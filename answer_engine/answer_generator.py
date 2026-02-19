"""
Answer Generator Module
Orchestrates retrieval, prompting, and answer generation with citations
"""

import re
import logging
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field

from .llm_client import LLMClient, LLMResponse
from .prompt_builder import PromptBuilder
from .grounding_validator import GroundingValidator, GroundingResult
from retrieval.hybrid_retriever import HybridRetriever, RetrievalResult
from ingestion.chunker import Chunk

logger = logging.getLogger(__name__)


@dataclass
class Citation:
    """Parsed citation from answer"""
    doc_id: str
    page: int
    chunk_id: Optional[str] = None
    raw: str = ""


@dataclass
class EvidenceTableRow:
    """Row from evidence table"""
    rank: int
    chunk_id: str
    quote: str
    supports: str


@dataclass
class StructuredAnswer:
    """Structured answer with citations and evidence"""
    question: str
    answer_text: str
    evidence_table: List[EvidenceTableRow]
    citations: List[Citation]
    sources_used: List[Chunk]
    not_found: bool
    confidence: str  # "high", "medium", "low", "none"
    warnings: List[str] = field(default_factory=list)
    raw_response: str = ""
    generation_time: float = 0.0


class AnswerGenerator:
    """
    Generates grounded answers with citations
    Orchestrates the full RAG pipeline
    """
    
    def __init__(self,
                 retriever: HybridRetriever,
                 llm_client: Optional[LLMClient] = None):
        """
        Initialize answer generator
        
        Args:
            retriever: Configured HybridRetriever
            llm_client: Optional LLM client (creates default if not provided)
        """
        self.retriever = retriever
        self.llm_client = llm_client or LLMClient()
        self.prompt_builder = PromptBuilder()
        self.grounding_validator = GroundingValidator(strict_mode=False)
    
    def _parse_citations(self, text: str) -> List[Citation]:
        """
        Extract citations from answer text
        Supports multiple formats:
          [Source: DOC_ID, Page: N]
          [doc:DOC_ID p:PAGE chunk:CHUNK_ID]
        """
        citations = []
        seen = set()
        
        # Pattern 1: Simplified format [Source: DOC_ID, Page: N]
        pattern1 = r'\[Source:\s*([^,\]]+),\s*Page:\s*(\d+)\]'
        for match in re.finditer(pattern1, text):
            key = (match.group(1).strip(), int(match.group(2)))
            if key not in seen:
                seen.add(key)
                citations.append(Citation(
                    doc_id=match.group(1).strip(),
                    page=int(match.group(2)),
                    raw=match.group(0)
                ))
        
        # Pattern 2: Original format [doc:DOC_ID p:PAGE chunk:CHUNK_ID]
        pattern2 = r'\[doc:([^\s\]]+)\s+p:(\d+)(?:\s+chunk:([^\]]+))?\]'
        for match in re.finditer(pattern2, text):
            key = (match.group(1), int(match.group(2)))
            if key not in seen:
                seen.add(key)
                citations.append(Citation(
                    doc_id=match.group(1),
                    page=int(match.group(2)),
                    chunk_id=match.group(3) if match.group(3) else None,
                    raw=match.group(0)
                ))
        
        return citations
    
    def _parse_evidence_table(self, text: str) -> List[EvidenceTableRow]:
        """
        Parse evidence table from answer
        """
        rows = []
        
        # Look for table section
        table_match = re.search(r'## Evidence Table\s*([\s\S]*?)(?=## |$)', text)
        if not table_match:
            return rows
        
        table_text = table_match.group(1)
        
        # Parse table rows (skip header)
        row_pattern = r'\|\s*(\d+)\s*\|\s*([^\|]+)\s*\|\s*([^\|]+)\s*\|\s*([^\|]+)\s*\|'
        
        for match in re.finditer(row_pattern, table_text):
            try:
                rows.append(EvidenceTableRow(
                    rank=int(match.group(1)),
                    chunk_id=match.group(2).strip(),
                    quote=match.group(3).strip(),
                    supports=match.group(4).strip()
                ))
            except ValueError:
                continue
        
        return rows
    
    def _extract_final_answer(self, text: str) -> str:
        """Extract the actual answer from the LLM response, cleaning out any metadata"""
        if not text or not text.strip():
            return "NOT FOUND in provided documents."
        
        # Look for Final Answer section
        answer_match = re.search(r'##\s*Final\s*Answer\s*([\s\S]*?)(?=##\s|$)', text)
        if answer_match:
            answer = answer_match.group(1).strip()
            if answer and len(answer) > 20:
                return answer
        
        # Try alternative headers
        for header in [r'Answer:', r'Response:', r'Conclusion:']:
            match = re.search(header + r'\s*([\s\S]*?)(?=##\s|$)', text, re.IGNORECASE)
            if match:
                answer = match.group(1).strip()
                if answer and len(answer) > 20:
                    return answer
        
        # Detect garbage output: if the text is mostly numbers/IDs, reject it
        # This catches cases where the LLM dumps chunk IDs instead of answering
        words = text.split()
        if len(words) > 20:
            num_count = sum(1 for w in words if w.strip(',').isdigit())
            if num_count / len(words) > 0.5:
                logger.warning(f"Detected garbage output (mostly numbers/IDs). Rejecting.")
                return "NOT FOUND in provided documents. Please rephrase your question."
        
        # Just return the full text (LLM might not follow format)
        return text.strip()
    
    def _calculate_confidence(self, 
                               answer: str, 
                               citations: List[Citation],
                               evidence_count: int) -> str:
        """
        Calculate confidence level based on citations and evidence
        """
        # Check for "not found" indicators
        not_found_patterns = [
            "not found in provided documents",
            "no information available",
            "evidence does not contain",
            "cannot determine",
            "inconclusive"
        ]
        
        answer_lower = answer.lower()
        for pattern in not_found_patterns:
            if pattern in answer_lower:
                return "none"
        
        # Calculate based on citation density
        if not citations:
            return "low"
        
        citation_ratio = len(citations) / max(1, len(answer.split('.')))  # Citations per sentence
        
        if citation_ratio >= 0.5 and len(citations) >= 3:
            return "high"
        elif citation_ratio >= 0.3 or len(citations) >= 2:
            return "medium"
        else:
            return "low"
    
    def _get_sources_used(self, 
                           citations: List[Citation],
                           retrieval_result: RetrievalResult) -> List[Chunk]:
        """Get chunks that were actually cited, or top evidence if no citations"""
        cited_ids = set()
        for citation in citations:
            if citation.chunk_id:
                cited_ids.add(citation.chunk_id)
            # Also match by doc_id and page
            for result in retrieval_result.results:
                chunk = result.chunk
                if (chunk.doc_id == citation.doc_id and 
                    chunk.page_number == citation.page):
                    cited_ids.add(chunk.chunk_id)
        
        cited_chunks = [
            r.chunk for r in retrieval_result.results
            if r.chunk.chunk_id in cited_ids
        ]
        
        # If no citations were parsed, return top evidence chunks
        if not cited_chunks and retrieval_result.results:
            return [r.chunk for r in retrieval_result.results[:3]]
        
        return cited_chunks
    
    def answer(self,
               question: str,
               top_k: int = 6,
               property_key: Optional[str] = None) -> StructuredAnswer:
        """
        Generate grounded answer to a question
        
        Args:
            question: User's question
            top_k: Number of evidence chunks to retrieve
            property_key: Optional property filter
            
        Returns:
            StructuredAnswer with citations
        """
        logger.info(f"Generating answer for: {question[:100]}...")
        
        # Step 1: Retrieve evidence
        retrieval_result = self.retriever.retrieve(
            query=question,
            top_k=top_k,
            property_key=property_key
        )
        
        if not retrieval_result.results:
            return StructuredAnswer(
                question=question,
                answer_text="NOT FOUND in provided documents. No relevant evidence was retrieved.",
                evidence_table=[],
                citations=[],
                sources_used=[],
                not_found=True,
                confidence="none",
                warnings=["No evidence retrieved for this query"]
            )
        
        # Step 2: Build prompt
        prompt = self.prompt_builder.build_qa_prompt(question, retrieval_result)
        system_prompt = self.prompt_builder.get_system_prompt()
        
        # Step 3: Generate answer
        try:
            response = self.llm_client.generate(
                prompt=prompt,
                system_prompt=system_prompt
            )
        except Exception as e:
            logger.error(f"LLM generation failed: {e}")
            return StructuredAnswer(
                question=question,
                answer_text=f"Error generating answer: {e}",
                evidence_table=[],
                citations=[],
                sources_used=[],
                not_found=True,
                confidence="none",
                warnings=["LLM generation failed"]
            )
        
        # Step 4: Parse response
        raw_response = response.content
        citations = self._parse_citations(raw_response)
        evidence_table = self._parse_evidence_table(raw_response)
        answer_text = self._extract_final_answer(raw_response)
        
        # Step 5: Calculate confidence
        confidence = self._calculate_confidence(
            answer_text, 
            citations, 
            len(retrieval_result.results)
        )
        
        # Step 6: Get sources used
        sources_used = self._get_sources_used(citations, retrieval_result)
        
        # Step 7: GROUNDING VALIDATION (anti-hallucination)
        evidence_chunks = [r.chunk for r in retrieval_result.results]
        grounding_result = self.grounding_validator.validate(
            answer_text=answer_text,
            evidence_chunks=evidence_chunks,
            citations=citations,
            raw_response=raw_response
        )
        
        # Apply grounding result
        if grounding_result.confidence_adjustment == "reject":
            answer_text = grounding_result.validated_answer
            confidence = "none"
            logger.warning(f"Answer REJECTED by grounding validator: "
                          f"{grounding_result.hallucination_flags}")
        elif grounding_result.confidence_adjustment == "downgrade":
            if confidence == "high":
                confidence = "medium"
            elif confidence == "medium":
                confidence = "low"
            logger.info(f"Answer confidence DOWNGRADED by grounding validator")
        
        # Step 8: Check for warnings
        warnings = []
        warnings.extend(grounding_result.warnings)
        if not citations:
            warnings.append("No citations found in answer - verify against evidence")
        if confidence == "low":
            warnings.append("Low confidence answer - review evidence manually")
        if retrieval_result.property_filter_applied:
            warnings.append(f"Results filtered by property: {retrieval_result.property_identifier.key if retrieval_result.property_identifier else 'N/A'}")
        if grounding_result.hallucination_flags:
            warnings.append(f"Grounding flags: {len(grounding_result.hallucination_flags)} potential issues detected")
        
        not_found = confidence == "none" or "not found" in answer_text.lower()
        
        return StructuredAnswer(
            question=question,
            answer_text=answer_text,
            evidence_table=evidence_table,
            citations=citations,
            sources_used=sources_used,
            not_found=not_found,
            confidence=confidence,
            warnings=warnings,
            raw_response=raw_response,
            generation_time=response.generation_time
        )
    
    def analyze_mortgages(self, 
                          property_key: Optional[str] = None) -> StructuredAnswer:
        """
        Specialized mortgage/encumbrance analysis
        """
        retrieval_result = self.retriever.retrieve_ec_entries(
            query="mortgage encumbrance உரிமை வைப்பு அடமானம் hypothecation",
            entry_type=None,  # Get all types to find releases too
            top_k=20
        )
        
        prompt = self.prompt_builder.build_mortgage_analysis_prompt(retrieval_result)
        
        response = self.llm_client.generate(
            prompt=prompt,
            system_prompt=self.prompt_builder.get_system_prompt()
        )
        
        return self._process_response(
            question="Mortgage/Encumbrance Analysis",
            response=response,
            retrieval_result=retrieval_result
        )
    
    def trace_ownership(self,
                        property_key: Optional[str] = None) -> StructuredAnswer:
        """
        Trace ownership chain for a property
        """
        retrieval_result = self.retriever.retrieve(
            query="sale deed gift settlement partition ownership transfer விற்பனை தானம்",
            top_k=20,
            property_key=property_key
        )
        
        prompt = self.prompt_builder.build_ownership_chain_prompt(retrieval_result)
        
        response = self.llm_client.generate(
            prompt=prompt,
            system_prompt=self.prompt_builder.get_system_prompt()
        )
        
        return self._process_response(
            question="Ownership Chain Analysis",
            response=response,
            retrieval_result=retrieval_result
        )
    
    def summarize_ec(self,
                     property_key: Optional[str] = None) -> StructuredAnswer:
        """
        Summarize Encumbrance Certificate
        """
        retrieval_result = self.retriever.retrieve_ec_entries(
            query="encumbrance certificate EC சுமை சான்றிதழ்",
            top_k=50  # Get all EC entries
        )
        
        prompt = self.prompt_builder.build_ec_summary_prompt(retrieval_result)
        
        response = self.llm_client.generate(
            prompt=prompt,
            system_prompt=self.prompt_builder.get_system_prompt()
        )
        
        return self._process_response(
            question="EC Summary",
            response=response,
            retrieval_result=retrieval_result
        )
    
    def _process_response(self,
                           question: str,
                           response: LLMResponse,
                           retrieval_result: RetrievalResult) -> StructuredAnswer:
        """Helper to process LLM response into StructuredAnswer with grounding validation"""
        raw_response = response.content
        citations = self._parse_citations(raw_response)
        evidence_table = self._parse_evidence_table(raw_response)
        answer_text = self._extract_final_answer(raw_response)
        confidence = self._calculate_confidence(
            answer_text, citations, len(retrieval_result.results)
        )
        sources_used = self._get_sources_used(citations, retrieval_result)
        
        # Grounding validation
        evidence_chunks = [r.chunk for r in retrieval_result.results]
        grounding_result = self.grounding_validator.validate(
            answer_text=answer_text,
            evidence_chunks=evidence_chunks,
            citations=citations,
            raw_response=raw_response
        )
        
        warnings = []
        warnings.extend(grounding_result.warnings)
        
        if grounding_result.confidence_adjustment == "reject":
            answer_text = grounding_result.validated_answer
            confidence = "none"
        elif grounding_result.confidence_adjustment == "downgrade":
            if confidence == "high":
                confidence = "medium"
            elif confidence == "medium":
                confidence = "low"
        
        if not citations:
            warnings.append("No citations found in answer")
        if confidence == "low":
            warnings.append("Low confidence - review manually")
        
        return StructuredAnswer(
            question=question,
            answer_text=answer_text,
            evidence_table=evidence_table,
            citations=citations,
            sources_used=sources_used,
            not_found=confidence == "none",
            confidence=confidence,
            warnings=warnings,
            raw_response=raw_response,
            generation_time=response.generation_time
        )
