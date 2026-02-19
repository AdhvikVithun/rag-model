"""
Prompt Builder Module
Constructs grounded prompts with strict citation requirements
"""

from typing import Dict, List, Optional
from dataclasses import dataclass

from retrieval.hybrid_retriever import RetrievalResult
from ingestion.chunker import Chunk


# System prompt for strict grounding - ZERO HALLUCINATION for legal documents
SYSTEM_PROMPT = """You are a Land Due Diligence Document Extraction Tool for Indian land records.

RULES:
1. ONLY use information from the EVIDENCE provided below. Do NOT use external knowledge.
2. Quote relevant text directly from the evidence.
3. If the answer is not in the evidence, say: "NOT FOUND in provided documents."
4. NEVER make legal conclusions, recommendations, or assumptions.
5. Keep answers concise and factual.

You extract facts from documents. You do NOT interpret or advise."""


@dataclass
class EvidenceItem:
    """Formatted evidence item for prompt"""
    chunk_id: str
    doc_id: str
    page: int
    chunk_type: str
    content: str
    rank: int


class PromptBuilder:
    """
    Builds prompts for the answer engine with:
    - Strict grounding instructions
    - Formatted evidence
    - Citation requirements
    """
    
    def __init__(self):
        self.system_prompt = SYSTEM_PROMPT
    
    def format_evidence(self, retrieval_result: RetrievalResult) -> List[EvidenceItem]:
        """
        Format retrieval results as evidence items
        
        Args:
            retrieval_result: Results from hybrid retriever
            
        Returns:
            List of formatted evidence items
        """
        evidence = []
        for result in retrieval_result.results:
            chunk = result.chunk
            evidence.append(EvidenceItem(
                chunk_id=chunk.chunk_id,
                doc_id=chunk.doc_id,
                page=chunk.page_number,
                chunk_type=chunk.chunk_type,
                content=chunk.content,
                rank=result.rank
            ))
        return evidence
    
    def build_evidence_section(self, evidence: List[EvidenceItem]) -> str:
        """Build formatted evidence section for prompt"""
        if not evidence:
            return "NO EVIDENCE AVAILABLE\n"
        
        sections = []
        sections.append("EVIDENCE:")
        
        for item in evidence:
            # Truncate content to avoid overwhelming the LLM context
            content = item.content
            if len(content) > 800:
                content = content[:800] + "..."
            
            sections.append(f"""
[{item.rank}] Source: {item.doc_id} | Page: {item.page}
{content}
""")
        
        sections.append("--- END OF EVIDENCE ---")
        
        return "\n".join(sections)
    
    def build_qa_prompt(self, 
                        question: str,
                        retrieval_result: RetrievalResult,
                        additional_instructions: Optional[str] = None) -> str:
        """
        Build complete QA prompt with evidence and grounding rules
        
        Args:
            question: User's question
            retrieval_result: Retrieved evidence
            additional_instructions: Optional extra instructions
            
        Returns:
            Complete prompt string
        """
        evidence = self.format_evidence(retrieval_result)
        evidence_section = self.build_evidence_section(evidence)
        
        prompt_parts = [
            evidence_section,
            "",
            "QUESTION:",
            question,
            "",
            "Answer the question using ONLY the evidence above.",
            "Quote relevant text from the evidence.",
            "Cite sources as [Source: DOC_ID, Page: N].",
            "If the answer is not in the evidence, say: NOT FOUND in provided documents.",
            "",
        ]
        
        if additional_instructions:
            prompt_parts.extend([
                "ADDITIONAL INSTRUCTIONS:",
                additional_instructions,
                ""
            ])
        
        prompt_parts.extend([
            "Now answer the question:"
        ])
        
        return "\n".join(prompt_parts)
    
    def build_mortgage_analysis_prompt(self, 
                                        retrieval_result: RetrievalResult) -> str:
        """
        Specialized prompt for mortgage/encumbrance analysis
        """
        question = """Analyze the encumbrance history and identify:
1. All mortgage entries (உரிமை வைப்பு, hypothecation, equitable mortgage)
2. Whether each mortgage has been released/discharged
3. Any active/pending encumbrances

For each mortgage found, provide:
- Document Number
- Date
- Nature
- Mortgagor (who mortgaged)
- Mortgagee (to whom)
- Status: ACTIVE / RELEASED / UNCLEAR"""
        
        additional = """Pay special attention to:
- Release deeds or discharge entries referencing mortgage doc numbers
- The word "ரத்து" (cancellation)
- Entries marked as "விடுவிப்பு" (release)
- If a mortgage has no corresponding release, mark as ACTIVE"""
        
        return self.build_qa_prompt(question, retrieval_result, additional)
    
    def build_ownership_chain_prompt(self, 
                                      retrieval_result: RetrievalResult) -> str:
        """
        Specialized prompt for ownership chain verification
        """
        question = """Trace the ownership chain (chain of title) for this property.

For each transfer, identify:
1. Previous Owner (Seller/Transferor)
2. New Owner (Buyer/Transferee)  
3. Document Number and Date
4. Nature of transfer (Sale/Gift/Partition/Inheritance)

List transfers in chronological order.
Flag any gaps or breaks in the chain."""
        
        additional = """Important:
- A valid chain requires each new owner to have acquired from the previous owner
- Look for partition deeds, settlement deeds, gift deeds in addition to sales
- Mark "CHAIN BREAK" if any transfer doesn't link to previous owner"""
        
        return self.build_qa_prompt(question, retrieval_result, additional)
    
    def build_property_details_prompt(self,
                                       retrieval_result: RetrievalResult) -> str:
        """
        Specialized prompt for property details extraction
        """
        question = """Extract all property identification details:

1. Survey Number(s)
2. Village/Town
3. Taluk
4. District
5. Extent/Area (in acres, cents, hectares, sq.ft as mentioned)
6. Boundaries (North, South, East, West)
7. Patta Number (if available)
8. Door/Plot Number (if applicable)"""
        
        additional = """Note any discrepancies if different documents show different details.
Mark as "NOT MENTIONED" if a field is not in the evidence."""
        
        return self.build_qa_prompt(question, retrieval_result, additional)
    
    def build_ec_summary_prompt(self,
                                 retrieval_result: RetrievalResult) -> str:
        """
        Specialized prompt for EC summary
        """
        question = """Provide a summary of the Encumbrance Certificate:

1. Period covered (From date - To date)
2. Total number of entries
3. Breakdown by type:
   - Sale transactions
   - Mortgage/Hypothecation
   - Gift/Settlement
   - Release/Discharge
   - Partition
   - Others
4. Any notable concerns or red flags"""
        
        additional = """Count entries carefully.
If some entries are unclear, provide a range and explain."""
        
        return self.build_qa_prompt(question, retrieval_result, additional)
    
    def build_custom_prompt(self,
                            question: str,
                            evidence_chunks: List[Chunk],
                            task_type: str = "analysis") -> str:
        """
        Build prompt from raw chunks (without RetrievalResult)
        
        Args:
            question: User's question
            evidence_chunks: List of Chunk objects
            task_type: Type of task (analysis, extraction, verification)
            
        Returns:
            Complete prompt string
        """
        # Create mock retrieval result
        from retrieval.reranker import RerankedResult
        
        results = [
            RerankedResult(
                chunk=chunk,
                original_score=1.0,
                rerank_score=1.0,
                combined_score=1.0,
                rank=i+1
            )
            for i, chunk in enumerate(evidence_chunks)
        ]
        
        mock_result = RetrievalResult(
            query=question,
            results=results,
            property_filter_applied=False,
            property_identifier=None,
            vector_count=len(results),
            bm25_count=len(results),
            final_count=len(results)
        )
        
        # Task-specific instructions
        task_instructions = {
            "analysis": None,
            "extraction": "Extract and list all requested information without interpretation.",
            "verification": "Verify each claim against the evidence. Mark as VERIFIED, NOT FOUND, or CONTRADICTED.",
            "comparison": "Compare information across documents. Note any discrepancies."
        }
        
        return self.build_qa_prompt(
            question, 
            mock_result, 
            task_instructions.get(task_type)
        )
    
    def get_system_prompt(self) -> str:
        """Get the system prompt for LLM"""
        return self.system_prompt
