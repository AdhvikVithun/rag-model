"""
Grounding Validator Module
Post-processes LLM answers to detect and remove hallucinated content.

This is the LAST LINE OF DEFENSE against hallucination in legal document analysis.
Every answer passes through this validator before reaching the user.
"""

import re
import logging
from typing import Dict, List, Optional, Tuple, Set
from dataclasses import dataclass, field
from collections import Counter
from difflib import SequenceMatcher
from datetime import datetime

logger = logging.getLogger(__name__)

# Words that signal the LLM is using external knowledge (hallucination markers)
# NOTE: Keep this focused — overly aggressive lists cause every answer to be rejected,
# resulting in the same generic fallback for different questions.
HALLUCINATION_MARKERS = [
    # Speculation / uncertainty hedging (strong signals only)
    "based on my knowledge", "from my understanding",
    "it is likely", "it appears that", "one would expect",
    "as per standard practice", "according to common practice",
    # Legal conclusions (forbidden — LLM should not conclude)
    "title is clear", "title appears clear",
    "property is free from", "no legal issues",
    "safe to proceed", "safe to purchase",
    "legally valid", "legally sound",
    "i recommend", "i suggest", "i advise",
    # External knowledge injection (strong signals)
    "the law requires", "legally speaking",
    "as per government", "government guidelines",
]

# Tamil hallucination markers
TAMIL_HALLUCINATION_MARKERS = [
    "என் அறிவின் படி",  # "according to my knowledge"
    "என் புரிதலின் படி",  # "from my understanding"
    "பொதுவாக",  # "generally"
    "சட்டப்படி",  # "as per law" (external knowledge)
    "அரசாங்க விதிகள்",  # "government rules"
    "சட்டரீதியாக",  # "legally"
    "நான் பரிந்துரைக்கிறேன்",  # "I recommend"
    "வாங்க பாதுகாப்பானது",  # "safe to purchase"
]

# Phrases that are acceptable even without citations
SAFE_PHRASES = [
    "not found in provided documents",
    "evidence is inconclusive",
    "requires verification",
    "no evidence",
    "no relevant evidence",
    "not mentioned in the evidence",
    "not present in the documents",
]

# Tamil safe phrases
TAMIL_SAFE_PHRASES = [
    "ஆவணங்களில் குறிப்பிடப்படவில்லை",  # "not mentioned in documents"
    "சான்றுகள் இல்லை",  # "no evidence"
    "சரிபார்க்க வேண்டும்",  # "needs verification"
    "தகவல் இல்லை",  # "no information"
]

# Tamil legal terms for entity extraction
TAMIL_LEGAL_TERMS = {
    "சர்வே": "survey",
    "சர்வே எண்": "survey_no",
    "வில்லங்கம்": "encumbrance",
    "அடமானம்": "mortgage",
    "பத்திரம்": "deed",
    "உரிமை": "ownership",
    "பதிவு": "registration",
    "கிராமம்": "village",
    "பட்டா": "patta",
}

# Document types (English + Tamil)
DOCUMENT_TYPES = {
    'sale_deed': r'(?:sale\s*deed|conveyance\s*deed|விற்பனை\s*பத்திரம்)',
    'gift_deed': r'(?:gift\s*deed|donation\s*deed|தானப்\s*பத்திரம்)',
    'partition_deed': r'(?:partition\s*deed|பங்கீட்டு\s*பத்திரம்)',
    'mortgage_deed': r'(?:mortgage\s*deed|அடமானச்\s*பத்திரம்)',
    'lease_deed': r'(?:lease\s*deed|குத்தகை\s*பத்திரம்)',
    'poa': r'(?:power\s*of\s*attorney|POA|அதிகார\s*பத்திரம்)',
    'will': r'(?:testament|will|உயில்)',
    'release_deed': r'(?:release\s*deed|cancellation\s*deed)',
    'settlement_deed': r'(?:settlement\s*deed|compromise\s*deed)',
    'exchange_deed': r'(?:exchange\s*deed|மாற்று\s*பத்திரம்)',
}

# Property classification types
PROPERTY_TYPES = {
    'residential': r'(?:residential|dwelling|house|apartment|flat|villa|குடியிருப்பு|வீடு)',
    'commercial': r'(?:commercial|shop|office|warehouse|godown|showroom|வணிக|கடை)',
    'agricultural': r'(?:agricultural|farm|crop|cultivation|wet\s*land|dry\s*land|poramboke|விவசாய|நன்செய்|புன்செய்)',
    'industrial': r'(?:industrial|factory|manufacturing|workshop)',
}

# Encumbrance types
ENCUMBRANCE_TYPES = {
    'simple_mortgage': r'simple\s*mortgage',
    'equitable_mortgage': r'equitable\s*mortgage',
    'registered_mortgage': r'registered\s*mortgage',
    'hypothecation': r'hypothecation',
    'lien': r'lien',
    'charge': r'charge',
    'attachment': r'attachment\s*order',
    'garnishment': r'garnishment',
}


@dataclass
class GroundingResult:
    """Result of grounding validation"""
    original_answer: str
    validated_answer: str
    is_grounded: bool
    hallucination_flags: List[str] = field(default_factory=list)
    uncited_claims: List[str] = field(default_factory=list)
    confidence_adjustment: str = ""  # "", "downgrade", "reject"
    warnings: List[str] = field(default_factory=list)


class GroundingValidator:
    """
    Validates that LLM answers are strictly grounded in retrieved evidence.
    
    Checks performed:
    1. Hallucination marker detection (forbidden words/phrases)
    2. Citation completeness (every claim must have a citation)
    3. Citation validity (cited chunk IDs must exist in evidence)
    4. Content overlap verification (answer text must overlap with evidence)
    """
    
    def __init__(self, strict_mode: bool = False):
        """
        Args:
            strict_mode: If True, reject answers with any hallucination markers.
                         If False (default), downgrade confidence but keep the answer.
                         Using False prevents all questions getting the same generic rejection.
        """
        self.strict_mode = strict_mode
    
    def validate(self,
                 answer_text: str,
                 evidence_chunks: List,  # List of Chunk objects
                 citations: List,        # List of Citation objects
                 raw_response: str = "") -> GroundingResult:
        """
        Validate that the answer is grounded in evidence.
        
        Args:
            answer_text: The extracted final answer text
            evidence_chunks: The evidence chunks that were provided to the LLM
            citations: Parsed citations from the answer
            raw_response: Full raw LLM response
            
        Returns:
            GroundingResult with validation details
        """
        flags = []
        warnings = []
        uncited = []
        
        # Check 0: Garbage detection (chunk ID dumps, repetition, malformed output)
        if self._is_garbage_answer(answer_text):
            return GroundingResult(
                original_answer=answer_text,
                validated_answer="⚠ The generated answer appears to be malformed or contains garbage output. Please try rephrasing your question or re-uploading the documents.",
                is_grounded=False,
                hallucination_flags=["Garbage output detected"],
                confidence_adjustment="reject",
                warnings=["Answer rejected: garbage/malformed output detected"]
            )
        
        # Check 1: Hallucination marker detection (English + Tamil)
        marker_flags = self._check_hallucination_markers(answer_text)
        flags.extend(marker_flags)
        
        # Check 2: Citation completeness
        uncited_claims = self._check_citation_completeness(answer_text)
        uncited.extend(uncited_claims)
        
        # Check 3: Citation validity (do cited IDs exist in evidence?)
        invalid_citations = self._check_citation_validity(citations, evidence_chunks)
        if invalid_citations:
            flags.extend([f"Invalid citation: {c}" for c in invalid_citations])
        
        # Check 4: Content overlap — does answer text actually appear in evidence?
        overlap_score = self._check_content_overlap(answer_text, evidence_chunks)
        if overlap_score < 0.05 and not self._is_not_found_answer(answer_text):
            flags.append(f"Very low evidence overlap ({overlap_score:.0%}): "
                        f"answer may contain fabricated content")
        
        # Check 5: Temporal consistency (dates make sense?)
        temporal_warnings = self._check_temporal_consistency(answer_text)
        if temporal_warnings:
            warnings.extend(temporal_warnings)
        
        # Check 6: Cross-reference validation (Survey Nos, Doc Nos match evidence?)
        xref_warnings = self._validate_cross_references(answer_text, evidence_chunks)
        if xref_warnings:
            warnings.extend(xref_warnings)
        
        # Determine grounding status
        is_grounded = len(flags) == 0
        confidence_adjustment = ""
        
        if flags:
            if self.strict_mode and len(flags) >= 3:
                # Only reject in strict mode when MANY hallucination flags
                confidence_adjustment = "reject"
                warnings.append("STRICT MODE: Answer rejected due to multiple hallucination markers")
            else:
                # Downgrade confidence but keep the answer (avoid same generic rejection)
                confidence_adjustment = "downgrade"
                warnings.append("Answer contains potentially ungrounded content — confidence reduced")
        
        if uncited and not self._is_not_found_answer(answer_text):
            warnings.append(f"{len(uncited)} claim(s) without citations")
            if not confidence_adjustment:
                confidence_adjustment = "downgrade"
        
        # Build validated answer
        validated_answer = answer_text
        if confidence_adjustment == "reject":
            validated_answer = self._build_safe_answer(answer_text, flags, evidence_chunks)
        
        result = GroundingResult(
            original_answer=answer_text,
            validated_answer=validated_answer,
            is_grounded=is_grounded,
            hallucination_flags=flags,
            uncited_claims=uncited,
            confidence_adjustment=confidence_adjustment,
            warnings=warnings
        )
        
        if flags:
            logger.warning(f"Grounding validation failed: {len(flags)} flags: {flags}")
        else:
            logger.info("Grounding validation passed")
        
        return result
    
    def _check_hallucination_markers(self, text: str) -> List[str]:
        """Check for words/phrases that indicate hallucination (English + Tamil)"""
        text_lower = text.lower()
        found = []
        
        # Check English markers
        for marker in HALLUCINATION_MARKERS:
            if marker in text_lower:
                # Make sure it's not inside a quoted evidence passage
                # (evidence itself might contain these words)
                if not self._is_inside_quote(text, marker):
                    found.append(f"Hallucination marker: \"{marker}\"")
        
        # Check Tamil markers
        for marker in TAMIL_HALLUCINATION_MARKERS:
            if marker in text:
                if not self._is_inside_quote(text, marker):
                    found.append(f"Tamil hallucination marker: \"{marker}\"")
        
        return found
    
    def _is_inside_quote(self, text: str, marker: str) -> bool:
        """Check if a marker appears inside a quoted passage (evidence quote)"""
        # Find the marker position
        pos = text.lower().find(marker.lower())
        if pos == -1:
            return False
        
        # Count quotes before this position
        text_before = text[:pos]
        double_quotes = text_before.count('"')
        
        # If odd number of quotes before, we're inside a quote
        return double_quotes % 2 == 1
    
    def _check_citation_completeness(self, text: str) -> List[str]:
        """Context-aware citation checking - only flags factual claims that need citations"""
        uncited = []
        
        # Split into sentences
        sentences = re.split(r'(?<=[.!?])\s+', text)
        
        # Multiple citation formats
        citation_pattern = r'\[(?:doc:[^\]]+|Source:[^\]]+)\]'
        
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
            
            # Skip safe phrases (NOT FOUND, etc.) - English + Tamil
            if self._is_safe_phrase(sentence):
                continue
            
            # Skip table rows and headers
            if sentence.startswith('|') or sentence.startswith('#'):
                continue
            
            # Skip very short fragments
            if len(sentence) < 15:
                continue
            
            # Skip non-factual content (questions, meta-statements)
            if self._is_non_factual(sentence):
                continue
            
            # Check if this sentence needs a citation
            if not self._needs_citation(sentence):
                continue
            
            # Check if this sentence has a citation
            if not re.search(citation_pattern, sentence):
                # This is a factual claim without citation
                uncited.append(sentence[:100])
        
        return uncited
    
    def _check_citation_validity(self, citations: List, evidence_chunks: List) -> List[str]:
        """Check that cited chunk IDs actually exist in evidence"""
        if not citations or not evidence_chunks:
            return []
        
        evidence_chunk_ids = set()
        evidence_doc_ids = set()
        for chunk in evidence_chunks:
            evidence_chunk_ids.add(chunk.chunk_id)
            evidence_doc_ids.add(chunk.doc_id)
        
        invalid = []
        for citation in citations:
            # Check doc_id exists
            if citation.doc_id not in evidence_doc_ids:
                invalid.append(f"doc:{citation.doc_id} not in evidence")
            # Check chunk_id if provided
            if citation.chunk_id and citation.chunk_id not in evidence_chunk_ids:
                invalid.append(f"chunk:{citation.chunk_id} not in evidence")
        
        return invalid
    
    def _check_content_overlap(self, answer: str, evidence_chunks: List) -> float:
        """
        Multi-level overlap checking: phrases, words, and entities.
        Now includes fuzzy matching for spelling variations.
        """
        if not evidence_chunks or not answer:
            return 0.0
        
        evidence_text = " ".join(chunk.content for chunk in evidence_chunks)
        
        # Level 1: Phrase overlap (3-grams) - 30% weight
        phrase_overlap = self._calculate_phrase_overlap(answer, evidence_text, n=3)
        
        # Level 2: Word overlap (current approach) - 25% weight
        word_overlap = self._calculate_word_overlap(answer, evidence_text)
        
        # Level 3: Entity overlap (numbers, IDs, dates) - 25% weight
        entity_overlap = self._calculate_entity_overlap(answer, evidence_text)
        
        # Level 4: Fuzzy entity matching (spelling variations) - 20% weight
        fuzzy_overlap = self._fuzzy_match_entities(answer, evidence_text)
        
        # Weighted combination
        total_overlap = (
            0.30 * phrase_overlap +
            0.25 * word_overlap +
            0.25 * entity_overlap +
            0.20 * fuzzy_overlap
        )
        
        logger.debug(f"Overlap breakdown - Phrase: {phrase_overlap:.2f}, "
                    f"Word: {word_overlap:.2f}, Entity: {entity_overlap:.2f}, "
                    f"Fuzzy: {fuzzy_overlap:.2f}, Total: {total_overlap:.2f}")
        
        return total_overlap
    
    def _extract_significant_words(self, text: str) -> List[str]:
        """Extract significant words (skip common/stop words)"""
        common_words = {
            'the', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been',
            'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would',
            'could', 'should', 'may', 'might', 'can', 'shall', 'to',
            'of', 'in', 'for', 'on', 'with', 'at', 'by', 'from', 'as',
            'into', 'through', 'during', 'before', 'after', 'above',
            'below', 'between', 'under', 'again', 'further', 'then',
            'once', 'here', 'there', 'when', 'where', 'why', 'how',
            'all', 'each', 'every', 'both', 'few', 'more', 'most',
            'other', 'some', 'such', 'no', 'not', 'only', 'own',
            'same', 'so', 'than', 'too', 'very', 'just', 'because',
            'but', 'or', 'and', 'if', 'this', 'that', 'these', 'those',
            'it', 'its', 'they', 'them', 'their', 'we', 'our', 'you',
            'your', 'he', 'him', 'his', 'she', 'her', 'i', 'me', 'my',
            # Domain-specific common words (ok to appear)
            'document', 'documents', 'evidence', 'provided', 'found',
            'chunk', 'page', 'doc', 'table', 'answer',
        }
        
        words = re.findall(r'\b[a-zA-Z]{3,}\b', text.lower())
        return [w for w in words if w not in common_words]
    
    def _is_not_found_answer(self, text: str) -> bool:
        """Check if this is a NOT FOUND response"""
        text_lower = text.lower()
        return any(phrase in text_lower for phrase in SAFE_PHRASES)
    
    def _is_safe_phrase(self, sentence: str) -> bool:
        """Check if a sentence is a safe/system phrase (English + Tamil)"""
        s_lower = sentence.lower()
        # Check English safe phrases
        if any(phrase in s_lower for phrase in SAFE_PHRASES):
            return True
        # Check Tamil safe phrases
        if any(phrase in sentence for phrase in TAMIL_SAFE_PHRASES):
            return True
        return False
    
    def _is_garbage_answer(self, text: str) -> bool:
        """
        Enhanced garbage detection for malformed LLM outputs.
        
        Detects:
        1. Excessive chunk IDs
        2. Repeated patterns
        3. Malformed citations
        4. Only table fragments
        5. Excessive special characters
        """
        if not text or len(text) < 10:
            return True
        
        words = text.split()
        if len(words) < 3:
            return True
        
        # Check 1: Too many chunk IDs (>50% of words are IDs)
        chunk_id_patterns = [
            r'\w+_\d+_\d+_\d+',  # download_123_456_789
            r'chunk\s*\d+',  # chunk 123
            r'\bID[:\s]*\d+',  # ID: 123
        ]
        chunk_id_count = sum(1 for w in words if any(re.match(p, w) for p in chunk_id_patterns))
        if chunk_id_count > len(words) * 0.5:
            logger.warning(f"Garbage detected: {chunk_id_count}/{len(words)} words are chunk IDs")
            return True
        
        # Check 2: Excessive repetition (same phrase repeated 3+ times)
        if self._has_excessive_repetition(text, threshold=3):
            logger.warning("Garbage detected: excessive repetition")
            return True
        
        # Check 3: Malformed citations (many unmatched brackets)
        bracket_diff = abs(text.count('[') - text.count(']'))
        if bracket_diff > 10 or (text.count('[') > 20 and bracket_diff > 3):
            logger.warning(f"Garbage detected: {bracket_diff} unmatched brackets")
            return True
        
        # Check 4: Only table fragments (>30% pipe characters)
        if text.count('|') > len(text) * 0.3:
            logger.warning("Garbage detected: only table fragments")
            return True
        
        # Check 5: Excessive special characters (>40% non-alphanumeric)
        # Allow Tamil Unicode range: \u0B80-\u0BFF
        alphanumeric_count = len(re.findall(r'[a-zA-Z0-9\u0B80-\u0BFF]', text))
        if alphanumeric_count < len(text) * 0.6:
            logger.warning(f"Garbage detected: only {alphanumeric_count}/{len(text)} alphanumeric chars")
            return True
        
        return False
    
    def _has_excessive_repetition(self, text: str, threshold: int = 3) -> bool:
        """Check if text has the same phrase repeated many times"""
        words = text.split()
        if len(words) < 15:
            return False
        
        # Check 5-word sliding window for repetition
        n = 5
        if len(words) < n:
            return False
        
        ngrams = [' '.join(words[i:i+n]) for i in range(len(words)-n+1)]
        counts = Counter(ngrams)
        most_common_count = counts.most_common(1)[0][1] if counts else 0
        
        return most_common_count >= threshold
    
    def _is_non_factual(self, text: str) -> bool:
        """Check if text is non-factual (questions, meta-statements)"""
        text_lower = text.lower()
        
        # Questions
        if text.strip().endswith('?'):
            return True
        
        # Meta-statements and headers
        non_factual_starts = [
            'based on', 'according to', 'as shown in', 'as mentioned',
            'note:', 'warning:', 'disclaimer:', 'summary:', 'conclusion:',
            'evidence shows', 'the document states', 'the evidence indicates'
        ]
        if any(text_lower.startswith(prefix) for prefix in non_factual_starts):
            return True
        
        return False
    
    def _needs_citation(self, text: str) -> bool:
        """Determine if a sentence makes a factual claim needing citation"""
        text_lower = text.lower()
        
        # Contains specific facts (numbers, dates, IDs)
        has_specific_facts = bool(re.search(
            r'(\d+|survey\s+no|rs\.|document\s+no|[\d\/]+|patta|mortgage|deed|registration)',
            text_lower
        ))
        
        # Contains Tamil legal terms
        has_tamil_legal = any(term in text for term in TAMIL_LEGAL_TERMS.keys())
        
        # Contains English legal terms
        legal_terms = [
            'encumbrance', 'mortgage', 'deed', 'transfer', 'ownership',
            'title', 'patta', 'registration', 'survey', 'property',
            'village', 'sale', 'purchase', 'document'
        ]
        has_legal_terms = any(term in text_lower for term in legal_terms)
        
        # Is substantive (>5 words)
        is_substantive = len(text.split()) > 5
        
        return (has_specific_facts or has_legal_terms or has_tamil_legal) and is_substantive
    
    def _calculate_phrase_overlap(self, answer: str, evidence: str, n: int = 3) -> float:
        """Calculate overlap of n-gram phrases between answer and evidence"""
        answer_ngrams = self._extract_ngrams(answer, n)
        evidence_ngrams = self._extract_ngrams(evidence, n)
        
        if not answer_ngrams:
            return 1.0
        
        overlap = answer_ngrams.intersection(evidence_ngrams)
        return len(overlap) / len(answer_ngrams)
    
    def _extract_ngrams(self, text: str, n: int) -> Set[str]:
        """Extract n-grams from text"""
        words = re.findall(r'\w+', text.lower())
        if len(words) < n:
            return set()
        return set(' '.join(words[i:i+n]) for i in range(len(words)-n+1))
    
    def _calculate_word_overlap(self, answer: str, evidence: str) -> float:
        """Calculate word-level overlap (original approach)"""
        answer_words = set(self._extract_significant_words(answer))
        if not answer_words:
            return 1.0
        
        evidence_words = set(self._extract_significant_words(evidence))
        overlap = answer_words.intersection(evidence_words)
        
        return len(overlap) / len(answer_words)
    
    def _calculate_entity_overlap(self, answer: str, evidence: str) -> float:
        """Calculate overlap of named entities (numbers, IDs, dates)"""
        answer_entities = self._extract_entities(answer)
        evidence_entities = self._extract_entities(evidence)
        
        if not answer_entities:
            return 1.0
        
        overlap = answer_entities.intersection(evidence_entities)
        return len(overlap) / len(answer_entities)
    
    def _extract_entities(self, text: str) -> Set[str]:
        """
        Comprehensive entity extraction for land due diligence documents.
        
        Extracts:
        - Property identifiers (Survey No, Plot No, Patta No)
        - Document references (Doc No, Book/Volume/Page)
        - Dates and year ranges
        - Financial amounts (Rs., EMI)
        - Location details (Village, Taluk, District, SRO)
        - Property measurements (acres, cents, sq.ft)
        - Person relations (S/o, W/o)
        - Entry/Serial numbers
        """
        entities = set()
        
        # 1. Survey numbers: 311/4B, 123/2A
        entities.update(re.findall(r'\d+/\d+[A-Z]?', text))
        
        # 2. Document numbers (English + Tamil)
        entities.update(re.findall(r'(?:Doc|Document|Reg|Registration)\s*(?:No|Number)[:\s]*(\d+)', text, re.I))
        entities.update(re.findall(r'(?:ஆவணம்|பதிவு)\s*(?:எண்)[:\s]*(\d+)', text))
        
        # 3. Dates (multiple formats)
        entities.update(re.findall(r'\d{1,2}[/-]\d{1,2}[/-]\d{2,4}', text))
        entities.update(re.findall(r'\d{4}-\d{2}-\d{2}', text))
        
        # 4. Year ranges: 2010-2020, 2015 to 2023
        year_ranges = re.findall(r'(\d{4}\s*[-–to]\s*\d{4})', text)
        entities.update(year_ranges)
        
        # 5. Amounts (Rs. in English + Tamil)
        entities.update(re.findall(r'[Rr]s\.?\s*[\d,]+', text))
        entities.update(re.findall(r'ரூ\.?\s*[\d,]+', text))
        
        # 6. Village names (English + Tamil)
        village_pattern = r'(?:Village|கிராமம்)[:\s]*([\w\s]+?)(?:[,.]|$)'
        villages = re.findall(village_pattern, text, re.I)
        entities.update(v.strip() for v in villages if v.strip())
        
        # 7. Plot/Door numbers
        entities.update(re.findall(r'(?:Plot|Door)\s*(?:No|Number)[:\s]*(\d+[A-Z]?)', text, re.I))
        
        # 8. Patta numbers (English + Tamil)
        entities.update(re.findall(r'(?:Patta|பட்டா)\s*(?:No|Number|எண்)[:\s]*(\d+)', text, re.I))
        
        # 9. Assessment numbers
        entities.update(re.findall(r'(?:Assessment|Assmt)\s*(?:No|Number)[:\s]*(\d+)', text, re.I))
        
        # 10. Book/Volume/Page references
        entities.update(re.findall(r'(?:Book|Volume|Vol)\s*(?:No|Number)[:\s]*(\d+)', text, re.I))
        entities.update(re.findall(r'Page\s*(?:No|Number)[:\s]*(\d+)', text, re.I))
        
        # 11. Extent/Area measurements
        extent_pattern = r'\d+\.?\d*\s*(?:acres?|cents?|grounds?|sq\.?\s*(?:ft|m|yards?)|hectares?)'
        entities.update(re.findall(extent_pattern, text, re.I))
        
        # 12. Sub-Registrar Office (SRO)
        sro_pattern = r'(?:Sub[\s-]?Registrar|SRO)\s*(?:Office)?[:\s]*([A-Za-z\s]+?)(?:,|\.|\s+Taluk)'
        sro_matches = re.findall(sro_pattern, text, re.I)
        entities.update(s.strip() for s in sro_matches if s.strip())
        
        # 13. Taluk/District (English + Tamil)
        taluk_pattern = r'(?:Taluk|Taluka|வட்டம்)[:\s]*([A-Za-z\s]+?)(?:,|\.)'
        taluk_matches = re.findall(taluk_pattern, text, re.I)
        entities.update(t.strip() for t in taluk_matches if t.strip())
        
        district_pattern = r'(?:District|Dt|மாவட்டம்)[:\s]*([A-Za-z\s]+?)(?:,|\.)'
        district_matches = re.findall(district_pattern, text, re.I)
        entities.update(d.strip() for d in district_matches if d.strip())
        
        # 14. Person relations (S/o, W/o, D/o)
        entities.update(re.findall(r'[SWD]/[Oo]\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)', text))
        
        # 15. Entry numbers (common in EC documents)
        entities.update(re.findall(r'Entry\s*(?:No|Number)[:\s]*(\d+)', text, re.I))
        
        # 16. Serial/Item numbers
        entities.update(re.findall(r'(?:Sl|Serial|Item)\s*(?:No|Number)[:\s]*(\d+)', text, re.I))
        
        # 17. Ward numbers
        entities.update(re.findall(r'Ward\s*(?:No|Number)?[:\s]*(\d+)', text, re.I))
        
        # 18. Zone information
        zone_matches = re.findall(r'Zone[:\s]*([A-Z]+(?:\s+[A-Z]+)*)', text)
        entities.update(z.strip() for z in zone_matches if z.strip())
        
        # 19. Road width (30 feet road, 40 ft wide road)
        road_pattern = r'(\d+)\s*(?:feet|ft|meter|m)\s*(?:wide\s+)?road'
        entities.update(re.findall(road_pattern, text, re.I))
        
        # 20. Age mentions (useful for person identification)
        entities.update(re.findall(r'(?:aged?|age)[:\s]*(\d+)\s*years?', text, re.I))
        
        return entities
    
    def _extract_boundaries(self, text: str) -> Dict[str, str]:
        """Extract property boundaries (North, South, East, West)"""
        boundaries = {}
        
        # English boundaries
        patterns = {
            'North': r'(?:North|Northern|N)[:\s-]+([^,;.]+?)(?:,|;|\.|South|East|West|$)',
            'South': r'(?:South|Southern|S)[:\s-]+([^,;.]+?)(?:,|;|\.|North|East|West|$)',
            'East': r'(?:East|Eastern|E)[:\s-]+([^,;.]+?)(?:,|;|\.|North|South|West|$)',
            'West': r'(?:West|Western|W)[:\s-]+([^,;.]+?)(?:,|;|\.|North|South|East|$)',
        }
        
        # Tamil boundaries
        tamil_patterns = {
            'North': r'(?:வடக்கு|வடபுறம்)[:\s-]+([^,;.]+?)(?:,|;|\.|தெற்கு|கிழக்கு|மேற்கு|$)',
            'South': r'(?:தெற்கு|தென்பக்கம்)[:\s-]+([^,;.]+?)(?:,|;|\.|வடக்கு|கிழக்கு|மேற்கு|$)',
            'East': r'(?:கிழக்கு|கீழ்ப்புறம்)[:\s-]+([^,;.]+?)(?:,|;|\.|வடக்கு|தெற்கு|மேற்கு|$)',
            'West': r'(?:மேற்கு|மேல்புறம்)[:\s-]+([^,;.]+?)(?:,|;|\.|வடக்கு|தெற்கு|கிழக்கு|$)',
        }
        
        for direction, pattern in patterns.items():
            match = re.search(pattern, text, re.I)
            if match:
                boundaries[direction] = match.group(1).strip()
        
        for direction, pattern in tamil_patterns.items():
            match = re.search(pattern, text)
            if match:
                boundaries[f"Tamil_{direction}"] = match.group(1).strip()
        
        return boundaries
    
    def _extract_court_cases(self, text: str) -> Set[str]:
        """Extract court case references"""
        cases = set()
        
        # English patterns
        patterns = [
            r'(?:O\.S\.|Original\s+Suit|W\.P\.|Writ\s+Petition|C\.S\.|Civil\s+Suit)\s*(?:No|Number)?[:\s]*(\d+/\d{4})',
            r'Case\s*(?:No|Number)[:\s]*(\d+/\d{4})',
        ]
        
        for pattern in patterns:
            cases.update(re.findall(pattern, text, re.I))
        
        # Tamil patterns
        tamil_pattern = r'(?:சட்ட வழக்கு|வழக்கு எண்)[:\s]*(\d+/\d{4})'
        cases.update(re.findall(tamil_pattern, text))
        
        return cases
    
    def _extract_owner_names(self, text: str) -> Set[str]:
        """Extract property owner names"""
        names = set()
        
        # Pattern: Name followed by S/o, W/o, D/o
        pattern = r'([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\s+[SWD]/[Oo]'
        names.update(re.findall(pattern, text))
        
        # Tamil names with titles
        tamil_pattern = r'(?:திரு|திருமதி|செல்வி)\.?\s+([^\s,]+(?:\s+[^\s,]+){0,2})'
        tamil_names = re.findall(tamil_pattern, text)
        names.update(n.strip() for n in tamil_names if n.strip())
        
        # Pattern: "owned by [Name]"
        owned_pattern = r'owned\s+by\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)'
        names.update(re.findall(owned_pattern, text, re.I))
        
        return names
    
    def _extract_government_forms(self, text: str) -> Set[str]:
        """Extract government form numbers (7/12, 8A, Adangal, Chitta, FMB)"""
        forms = set()
        
        # English patterns
        patterns = [
            r'(?:Form|Adangal|Chitta|FMB)\s*(?:No|Number)?[:\s]*([78]/12|8[A-Z]|\d+)',
        ]
        
        for pattern in patterns:
            forms.update(re.findall(pattern, text, re.I))
        
        # Tamil patterns
        tamil_pattern = r'(?:அடங்கல்|சிட்டா)[:\s]*(\d+)'
        forms.update(re.findall(tamil_pattern, text))
        
        return forms
    
    def _extract_property_type(self, text: str) -> Optional[str]:
        """Classify property type from text"""
        text_lower = text.lower()
        
        for prop_type, pattern in PROPERTY_TYPES.items():
            if re.search(pattern, text, re.I):
                return prop_type
        
        return None
    
    def _extract_document_type(self, text: str) -> Optional[str]:
        """Classify document type from text"""
        for doc_type, pattern in DOCUMENT_TYPES.items():
            if re.search(pattern, text, re.I):
                return doc_type
        
        return None
    
    def _extract_encumbrance_type(self, text: str) -> Set[str]:
        """Extract specific encumbrance types"""
        types = set()
        
        for enc_type, pattern in ENCUMBRANCE_TYPES.items():
            if re.search(pattern, text, re.I):
                types.add(enc_type)
        
        return types
    
    def _extract_landmarks(self, text: str) -> Set[str]:
        """Extract nearby landmarks"""
        landmarks = set()
        
        # English patterns
        landmark_pattern = r'(?:near|adjacent\s+to|opposite|beside|next\s+to)\s+([A-Za-z\s]+?)(?:,|\.)'
        matches = re.findall(landmark_pattern, text, re.I)
        landmarks.update(m.strip() for m in matches if m.strip())
        
        # Tamil patterns
        tamil_pattern = r'(?:அருகில்|பக்கத்தில்|எதிரில்)\s+([^\s,]+(?:\s+[^\s,]+)*)'
        tamil_matches = re.findall(tamil_pattern, text)
        landmarks.update(m.strip() for m in tamil_matches if m.strip())
        
        return landmarks
    
    def _fuzzy_match_entities(self, answer: str, evidence: str, threshold: float = 0.85) -> float:
        """
        Fuzzy entity matching for spelling variations.
        Handles: Thiruvanmiyur vs Tiruvanmiyur, Kumar vs Kumarr
        """
        answer_entities = self._extract_entities(answer)
        evidence_entities = self._extract_entities(evidence)
        
        if not answer_entities:
            return 1.0
        
        matched = 0
        for ans_entity in answer_entities:
            for ev_entity in evidence_entities:
                ratio = SequenceMatcher(None, str(ans_entity).lower(), str(ev_entity).lower()).ratio()
                if ratio >= threshold:
                    matched += 1
                    break
        
        return matched / len(answer_entities)
    
    def _check_temporal_consistency(self, text: str) -> List[str]:
        """Check if dates mentioned make logical sense"""
        warnings = []
        
        # Extract dates
        date_patterns = [
            r'\d{1,2}[-/]\d{1,2}[-/]\d{2,4}',
            r'\d{4}-\d{2}-\d{2}',
        ]
        
        dates = []
        for pattern in date_patterns:
            dates.extend(re.findall(pattern, text))
        
        if not dates:
            return warnings
        
        # Parse dates
        parsed_dates = []
        for date_str in dates:
            try:
                # Try different formats
                for fmt in ['%d-%m-%Y', '%d/%m/%Y', '%Y-%m-%d', '%d-%m-%y', '%d/%m/%y']:
                    try:
                        parsed = datetime.strptime(date_str, fmt)
                        parsed_dates.append((date_str, parsed))
                        break
                    except:
                        continue
            except:
                continue
        
        # Check for future dates
        now = datetime.now()
        for date_str, date_obj in parsed_dates:
            if date_obj > now:
                warnings.append(f"Date {date_str} is in the future")
        
        # Check for unrealistic old dates (before 1800)
        for date_str, date_obj in parsed_dates:
            if date_obj.year < 1800:
                warnings.append(f"Date {date_str} is unrealistically old")
        
        return warnings
    
    def _validate_cross_references(self, answer: str, evidence_chunks: List) -> List[str]:
        """
        Check if specific references in answer (Survey No X, Doc No Y) 
        actually appear in evidence
        """
        warnings = []
        
        if not evidence_chunks:
            return warnings
        
        evidence_text = " ".join(c.content for c in evidence_chunks)
        
        # Extract Survey Nos mentioned in answer
        answer_surveys = set(re.findall(r'(?:Survey|சர்வே)\s*(?:No|Number|எண்)[:\s]*(\d+/\d+[A-Z]?)', answer, re.I))
        evidence_surveys = set(re.findall(r'\d+/\d+[A-Z]?', evidence_text))
        
        for survey in answer_surveys:
            if survey not in evidence_surveys:
                warnings.append(f"Survey No {survey} mentioned in answer not found in evidence")
        
        # Extract Document Nos mentioned in answer
        answer_docs = set(re.findall(r'(?:Doc|Document)\s*(?:No|Number)[:\s]*(\d+)', answer, re.I))
        evidence_docs = set(re.findall(r'(?:Doc|Document)\s*(?:No|Number)[:\s]*(\d+)', evidence_text, re.I))
        
        for doc in answer_docs:
            if doc not in evidence_docs:
                warnings.append(f"Document No {doc} mentioned in answer not found in evidence")
        
        # Extract Patta Nos
        answer_pattas = set(re.findall(r'(?:Patta|பட்டா)\s*(?:No|Number|எண்)[:\s]*(\d+)', answer, re.I))
        evidence_pattas = set(re.findall(r'(?:Patta|பட்டா)\s*(?:No|Number|எண்)[:\s]*(\d+)', evidence_text, re.I))
        
        for patta in answer_pattas:
            if patta not in evidence_pattas:
                warnings.append(f"Patta No {patta} mentioned in answer not found in evidence")
        
        return warnings
    
    def _build_safe_answer(self, 
                           original: str,
                           flags: List[str],
                           evidence_chunks: List) -> str:
        """
        Build a safe answer when the original is rejected due to hallucination.
        Provides only the raw evidence excerpts without LLM interpretation.
        """
        safe_parts = [
            "⚠ The generated answer was rejected because it contained potentially "
            "ungrounded content. Below are the raw evidence excerpts for manual review:\n"
        ]
        
        if evidence_chunks:
            for i, chunk in enumerate(evidence_chunks[:5], 1):
                safe_parts.append(
                    f"[Evidence {i}] Document: {chunk.doc_id} | "
                    f"Page: {chunk.page_number}\n"
                    f"{chunk.content[:300]}\n"
                )
        else:
            safe_parts.append("No evidence chunks were available.")
        
        safe_parts.append(
            "\n⚠ REQUIRES VERIFICATION BY LEGAL PROFESSIONAL. "
            "Please review the raw evidence above to answer your question."
        )
        
        return "\n".join(safe_parts)
