"""
Document Classification Module
Classifies land documents into types: EC, Sale Deed, Patta, POA, etc.
"""

import re
import logging
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from enum import Enum

logger = logging.getLogger(__name__)


class DocumentType(Enum):
    """Types of land documents"""
    EC = "encumbrance_certificate"
    SALE_DEED = "sale_deed"
    GIFT_DEED = "gift_deed"
    PARTITION_DEED = "partition_deed"
    RELEASE_DEED = "release_deed"
    MORTGAGE_DEED = "mortgage_deed"
    PATTA = "patta"
    CHITTA = "chitta"
    POA = "power_of_attorney"
    TAX_RECEIPT = "tax_receipt"
    WILL = "will"
    AGREEMENT = "agreement"
    UNKNOWN = "unknown"


@dataclass
class ClassificationResult:
    """Result of document classification"""
    doc_type: DocumentType
    confidence: float
    matched_patterns: List[str]
    metadata: Dict


class DocumentClassifier:
    """
    Classifies land documents based on pattern matching and keywords
    Uses both English and Tamil patterns
    """
    
    def __init__(self):
        self._setup_patterns()
    
    def _setup_patterns(self):
        """Setup regex patterns for each document type"""
        
        # EC patterns (Encumbrance Certificate)
        self.ec_patterns = [
            r"encumbrance\s+certificate",
            r"certificate\s+of\s+encumbrance",
            r"வில்லங்கச்?\s*சான்று",
            r"சுமை\s*சான்றிதழ்",
            r"e\.?c\.?\s*(?:no|number)",
            r"sub[\s-]*registrar.*office",
            r"சா\.?ப\.?அ",  # Tamil abbreviation for SRO
            r"document\s+no\.?\s+\d+/\d{4}",
            r"nature\s+of\s+document",
            r"executant.*claimant",
            r"schedule\s+of\s+property",
            r"registration\s+department",
            r"பதிவுத்துறை",  # Tamil for Registration Department
            r"search\s+period",
            r"date\s+of\s+execution",
        ]
        
        # Sale Deed patterns
        self.sale_deed_patterns = [
            r"sale\s+deed",
            r"விற்பனை\s*பத்திரம்",
            r"conveyance\s+deed",
            r"vendor.*vendee",
            r"seller.*buyer",
            r"consideration\s+amount",
            r"absolute\s+sale",
        ]
        
        # Gift Deed patterns
        self.gift_deed_patterns = [
            r"gift\s+deed",
            r"தான\s*பத்திரம்",
            r"settlement\s+deed",
            r"donor.*donee",
            r"love\s+and\s+affection",
        ]
        
        # Partition Deed patterns
        self.partition_deed_patterns = [
            r"partition\s+deed",
            r"பாகப்பிரிவினை",
            r"family\s+partition",
            r"division\s+of\s+property",
        ]
        
        # Release Deed patterns
        self.release_deed_patterns = [
            r"release\s+deed",
            r"விடுவிப்பு",
            r"relinquishment\s+deed",
            r"discharge",
        ]
        
        # Mortgage patterns
        self.mortgage_patterns = [
            r"mortgage\s+deed",
            r"அடமான\s*பத்திரம்",
            r"உரிமை\s*வைப்பு",
            r"hypothecation",
            r"equitable\s+mortgage",
            r"deposit\s+of\s+title\s+deeds",
            r"mortgagor.*mortgagee",
        ]
        
        # Patta patterns (must be more specific to avoid false positives)
        self.patta_patterns = [
            r"patta\s+(?:no|number|transfer|extract)",
            r"patta\s+passbook",
            r"பட்டா\s+(?:எண்|மாற்றம்|புத்தகம்)",
            r"adangal",
            r"அடங்கல்",
            r"revenue\s+record",
            r"land\s+tax\s+(?:receipt|paid|payment)",
            r"(?:old|new)\s+patta",
        ]
        
        # Chitta patterns
        self.chitta_patterns = [
            r"chitta",
            r"சிட்டா",
            r"a[\s-]*register",
        ]
        
        # POA patterns
        self.poa_patterns = [
            r"power\s+of\s+attorney",
            r"அதிகார\s*பத்திரம்",
            r"general\s+power\s+of\s+attorney",
            r"special\s+power\s+of\s+attorney",
            r"g\.?p\.?a\.?",
            r"principal.*attorney",
        ]
        
        # Tax Receipt patterns
        self.tax_receipt_patterns = [
            r"tax\s+receipt",
            r"property\s+tax",
            r"வரி\s*ரசீது",
            r"land\s+revenue",
        ]
        
        # Will patterns
        self.will_patterns = [
            r"last\s+will",
            r"testament",
            r"உயில்",
            r"testator",
            r"probate",
        ]
        
        # Agreement patterns
        self.agreement_patterns = [
            r"agreement\s+(?:for|of)\s+sale",
            r"preliminary\s+agreement",
            r"ஒப்பந்தம்",
        ]
        
        # Compile all patterns
        self.type_patterns = {
            DocumentType.EC: self.ec_patterns,
            DocumentType.SALE_DEED: self.sale_deed_patterns,
            DocumentType.GIFT_DEED: self.gift_deed_patterns,
            DocumentType.PARTITION_DEED: self.partition_deed_patterns,
            DocumentType.RELEASE_DEED: self.release_deed_patterns,
            DocumentType.MORTGAGE_DEED: self.mortgage_patterns,
            DocumentType.PATTA: self.patta_patterns,
            DocumentType.CHITTA: self.chitta_patterns,
            DocumentType.POA: self.poa_patterns,
            DocumentType.TAX_RECEIPT: self.tax_receipt_patterns,
            DocumentType.WILL: self.will_patterns,
            DocumentType.AGREEMENT: self.agreement_patterns,
        }
    
    def _extract_metadata(self, text: str, doc_type: DocumentType) -> Dict:
        """Extract relevant metadata based on document type"""
        metadata = {}
        
        # Extract survey number
        survey_patterns = [
            r"survey\s*(?:no\.?|number)[:\s]*(\d+[\/\-]?\d*[A-Z]?\d*)",
            r"s\.?(?:f\.?)?no\.?[:\s]*(\d+[\/\-]?\d*[A-Z]?\d*)",
            r"சர்வே\s*(?:எண்|நம்பர்)[:\s]*(\d+[\/\-]?\d*)",
        ]
        for pattern in survey_patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                metadata["survey_no"] = match.group(1)
                break
        
        # Extract village/town
        village_patterns = [
            r"village[:\s]+([A-Za-z\s]+?)(?:,|\.|taluk|district)",
            r"கிராமம்[:\s]+([^\s,\.]+)",
        ]
        for pattern in village_patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                metadata["village"] = match.group(1).strip()
                break
        
        # Extract taluk
        taluk_patterns = [
            r"taluk[:\s]+([A-Za-z\s]+?)(?:,|\.|district)",
            r"தாலுகா[:\s]+([^\s,\.]+)",
        ]
        for pattern in taluk_patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                metadata["taluk"] = match.group(1).strip()
                break
        
        # Extract district
        district_patterns = [
            r"district[:\s]+([A-Za-z\s]+?)(?:,|\.|$|\n)",
            r"மாவட்டம்[:\s]+([^\s,\.]+)",
        ]
        for pattern in district_patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                metadata["district"] = match.group(1).strip()
                break
        
        # Extract document number (for EC entries)
        if doc_type == DocumentType.EC:
            doc_no_pattern = r"(?:doc|document)\s*(?:no\.?|number)[:\s]*(\d+[\/\-]\d{4})"
            matches = re.findall(doc_no_pattern, text, re.IGNORECASE)
            if matches:
                metadata["doc_numbers"] = list(set(matches))
        
        # Extract SRO (Sub-Registrar Office)
        sro_patterns = [
            r"(?:sub[\s-]*registrar|s\.?r\.?o\.?)[:\s]*(?:office\s+)?([A-Za-z\s]+?)(?:,|\.|$|\n)",
        ]
        for pattern in sro_patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                metadata["sro"] = match.group(1).strip()
                break
        
        # Extract date range (for EC)
        if doc_type == DocumentType.EC:
            date_range_pattern = r"from[:\s]+(\d{1,2}[\/\-\.]\d{1,2}[\/\-\.]\d{2,4})\s*to[:\s]+(\d{1,2}[\/\-\.]\d{1,2}[\/\-\.]\d{2,4})"
            match = re.search(date_range_pattern, text, re.IGNORECASE)
            if match:
                metadata["date_from"] = match.group(1)
                metadata["date_to"] = match.group(2)
        
        # Extract extent/area
        extent_patterns = [
            r"extent[:\s]+([0-9\.\s]+(?:acres?|hectares?|cents?|sq\.?\s*(?:ft|feet|meters?|m)))",
            r"([0-9\.]+)\s*(?:acres?|hectares?|cents?)",
        ]
        for pattern in extent_patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                metadata["extent"] = match.group(1) if match.lastindex == 1 else match.group(0)
                break
        
        return metadata
    
    def classify(self, text: str) -> ClassificationResult:
        """
        Classify a document based on its text content
        
        Args:
            text: Full text of the document
            
        Returns:
            ClassificationResult with type, confidence, and metadata
        """
        text_lower = text.lower()
        scores: Dict[DocumentType, Tuple[float, List[str]]] = {}
        
        for doc_type, patterns in self.type_patterns.items():
            matched = []
            for pattern in patterns:
                if re.search(pattern, text_lower, re.IGNORECASE):
                    matched.append(pattern)
            
            if matched:
                # Score based on number of matched patterns
                score = len(matched) / len(patterns)
                scores[doc_type] = (score, matched)
        
        if not scores:
            return ClassificationResult(
                doc_type=DocumentType.UNKNOWN,
                confidence=0.0,
                matched_patterns=[],
                metadata={}
            )
        
        # Get highest scoring type
        best_type = max(scores.keys(), key=lambda t: scores[t][0])
        confidence, matched_patterns = scores[best_type]
        
        # Extract metadata based on identified type
        metadata = self._extract_metadata(text, best_type)
        
        return ClassificationResult(
            doc_type=best_type,
            confidence=min(confidence * 1.5, 1.0),  # Scale up confidence
            matched_patterns=matched_patterns,
            metadata=metadata
        )
    
    def classify_with_llm_fallback(self, text: str, llm_client=None) -> ClassificationResult:
        """
        Classify document, falling back to LLM for uncertain cases
        
        Args:
            text: Document text
            llm_client: Optional LLM client for fallback
            
        Returns:
            ClassificationResult
        """
        result = self.classify(text)
        
        # If confidence is low and LLM is available, use it
        if result.confidence < 0.5 and llm_client:
            prompt = f"""Classify this land document into one of these types:
- encumbrance_certificate (EC)
- sale_deed
- gift_deed  
- partition_deed
- release_deed
- mortgage_deed
- patta
- chitta
- power_of_attorney (POA)
- tax_receipt
- will
- agreement
- unknown

Document text (first 2000 chars):
{text[:2000]}

Respond with ONLY the document type name."""
            
            try:
                response = llm_client.generate(prompt)
                type_name = response.strip().lower().replace(" ", "_")
                
                # Map to DocumentType
                type_map = {t.value: t for t in DocumentType}
                if type_name in type_map:
                    return ClassificationResult(
                        doc_type=type_map[type_name],
                        confidence=0.7,  # LLM-based confidence
                        matched_patterns=["llm_classification"],
                        metadata=self._extract_metadata(text, type_map[type_name])
                    )
            except Exception as e:
                logger.warning(f"LLM classification failed: {e}")
        
        return result
