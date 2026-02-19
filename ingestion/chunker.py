"""
Structure-Aware Document Chunking Module
Critical for accurate retrieval in land documents
"""

import re
import hashlib
import logging
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from enum import Enum

from .doc_classifier import DocumentType

logger = logging.getLogger(__name__)


@dataclass
class Chunk:
    """A document chunk with metadata"""
    chunk_id: str
    content: str
    doc_id: str
    doc_type: DocumentType
    page_number: int
    chunk_type: str  # "ec_entry", "parties", "schedule", "paragraph", etc.
    metadata: Dict = field(default_factory=dict)
    property_key: Optional[str] = None
    start_line: int = 1  # Line number within the page where this chunk starts
    
    def __post_init__(self):
        if not self.chunk_id:
            # Generate chunk ID from content hash
            content_hash = hashlib.md5(self.content.encode()).hexdigest()[:8]
            self.chunk_id = f"{self.doc_id}_{self.page_number}_{content_hash}"


@dataclass 
class ECEntry:
    """Single entry from Encumbrance Certificate"""
    doc_no: str
    date: str
    nature: str
    executant: str
    claimant: str
    schedule: str
    remarks: str = ""
    raw_text: str = ""


class DocumentChunker:
    """
    Structure-aware chunking for land documents
    - EC: Chunks by entry row
    - Deeds: Chunks by logical sections
    - Other: Paragraph-based with overlap
    """
    
    def __init__(self, 
                 max_chunk_size: int = 512,
                 chunk_overlap: int = 50):
        self.max_chunk_size = max_chunk_size
        self.chunk_overlap = chunk_overlap
        
        # Section markers for deeds
        self.deed_section_patterns = {
            "parties": [
                r"(?:PARTIES|BETWEEN|VENDOR|VENDEE|SELLER|BUYER)",
                r"(?:கட்சிகள்|விற்பவர்|வாங்குபவர்)",
            ],
            "schedule": [
                r"(?:SCHEDULE|PROPERTY DESCRIPTION|BOUNDARIES)",
                r"(?:அட்டவணை|சொத்து விவரம்)",
            ],
            "consideration": [
                r"(?:CONSIDERATION|PAYMENT|SALE PRICE)",
                r"(?:விலை|தொகை)",
            ],
            "encumbrance": [
                r"(?:ENCUMBRANCE|REPRESENTATIONS|WARRANTIES|COVENANTS)",
                r"(?:சுமை|உறுதி)",
            ],
            "witness": [
                r"(?:WITNESS|ATTESTED|IN WITNESS WHEREOF)",
                r"(?:சாட்சி)",
            ],
            "registration": [
                r"(?:REGISTERED|REGISTRATION|DOCUMENT NO)",
                r"(?:பதிவு)",
            ],
        }
    
    def _generate_property_key(self, metadata: Dict) -> Optional[str]:
        """
        Generate normalized property key for cross-document linking
        Format: village_surveyno_extent_plot
        """
        parts = []
        
        village = metadata.get("village", "").strip().lower()
        if village:
            parts.append(re.sub(r'[^a-z0-9]', '', village))
        
        survey_no = metadata.get("survey_no", "").strip()
        if survey_no:
            # Normalize survey number: 311/4B -> 311_4B
            normalized = re.sub(r'[\/\-]', '_', survey_no)
            parts.append(normalized.upper())
        
        extent = metadata.get("extent", "").strip()
        if extent:
            # Normalize extent: remove spaces, standardize units
            normalized = re.sub(r'\s+', '', extent.lower())
            parts.append(normalized)
        
        if parts:
            return "_".join(parts)
        return None
    
    def _chunk_ec_document(self, text: str, doc_id: str, page_numbers: Dict[int, str]) -> List[Chunk]:
        """
        Chunk EC by individual entries
        Each entry becomes one chunk with rich metadata
        """
        chunks = []
        
        # Pattern to match EC entries
        # Format: Doc No. | Date | Nature | Executant | Claimant | Schedule | Remarks
        entry_pattern = r"""
            (\d{1,5}[\/\-]\d{4})  # Doc number like 2315/2015
            \s*[\|\t,]\s*
            (\d{1,2}[\/\.\-]\d{1,2}[\/\.\-]\d{2,4})  # Date
            \s*[\|\t,]\s*
            ([^\|]+?)  # Nature of document
            \s*[\|\t,]\s*
            ([^\|]+?)  # Executant
            \s*[\|\t,]\s*
            ([^\|]+?)  # Claimant
            \s*[\|\t,]\s*
            ([^\|]+?)  # Schedule
            (?:\s*[\|\t,]\s*([^\|\n]+))?  # Optional remarks
        """
        
        # Also try simpler patterns for different EC formats
        simple_patterns = [
            # Format: just doc no and nature on same line
            r"(\d{1,5}[\/\-]\d{4})\s+[\-]\s+(.+?)(?:\n|$)",
            # Format with explicit labels
            r"Doc(?:ument)?\s*(?:No\.?|Number)[:\s]*(\d{1,5}[\/\-]\d{4})",
        ]
        
        # Try structured pattern first
        matches = list(re.finditer(entry_pattern, text, re.VERBOSE | re.IGNORECASE))
        
        if matches:
            for match in matches:
                entry = ECEntry(
                    doc_no=match.group(1),
                    date=match.group(2),
                    nature=match.group(3).strip(),
                    executant=match.group(4).strip(),
                    claimant=match.group(5).strip(),
                    schedule=match.group(6).strip(),
                    remarks=match.group(7).strip() if match.group(7) else "",
                    raw_text=match.group(0)
                )
                
                # Determine nature category
                nature_lower = entry.nature.lower()
                nature_category = "other"
                if any(w in nature_lower for w in ["sale", "விற்பனை"]):
                    nature_category = "sale"
                elif any(w in nature_lower for w in ["mortgage", "அடமானம்", "உரிமை வைப்பு"]):
                    nature_category = "mortgage"
                elif any(w in nature_lower for w in ["release", "discharge", "விடுவிப்பு"]):
                    nature_category = "release"
                elif any(w in nature_lower for w in ["gift", "settlement", "தானம்"]):
                    nature_category = "gift"
                elif any(w in nature_lower for w in ["cancel", "ரத்து"]):
                    nature_category = "cancellation"
                
                # Extract year from doc number
                year_match = re.search(r'(\d{4})$', entry.doc_no)
                year = year_match.group(1) if year_match else None
                
                # Create chunk
                content = f"""EC Entry: {entry.doc_no}
Date: {entry.date}
Nature: {entry.nature}
Executant: {entry.executant}
Claimant: {entry.claimant}
Schedule: {entry.schedule}
Remarks: {entry.remarks}"""
                
                # Find page number and line number for this entry
                page_num = 1
                start_line = 1
                for pg, pg_text in page_numbers.items():
                    if entry.doc_no in pg_text:
                        page_num = pg
                        # Find line number within page
                        pos = pg_text.find(entry.doc_no)
                        if pos >= 0:
                            start_line = pg_text[:pos].count('\n') + 1
                        break
                
                chunk = Chunk(
                    chunk_id="",
                    content=content,
                    doc_id=doc_id,
                    doc_type=DocumentType.EC,
                    page_number=page_num,
                    chunk_type="ec_entry",
                    start_line=start_line,
                    metadata={
                        "doc_no": entry.doc_no,
                        "date": entry.date,
                        "nature": entry.nature,
                        "nature_category": nature_category,
                        "executant": entry.executant,
                        "claimant": entry.claimant,
                        "schedule": entry.schedule,
                        "year": year,
                    }
                )
                chunks.append(chunk)
        
        # If no structured entries found, fall back to paragraph chunking
        if not chunks:
            logger.warning(f"No structured EC entries found in {doc_id}, using paragraph chunking")
            chunks = self._chunk_by_paragraphs(text, doc_id, DocumentType.EC, page_numbers)
        
        return chunks
    
    def _chunk_deed_document(self, text: str, doc_id: str, 
                              doc_type: DocumentType, 
                              page_numbers: Dict[int, str]) -> List[Chunk]:
        """
        Chunk deeds by logical sections:
        - Parties section
        - Property schedule section  
        - Consideration/payment section
        - Encumbrance/representations section
        - Witness/registration details
        """
        chunks = []
        
        # Find section boundaries
        section_positions = {}
        for section_name, patterns in self.deed_section_patterns.items():
            for pattern in patterns:
                match = re.search(pattern, text, re.IGNORECASE)
                if match:
                    section_positions[section_name] = match.start()
                    break
        
        # Sort sections by position
        sorted_sections = sorted(section_positions.items(), key=lambda x: x[1])
        
        if sorted_sections:
            for i, (section_name, start_pos) in enumerate(sorted_sections):
                # Get end position (start of next section or end of document)
                end_pos = sorted_sections[i + 1][1] if i + 1 < len(sorted_sections) else len(text)
                
                section_text = text[start_pos:end_pos].strip()
                
                # Find page number and line number
                page_num = 1
                start_line = 1
                for pg, pg_text in page_numbers.items():
                    if section_text[:100] in pg_text:
                        page_num = pg
                        pos = pg_text.find(section_text[:100])
                        if pos >= 0:
                            start_line = pg_text[:pos].count('\n') + 1
                        break
                
                chunk = Chunk(
                    chunk_id="",
                    content=section_text,
                    doc_id=doc_id,
                    doc_type=doc_type,
                    page_number=page_num,
                    chunk_type=f"deed_{section_name}",
                    start_line=start_line,
                    metadata={"section": section_name}
                )
                chunks.append(chunk)
        
        # If no sections found or text before first section, use paragraph chunking
        if not chunks or (sorted_sections and sorted_sections[0][1] > 200):
            prefix_text = text[:sorted_sections[0][1]] if sorted_sections else text
            prefix_chunks = self._chunk_by_paragraphs(
                prefix_text, doc_id, doc_type, page_numbers
            )
            chunks = prefix_chunks + chunks
        
        return chunks
    
    def _chunk_by_paragraphs(self, text: str, doc_id: str, 
                              doc_type: DocumentType,
                              page_numbers: Dict[int, str]) -> List[Chunk]:
        """
        Fall-back paragraph-based chunking with overlap.
        Enforces max_chunk_size by splitting oversized paragraphs.
        """
        chunks = []
        
        # Split by paragraph breaks
        paragraphs = re.split(r'\n\s*\n', text)
        
        # Sub-split any oversized paragraphs by sentence/line boundaries
        split_paragraphs = []
        for para in paragraphs:
            para = para.strip()
            if not para:
                continue
            if len(para) > self.max_chunk_size:
                # Split by newlines first
                sub_parts = re.split(r'\n', para)
                current_sub = ""
                for sp in sub_parts:
                    sp = sp.strip()
                    if not sp:
                        continue
                    # Hard limit: if a single line is huge, force character split
                    if len(sp) > self.max_chunk_size:
                        # Split this huge line by character windows (reduce size to account for overlap)
                        effective_size = self.max_chunk_size - self.chunk_overlap
                        for i in range(0, len(sp), effective_size):
                            split_paragraphs.append(sp[i:i+effective_size])
                        continue
                    
                    if len(current_sub) + len(sp) > self.max_chunk_size and current_sub:
                        split_paragraphs.append(current_sub.strip())
                        current_sub = sp
                    else:
                        current_sub += "\n" + sp if current_sub else sp
                if current_sub.strip():
                    split_paragraphs.append(current_sub.strip())
            else:
                split_paragraphs.append(para)
        
        current_chunk = ""
        
        for para in split_paragraphs:
            if not para:
                continue
            
            # If adding this paragraph exceeds max size, save current chunk
            if len(current_chunk) + len(para) > self.max_chunk_size and current_chunk:
                # Find page number and line number
                page_num = 1
                start_line = 1
                for pg, pg_text in page_numbers.items():
                    if current_chunk[:50] in pg_text:
                        page_num = pg
                        pos = pg_text.find(current_chunk[:50])
                        if pos >= 0:
                            start_line = pg_text[:pos].count('\n') + 1
                        break
                
                chunk = Chunk(
                    chunk_id="",
                    content=current_chunk.strip(),
                    doc_id=doc_id,
                    doc_type=doc_type,
                    page_number=page_num,
                    chunk_type="paragraph",
                    start_line=start_line
                )
                chunks.append(chunk)
                
                # Keep overlap
                overlap_text = current_chunk[-self.chunk_overlap:] if len(current_chunk) > self.chunk_overlap else ""
                current_chunk = overlap_text + "\n" + para
            else:
                candidate = current_chunk + "\n" + para if current_chunk else para
                # Hard limit: if adding this para exceeds limit, flush first
                if len(candidate) > self.max_chunk_size and current_chunk:
                    # Flush current_chunk
                    page_num = 1
                    start_line = 1
                    for pg, pg_text in page_numbers.items():
                        if current_chunk[:50] in pg_text:
                            page_num = pg
                            pos = pg_text.find(current_chunk[:50])
                            if pos >= 0:
                                start_line = pg_text[:pos].count('\n') + 1
                            break
                    
                    chunk = Chunk(
                        chunk_id="",
                        content=current_chunk.strip(),
                        doc_id=doc_id,
                        doc_type=doc_type,
                        page_number=page_num,
                        chunk_type="paragraph",
                        start_line=start_line
                    )
                    chunks.append(chunk)
                    
                    overlap_text = current_chunk[-self.chunk_overlap:] if len(current_chunk) > self.chunk_overlap else ""
                    current_chunk = overlap_text + "\n" + para
                else:
                    current_chunk = candidate
        
        # Don't forget the last chunk
        if current_chunk.strip():
            page_num = 1
            start_line = 1
            for pg, pg_text in page_numbers.items():
                if current_chunk[:50] in pg_text:
                    page_num = pg
                    pos = pg_text.find(current_chunk[:50])
                    if pos >= 0:
                        start_line = pg_text[:pos].count('\n') + 1
                    break
            
            chunk = Chunk(
                chunk_id="",
                content=current_chunk.strip(),
                doc_id=doc_id,
                doc_type=doc_type,
                page_number=page_num,
                chunk_type="paragraph",
                start_line=start_line
            )
            chunks.append(chunk)
        
        return chunks
    
    def chunk_document(self, 
                       text: str,
                       doc_id: str,
                       doc_type: DocumentType,
                       page_texts: Dict[int, str],
                       metadata: Optional[Dict] = None) -> List[Chunk]:
        """
        Main chunking method - routes to appropriate strategy based on doc type
        
        Args:
            text: Full document text
            doc_id: Document identifier
            doc_type: Classified document type
            page_texts: Dict mapping page numbers to page text
            metadata: Optional document-level metadata
            
        Returns:
            List of Chunk objects
        """
        metadata = metadata or {}
        
        # Generate property key if we have metadata
        property_key = self._generate_property_key(metadata)
        
        # Route to appropriate chunking strategy
        if doc_type == DocumentType.EC:
            chunks = self._chunk_ec_document(text, doc_id, page_texts)
            
        elif doc_type in [DocumentType.SALE_DEED, DocumentType.GIFT_DEED, 
                          DocumentType.PARTITION_DEED, DocumentType.RELEASE_DEED,
                          DocumentType.MORTGAGE_DEED, DocumentType.POA]:
            chunks = self._chunk_deed_document(text, doc_id, doc_type, page_texts)
            
        else:
            # Patta, tax receipts, etc. - use paragraph chunking
            chunks = self._chunk_by_paragraphs(text, doc_id, doc_type, page_texts)
        
        # Add property key and document metadata to all chunks
        for chunk in chunks:
            chunk.property_key = property_key
            chunk.metadata.update({
                "doc_metadata": metadata,
                "property_key": property_key,
            })
        
        logger.info(f"Created {len(chunks)} chunks for document {doc_id}")
        return chunks
    
    def chunk_batch(self, documents: List[Dict]) -> List[Chunk]:
        """
        Chunk multiple documents
        
        Args:
            documents: List of dicts with keys: text, doc_id, doc_type, page_texts, metadata
            
        Returns:
            All chunks from all documents
        """
        all_chunks = []
        for doc in documents:
            chunks = self.chunk_document(
                text=doc["text"],
                doc_id=doc["doc_id"],
                doc_type=doc["doc_type"],
                page_texts=doc.get("page_texts", {1: doc["text"]}),
                metadata=doc.get("metadata", {})
            )
            all_chunks.extend(chunks)
        return all_chunks
