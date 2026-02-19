"""
Chain Validator Module
Validates ownership chain (chain of title) using rule-based logic
"""

import re
import logging
from typing import Dict, List, Optional, Set, Tuple
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum

from ingestion.chunker import Chunk
from ingestion.doc_classifier import DocumentType

logger = logging.getLogger(__name__)


class TransferType(Enum):
    """Type of property transfer"""
    SALE = "sale"
    GIFT = "gift"
    SETTLEMENT = "settlement"
    PARTITION = "partition"
    INHERITANCE = "inheritance"
    RELEASE = "release"
    EXCHANGE = "exchange"
    COURT_ORDER = "court_order"
    UNKNOWN = "unknown"


class ChainStatus(Enum):
    """Status of ownership chain"""
    COMPLETE = "complete"
    BROKEN = "broken"
    UNCLEAR = "unclear"


@dataclass
class OwnershipTransfer:
    """Single ownership transfer in the chain"""
    doc_no: str
    date: str
    date_parsed: Optional[datetime] = None
    transfer_type: TransferType = TransferType.UNKNOWN
    from_owner: str = ""
    to_owner: str = ""
    extent: Optional[str] = None
    consideration: Optional[str] = None
    source_chunk_id: str = ""
    notes: List[str] = field(default_factory=list)


@dataclass
class ChainLink:
    """Link in the ownership chain"""
    transfer: OwnershipTransfer
    previous_link: Optional['ChainLink'] = None
    is_valid: bool = True
    validation_notes: List[str] = field(default_factory=list)


@dataclass
class ChainValidationResult:
    """Complete chain validation result"""
    transfers: List[OwnershipTransfer]
    chain_links: List[ChainLink]
    current_owner: Optional[str]
    original_owner: Optional[str]
    chain_status: ChainStatus
    breaks: List[Dict]  # List of chain breaks
    is_valid: bool
    warnings: List[str] = field(default_factory=list)
    recommendations: List[str] = field(default_factory=list)


class ChainValidator:
    """
    Validates ownership chain using rule-based logic
    
    Rules:
    - Each transfer must link to previous owner
    - No gaps in ownership (buyer must become next seller)
    - Dates must be chronological
    - Partition affects multiple co-owners
    """
    
    def __init__(self):
        self._setup_patterns()
    
    def _setup_patterns(self):
        """Setup transfer type detection patterns"""
        self.transfer_patterns = {
            TransferType.SALE: [
                r"sale\s+deed", r"conveyance", r"absolute\s+sale",
                r"விற்பனை\s*பத்திரம்",
            ],
            TransferType.GIFT: [
                r"gift\s+deed", r"தான\s*பத்திரம்",
            ],
            TransferType.SETTLEMENT: [
                r"settlement\s+deed", r"family\s+settlement",
            ],
            TransferType.PARTITION: [
                r"partition\s+deed", r"பாகப்பிரிவினை",
            ],
            TransferType.RELEASE: [
                r"release\s+deed", r"relinquishment",
                r"விடுவிப்பு",
            ],
            TransferType.EXCHANGE: [
                r"exchange\s+deed", r"பரிவர்த்தனை",
            ],
            TransferType.COURT_ORDER: [
                r"court\s+(?:order|decree)", r"decree\s+holder",
            ],
        }
    
    def _detect_transfer_type(self, chunk: Chunk) -> TransferType:
        """Detect transfer type from chunk"""
        content_lower = chunk.content.lower()
        nature = chunk.metadata.get("nature", "").lower()
        nature_category = chunk.metadata.get("nature_category", "")
        
        # Check nature category first
        if nature_category == "sale":
            return TransferType.SALE
        elif nature_category == "gift":
            return TransferType.GIFT
        
        # Pattern matching
        for transfer_type, patterns in self.transfer_patterns.items():
            for pattern in patterns:
                if re.search(pattern, content_lower) or re.search(pattern, nature):
                    return transfer_type
        
        return TransferType.UNKNOWN
    
    def _extract_transfer_details(self, chunk: Chunk) -> OwnershipTransfer:
        """Extract transfer details from chunk"""
        metadata = chunk.metadata
        
        transfer = OwnershipTransfer(
            doc_no=metadata.get("doc_no", ""),
            date=metadata.get("date", ""),
            transfer_type=self._detect_transfer_type(chunk),
            from_owner=metadata.get("executant", ""),
            to_owner=metadata.get("claimant", ""),
            source_chunk_id=chunk.chunk_id
        )
        
        # Parse date
        transfer.date_parsed = self._parse_date(transfer.date)
        
        # Extract consideration amount
        amount_match = re.search(
            r"(?:for|consideration|sum\s+of)\s*(?:Rs\.?|₹)\s*([\d,]+)",
            chunk.content,
            re.IGNORECASE
        )
        if amount_match:
            transfer.consideration = amount_match.group(1)
        
        # Extract extent
        extent_match = re.search(
            r"extent[:\s]+([^\n,]+)",
            chunk.content,
            re.IGNORECASE
        )
        if extent_match:
            transfer.extent = extent_match.group(1).strip()
        
        return transfer
    
    def _parse_date(self, date_str: str) -> Optional[datetime]:
        """Parse date string"""
        if not date_str:
            return None
        
        formats = [
            "%d/%m/%Y", "%d-%m-%Y", "%d.%m.%Y",
            "%d/%m/%y", "%d-%m-%y", "%Y-%m-%d",
        ]
        
        for fmt in formats:
            try:
                return datetime.strptime(date_str, fmt)
            except ValueError:
                continue
        
        return None
    
    def _normalize_name(self, name: str) -> str:
        """Normalize a name for comparison"""
        if not name:
            return ""
        
        # Remove titles, extra spaces, and standardize
        name = name.lower().strip()
        name = re.sub(r'\b(mr\.|mrs\.|ms\.|sri\.|smt\.|thiru\.|thirumathi\.)\s*', '', name)
        name = re.sub(r'\s+', ' ', name)
        name = re.sub(r'[^\w\s]', '', name)
        
        return name
    
    def _names_match(self, name1: str, name2: str, threshold: float = 0.7) -> bool:
        """Check if two names match (with fuzzy matching)"""
        n1 = self._normalize_name(name1)
        n2 = self._normalize_name(name2)
        
        if not n1 or not n2:
            return False
        
        # Exact match
        if n1 == n2:
            return True
        
        # One contains the other
        if n1 in n2 or n2 in n1:
            return True
        
        # Check first name matches
        n1_parts = n1.split()
        n2_parts = n2.split()
        
        if n1_parts and n2_parts:
            # First names match
            if n1_parts[0] == n2_parts[0]:
                return True
            # Last names match (common in Indian names)
            if n1_parts[-1] == n2_parts[-1] and len(n1_parts[-1]) > 2:
                return True
        
        # Simple Jaccard similarity on name parts
        set1 = set(n1_parts)
        set2 = set(n2_parts)
        intersection = len(set1 & set2)
        union = len(set1 | set2)
        
        if union > 0 and intersection / union >= threshold:
            return True
        
        return False
    
    def _is_transfer_entry(self, chunk: Chunk) -> bool:
        """Check if chunk represents an ownership transfer"""
        transfer_types = [
            TransferType.SALE, TransferType.GIFT, TransferType.SETTLEMENT,
            TransferType.PARTITION, TransferType.EXCHANGE
        ]
        
        chunk_type = self._detect_transfer_type(chunk)
        return chunk_type in transfer_types
    
    def validate_chain(self, chunks: List[Chunk]) -> ChainValidationResult:
        """
        Validate ownership chain from document chunks
        
        Args:
            chunks: List of document chunks
            
        Returns:
            ChainValidationResult with validation status
        """
        # Extract transfer entries
        transfers: List[OwnershipTransfer] = []
        
        for chunk in chunks:
            if self._is_transfer_entry(chunk):
                transfer = self._extract_transfer_details(chunk)
                if transfer.doc_no:  # Only include if we have doc number
                    transfers.append(transfer)
        
        if not transfers:
            return ChainValidationResult(
                transfers=[],
                chain_links=[],
                current_owner=None,
                original_owner=None,
                chain_status=ChainStatus.UNCLEAR,
                breaks=[],
                is_valid=False,
                warnings=["No ownership transfer entries found"]
            )
        
        # Sort by date
        transfers.sort(key=lambda t: t.date_parsed or datetime.min)
        
        # Build chain
        chain_links: List[ChainLink] = []
        breaks: List[Dict] = []
        warnings: List[str] = []
        
        for i, transfer in enumerate(transfers):
            link = ChainLink(transfer=transfer)
            
            if i == 0:
                # First transfer - no previous to validate against
                link.validation_notes.append("First transfer in chain")
                chain_links.append(link)
                continue
            
            previous_link = chain_links[-1]
            previous_transfer = previous_link.transfer
            
            # Validate: current seller should be previous buyer
            seller = transfer.from_owner
            expected_seller = previous_transfer.to_owner
            
            if self._names_match(seller, expected_seller):
                link.is_valid = True
                link.previous_link = previous_link
                link.validation_notes.append(f"Links to previous: {expected_seller}")
            else:
                link.is_valid = False
                link.validation_notes.append(f"CHAIN BREAK: Seller '{seller}' != Expected '{expected_seller}'")
                
                breaks.append({
                    "position": i,
                    "expected_seller": expected_seller,
                    "actual_seller": seller,
                    "doc_no": transfer.doc_no,
                    "previous_doc_no": previous_transfer.doc_no
                })
                
                warnings.append(
                    f"Chain break at Doc {transfer.doc_no}: "
                    f"Expected seller '{expected_seller}', found '{seller}'"
                )
            
            # Validate dates are chronological
            if transfer.date_parsed and previous_transfer.date_parsed:
                if transfer.date_parsed < previous_transfer.date_parsed:
                    link.validation_notes.append("DATE WARNING: Earlier than previous transfer")
                    warnings.append(f"Doc {transfer.doc_no} dated before previous transfer")
            
            chain_links.append(link)
        
        # Determine chain status
        if not breaks:
            chain_status = ChainStatus.COMPLETE
        elif len(breaks) <= len(transfers) * 0.2:  # Less than 20% broken
            chain_status = ChainStatus.UNCLEAR
        else:
            chain_status = ChainStatus.BROKEN
        
        # Get current and original owners
        current_owner = transfers[-1].to_owner if transfers else None
        original_owner = transfers[0].from_owner if transfers else None
        
        # Generate recommendations
        recommendations = []
        if breaks:
            recommendations.append("Obtain missing link documents to complete chain")
            for brk in breaks:
                recommendations.append(
                    f"Verify how {brk['actual_seller']} acquired from {brk['expected_seller']}"
                )
        
        if len(transfers) > 10:
            recommendations.append("Consider title insurance for complex chain")
        
        return ChainValidationResult(
            transfers=transfers,
            chain_links=chain_links,
            current_owner=current_owner,
            original_owner=original_owner,
            chain_status=chain_status,
            breaks=breaks,
            is_valid=chain_status == ChainStatus.COMPLETE,
            warnings=warnings,
            recommendations=recommendations
        )
    
    def format_report(self, result: ChainValidationResult) -> str:
        """Format validation result as readable report"""
        lines = [
            "=" * 60,
            "OWNERSHIP CHAIN VALIDATION REPORT",
            "=" * 60,
            "",
            f"Chain Status: {result.chain_status.value.upper()}",
            f"Total Transfers Found: {len(result.transfers)}",
            f"Chain Breaks: {len(result.breaks)}",
            "",
        ]
        
        if result.original_owner:
            lines.append(f"Original Owner: {result.original_owner}")
        if result.current_owner:
            lines.append(f"Current Owner: {result.current_owner}")
        
        lines.append("")
        lines.append("OWNERSHIP CHAIN:")
        lines.append("-" * 40)
        
        for i, transfer in enumerate(result.transfers):
            arrow = "→" if i == 0 else "↓"
            status = "✓" if result.chain_links[i].is_valid else "✗"
            
            lines.append(f"""
{status} Doc: {transfer.doc_no} | Date: {transfer.date}
   {transfer.from_owner}
   {arrow} {transfer.to_owner}
   Type: {transfer.transfer_type.value}
""")
        
        if result.breaks:
            lines.append("")
            lines.append("🔴 CHAIN BREAKS:")
            lines.append("-" * 40)
            for brk in result.breaks:
                lines.append(f"  At Doc {brk['doc_no']}:")
                lines.append(f"    Expected: {brk['expected_seller']}")
                lines.append(f"    Found: {brk['actual_seller']}")
                lines.append("")
        
        if result.warnings:
            lines.append("⚠️  WARNINGS:")
            for warning in result.warnings:
                lines.append(f"  • {warning}")
        
        if result.recommendations:
            lines.append("")
            lines.append("📋 RECOMMENDATIONS:")
            for rec in result.recommendations:
                lines.append(f"  • {rec}")
        
        lines.append("")
        lines.append("=" * 60)
        
        return "\n".join(lines)
