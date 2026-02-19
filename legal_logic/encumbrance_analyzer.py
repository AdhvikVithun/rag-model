"""
Encumbrance Analyzer Module
Analyzes mortgage and encumbrance status using rule-based logic
"""

import re
import logging
from typing import Dict, List, Optional, Set, Tuple
from dataclasses import dataclass, field
from enum import Enum
from datetime import datetime

from ingestion.chunker import Chunk
from ingestion.doc_classifier import DocumentType

logger = logging.getLogger(__name__)


class MortgageStatus(Enum):
    """Status of a mortgage"""
    ACTIVE = "active"
    RELEASED = "released"
    CANCELLED = "cancelled"
    UNCLEAR = "unclear"


class EncumbranceType(Enum):
    """Type of encumbrance"""
    MORTGAGE = "mortgage"
    EQUITABLE_MORTGAGE = "equitable_mortgage"
    HYPOTHECATION = "hypothecation"
    CHARGE = "charge"
    LIEN = "lien"
    LEASE = "lease"
    ATTACHMENT = "attachment"
    LIS_PENDENS = "lis_pendens"
    OTHER = "other"


@dataclass
class MortgageEntry:
    """A mortgage entry found in documents"""
    doc_no: str
    date: str
    mortgagor: str  # Person who mortgaged
    mortgagee: str  # Person/Bank to whom mortgaged
    amount: Optional[str] = None
    encumbrance_type: EncumbranceType = EncumbranceType.MORTGAGE
    status: MortgageStatus = MortgageStatus.UNCLEAR
    release_doc_no: Optional[str] = None
    release_date: Optional[str] = None
    source_chunk_id: str = ""
    notes: List[str] = field(default_factory=list)


@dataclass
class EncumbranceAnalysis:
    """Complete encumbrance analysis result"""
    mortgages: List[MortgageEntry]
    active_mortgages: List[MortgageEntry]
    released_mortgages: List[MortgageEntry]
    unclear_mortgages: List[MortgageEntry]
    other_encumbrances: List[Dict]
    total_encumbrances: int
    has_active_mortgage: bool
    risk_level: str  # "high", "medium", "low", "none"
    warnings: List[str] = field(default_factory=list)


class EncumbranceAnalyzer:
    """
    Analyzes encumbrance/mortgage status using rule-based logic
    
    Rules:
    - Active mortgage = mortgage entry exists AND no later release/discharge
    - Released = mortgage entry has corresponding release/discharge entry
    - Cancelled = ரத்து entry points to the mortgage doc number
    """
    
    def __init__(self):
        self._setup_patterns()
    
    def _setup_patterns(self):
        """Setup encumbrance detection patterns"""
        
        # Mortgage patterns
        self.mortgage_patterns = [
            r"(?:simple\s+)?mortgage",
            r"equitable\s+mortgage",
            r"mortgage\s+(?:by\s+)?deposit",
            r"deposit\s+of\s+title\s+deeds",
            r"hypothecation",
            r"அடமானம்",
            r"உரிமை\s*வைப்பு",
        ]
        
        # Release/discharge patterns
        self.release_patterns = [
            r"release\s+(?:of\s+)?(?:mortgage|charge)",
            r"discharge\s+(?:of\s+)?mortgage",
            r"satisfaction\s+of\s+mortgage",
            r"reconveyance",
            r"விடுவிப்பு",
            r"அடமான\s*விடுவிப்பு",
        ]
        
        # Cancellation patterns
        self.cancellation_patterns = [
            r"cancellation",
            r"cancel(?:l)?ed",
            r"ரத்து",
            r"revocation",
        ]
        
        # Other encumbrance patterns
        self.other_encumbrance_patterns = {
            EncumbranceType.CHARGE: [r"charge", r"secured\s+creditor"],
            EncumbranceType.LIEN: [r"lien", r"பணயம்"],
            EncumbranceType.LEASE: [r"lease", r"குத்தகை"],
            EncumbranceType.ATTACHMENT: [r"attachment", r"ஜப்தி", r"court\s+order"],
            EncumbranceType.LIS_PENDENS: [r"lis\s+pendens", r"pending\s+suit", r"litigation"],
        }
    
    def _is_mortgage_entry(self, chunk: Chunk) -> Tuple[bool, EncumbranceType]:
        """Check if chunk represents a mortgage entry"""
        content_lower = chunk.content.lower()
        
        # Check nature category if available
        if chunk.metadata.get("nature_category") == "mortgage":
            # Determine specific type
            if "deposit" in content_lower or "title deed" in content_lower:
                return True, EncumbranceType.EQUITABLE_MORTGAGE
            elif "hypothecation" in content_lower:
                return True, EncumbranceType.HYPOTHECATION
            return True, EncumbranceType.MORTGAGE
        
        # Pattern-based detection
        for pattern in self.mortgage_patterns:
            if re.search(pattern, content_lower):
                if "equitable" in content_lower or "deposit" in content_lower:
                    return True, EncumbranceType.EQUITABLE_MORTGAGE
                elif "hypothecation" in content_lower:
                    return True, EncumbranceType.HYPOTHECATION
                return True, EncumbranceType.MORTGAGE
        
        return False, EncumbranceType.OTHER
    
    def _is_release_entry(self, chunk: Chunk) -> Tuple[bool, Optional[str]]:
        """
        Check if chunk is a release/discharge entry
        Returns (is_release, referenced_doc_no)
        """
        content_lower = chunk.content.lower()
        
        # Check nature category
        if chunk.metadata.get("nature_category") == "release":
            # Try to find referenced doc number
            ref_doc = self._extract_referenced_doc(chunk.content)
            return True, ref_doc
        
        # Pattern-based detection
        for pattern in self.release_patterns:
            if re.search(pattern, content_lower):
                ref_doc = self._extract_referenced_doc(chunk.content)
                return True, ref_doc
        
        return False, None
    
    def _is_cancellation_entry(self, chunk: Chunk) -> Tuple[bool, Optional[str]]:
        """
        Check if chunk is a cancellation entry
        Returns (is_cancellation, referenced_doc_no)
        """
        content_lower = chunk.content.lower()
        
        # Check nature category
        if chunk.metadata.get("nature_category") == "cancellation":
            ref_doc = self._extract_referenced_doc(chunk.content)
            return True, ref_doc
        
        # Pattern-based detection
        for pattern in self.cancellation_patterns:
            if re.search(pattern, content_lower):
                ref_doc = self._extract_referenced_doc(chunk.content)
                return True, ref_doc
        
        return False, None
    
    def _extract_referenced_doc(self, text: str) -> Optional[str]:
        """Extract referenced document number from text"""
        # Look for patterns like "in respect of Doc No. 1234/2020"
        patterns = [
            r"(?:in\s+respect\s+of|referring\s+to|relates\s+to|cancelling)\s+(?:doc(?:ument)?\.?\s*(?:no\.?)?\s*)?(\d+[\/\-]\d{4})",
            r"(?:earlier|previous|original)\s+(?:doc(?:ument)?\.?\s*(?:no\.?)?\s*)?(\d+[\/\-]\d{4})",
            r"(?:doc(?:ument)?\.?\s*(?:no\.?)?\s*)(\d+[\/\-]\d{4})",
        ]
        
        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                return match.group(1)
        
        return None
    
    def _extract_mortgage_details(self, chunk: Chunk) -> Dict:
        """Extract mortgage details from chunk"""
        content = chunk.content
        metadata = chunk.metadata
        
        details = {
            "doc_no": metadata.get("doc_no", ""),
            "date": metadata.get("date", ""),
            "mortgagor": metadata.get("executant", ""),
            "mortgagee": metadata.get("claimant", ""),
            "amount": None,
        }
        
        # Try to extract amount
        amount_patterns = [
            r"(?:for|amount|sum\s+of)\s*(?:Rs\.?|₹)\s*([\d,]+)",
            r"(?:Rs\.?|₹)\s*([\d,]+)",
        ]
        
        for pattern in amount_patterns:
            match = re.search(pattern, content, re.IGNORECASE)
            if match:
                details["amount"] = match.group(1)
                break
        
        return details
    
    def _parse_date(self, date_str: str) -> Optional[datetime]:
        """Parse date string to datetime"""
        if not date_str:
            return None
        
        date_formats = [
            "%d/%m/%Y", "%d-%m-%Y", "%d.%m.%Y",
            "%d/%m/%y", "%d-%m-%y", "%d.%m.%y",
            "%Y-%m-%d",
        ]
        
        for fmt in date_formats:
            try:
                return datetime.strptime(date_str, fmt)
            except ValueError:
                continue
        
        return None
    
    def analyze(self, chunks: List[Chunk]) -> EncumbranceAnalysis:
        """
        Analyze encumbrance status from document chunks
        
        Args:
            chunks: List of document chunks (typically EC entries)
            
        Returns:
            EncumbranceAnalysis with mortgage status
        """
        mortgages: Dict[str, MortgageEntry] = {}
        releases: Dict[str, Tuple[str, str]] = {}  # doc_no -> (release_doc, release_date)
        cancellations: Set[str] = set()
        other_encumbrances: List[Dict] = []
        warnings: List[str] = []
        
        # First pass: identify all entries
        for chunk in chunks:
            # Check for mortgage
            is_mortgage, enc_type = self._is_mortgage_entry(chunk)
            if is_mortgage:
                details = self._extract_mortgage_details(chunk)
                if details["doc_no"]:
                    mortgages[details["doc_no"]] = MortgageEntry(
                        doc_no=details["doc_no"],
                        date=details["date"],
                        mortgagor=details["mortgagor"],
                        mortgagee=details["mortgagee"],
                        amount=details["amount"],
                        encumbrance_type=enc_type,
                        source_chunk_id=chunk.chunk_id
                    )
                continue
            
            # Check for release
            is_release, ref_doc = self._is_release_entry(chunk)
            if is_release:
                release_doc = chunk.metadata.get("doc_no", "")
                release_date = chunk.metadata.get("date", "")
                if ref_doc:
                    releases[ref_doc] = (release_doc, release_date)
                continue
            
            # Check for cancellation
            is_cancel, ref_doc = self._is_cancellation_entry(chunk)
            if is_cancel and ref_doc:
                cancellations.add(ref_doc)
                continue
            
            # Check for other encumbrances
            for enc_type, patterns in self.other_encumbrance_patterns.items():
                for pattern in patterns:
                    if re.search(pattern, chunk.content.lower()):
                        other_encumbrances.append({
                            "type": enc_type.value,
                            "doc_no": chunk.metadata.get("doc_no", ""),
                            "date": chunk.metadata.get("date", ""),
                            "details": chunk.content[:200],
                            "source_chunk_id": chunk.chunk_id
                        })
                        break
        
        # Second pass: determine status of each mortgage
        for doc_no, mortgage in mortgages.items():
            if doc_no in cancellations:
                mortgage.status = MortgageStatus.CANCELLED
                mortgage.notes.append("Cancelled by cancellation entry")
            elif doc_no in releases:
                mortgage.status = MortgageStatus.RELEASED
                mortgage.release_doc_no, mortgage.release_date = releases[doc_no]
                mortgage.notes.append(f"Released by Doc {mortgage.release_doc_no}")
            else:
                # Check if release exists by date comparison
                mortgage_date = self._parse_date(mortgage.date)
                has_later_release = False
                
                for ref_doc, (rel_doc, rel_date) in releases.items():
                    # Generic releases (without specific reference)
                    if not ref_doc:
                        release_dt = self._parse_date(rel_date)
                        if mortgage_date and release_dt and release_dt > mortgage_date:
                            has_later_release = True
                            mortgage.notes.append(f"Possible release: Doc {rel_doc} dated {rel_date}")
                
                if has_later_release:
                    mortgage.status = MortgageStatus.UNCLEAR
                    warnings.append(f"Mortgage {doc_no} may have unlinked release - verify manually")
                else:
                    mortgage.status = MortgageStatus.ACTIVE
                    mortgage.notes.append("No release found - assumed active")
        
        # Categorize mortgages
        mortgage_list = list(mortgages.values())
        active = [m for m in mortgage_list if m.status == MortgageStatus.ACTIVE]
        released = [m for m in mortgage_list if m.status == MortgageStatus.RELEASED]
        unclear = [m for m in mortgage_list if m.status == MortgageStatus.UNCLEAR]
        
        # Calculate risk level
        if active:
            risk_level = "high"
            warnings.append(f"Found {len(active)} active mortgage(s) without release")
        elif unclear:
            risk_level = "medium"
            warnings.append(f"{len(unclear)} mortgage(s) with unclear status")
        elif other_encumbrances:
            risk_level = "low"
        else:
            risk_level = "none"
        
        return EncumbranceAnalysis(
            mortgages=mortgage_list,
            active_mortgages=active,
            released_mortgages=released,
            unclear_mortgages=unclear,
            other_encumbrances=other_encumbrances,
            total_encumbrances=len(mortgage_list) + len(other_encumbrances),
            has_active_mortgage=len(active) > 0,
            risk_level=risk_level,
            warnings=warnings
        )
    
    def format_report(self, analysis: EncumbranceAnalysis) -> str:
        """Format analysis as readable report"""
        lines = [
            "=" * 60,
            "ENCUMBRANCE ANALYSIS REPORT",
            "=" * 60,
            "",
            f"Total Encumbrances Found: {analysis.total_encumbrances}",
            f"Risk Level: {analysis.risk_level.upper()}",
            "",
        ]
        
        if analysis.active_mortgages:
            lines.append("🔴 ACTIVE MORTGAGES (Require Release):")
            lines.append("-" * 40)
            for m in analysis.active_mortgages:
                lines.append(f"  Doc No: {m.doc_no}")
                lines.append(f"  Date: {m.date}")
                lines.append(f"  Mortgagor: {m.mortgagor}")
                lines.append(f"  Mortgagee: {m.mortgagee}")
                if m.amount:
                    lines.append(f"  Amount: Rs. {m.amount}")
                lines.append("")
        
        if analysis.released_mortgages:
            lines.append("🟢 RELEASED MORTGAGES:")
            lines.append("-" * 40)
            for m in analysis.released_mortgages:
                lines.append(f"  Doc No: {m.doc_no} → Released by {m.release_doc_no}")
                lines.append("")
        
        if analysis.unclear_mortgages:
            lines.append("🟡 MORTGAGES WITH UNCLEAR STATUS:")
            lines.append("-" * 40)
            for m in analysis.unclear_mortgages:
                lines.append(f"  Doc No: {m.doc_no}")
                for note in m.notes:
                    lines.append(f"    Note: {note}")
                lines.append("")
        
        if analysis.other_encumbrances:
            lines.append("📋 OTHER ENCUMBRANCES:")
            lines.append("-" * 40)
            for enc in analysis.other_encumbrances:
                lines.append(f"  Type: {enc['type']}")
                lines.append(f"  Doc No: {enc['doc_no']}")
                lines.append("")
        
        if analysis.warnings:
            lines.append("⚠️  WARNINGS:")
            lines.append("-" * 40)
            for warning in analysis.warnings:
                lines.append(f"  • {warning}")
        
        lines.append("")
        lines.append("=" * 60)
        
        return "\n".join(lines)
