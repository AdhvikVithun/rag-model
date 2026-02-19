"""
Property Key Filter Module
Filters retrieval results by property identifier to avoid cross-document confusion
"""

import re
import logging
from typing import Dict, List, Optional, Set, Tuple
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class PropertyIdentifier:
    """Normalized property identifier"""
    village: Optional[str] = None
    survey_no: Optional[str] = None
    extent: Optional[str] = None
    plot_no: Optional[str] = None
    door_no: Optional[str] = None
    
    @property
    def key(self) -> str:
        """Generate normalized property key"""
        parts = []
        if self.village:
            parts.append(re.sub(r'[^a-z0-9]', '', self.village.lower()))
        if self.survey_no:
            parts.append(re.sub(r'[\/\-]', '_', self.survey_no).upper())
        if self.extent:
            parts.append(re.sub(r'\s+', '', self.extent.lower()))
        if self.plot_no:
            parts.append(f"plot{self.plot_no}")
        if self.door_no:
            parts.append(f"door{self.door_no}")
        return "_".join(parts) if parts else ""


class PropertyFilter:
    """
    Extracts property identifiers from queries and filters retrieval results
    to avoid mixing information from different properties
    """
    
    def __init__(self):
        self._setup_patterns()
    
    def _setup_patterns(self):
        """Setup extraction patterns"""
        self.survey_patterns = [
            r"survey\s*(?:no\.?|number)?[:\s]*(\d+[\/\-]?\d*[A-Z]?\d*)",
            r"s\.?f\.?\s*no\.?[:\s]*(\d+[\/\-]?\d*[A-Z]?\d*)",
            r"சர்வே\s*(?:எண்|நம்பர்)?[:\s]*(\d+[\/\-]?\d*)",
            r"(\d+[\/]\d+[A-Z]?\d*)",  # Direct patterns like 311/4B
        ]
        
        self.village_patterns = [
            r"village[:\s]+([A-Za-z]+)",
            r"கிராமம்[:\s]+([^\s,]+)",
            r"in\s+([A-Za-z]+)\s+village",
        ]
        
        self.extent_patterns = [
            r"(\d+[\.\d]*)\s*(?:acres?|hectares?|cents?)",
            r"extent[:\s]+(.+?)(?:,|$|\s+in)",
        ]
        
        self.plot_patterns = [
            r"plot\s*(?:no\.?)?[:\s]*(\d+[A-Z]?)",
            r"sub[\s-]*division[:\s]*(\d+[A-Z]?)",
        ]
        
        self.door_patterns = [
            r"door\s*(?:no\.?)?[:\s]*(\d+[\/\-]?\d*[A-Z]?)",
            r"house\s*(?:no\.?)?[:\s]*(\d+[\/\-]?\d*[A-Z]?)",
        ]
    
    def extract_property_identifier(self, text: str) -> PropertyIdentifier:
        """
        Extract property identifier from text (query or document)
        
        Args:
            text: Input text
            
        Returns:
            PropertyIdentifier with extracted fields
        """
        identifier = PropertyIdentifier()
        
        # Extract survey number
        for pattern in self.survey_patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                identifier.survey_no = match.group(1)
                break
        
        # Extract village
        for pattern in self.village_patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                identifier.village = match.group(1)
                break
        
        # Extract extent
        for pattern in self.extent_patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                identifier.extent = match.group(1)
                break
        
        # Extract plot number
        for pattern in self.plot_patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                identifier.plot_no = match.group(1)
                break
        
        # Extract door number
        for pattern in self.door_patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                identifier.door_no = match.group(1)
                break
        
        return identifier
    
    def filter_by_property(self, 
                           results: List[Tuple],
                           property_identifier: PropertyIdentifier,
                           strict: bool = False) -> List[Tuple]:
        """
        Filter retrieval results by property identifier
        
        Args:
            results: List of (chunk, score) tuples
            property_identifier: Target property
            strict: If True, require exact match; if False, allow partial matches
            
        Returns:
            Filtered results
        """
        if not property_identifier.key:
            # No filter criteria, return all results
            return results
        
        target_key = property_identifier.key.lower()
        filtered = []
        
        for chunk, score in results:
            chunk_key = (chunk.property_key or "").lower()
            
            if strict:
                # Exact key match
                if chunk_key == target_key:
                    filtered.append((chunk, score))
            else:
                # Partial match - check if survey number or village matches
                match = False
                
                # Check survey number match
                if property_identifier.survey_no:
                    survey_norm = re.sub(r'[\/\-]', '_', property_identifier.survey_no).upper()
                    if survey_norm in chunk_key.upper():
                        match = True
                    # Also check in chunk metadata
                    chunk_survey = chunk.metadata.get("survey_no", "")
                    if chunk_survey and survey_norm in re.sub(r'[\/\-]', '_', chunk_survey).upper():
                        match = True
                
                # Check village match
                if property_identifier.village and not match:
                    village_norm = re.sub(r'[^a-z0-9]', '', property_identifier.village.lower())
                    if village_norm in chunk_key:
                        match = True
                
                if match or not chunk_key:
                    # Include if matches or if chunk has no property key
                    filtered.append((chunk, score))
        
        return filtered
    
    def get_related_property_keys(self, 
                                   property_identifier: PropertyIdentifier,
                                   all_property_keys: Set[str],
                                   max_matches: int = 3) -> List[str]:
        """
        Find property keys that might be related to the query property
        Useful for finding subdivision or parent plots
        
        Args:
            property_identifier: Target property
            all_property_keys: Set of all known property keys
            max_matches: Maximum number of matches to return
            
        Returns:
            List of related property keys
        """
        if not property_identifier.survey_no:
            return []
        
        related = []
        survey_base = property_identifier.survey_no.split('/')[0]  # Get main survey number
        
        for key in all_property_keys:
            if survey_base in key.upper():
                related.append(key)
                if len(related) >= max_matches:
                    break
        
        return related
    
    def should_filter_query(self, query: str) -> bool:
        """
        Determine if a query should have property filtering applied
        
        Some queries are general (e.g., "how many mortgages?") and should
        not be filtered by property
        """
        # If query mentions specific property identifiers, filter
        identifier = self.extract_property_identifier(query)
        if identifier.survey_no or identifier.plot_no or identifier.door_no:
            return True
        
        # If query mentions village explicitly, filter
        if identifier.village:
            return True
        
        # General queries should not be filtered
        general_patterns = [
            r"all\s+(?:documents?|entries|mortgages?|encumbrances?)",
            r"how\s+many",
            r"list\s+all",
            r"total\s+(?:entries|mortgages?|transactions?)",
        ]
        
        for pattern in general_patterns:
            if re.search(pattern, query, re.IGNORECASE):
                return False
        
        return False
