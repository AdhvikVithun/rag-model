"""
Hybrid Retriever Module
Combines vector search and BM25 keyword search with reranking
"""

import logging
from typing import Dict, List, Optional, Tuple, Set
from dataclasses import dataclass, field

from config.settings import RetrievalConfig, get_config
from ingestion.indexer import DocumentIndexer
from ingestion.chunker import Chunk
from .reranker import Reranker, RerankedResult
from .property_filter import PropertyFilter, PropertyIdentifier

logger = logging.getLogger(__name__)


@dataclass
class RetrievalResult:
    """Complete retrieval result with evidence"""
    query: str
    results: List[RerankedResult]
    property_filter_applied: bool
    property_identifier: Optional[PropertyIdentifier]
    vector_count: int
    bm25_count: int
    final_count: int
    
    @property
    def evidence_chunks(self) -> List[Chunk]:
        """Get just the chunks from results"""
        return [r.chunk for r in self.results]
    
    def format_evidence(self) -> str:
        """Format evidence for prompt"""
        evidence_parts = []
        for r in self.results:
            chunk = r.chunk
            evidence_parts.append(f"""
[{r.rank}] Chunk ID: {chunk.chunk_id}
Source: {chunk.doc_id} | Page: {chunk.page_number} | Type: {chunk.chunk_type}
Content:
{chunk.content}
---""")
        return "\n".join(evidence_parts)


class HybridRetriever:
    """
    Hybrid retrieval system combining:
    1. Vector (semantic) search via FAISS
    2. Keyword (BM25) search
    3. Cross-encoder reranking
    4. Property-based filtering
    """
    
    def __init__(self,
                 indexer: DocumentIndexer,
                 config: Optional[RetrievalConfig] = None,
                 use_cross_encoder: bool = True):
        """
        Initialize hybrid retriever
        
        Args:
            indexer: DocumentIndexer with loaded indexes
            config: Retrieval configuration
            use_cross_encoder: Whether to use cross-encoder for reranking
        """
        self.indexer = indexer
        self.config = config or RetrievalConfig()
        
        # Initialize components
        self.reranker = Reranker(use_cross_encoder=use_cross_encoder)
        self.property_filter = PropertyFilter()
        
        # Tamil + English keywords for query expansion
        self.keyword_mappings = get_config().tamil_keywords
    
    def _expand_query_keywords(self, query: str) -> List[str]:
        """
        Expand query with Tamil/English equivalents
        
        Args:
            query: Original query
            
        Returns:
            List of additional keywords to search
        """
        query_lower = query.lower()
        expanded = []
        
        for category, keywords in self.keyword_mappings.items():
            for keyword in keywords:
                if keyword.lower() in query_lower:
                    # Add all keywords in this category
                    expanded.extend(keywords)
                    break
        
        # Remove duplicates and the original query terms
        expanded = list(set(expanded))
        return expanded
    
    def _build_bm25_query(self, query: str, expanded_keywords: List[str]) -> str:
        """
        Build enhanced BM25 query with expanded keywords
        """
        all_terms = [query] + expanded_keywords[:5]  # Limit expansion
        return " ".join(all_terms)
    
    def retrieve(self,
                 query: str,
                 top_k: Optional[int] = None,
                 property_key: Optional[str] = None,
                 apply_property_filter: Optional[bool] = None) -> RetrievalResult:
        """
        Perform hybrid retrieval
        
        Args:
            query: Search query
            top_k: Number of final results (default from config)
            property_key: Optional property key to filter by
            apply_property_filter: Override auto-detection of property filtering
            
        Returns:
            RetrievalResult with ranked evidence
        """
        top_k = top_k or self.config.final_top_k
        
        logger.info(f"Retrieving for query: {query[:100]}...")
        
        # Step 1: Expand query with Tamil/English keywords
        expanded_keywords = self._expand_query_keywords(query)
        if expanded_keywords:
            logger.debug(f"Expanded keywords: {expanded_keywords}")
        
        # Step 2: Extract property identifier from query
        property_identifier = self.property_filter.extract_property_identifier(query)
        
        # Determine if property filter should be applied
        if apply_property_filter is None:
            apply_property_filter = self.property_filter.should_filter_query(query)
        
        # Step 3: Vector search
        vector_results = self.indexer.vector_search(
            query, 
            top_k=self.config.vector_top_k
        )
        logger.debug(f"Vector search returned {len(vector_results)} results")
        
        # Step 4: BM25 search with expanded query
        bm25_query = self._build_bm25_query(query, expanded_keywords)
        bm25_results = self.indexer.bm25_search(
            bm25_query,
            top_k=self.config.bm25_top_k
        )
        logger.debug(f"BM25 search returned {len(bm25_results)} results")
        
        # Step 5: Apply property filter if needed
        property_filter_applied = False
        if apply_property_filter and property_identifier.key:
            vector_results = self.property_filter.filter_by_property(
                vector_results, property_identifier, strict=False
            )
            bm25_results = self.property_filter.filter_by_property(
                bm25_results, property_identifier, strict=False
            )
            property_filter_applied = True
            logger.debug(f"After property filter: vector={len(vector_results)}, bm25={len(bm25_results)}")
        
        # Override with explicit property_key if provided
        if property_key:
            chunks = self.indexer.get_chunks_by_property_key(property_key)
            if chunks:
                # Replace results with property-specific chunks
                vector_results = [(c, 1.0) for c in chunks[:self.config.vector_top_k]]
                bm25_results = [(c, 1.0) for c in chunks[:self.config.bm25_top_k]]
                property_filter_applied = True
        
        # Step 6: Rerank combined results
        reranked = self.reranker.rerank(
            query=query,
            vector_results=vector_results,
            bm25_results=bm25_results,
            top_k=top_k
        )
        
        # Step 7: Filter out low-relevance chunks (anti-hallucination)
        min_score = self.config.min_rerank_score
        filtered_reranked = [r for r in reranked if r.combined_score >= min_score]
        
        if len(filtered_reranked) < len(reranked):
            dropped = len(reranked) - len(filtered_reranked)
            logger.info(f"Score threshold filter: dropped {dropped}/{len(reranked)} "
                        f"chunks below min_rerank_score={min_score}")
        
        # Re-assign ranks after filtering
        for i, r in enumerate(filtered_reranked, 1):
            r.rank = i
        
        return RetrievalResult(
            query=query,
            results=filtered_reranked,
            property_filter_applied=property_filter_applied,
            property_identifier=property_identifier if property_filter_applied else None,
            vector_count=len(vector_results),
            bm25_count=len(bm25_results),
            final_count=len(filtered_reranked)
        )
    
    def retrieve_for_question_type(self,
                                   query: str,
                                   question_type: str,
                                   top_k: Optional[int] = None) -> RetrievalResult:
        """
        Specialized retrieval based on question type
        
        Args:
            query: Search query
            question_type: Type of question (mortgage, ownership, encumbrance, etc.)
            top_k: Number of results
            
        Returns:
            RetrievalResult
        """
        # Add type-specific keywords to query
        type_keywords = self.keyword_mappings.get(question_type, [])
        enhanced_query = f"{query} {' '.join(type_keywords)}"
        
        return self.retrieve(enhanced_query, top_k=top_k)
    
    def retrieve_ec_entries(self,
                            query: str,
                            entry_type: Optional[str] = None,
                            top_k: int = 20) -> RetrievalResult:
        """
        Specialized retrieval for EC entries
        
        Args:
            query: Search query
            entry_type: Filter by nature category (sale, mortgage, release, etc.)
            top_k: Number of results
            
        Returns:
            RetrievalResult with EC entries
        """
        # First get general results
        result = self.retrieve(query, top_k=top_k * 2)
        
        # Filter to EC entries only
        ec_results = [
            r for r in result.results
            if r.chunk.chunk_type == "ec_entry"
        ]
        
        # Further filter by entry type if specified
        if entry_type:
            ec_results = [
                r for r in ec_results
                if r.chunk.metadata.get("nature_category") == entry_type
            ]
        
        # Update result
        result.results = ec_results[:top_k]
        result.final_count = len(result.results)
        
        return result
    
    def get_all_property_keys(self) -> Set[str]:
        """Get all indexed property keys"""
        return set(self.indexer.property_key_to_chunks.keys())
    
    def get_related_documents(self, 
                               chunk_id: str,
                               top_k: int = 5) -> List[Chunk]:
        """
        Find documents related to a given chunk
        Based on property key and document linkages
        """
        source_chunk = self.indexer.get_chunk_by_id(chunk_id)
        if not source_chunk:
            return []
        
        related = []
        
        # Get chunks with same property key
        if source_chunk.property_key:
            property_chunks = self.indexer.get_chunks_by_property_key(source_chunk.property_key)
            related.extend([c for c in property_chunks if c.chunk_id != chunk_id])
        
        # If EC entry, look for linked documents
        if source_chunk.chunk_type == "ec_entry":
            doc_no = source_chunk.metadata.get("doc_no")
            if doc_no:
                # Search for documents referencing this doc number
                results = self.indexer.bm25_search(doc_no, top_k=10)
                related.extend([chunk for chunk, _ in results if chunk.chunk_id != chunk_id])
        
        # Deduplicate
        seen = set()
        unique_related = []
        for chunk in related:
            if chunk.chunk_id not in seen:
                seen.add(chunk.chunk_id)
                unique_related.append(chunk)
        
        return unique_related[:top_k]
