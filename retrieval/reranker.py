"""
Reranker Module
Cross-encoder based reranking for improved retrieval precision
"""

import logging
from typing import List, Optional, Tuple
from dataclasses import dataclass

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class RerankedResult:
    """Result after reranking"""
    chunk: object  # Chunk type
    original_score: float
    rerank_score: float
    combined_score: float
    rank: int


class Reranker:
    """
    Reranks retrieval results using cross-encoder models
    Combines vector similarity, BM25, and cross-encoder scores
    """
    
    def __init__(self, 
                 model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
                 device: str = "cuda",
                 use_cross_encoder: bool = True):
        """
        Initialize reranker
        
        Args:
            model_name: Cross-encoder model name (from sentence-transformers)
            device: Device to run model on
            use_cross_encoder: Whether to use cross-encoder (if False, uses RRF only)
        """
        self.use_cross_encoder = use_cross_encoder
        self.cross_encoder = None
        
        if use_cross_encoder:
            try:
                from sentence_transformers import CrossEncoder
                logger.info(f"Loading cross-encoder: {model_name}")
                self.cross_encoder = CrossEncoder(model_name, device=device)
            except Exception as e:
                logger.warning(f"Failed to load cross-encoder: {e}. Using RRF only.")
                self.use_cross_encoder = False
    
    def _reciprocal_rank_fusion(self, 
                                 rankings: List[List[Tuple]],
                                 k: int = 60) -> List[Tuple]:
        """
        Combine multiple rankings using Reciprocal Rank Fusion
        
        Args:
            rankings: List of rankings, each is list of (chunk, score) tuples
            k: RRF parameter (default 60)
            
        Returns:
            Combined ranking as list of (chunk, rrf_score) tuples
        """
        # Map chunk_id to RRF score
        rrf_scores = {}
        chunk_map = {}
        
        for ranking in rankings:
            for rank, (chunk, score) in enumerate(ranking, 1):
                chunk_id = chunk.chunk_id
                if chunk_id not in rrf_scores:
                    rrf_scores[chunk_id] = 0
                    chunk_map[chunk_id] = chunk
                
                rrf_scores[chunk_id] += 1 / (k + rank)
        
        # Sort by RRF score
        sorted_chunks = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
        
        return [(chunk_map[chunk_id], score) for chunk_id, score in sorted_chunks]
    
    def _normalize_scores(self, results: List[Tuple]) -> List[Tuple]:
        """Normalize scores to [0, 1] range"""
        if not results:
            return results
        
        scores = [score for _, score in results]
        min_score = min(scores)
        max_score = max(scores)
        
        if max_score == min_score:
            return [(chunk, 1.0) for chunk, _ in results]
        
        return [
            (chunk, (score - min_score) / (max_score - min_score))
            for chunk, score in results
        ]
    
    def rerank(self,
               query: str,
               vector_results: List[Tuple],
               bm25_results: List[Tuple],
               top_k: int = 10,
               alpha: float = 0.7) -> List[RerankedResult]:
        """
        Rerank combined results
        
        Args:
            query: Original query
            vector_results: Results from vector search [(chunk, score), ...]
            bm25_results: Results from BM25 search [(chunk, score), ...]
            top_k: Number of results to return
            alpha: Weight for cross-encoder score vs RRF (if cross-encoder enabled)
            
        Returns:
            List of RerankedResult objects
        """
        if not vector_results and not bm25_results:
            return []
        
        # Step 1: Combine using RRF
        rrf_results = self._reciprocal_rank_fusion([vector_results, bm25_results])
        rrf_results = self._normalize_scores(rrf_results)
        
        # Take top candidates for cross-encoder (expensive, limit candidates)
        top_candidates = rrf_results[:min(30, len(rrf_results))]
        
        # Step 2: Apply cross-encoder if available
        if self.use_cross_encoder and self.cross_encoder:
            # Prepare pairs for cross-encoder
            pairs = [(query, chunk.content) for chunk, _ in top_candidates]
            
            try:
                # Get cross-encoder scores
                ce_scores = self.cross_encoder.predict(pairs)
                
                # Normalize cross-encoder scores
                ce_min, ce_max = min(ce_scores), max(ce_scores)
                if ce_max > ce_min:
                    ce_scores = [(s - ce_min) / (ce_max - ce_min) for s in ce_scores]
                else:
                    ce_scores = [1.0] * len(ce_scores)
                
                # Combine RRF and cross-encoder scores
                final_results = []
                for i, (chunk, rrf_score) in enumerate(top_candidates):
                    ce_score = ce_scores[i]
                    combined = alpha * ce_score + (1 - alpha) * rrf_score
                    final_results.append((chunk, rrf_score, ce_score, combined))
                
                # Sort by combined score
                final_results.sort(key=lambda x: x[3], reverse=True)
                
            except Exception as e:
                logger.warning(f"Cross-encoder failed: {e}. Using RRF scores only.")
                final_results = [(chunk, score, 0.0, score) for chunk, score in top_candidates]
        else:
            # No cross-encoder, use RRF scores
            final_results = [(chunk, score, 0.0, score) for chunk, score in top_candidates]
        
        # Step 3: Create RerankedResult objects
        reranked = []
        for rank, (chunk, rrf_score, ce_score, combined) in enumerate(final_results[:top_k], 1):
            reranked.append(RerankedResult(
                chunk=chunk,
                original_score=rrf_score,
                rerank_score=ce_score,
                combined_score=combined,
                rank=rank
            ))
        
        return reranked
    
    def rerank_single_source(self,
                             query: str,
                             results: List[Tuple],
                             top_k: int = 10) -> List[RerankedResult]:
        """
        Rerank results from a single source (no RRF)
        
        Args:
            query: Original query
            results: Results to rerank
            top_k: Number of results to return
            
        Returns:
            List of RerankedResult objects
        """
        if not results:
            return []
        
        if self.use_cross_encoder and self.cross_encoder:
            # Limit candidates
            candidates = results[:min(30, len(results))]
            pairs = [(query, chunk.content) for chunk, _ in candidates]
            
            try:
                ce_scores = self.cross_encoder.predict(pairs)
                
                # Sort by cross-encoder score
                scored = list(zip(candidates, ce_scores))
                scored.sort(key=lambda x: x[1], reverse=True)
                
                reranked = []
                for rank, ((chunk, orig_score), ce_score) in enumerate(scored[:top_k], 1):
                    reranked.append(RerankedResult(
                        chunk=chunk,
                        original_score=orig_score,
                        rerank_score=ce_score,
                        combined_score=ce_score,
                        rank=rank
                    ))
                return reranked
                
            except Exception as e:
                logger.warning(f"Cross-encoder failed: {e}")
        
        # Fallback: return original order
        return [
            RerankedResult(
                chunk=chunk,
                original_score=score,
                rerank_score=0.0,
                combined_score=score,
                rank=rank
            )
            for rank, (chunk, score) in enumerate(results[:top_k], 1)
        ]
