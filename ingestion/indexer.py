"""
Document Indexer Module
Handles FAISS vector indexing and BM25 keyword indexing
"""

import json
import pickle
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dataclasses import asdict

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi

from .chunker import Chunk
from config.settings import EmbeddingConfig, StorageConfig

logger = logging.getLogger(__name__)


class DocumentIndexer:
    """
    Dual-index system for hybrid retrieval:
    1. FAISS vector index for semantic search
    2. BM25 index for keyword search
    """
    
    def __init__(self,
                 embedding_config: Optional[EmbeddingConfig] = None,
                 storage_config: Optional[StorageConfig] = None):
        """
        Initialize indexer with embedding model and storage paths
        """
        self.embedding_config = embedding_config or EmbeddingConfig()
        self.storage_config = storage_config or StorageConfig()
        
        # Initialize embedding model
        logger.info(f"Loading embedding model: {self.embedding_config.model_name}")
        self.encoder = SentenceTransformer(
            self.embedding_config.model_name,
            device=self.embedding_config.device
        )
        self.embedding_dim = self.encoder.get_sentence_embedding_dimension()
        
        # Initialize indexes
        self.faiss_index: Optional[faiss.Index] = None
        self.bm25_index: Optional[BM25Okapi] = None
        
        # Store chunks for retrieval
        self.chunks: List[Chunk] = []
        self.chunk_id_to_idx: Dict[str, int] = {}
        
        # Property key index for filtering
        self.property_key_to_chunks: Dict[str, List[int]] = {}
    
    def _tokenize_for_bm25(self, text: str) -> List[str]:
        """
        Tokenize text for BM25 indexing
        Handles both English and Tamil text
        """
        import re
        
        # Simple tokenization: split on whitespace and punctuation
        # Keep Tamil characters together
        tokens = re.findall(r'\w+', text.lower())
        
        # Also add important patterns as single tokens
        # Doc numbers like 2315/2015
        doc_numbers = re.findall(r'\d+[\/\-]\d{4}', text)
        tokens.extend([dn.lower() for dn in doc_numbers])
        
        # Survey numbers
        survey_numbers = re.findall(r'\d+[\/\-]?\d*[A-Za-z]?\d*', text)
        tokens.extend([sn.lower() for sn in survey_numbers if len(sn) > 2])
        
        return tokens
    
    def _create_faiss_index(self, embeddings: np.ndarray) -> faiss.Index:
        """
        Create FAISS index from embeddings
        Uses IVF for faster search on larger datasets
        """
        n_vectors = len(embeddings)
        dimension = embeddings.shape[1]
        
        if n_vectors < 1000:
            # Small dataset: use flat index
            index = faiss.IndexFlatIP(dimension)  # Inner product (cosine similarity for normalized vectors)
        else:
            # Larger dataset: use IVF
            n_centroids = min(int(np.sqrt(n_vectors)), 100)
            quantizer = faiss.IndexFlatIP(dimension)
            index = faiss.IndexIVFFlat(quantizer, dimension, n_centroids, faiss.METRIC_INNER_PRODUCT)
            index.train(embeddings.astype(np.float32))
            index.nprobe = min(10, n_centroids)  # Search top 10 centroids
        
        index.add(embeddings.astype(np.float32))
        return index
    
    def index_chunks(self, chunks: List[Chunk]) -> None:
        """
        Index a list of chunks for both vector and keyword search
        
        Args:
            chunks: List of Chunk objects to index
        """
        if not chunks:
            logger.warning("No chunks to index")
            return
        
        logger.info(f"Indexing {len(chunks)} chunks...")
        
        # Store chunks
        start_idx = len(self.chunks)
        self.chunks.extend(chunks)
        
        # Update chunk ID mapping
        for i, chunk in enumerate(chunks):
            self.chunk_id_to_idx[chunk.chunk_id] = start_idx + i
        
        # Update property key index
        for i, chunk in enumerate(chunks):
            if chunk.property_key:
                if chunk.property_key not in self.property_key_to_chunks:
                    self.property_key_to_chunks[chunk.property_key] = []
                self.property_key_to_chunks[chunk.property_key].append(start_idx + i)
        
        # Generate embeddings
        logger.info("Generating embeddings...")
        texts = [chunk.content for chunk in chunks]
        embeddings = self.encoder.encode(
            texts,
            batch_size=self.embedding_config.batch_size,
            normalize_embeddings=self.embedding_config.normalize_embeddings,
            show_progress_bar=True
        )
        
        # Create or update FAISS index
        if self.faiss_index is None:
            self.faiss_index = self._create_faiss_index(embeddings)
        else:
            self.faiss_index.add(embeddings.astype(np.float32))
        
        # Create or update BM25 index
        logger.info("Building BM25 index...")
        tokenized_chunks = [self._tokenize_for_bm25(chunk.content) for chunk in self.chunks]
        self.bm25_index = BM25Okapi(tokenized_chunks)
        
        logger.info(f"Indexing complete. Total chunks: {len(self.chunks)}")
    
    def save(self) -> None:
        """Save indexes and chunk data to disk"""
        logger.info("Saving indexes...")
        
        # Save FAISS index
        faiss_path = self.storage_config.vector_index_path / "index.faiss"
        faiss.write_index(self.faiss_index, str(faiss_path))
        
        # Save BM25 index
        bm25_path = self.storage_config.bm25_index_path / "index.pkl"
        with open(bm25_path, 'wb') as f:
            pickle.dump(self.bm25_index, f)
        
        # Save chunks as JSON
        chunks_path = self.storage_config.metadata_path / "chunks.json"
        chunks_data = []
        for chunk in self.chunks:
            chunk_dict = {
                "chunk_id": chunk.chunk_id,
                "content": chunk.content,
                "doc_id": chunk.doc_id,
                "doc_type": chunk.doc_type.value,
                "page_number": chunk.page_number,
                "chunk_type": chunk.chunk_type,
                "metadata": chunk.metadata,
                "property_key": chunk.property_key,
                "start_line": chunk.start_line,
            }
            chunks_data.append(chunk_dict)
        
        with open(chunks_path, 'w', encoding='utf-8') as f:
            json.dump(chunks_data, f, ensure_ascii=False, indent=2)
        
        # Save chunk ID mapping
        mapping_path = self.storage_config.metadata_path / "chunk_mapping.json"
        with open(mapping_path, 'w') as f:
            json.dump(self.chunk_id_to_idx, f)
        
        # Save property key index
        property_path = self.storage_config.metadata_path / "property_index.json"
        with open(property_path, 'w') as f:
            json.dump(self.property_key_to_chunks, f)
        
        logger.info("Indexes saved successfully")
    
    def load(self) -> bool:
        """
        Load indexes and chunk data from disk
        
        Returns:
            True if loaded successfully, False otherwise
        """
        try:
            # Load FAISS index
            faiss_path = self.storage_config.vector_index_path / "index.faiss"
            if not faiss_path.exists():
                logger.warning("FAISS index not found")
                return False
            self.faiss_index = faiss.read_index(str(faiss_path))
            
            # Load BM25 index
            bm25_path = self.storage_config.bm25_index_path / "index.pkl"
            if not bm25_path.exists():
                logger.warning("BM25 index not found")
                return False
            with open(bm25_path, 'rb') as f:
                self.bm25_index = pickle.load(f)
            
            # Load chunks
            chunks_path = self.storage_config.metadata_path / "chunks.json"
            if not chunks_path.exists():
                logger.warning("Chunks data not found")
                return False
            
            with open(chunks_path, 'r', encoding='utf-8') as f:
                chunks_data = json.load(f)
            
            from .doc_classifier import DocumentType
            self.chunks = []
            for chunk_dict in chunks_data:
                chunk = Chunk(
                    chunk_id=chunk_dict["chunk_id"],
                    content=chunk_dict["content"],
                    doc_id=chunk_dict["doc_id"],
                    doc_type=DocumentType(chunk_dict["doc_type"]),
                    page_number=chunk_dict["page_number"],
                    chunk_type=chunk_dict["chunk_type"],
                    metadata=chunk_dict.get("metadata", {}),
                    property_key=chunk_dict.get("property_key"),
                    start_line=chunk_dict.get("start_line", 1),
                )
                self.chunks.append(chunk)
            
            # Load chunk ID mapping
            mapping_path = self.storage_config.metadata_path / "chunk_mapping.json"
            if mapping_path.exists():
                with open(mapping_path, 'r') as f:
                    self.chunk_id_to_idx = json.load(f)
            
            # Load property key index
            property_path = self.storage_config.metadata_path / "property_index.json"
            if property_path.exists():
                with open(property_path, 'r') as f:
                    self.property_key_to_chunks = json.load(f)
            
            logger.info(f"Loaded {len(self.chunks)} chunks from disk")
            return True
            
        except Exception as e:
            logger.error(f"Failed to load indexes: {e}")
            return False
    
    def vector_search(self, query: str, top_k: int = 20) -> List[Tuple[Chunk, float]]:
        """
        Semantic vector search using FAISS
        
        Args:
            query: Search query
            top_k: Number of results to return
            
        Returns:
            List of (chunk, score) tuples
        """
        if self.faiss_index is None:
            logger.warning("FAISS index not initialized")
            return []
        
        # Encode query
        query_embedding = self.encoder.encode(
            [query],
            normalize_embeddings=self.embedding_config.normalize_embeddings
        ).astype(np.float32)
        
        # Search
        scores, indices = self.faiss_index.search(query_embedding, top_k)
        
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < len(self.chunks) and idx >= 0:
                results.append((self.chunks[idx], float(score)))
        
        return results
    
    def bm25_search(self, query: str, top_k: int = 20) -> List[Tuple[Chunk, float]]:
        """
        Keyword search using BM25
        
        Args:
            query: Search query
            top_k: Number of results to return
            
        Returns:
            List of (chunk, score) tuples
        """
        if self.bm25_index is None:
            logger.warning("BM25 index not initialized")
            return []
        
        # Tokenize query
        query_tokens = self._tokenize_for_bm25(query)
        
        # Get scores for all documents
        scores = self.bm25_index.get_scores(query_tokens)
        
        # Get top-k indices
        top_indices = np.argsort(scores)[::-1][:top_k]
        
        results = []
        for idx in top_indices:
            if scores[idx] > 0:
                results.append((self.chunks[idx], float(scores[idx])))
        
        return results
    
    def get_chunks_by_property_key(self, property_key: str) -> List[Chunk]:
        """Get all chunks for a specific property"""
        indices = self.property_key_to_chunks.get(property_key, [])
        return [self.chunks[i] for i in indices if i < len(self.chunks)]
    
    def get_chunk_by_id(self, chunk_id: str) -> Optional[Chunk]:
        """Get a specific chunk by ID"""
        idx = self.chunk_id_to_idx.get(chunk_id)
        if idx is not None and idx < len(self.chunks):
            return self.chunks[idx]
        return None
