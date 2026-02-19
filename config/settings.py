"""
Configuration settings for Land Due Diligence RAG System
"""

import os
from dataclasses import dataclass, field
from typing import List, Optional
from pathlib import Path


@dataclass
class EmbeddingConfig:
    """Embedding model configuration"""
    model_name: str = "BAAI/bge-m3"  # Multilingual, great for Tamil + English
    device: str = "cuda"  # RTX 5090 with PyTorch 2.10.0+cu128 ✓
    batch_size: int = 128  # Increased for RTX 5090 performance
    normalize_embeddings: bool = True
    

@dataclass
class LLMConfig:
    """LLM configuration for answer engine"""
    model_name: str = "gpt-oss:20b"
    api_base: str = "http://localhost:11434"  # Ollama default
    api_type: str = "ollama"  # "ollama" or "vllm"
    temperature: float = 0.1  # Very low randomness — preserves accuracy while avoiding identical outputs
    max_tokens: int = 2048
    timeout: int = 300  # 5 min timeout for 20B model with large context
    
    # Ollama-specific settings for gpt-oss:20b
    num_ctx: int = 32768  # Context window size — needs room for evidence + prompt + answer
    num_gpu: int = -1  # Number of GPU layers (-1 = all)
    num_thread: int = 0  # CPU threads (0 = auto)
    repeat_penalty: float = 1.1  # Repetition penalty
    top_k: int = 40  # Top-k sampling
    top_p: float = 0.9  # Top-p (nucleus) sampling
    
    # Performance settings
    keep_alive: str = "30m"  # Keep model in memory
    use_mmap: bool = True  # Memory-mapped files
    use_mlock: bool = False  # Lock model in RAM


@dataclass
class RetrievalConfig:
    """Retrieval configuration"""
    vector_top_k: int = 20
    bm25_top_k: int = 20
    rerank_top_k: int = 10
    final_top_k: int = 6
    similarity_threshold: float = 0.3
    min_rerank_score: float = 0.15  # Minimum combined score after reranking (filters garbage)
    min_evidence_chunks: int = 1     # Minimum chunks required to proceed to LLM
    

@dataclass
class ChunkingConfig:
    """Document chunking configuration"""
    # EC-specific
    ec_entry_pattern: str = r"(\d{1,5}[\/\-]\d{4})"  # Doc No pattern like 2315/2015
    
    # General chunking
    max_chunk_size: int = 1500
    chunk_overlap: int = 200
    
    # Section markers for deeds
    deed_sections: List[str] = field(default_factory=lambda: [
        "PARTIES", "SCHEDULE", "CONSIDERATION", 
        "ENCUMBRANCE", "WITNESS", "REGISTRATION"
    ])


@dataclass
class StorageConfig:
    """Storage paths configuration"""
    base_path: Path = field(default_factory=lambda: Path("./data"))
    raw_docs_path: Path = field(default_factory=lambda: Path("./data/raw_docs"))
    processed_path: Path = field(default_factory=lambda: Path("./data/processed"))
    vector_index_path: Path = field(default_factory=lambda: Path("./data/indexes/faiss"))
    bm25_index_path: Path = field(default_factory=lambda: Path("./data/indexes/bm25"))
    metadata_path: Path = field(default_factory=lambda: Path("./data/metadata"))
    
    def __post_init__(self):
        """Create directories if they don't exist"""
        for path in [self.base_path, self.raw_docs_path, self.processed_path,
                     self.vector_index_path, self.bm25_index_path, self.metadata_path]:
            path.mkdir(parents=True, exist_ok=True)


@dataclass
class AppConfig:
    """Main application configuration"""
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    chunking: ChunkingConfig = field(default_factory=ChunkingConfig)
    storage: StorageConfig = field(default_factory=StorageConfig)
    
    # Tamil keywords for land documents
    tamil_keywords: dict = field(default_factory=lambda: {
        "mortgage": ["உரிமை வைப்பு", "அடமானம்", "mortgage", "hypothecation"],
        "sale": ["விற்பனை", "sale", "conveyance"],
        "gift": ["தானம்", "gift", "settlement"],
        "release": ["விடுவிப்பு", "release", "discharge"],
        "cancellation": ["ரத்து", "cancellation", "revocation"],
        "partition": ["பாகப்பிரிவினை", "partition"],
        "poa": ["அதிகாரப்பத்திரம்", "power of attorney", "POA"],
        "patta": ["பட்டா", "patta", "chitta"],
        "ec": ["சுமை சான்றிதழ்", "encumbrance certificate", "EC"],
    })


def get_config() -> AppConfig:
    """Get application configuration"""
    return AppConfig()
