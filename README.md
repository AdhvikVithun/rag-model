# Land Due Diligence RAG System

A two-engine RAG (Retrieval-Augmented Generation) system for analyzing Indian land documents including Encumbrance Certificates (EC), Sale Deeds, Patta, and Power of Attorney documents.

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    LAND DUE DILIGENCE RAG                        │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  ┌──────────────┐    ┌──────────────────┐    ┌───────────────┐ │
│  │   Ingestion  │    │   Retrieval      │    │  Answer       │ │
│  │   Service    │───▶│   Engine         │───▶│  Engine       │ │
│  │              │    │  (Fast+Accurate) │    │  (gpt-oss:20b)│ │
│  └──────────────┘    └──────────────────┘    └───────────────┘ │
│         │                     │                       │         │
│         ▼                     ▼                       ▼         │
│  ┌──────────────┐    ┌──────────────────┐    ┌───────────────┐ │
│  │ PDF Extract  │    │ Hybrid Search    │    │ Grounded      │ │
│  │ Classify     │    │ - Vector (FAISS) │    │ Answers with  │ │
│  │ Chunk        │    │ - BM25 Keyword   │    │ Citations     │ │
│  │ Index        │    │ - Rerank         │    │               │ │
│  └──────────────┘    └──────────────────┘    └───────────────┘ │
│                               │                                  │
│                               ▼                                  │
│                      ┌──────────────────┐                       │
│                      │   Legal Logic    │                       │
│                      │   Rules Engine   │                       │
│                      │ (Code decides)   │                       │
│                      └──────────────────┘                       │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

## Key Features

### 🔍 Hybrid Retrieval Engine
- **Vector Search (FAISS)**: Semantic search using multilingual embeddings (bge-m3)
- **BM25 Keyword Search**: Exact match for document numbers, survey numbers, names
- **Cross-Encoder Reranking**: Improved precision with reranking

### 📝 Structure-Aware Chunking
- **EC Documents**: Each entry becomes a separate chunk with metadata
- **Deeds**: Chunked by logical sections (Parties, Schedule, Consideration, etc.)
- **Property Key Filtering**: Avoids mixing information from different properties

### 🤖 Grounded Answer Engine
- **Strict Citation Policy**: Every claim must have a citation
- **No Hallucination**: "Not found" when information is missing
- **Evidence Tables**: Structured output with supporting quotes

### ⚖️ Legal Logic Rules Engine
- **Encumbrance Analysis**: Active vs Released mortgage detection
- **Chain Validation**: Ownership chain verification
- **Risk Assessment**: Automated risk level calculation

## Installation

### Prerequisites
- Python 3.10+
- Tesseract OCR (for scanned documents)
- Ollama or vLLM running gpt-oss:20b

### Install Ollama (Recommended)
```bash
# Windows: Download from https://ollama.ai
# Then run:
ollama pull gpt-oss:20b
```

### Install Dependencies
```bash
# Clone the repository
cd Rag_system

# Create virtual environment
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac

# Install requirements
pip install -r requirements.txt

# Install Tesseract for OCR (Windows)
# Download from: https://github.com/UB-Mannheim/tesseract/wiki
# Add to PATH

# For Tamil OCR support:
# Download Tamil language data: https://github.com/tesseract-ocr/tessdata
# Place tam.traineddata in Tesseract's tessdata folder
```

### GPU Support (Optional)
```bash
# For FAISS GPU support
pip install faiss-gpu

# For faster embeddings
pip install torch --index-url https://download.pytorch.org/whl/cu118
```

## Usage

### CLI Usage

```bash
# Ingest documents
python app.py ingest path/to/document1.pdf path/to/document2.pdf

# Ask questions
python app.py ask "How many mortgage entries exist?"
python app.py ask "What is the survey number?" --property "myvillage_311_4b"

# Run analysis
python app.py analyze encumbrance
python app.py analyze chain
python app.py analyze full

# Check health
python app.py health
```

### API Server

```bash
# Start the API server
python api_server.py

# Or with uvicorn directly
uvicorn api_server:app --host 0.0.0.0 --port 8000 --reload
```

API Endpoints:
- `POST /ingest` - Upload PDF documents
- `POST /ask` - Ask questions
- `POST /analyze/encumbrances` - Encumbrance analysis
- `POST /analyze/chain` - Ownership chain validation
- `POST /analyze/full` - Complete due diligence
- `GET /health` - System health check
- `GET /documents` - List indexed documents
- `GET /properties` - List property keys

### Python API

```python
from app import LandDueDiligenceRAG

# Initialize
rag = LandDueDiligenceRAG()

# Ingest documents
stats = rag.ingest_documents([
    "path/to/ec.pdf",
    "path/to/sale_deed.pdf",
    "path/to/patta.pdf"
])

# Ask questions
result = rag.ask("How many mortgage entries exist?")
print(result["answer"])
print(f"Confidence: {result['confidence']}")

# Analyze encumbrances
analysis = rag.analyze_encumbrances()
print(f"Active mortgages: {analysis['active']}")
print(analysis['report'])

# Validate ownership chain
chain = rag.validate_ownership_chain()
print(f"Chain valid: {chain['is_valid']}")
print(chain['report'])

# Full due diligence
report = rag.run_due_diligence()
print(f"Risk level: {report['overall_risk']}")
print(report['full_report'])
```

## Configuration

Edit `config/settings.py` to customize:

```python
# Embedding model (multilingual for Tamil+English)
EmbeddingConfig:
    model_name: str = "BAAI/bge-m3"
    device: str = "cuda"  # or "cpu"

# LLM settings
LLMConfig:
    model_name: str = "gpt-oss:20b"
    api_base: str = "http://localhost:11434"  # Ollama
    api_type: str = "ollama"  # or "vllm"
    temperature: float = 0.0  # Zero for deterministic

# Retrieval settings
RetrievalConfig:
    vector_top_k: int = 20
    bm25_top_k: int = 20
    final_top_k: int = 6
```

## Document Types Supported

| Document Type | Classification | Chunking Strategy |
|---------------|----------------|-------------------|
| EC (Encumbrance Certificate) | Automatic | Per entry row |
| Sale Deed | Automatic | By sections |
| Gift Deed | Automatic | By sections |
| Partition Deed | Automatic | By sections |
| Release Deed | Automatic | By sections |
| Mortgage Deed | Automatic | By sections |
| Patta | Automatic | Paragraphs |
| Chitta | Automatic | Paragraphs |
| Power of Attorney | Automatic | By sections |
| Tax Receipt | Automatic | Paragraphs |

## Tamil Language Support

The system supports Tamil (தமிழ்) documents:
- Multilingual embeddings (bge-m3)
- Tamil keyword mapping for retrieval
- OCR with Tamil support via Tesseract
- Tamil pattern matching for classification

Keywords mapped:
- உரிமை வைப்பு (mortgage)
- விற்பனை (sale)
- தானம் (gift)
- விடுவிப்பு (release)
- ரத்து (cancellation)
- பாகப்பிரிவினை (partition)
- பட்டா (patta)
- சுமை சான்றிதழ் (EC)

## Project Structure

```
Rag_system/
├── config/
│   ├── __init__.py
│   └── settings.py          # Configuration
├── ingestion/
│   ├── __init__.py
│   ├── pdf_extractor.py     # PDF text extraction
│   ├── doc_classifier.py    # Document classification
│   ├── chunker.py           # Structure-aware chunking
│   └── indexer.py           # FAISS + BM25 indexing
├── retrieval/
│   ├── __init__.py
│   ├── hybrid_retriever.py  # Combined search
│   ├── reranker.py          # Cross-encoder reranking
│   └── property_filter.py   # Property-based filtering
├── answer_engine/
│   ├── __init__.py
│   ├── llm_client.py        # Ollama/vLLM client
│   ├── prompt_builder.py    # Grounded prompts
│   └── answer_generator.py  # Answer with citations
├── legal_logic/
│   ├── __init__.py
│   ├── encumbrance_analyzer.py  # Mortgage analysis
│   ├── chain_validator.py       # Ownership chain
│   └── rules_engine.py          # Legal rules
├── app.py                   # Main application
├── api_server.py            # FastAPI server
└── requirements.txt
```

## No Hallucination Policy

The system enforces strict grounding:

1. **Answer only from evidence** - No external knowledge used
2. **Mandatory citations** - Every claim cites source: `[doc:EC_01 p:5 chunk:xyz]`
3. **Not found responses** - "NOT FOUND in provided documents" when missing
4. **No legal conclusions** - System reports facts, doesn't interpret law

## Legal Logic in Code

The system separates fact extraction (LLM) from legal decisions (code):

```python
# Model extracts facts; code decides:
Active mortgage = mortgage entry exists AND no later release/discharge
Cancellation = ரத்து entry exists AND points to a doc number
Chain break = owner changes but missing linking deed
```

This ensures:
- ✅ Consistent rule application
- ✅ Auditable decisions
- ✅ Defensible conclusions

## License

MIT License

## Contributing

1. Fork the repository
2. Create a feature branch
3. Submit a pull request

## Support

For issues or questions, please open a GitHub issue.
