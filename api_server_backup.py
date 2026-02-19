"""
FastAPI Server for Land Due Diligence RAG System
Provides REST API endpoints for document ingestion, querying, and analysis
"""

import os
import shutil
import tempfile
import logging
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, UploadFile, File, HTTPException, Query, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field

from app import LandDueDiligenceRAG

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Land Due Diligence RAG API",
    description="RAG system for analyzing land documents (EC, Sale Deed, Patta, POA)",
    version="1.0.0"
)

# Mount static files
static_dir = Path(__file__).parent / "static"
static_dir.mkdir(exist_ok=True)

# PDF storage directory
pdf_storage_dir = Path(__file__).parent / "data" / "raw_docs"
pdf_storage_dir.mkdir(parents=True, exist_ok=True)

app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize RAG system
rag_system: Optional[LandDueDiligenceRAG] = None


def get_rag_system() -> LandDueDiligenceRAG:
    """Get or initialize RAG system"""
    global rag_system
    if rag_system is None:
        rag_system = LandDueDiligenceRAG()
        # Try to load existing index
        rag_system.load_index()
    return rag_system


# Request/Response Models

class QuestionRequest(BaseModel):
    question: str = Field(..., description="Question to ask about the documents")
    top_k: int = Field(default=6, description="Number of evidence chunks to retrieve")
    property_key: Optional[str] = Field(default=None, description="Filter by property key")


class QuestionResponse(BaseModel):
    question: str
    answer: str
    not_found: bool
    confidence: str
    citations: List[dict]
    sources: List[dict]
    warnings: List[str]
    generation_time: float


class AnalysisRequest(BaseModel):
    property_key: Optional[str] = Field(default=None, description="Property key to analyze")


class EncumbranceResponse(BaseModel):
    total_mortgages: int
    active: int
    released: int
    unclear: int
    has_active_mortgage: bool
    risk_level: str
    mortgages: List[dict]
    warnings: List[str]
    report: str


class ChainValidationResponse(BaseModel):
    chain_status: str
    is_valid: bool
    total_transfers: int
    breaks: int
    current_owner: Optional[str]
    original_owner: Optional[str]
    transfers: List[dict]
    warnings: List[str]
    recommendations: List[str]
    report: str


class DueDiligenceResponse(BaseModel):
    overall_risk: str
    executive_summary: str
    clear_to_proceed: bool
    blockers: List[str]
    action_items: List[str]
    issues_count: int
    issues: List[dict]
    recommendations: List[str]
    requires_legal_opinion: bool
    additional_docs_needed: List[str]
    full_report: str


class HealthResponse(BaseModel):
    status: str
    index_loaded: bool
    chunks_count: int
    property_keys: int
    llm_status: str


class IngestResponse(BaseModel):
    total_docs: int
    successful: int
    failed: int
    total_pages: int
    total_chunks: int


# API Endpoints

@app.get("/", response_class=HTMLResponse)
async def root():
    """Serve the frontend application"""
    index_file = static_dir / "index.html"
    if index_file.exists():
        return FileResponse(index_file)
    return HTMLResponse(content="""
        <html>
            <head><title>Land Due Diligence RAG</title></head>
            <body>
                <h1>Land Due Diligence RAG API</h1>
                <p>Frontend not found. API is running.</p>
                <p>Visit <a href="/docs">/docs</a> for API documentation.</p>
            </body>
        </html>
    """)

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Check system health"""
    rag = get_rag_system()
    status = rag.health_check()
    return HealthResponse(
        status="healthy" if status["index_loaded"] else "no_index",
        index_loaded=status["index_loaded"],
        chunks_count=status["chunks_count"],
        property_keys=status["property_keys"],
        llm_status=status["llm_status"]
    )


@app.post("/ingest", response_model=IngestResponse)
async def ingest_documents(files: List[UploadFile] = File(...)):
    """
    Ingest PDF documents into the system
    
    Upload one or more PDF files (EC, Sale Deed, Patta, POA, etc.)
    """
    rag = get_rag_system()
    
    # Save uploaded files to temp directory
    temp_dir = tempfile.mkdtemp()
    file_paths = []
    
    try:
        for file in files:
            if not file.filename.lower().endswith('.pdf'):
                raise HTTPException(400, f"Only PDF files allowed: {file.filename}")
            
            file_path = os.path.join(temp_dir, file.filename)
            with open(file_path, 'wb') as f:
                shutil.copyfileobj(file.file, f)
            file_paths.append(file_path)
            
            # Persist a copy of the PDF for later viewing
            persist_path = pdf_storage_dir / file.filename
            shutil.copy2(file_path, str(persist_path))
            logger.info(f"PDF persisted: {persist_path}")
        
        # Ingest documents
        stats = rag.ingest_documents(file_paths, verbose=False)
        
        return IngestResponse(**stats)
        
    finally:
        # Cleanup temp files
        shutil.rmtree(temp_dir, ignore_errors=True)


@app.post("/ask", response_model=QuestionResponse)
async def ask_question(request: QuestionRequest):
    """
    Ask a question about the ingested documents
    
    The system will:
    1. Retrieve relevant evidence using hybrid search
    2. Generate a grounded answer with citations
    3. Return answer with confidence and warnings
    """
    rag = get_rag_system()
    
    if not rag.indexer.chunks:
        raise HTTPException(400, "No documents indexed. Please ingest documents first.")
    
    result = rag.ask(
        question=request.question,
        top_k=request.top_k,
        property_key=request.property_key
    )
    
    return QuestionResponse(**result)


@app.post("/analyze/encumbrances", response_model=EncumbranceResponse)
async def analyze_encumbrances(request: AnalysisRequest = AnalysisRequest()):
    """
    Analyze encumbrance/mortgage status
    
    Uses rule-based logic to:
    - Identify mortgage entries
    - Match releases to mortgages
    - Determine active vs released status
    """
    rag = get_rag_system()
    
    if not rag.indexer.chunks:
        raise HTTPException(400, "No documents indexed.")
    
    result = rag.analyze_encumbrances(property_key=request.property_key)
    return EncumbranceResponse(**result)


@app.post("/analyze/chain", response_model=ChainValidationResponse)
async def validate_chain(request: AnalysisRequest = AnalysisRequest()):
    """
    Validate ownership chain
    
    Uses rule-based logic to:
    - Extract transfer entries
    - Build ownership chain
    - Identify breaks or gaps
    """
    rag = get_rag_system()
    
    if not rag.indexer.chunks:
        raise HTTPException(400, "No documents indexed.")
    
    result = rag.validate_ownership_chain(property_key=request.property_key)
    return ChainValidationResponse(**result)


@app.post("/analyze/full", response_model=DueDiligenceResponse)
async def run_due_diligence(request: AnalysisRequest = AnalysisRequest()):
    """
    Run complete due diligence analysis
    
    Combines:
    - Encumbrance analysis
    - Chain validation
    - Issue identification
    - Risk assessment
    - Recommendations
    """
    rag = get_rag_system()
    
    if not rag.indexer.chunks:
        raise HTTPException(400, "No documents indexed.")
    
    result = rag.run_due_diligence(property_key=request.property_key)
    return DueDiligenceResponse(**result)


@app.get("/properties")
async def list_properties():
    """List all indexed property keys"""
    rag = get_rag_system()
    return {
        "property_keys": list(rag.indexer.property_key_to_chunks.keys())
    }


@app.get("/documents")
async def list_documents():
    """List all indexed documents"""
    rag = get_rag_system()
    
    # Get unique document IDs
    doc_ids = set()
    doc_types = {}
    
    for chunk in rag.indexer.chunks:
        doc_ids.add(chunk.doc_id)
        if chunk.doc_id not in doc_types:
            doc_types[chunk.doc_id] = chunk.doc_type.value
    
    return {
        "total": len(doc_ids),
        "documents": [
            {"doc_id": doc_id, "type": doc_types.get(doc_id, "unknown")}
            for doc_id in sorted(doc_ids)
        ]
    }


@app.get("/pdf/{filename}")
async def serve_pdf(filename: str):
    """
    Serve a stored PDF file for viewing
    Supports #page=N fragment in the browser for direct page navigation
    """
    # Security: prevent path traversal
    safe_name = Path(filename).name
    if not safe_name.lower().endswith('.pdf'):
        safe_name += '.pdf'
    
    pdf_path = pdf_storage_dir / safe_name
    
    if not pdf_path.exists():
        # Also try without .pdf extension matching
        candidates = list(pdf_storage_dir.glob(f"{Path(filename).stem}.*"))
        pdf_candidates = [c for c in candidates if c.suffix.lower() == '.pdf']
        if pdf_candidates:
            pdf_path = pdf_candidates[0]
        else:
            raise HTTPException(404, f"PDF not found: {filename}")
    
    return FileResponse(
        path=str(pdf_path),
        media_type="application/pdf",
        filename=pdf_path.name,
        headers={
            "Content-Disposition": f"inline; filename=\"{pdf_path.name}\"",
            "Access-Control-Allow-Origin": "*",
        }
    )


@app.post("/search")
async def search(
    query: str = Query(..., description="Search query"),
    method: str = Query("hybrid", description="Search method: vector, bm25, or hybrid"),
    top_k: int = Query(10, description="Number of results")
):
    """
    Search documents without generating an answer
    
    Useful for exploring what's in the index
    """
    rag = get_rag_system()
    
    if not rag.indexer.chunks:
        raise HTTPException(400, "No documents indexed.")
    
    if method == "vector":
        results = rag.indexer.vector_search(query, top_k=top_k)
    elif method == "bm25":
        results = rag.indexer.bm25_search(query, top_k=top_k)
    else:  # hybrid
        retrieval_result = rag.retriever.retrieve(query, top_k=top_k)
        return {
            "method": "hybrid",
            "query": query,
            "results": [
                {
                    "rank": r.rank,
                    "chunk_id": r.chunk.chunk_id,
                    "doc_id": r.chunk.doc_id,
                    "page": r.chunk.page_number,
                    "type": r.chunk.chunk_type,
                    "score": r.combined_score,
                    "content": r.chunk.content[:500]
                }
                for r in retrieval_result.results
            ]
        }
    
    return {
        "method": method,
        "query": query,
        "results": [
            {
                "chunk_id": chunk.chunk_id,
                "doc_id": chunk.doc_id,
                "page": chunk.page_number,
                "type": chunk.chunk_type,
                "score": score,
                "content": chunk.content[:500]
            }
            for chunk, score in results
        ]
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
