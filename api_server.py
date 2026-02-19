"""
FastAPI Server for Land Due Diligence RAG System
Provides REST API endpoints for document ingestion, querying, and analysis
ENHANCED VERSION: Background processing + Progress tracking for large PDFs
"""

import os
import shutil
import tempfile
import logging
import uuid
from pathlib import Path
from typing import List, Optional, Dict, Any
from datetime import datetime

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

# Job tracking for background processing (handles large PDFs)
job_store: Dict[str, Dict[str, Any]] = {}

app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# RAG system singleton
_rag_system = None

def get_rag_system() -> LandDueDiligenceRAG:
    """Get or create RAG system instance"""
    global _rag_system
    if _rag_system is None:
        _rag_system = LandDueDiligenceRAG()
    return _rag_system


# =============================================
# Request/Response Models
# =============================================

class HealthResponse(BaseModel):
    status: str
    index_loaded: bool
    chunks_count: int
    property_keys: List[str]
    llm_status: str


class IngestResponse(BaseModel):
    total_files: int
    total_chunks: int
    doc_types: dict
    properties: List[str]
    message: str


class JobStatusResponse(BaseModel):
    """Response model for job status tracking"""
    job_id: str
    status: str  # "queued", "processing", "completed", "failed"
    progress: float = 0.0  # 0-100
    message: str = ""
    result: Optional[Dict] = None
    error: Optional[str] = None
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    files: Optional[List[str]] = None


class QuestionRequest(BaseModel):
    question: str = Field(..., description="The question to ask")
    top_k: int = Field(default=6, description="Number of chunks to retrieve")
    property_key: Optional[str] = Field(None, description="Filter by property (Survey:123/4A Village:XYZ)")


class QuestionResponse(BaseModel):
    question: str
    answer: str
    confidence: str
    sources: List[dict]
    citations: List[dict]
    warnings: List[str]


class AnalysisRequest(BaseModel):
    property_key: Optional[str] = None


class EncumbranceResponse(BaseModel):
    property_key: Optional[str]
    active_mortgages: List[dict]
    released_mortgages: List[dict]
    summary: str


class OwnershipResponse(BaseModel):
    property_key: Optional[str]
    ownership_chain: List[dict]
    current_owner: Optional[str]
    summary: str


class FullAnalysisResponse(BaseModel):
    property_key: Optional[str]
    encumbrances: EncumbranceResponse
    ownership: OwnershipResponse
    warnings: List[str]
    recommendations: List[str]


# =============================================
# Background Processing Functions
# =============================================

def process_documents_background(job_id: str, file_paths: List[str], temp_dir: str):
    """
    Background task to process documents with progress tracking.
    Handles large PDFs (1000+ pages) without timeout.
    """
    try:
        job_store[job_id]["status"] = "processing"
        job_store[job_id]["started_at"] = datetime.now().isoformat()
        job_store[job_id]["message"] = "Initializing document processing..."
        
        rag = get_rag_system()
        total_files = len(file_paths)
        
        # Process each file with progress updates
        for i, file_path in enumerate(file_paths, 1):
            filename = os.path.basename(file_path)
            job_store[job_id]["message"] = f"Processing {filename} ({i}/{total_files})..."
            job_store[job_id]["progress"] = ((i - 1) / total_files) * 100
            
            logger.info(f"Job {job_id}: Processing file {i}/{total_files}: {filename}")
            
            try:
                # Process single file
                stats = rag.ingest_documents([file_path], verbose=False)
                logger.info(f"Job {job_id}: File {filename} processed - {stats.get('total_chunks', 0)} chunks")
            except Exception as e:
                logger.error(f"Job {job_id}: Error processing {filename}: {str(e)}")
                # Continue with next file
            
            job_store[job_id]["progress"] = (i / total_files) * 100
        
        # Get final stats
        final_stats = rag.health_check()
        
        job_store[job_id]["status"] = "completed"
        job_store[job_id]["progress"] = 100.0
        job_store[job_id]["message"] = f"Successfully processed {total_files} file(s)"
        job_store[job_id]["result"] = {
            "total_files": total_files,
            "chunks_indexed": final_stats["chunks_count"],
            "properties": final_stats["property_keys"]
        }
        job_store[job_id]["completed_at"] = datetime.now().isoformat()
        
        logger.info(f"Job {job_id}: Completed successfully - {final_stats['chunks_count']} total chunks")
        
    except Exception as e:
        logger.error(f"Job {job_id}: Failed with error: {str(e)}", exc_info=True)
        job_store[job_id]["status"] = "failed"
        job_store[job_id]["error"] = str(e)
        job_store[job_id]["message"] = f"Processing failed: {str(e)}"
        job_store[job_id]["completed_at"] = datetime.now().isoformat()
    
    finally:
        # Cleanup temp files
        try:
            shutil.rmtree(temp_dir, ignore_errors=True)
            logger.info(f"Job {job_id}: Cleaned up temp directory")
        except Exception as e:
            logger.error(f"Job {job_id}: Error cleaning temp dir: {e}")


# =============================================
# API Endpoints
# =============================================

@app.get("/")
async def root():
    """Serve the main UI"""
    index_path = static_dir / "index.html"
    if index_path.exists():
        return FileResponse(str(index_path))
    return {"message": "Land Due Diligence RAG API", "docs": "/docs"}


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    rag = get_rag_system()
    status = rag.health_check()
    return HealthResponse(
        status="healthy" if status["index_loaded"] else "no_index",
        index_loaded=status["index_loaded"],
        chunks_count=status["chunks_count"],
        property_keys=status["property_keys"],
        llm_status=status["llm_status"]
    )


@app.post("/ingest")
async def ingest_documents(
    files: List[UploadFile] = File(...),
    background_tasks: BackgroundTasks = BackgroundTasks()
):
    """
    Ingest PDF documents into the system (ENHANCED: Background processing)
    
    Upload one or more PDF files (EC, Sale Deed, Patta, POA, etc.)
    Returns a job_id for tracking progress. Supports large PDFs (1000+ pages).
    
    Use GET /job/{job_id} to check processing status.
    """
    # Generate unique job ID
    job_id = str(uuid.uuid4())
    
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
        
        # Initialize job status
        job_store[job_id] = {
            "job_id": job_id,
            "status": "queued",
            "progress": 0.0,
            "message": f"Queued {len(files)} file(s) for processing",
            "result": None,
            "error": None,
            "started_at": None,
            "completed_at": None,
            "files": [f.filename for f in files]
        }
        
        # Add background task
        background_tasks.add_task(process_documents_background, job_id, file_paths, temp_dir)
        
        logger.info(f"Job {job_id}: Created for {len(files)} file(s): {[f.filename for f in files]}")
        
        return {
            "job_id": job_id,
            "status": "queued",
            "message": f"Processing started for {len(files)} file(s). Use /job/{job_id} to check progress.",
            "files": [f.filename for f in files]
        }
        
    except Exception as e:
        # Cleanup on error
        shutil.rmtree(temp_dir, ignore_errors=True)
        logger.error(f"Failed to queue ingestion: {str(e)}", exc_info=True)
        raise HTTPException(500, f"Failed to queue ingestion: {str(e)}")


@app.get("/job/{job_id}", response_model=JobStatusResponse)
async def get_job_status(job_id: str):
    """
    Get status of a background processing job
    
    Returns real-time progress for document ingestion.
    Poll this endpoint every 2-5 seconds to track progress.
    """
    if job_id not in job_store:
        raise HTTPException(404, f"Job {job_id} not found")
    
    job = job_store[job_id]
    return JobStatusResponse(**job)


@app.get("/jobs")
async def list_jobs():
    """
    List all jobs (for debugging/monitoring)
    """
    return {"jobs": list(job_store.values()), "total": len(job_store)}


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
        raise HTTPException(400, "No documents indexed")
    
    result = rag.analyze_encumbrances(property_key=request.property_key)
    return EncumbranceResponse(**result)


@app.post("/analyze/ownership", response_model=OwnershipResponse)
async def analyze_ownership(request: AnalysisRequest = AnalysisRequest()):
    """
    Analyze ownership chain and current owner
    """
    rag = get_rag_system()
    
    if not rag.indexer.chunks:
        raise HTTPException(400, "No documents indexed")
    
    result = rag.analyze_ownership(property_key=request.property_key)
    return OwnershipResponse(**result)


@app.post("/analyze/full", response_model=FullAnalysisResponse)
async def full_analysis(request: AnalysisRequest = AnalysisRequest()):
    """
    Run full due diligence analysis
    
    Combines multiple analysis methods:
    - Encumbrance check
    - Ownership verification
    - Risk assessment
    """
    rag = get_rag_system()
    
    if not rag.indexer.chunks:
        raise HTTPException(400, "No documents indexed")
    
    enc_result = rag.analyze_encumbrances(property_key=request.property_key)
    own_result = rag.analyze_ownership(property_key=request.property_key)
    
    warnings = []
    recommendations = []
    
    if enc_result["active_mortgages"]:
        warnings.append(f"Property has {len(enc_result['active_mortgages'])} active mortgage(s)")
        recommendations.append("Verify mortgage details and obtain NOC if purchasing")
    
    if not own_result["current_owner"]:
        warnings.append("Current owner could not be determined")
        recommendations.append("Conduct manual verification of ownership chain")
    
    return FullAnalysisResponse(
        property_key=request.property_key,
        encumbrances=EncumbranceResponse(**enc_result),
        ownership=OwnershipResponse(**own_result),
        warnings=warnings,
        recommendations=recommendations
    )


@app.get("/pdf/{filename}")
async def get_pdf(filename: str):
    """
    Serve a PDF file for viewing in browser
    """
    pdf_path = pdf_storage_dir / filename
    
    if not pdf_path.exists():
        raise HTTPException(404, f"PDF not found: {filename}")
    
    return FileResponse(
        path=str(pdf_path),
        media_type="application/pdf",
        headers={"Content-Disposition": f"inline; filename={filename}"}
    )


@app.get("/documents")
async def list_documents():
    """
    List all indexed documents
    """
    rag = get_rag_system()
    
    if not rag.indexer.chunks:
        return {"documents": [], "total": 0}
    
    doc_ids = set(chunk.doc_id for chunk in rag.indexer.chunks)
    
    documents = []
    for doc_id in doc_ids:
        doc_chunks = [c for c in rag.indexer.chunks if c.doc_id == doc_id]
        documents.append({
            "doc_id": doc_id,
            "chunk_count": len(doc_chunks),
            "doc_type": doc_chunks[0].doc_type.value if doc_chunks else "unknown",
            "pages": len(set(c.page_number for c in doc_chunks))
        })
    
    return {"documents": documents, "total": len(documents)}


# =============================================
# Server Configuration
# =============================================

if __name__ == "__main__":
    import uvicorn
    
    logger.info("Starting Land Due Diligence RAG API Server...")
    logger.info("Enhanced with background processing for large PDFs (1000+ pages)")
    
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        timeout_keep_alive=7200,  # 2 hours for large PDF support
        limit_max_requests=1000,
        access_log=True,
        log_level="info"
    )
