"""
Quick diagnostic test for PDF processing
"""
import sys
from pathlib import Path

# Check basic imports
print("Testing imports...")
try:
    import fitz
    print("[OK] PyMuPDF (fitz) imported")
except Exception as e:
    print(f"[FAIL] PyMuPDF failed: {e}")

try:
    import pdfplumber
    print("[OK] pdfplumber imported")
except Exception as e:
    print(f"[FAIL] pdfplumber failed: {e}")

try:
    import pytesseract
    print("[OK] pytesseract imported")
except Exception as e:
    print(f"[FAIL] pytesseract failed: {e}")

try:
    from PIL import Image
    print("[OK] PIL imported")
except Exception as e:
    print(f"[FAIL] PIL failed: {e}")

# Test the RAG system
print("\nTesting RAG system...")
try:
    from app import LandDueDiligenceRAG
    print("[OK] RAG system imported")
    
    rag = LandDueDiligenceRAG()
    print("[OK] RAG system initialized")
    
    # Check if index is loaded
    loaded = rag.load_index()
    print(f"[OK] Index loaded: {loaded}")
    
    status = rag.health_check()
    print(f"[OK] System status:")
    print(f"  - Index loaded: {status['index_loaded']}")
    print(f"  - Chunks: {status['chunks_count']}")
    print(f"  - Properties: {status['property_keys']}")
    print(f"  - LLM: {status['llm_status']}")
    
except Exception as e:
    print(f"[FAIL] RAG system failed: {e}")
    import traceback
    traceback.print_exc()

# Test if we can process a simple file
print("\nReady to process PDFs!")
print("Upload files through: http://localhost:8000/")
