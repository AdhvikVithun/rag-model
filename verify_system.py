"""
Complete System Verification
Tests all components of the Land Due Diligence RAG system
"""

import sys
import subprocess

def print_header(title):
    print("\n" + "="*70)
    print(f" {title}")
    print("="*70)

def test_imports():
    """Test all critical imports"""
    print_header("Testing Imports")
    
    tests = {
        "PyTorch": "import torch; print(f'  Version: {torch.__version__}'); print(f'  CUDA: {torch.cuda.is_available()}')",
        "Sentence Transformers": "from sentence_transformers import SentenceTransformer; print('  OK')",
        "NumPy": "import numpy; print(f'  Version: {numpy.__version__}')",
        "FAISS": "import faiss; print('  OK')",
        "BM25": "from rank_bm25 import BM25Okapi; print('  OK')",
        "PyMuPDF": "import fitz; print('  OK')",
        "pdfplumber": "import pdfplumber; print('  OK')",
        "pytesseract": "import pytesseract; print('  OK')",
        "FastAPI": "from fastapi import FastAPI; print('  OK')",
        "Pydantic": "from pydantic import BaseModel; print('  OK')",
        "Requests": "import requests; print('  OK')",
    }
    
    passed = 0
    failed = []
    
    for name, code in tests.items():
        try:
            print(f"\n{name}:")
            exec(code)
            passed += 1
        except Exception as e:
            print(f"  ❌ FAILED: {e}")
            failed.append(name)
    
    print(f"\n{passed}/{len(tests)} imports successful")
    if failed:
        print(f"Failed: {', '.join(failed)}")
    
    return len(failed) == 0

def test_project_imports():
    """Test project module imports"""
    print_header("Testing Project Modules")
    
    sys.path.insert(0, '.')
    
    modules = [
        ("config.settings", "Configuration"),
        ("ingestion", "Ingestion"),
        ("retrieval", "Retrieval"),
        ("answer_engine", "Answer Engine"),
        ("legal_logic", "Legal Logic"),
        ("app", "Main App"),
    ]
    
    passed = 0
    failed = []
    
    for module, name in modules:
        try:
            __import__(module)
            print(f"✅ {name}")
            passed += 1
        except Exception as e:
            print(f"❌ {name}: {e}")
            failed.append(name)
    
    print(f"\n{passed}/{len(modules)} modules loaded")
    return len(failed) == 0

def test_embedding_model():
    """Test embedding model"""
    print_header("Testing Embedding Model")
    
    try:
        from sentence_transformers import SentenceTransformer
        import torch
        
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"Loading BAAI/bge-m3 on {device.upper()}...")
        
        model = SentenceTransformer('BAAI/bge-m3', device=device)
        
        # Test embedding
        test_texts = [
            "Survey Number 311/4B",
            "Mortgage dated 2020-03-15"
        ]
        
        embeddings = model.encode(test_texts, show_progress_bar=False)
        
        print(f"✅ Model working")
        print(f"   Device: {device.upper()}")
        print(f"   Dimension: {len(embeddings[0])}")
        print(f"   Embeddings generated: {len(embeddings)}")
        
        return True
    except Exception as e:
        print(f"❌ Model test failed: {e}")
        return False

def test_ollama():
    """Test Ollama connection"""
    print_header("Testing Ollama")
    
    try:
        import requests
        
        response = requests.get("http://localhost:11434/api/tags", timeout=5)
        
        if response.status_code == 200:
            data = response.json()
            models = data.get('models', [])
            
            print(f"✅ Ollama is running")
            print(f"   Models installed: {len(models)}")
            
            for model in models:
                name = model.get('name', 'unknown')
                print(f"     - {name}")
                if 'gpt-oss' in name:
                    print(f"       ✅ gpt-oss:20b found!")
            
            return True
        else:
            print(f"⚠️  Ollama responded with status {response.status_code}")
            return False
            
    except Exception as e:
        print(f"⚠️  Ollama not running: {e}")
        print("   Start Ollama to use the LLM")
        return False

def main():
    print("""
╔════════════════════════════════════════════════════════════════╗
║     Land Due Diligence RAG - System Verification              ║
╚════════════════════════════════════════════════════════════════╝
""")
    
    results = []
    
    # Run tests
    results.append(("External Imports", test_imports()))
    results.append(("Project Modules", test_project_imports()))
    results.append(("Embedding Model", test_embedding_model()))
    results.append(("Ollama LLM", test_ollama()))
    
    # Summary
    print_header("VERIFICATION SUMMARY")
    
    for name, passed in results:
        status = "✅ PASSED" if passed else "❌ FAILED"
        print(f"{name:25s} : {status}")
    
    passed_count = sum(1 for _, p in results if p)
    total_count = len(results)
    
    print(f"\n{passed_count}/{total_count} tests passed")
    
    if passed_count == total_count:
        print("\n" + "="*70)
        print("🎉 SYSTEM READY!")
        print("="*70)
        print("\nAll components verified successfully.")
        print("\nQuick Start:")
        print("  1. Ingest documents:")
        print("       python app.py ingest path/to/your/*.pdf")
        print("\n  2. Ask questions:")
        print("       python app.py ask 'List all mortgages on Survey 311/4B'")
        print("\n  3. Start API server:")
        print("       python api_server.py")
        print("\n  4. Access API docs:")
        print("       http://localhost:8000/docs")
        print("="*70)
    else:
        print("\n⚠️  Some tests failed. Review errors above.")
    
    return passed_count == total_count

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
