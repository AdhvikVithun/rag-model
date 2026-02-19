"""
Install Other Dependencies (excluding embeddings)
Installs: numpy, scipy, PDF tools, FAISS, BM25, FastAPI, etc.
"""

import sys
import subprocess

def print_header(title):
    print("\n" + "="*70)
    print(f" {title}")
    print("="*70)

def run_pip_install(packages, description):
    """Run pip install with real-time output"""
    print_header(description)
    
    cmd = [sys.executable, "-m", "pip", "install"] + packages
    print(f"Installing: {', '.join([p.split('>=')[0] for p in packages if not p.startswith('--')])}\n")
    
    try:
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1
        )
        
        for line in process.stdout:
            print(line, end='')
        
        process.wait()
        
        if process.returncode == 0:
            print(f"\n✅ SUCCESS")
            return True
        else:
            print(f"\n❌ FAILED")
            return False
            
    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        return False

def main():
    print("""
╔════════════════════════════════════════════════════════════════╗
║         Other Dependencies Installation                        ║
║         numpy, PDF tools, FAISS, BM25, FastAPI, etc.          ║
╚════════════════════════════════════════════════════════════════╝
""")
    
    results = {}
    
    # Core
    results['core'] = run_pip_install(
        ["numpy>=1.24.0", "scipy>=1.10.0"],
        "Step 1: Core (numpy, scipy)"
    )
    
    # PDF Processing
    results['pdf'] = run_pip_install(
        ["PyMuPDF>=1.23.0", "pdfplumber>=0.10.0", "Pillow>=10.0.0"],
        "Step 2: PDF Processing (PyMuPDF, pdfplumber, Pillow)"
    )
    
    # OCR
    results['ocr'] = run_pip_install(
        ["pytesseract>=0.3.10"],
        "Step 3: OCR (pytesseract)"
    )
    
    # FAISS
    results['faiss'] = run_pip_install(
        ["faiss-cpu>=1.7.4"],
        "Step 4: Vector Store (FAISS)"
    )
    
    # BM25
    results['bm25'] = run_pip_install(
        ["rank-bm25>=0.2.2"],
        "Step 5: Keyword Search (BM25)"
    )
    
    # Requests
    results['requests'] = run_pip_install(
        ["requests>=2.31.0"],
        "Step 6: HTTP Client (requests)"
    )
    
    # FastAPI
    results['fastapi'] = run_pip_install(
        ["fastapi>=0.104.0", "uvicorn>=0.24.0", "python-multipart>=0.0.6"],
        "Step 7: API Framework (FastAPI, uvicorn)"
    )
    
    # Pydantic
    results['pydantic'] = run_pip_install(
        ["pydantic>=2.5.0"],
        "Step 8: Data Validation (Pydantic)"
    )
    
    # Utils
    results['utils'] = run_pip_install(
        ["tqdm>=4.66.0"],
        "Step 9: Utilities (tqdm)"
    )
    
    # Summary
    print_header("INSTALLATION SUMMARY")
    
    for step, success in results.items():
        status = "✅ SUCCESS" if success else "❌ FAILED"
        print(f"{step:15s} : {status}")
    
    success_count = sum(results.values())
    total_count = len(results)
    
    print(f"\n{success_count}/{total_count} packages completed")
    
    if success_count == total_count:
        print("\n🎉 All dependencies installed!")
    else:
        print("\n⚠️  Some installations failed")
    
    print("="*70)
    
    return success_count == total_count

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
