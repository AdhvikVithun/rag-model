"""
Step-by-step dependency installer with better error handling
"""

import sys
import subprocess
import time

def run_command(cmd, description, timeout=300):
    """Run command and show output"""
    print(f"\n{'='*60}")
    print(f"{description}")
    print(f"{'='*60}")
    print(f"Command: {' '.join(cmd)}")
    print()
    
    try:
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            universal_newlines=True
        )
        
        # Stream output
        for line in process.stdout:
            print(line, end='')
        
        process.wait(timeout=timeout)
        
        if process.returncode == 0:
            print(f"\n✅ {description} - SUCCESS")
            return True
        else:
            print(f"\n❌ {description} - FAILED (exit code: {process.returncode})")
            return False
            
    except subprocess.TimeoutExpired:
        print(f"\n❌ {description} - TIMEOUT")
        return False
    except Exception as e:
        print(f"\n❌ {description} - ERROR: {e}")
        return False

def main():
    print("""
╔════════════════════════════════════════════════════════════════╗
║   Land Due Diligence RAG - Dependency Installer                ║
║   Installing packages in groups for better error handling      ║
╚════════════════════════════════════════════════════════════════╝
""")
    
    results = {}
    
    # Step 1: Upgrade pip
    results['pip_upgrade'] = run_command(
        [sys.executable, "-m", "pip", "install", "--upgrade", "pip"],
        "Step 1: Upgrading pip",
        timeout=120
    )
    
    # Step 2: Install core dependencies
    results['core'] = run_command(
        [sys.executable, "-m", "pip", "install", "numpy>=1.24.0", "scipy>=1.10.0"],
        "Step 2: Installing core (numpy, scipy)",
        timeout=180
    )
    
    # Step 3: Install PDF processing
    results['pdf'] = run_command(
        [sys.executable, "-m", "pip", "install", 
         "PyMuPDF>=1.23.0", "pdfplumber>=0.10.0", "Pillow>=10.0.0"],
        "Step 3: Installing PDF processing (PyMuPDF, pdfplumber, Pillow)",
        timeout=180
    )
    
    # Step 4: Install pytesseract
    results['ocr'] = run_command(
        [sys.executable, "-m", "pip", "install", "pytesseract>=0.3.10"],
        "Step 4: Installing OCR (pytesseract)",
        timeout=60
    )
    
    # Step 5: Install torch (required by sentence-transformers)
    print("\n" + "="*60)
    print("Step 5: Installing PyTorch (required for embeddings)")
    print("="*60)
    print("This may take several minutes...")
    results['torch'] = run_command(
        [sys.executable, "-m", "pip", "install", "torch", "torchvision", "torchaudio", "--index-url", "https://download.pytorch.org/whl/cpu"],
        "Installing PyTorch CPU version",
        timeout=600
    )
    
    # Step 6: Install embeddings
    results['embeddings'] = run_command(
        [sys.executable, "-m", "pip", "install", "sentence-transformers>=2.2.0", "transformers"],
        "Step 6: Installing sentence-transformers",
        timeout=300
    )
    
    # Step 7: Install FAISS
    results['faiss'] = run_command(
        [sys.executable, "-m", "pip", "install", "faiss-cpu>=1.7.4"],
        "Step 7: Installing FAISS (vector store)",
        timeout=120
    )
    
    # Step 8: Install BM25
    results['bm25'] = run_command(
        [sys.executable, "-m", "pip", "install", "rank-bm25>=0.2.2"],
        "Step 8: Installing BM25 (keyword search)",
        timeout=60
    )
    
    # Step 9: Install requests
    results['requests'] = run_command(
        [sys.executable, "-m", "pip", "install", "requests>=2.31.0"],
        "Step 9: Installing requests",
        timeout=60
    )
    
    # Step 10: Install FastAPI
    results['fastapi'] = run_command(
        [sys.executable, "-m", "pip", "install", 
         "fastapi>=0.104.0", "uvicorn>=0.24.0", "python-multipart>=0.0.6"],
        "Step 10: Installing FastAPI + uvicorn",
        timeout=120
    )
    
    # Step 11: Install Pydantic
    results['pydantic'] = run_command(
        [sys.executable, "-m", "pip", "install", "pydantic>=2.5.0"],
        "Step 11: Installing Pydantic",
        timeout=60
    )
    
    # Step 12: Install utilities
    results['utils'] = run_command(
        [sys.executable, "-m", "pip", "install", "tqdm>=4.66.0"],
        "Step 12: Installing utilities (tqdm)",
        timeout=60
    )
    
    # Summary
    print("\n" + "="*70)
    print(" INSTALLATION SUMMARY")
    print("="*70)
    
    success_count = sum(1 for v in results.values() if v)
    total_count = len(results)
    
    for step, success in results.items():
        status = "✅ SUCCESS" if success else "❌ FAILED"
        print(f"{step:20s} : {status}")
    
    print(f"\n{success_count}/{total_count} steps completed successfully")
    
    if success_count == total_count:
        print("\n🎉 All dependencies installed successfully!")
        print("\nNext steps:")
        print("  1. Run: python test_system.py")
        print("  2. If everything passes, ingest documents and start using the system")
    else:
        print("\n⚠️  Some installations failed. Common fixes:")
        print("  1. Make sure you have internet connection")
        print("  2. Try running as administrator")
        print("  3. Check if antivirus is blocking installations")
        print("  4. Try: python -m pip install --upgrade pip setuptools wheel")
    
    print("="*70)
    
    return success_count == total_count

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
