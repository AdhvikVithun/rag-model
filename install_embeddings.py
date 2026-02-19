"""
Install Embedding Model Dependencies
Installs PyTorch + sentence-transformers + downloads bge-m3 model
"""

import sys
import subprocess
import time

def print_header(title):
    print("\n" + "="*70)
    print(f" {title}")
    print("="*70)

def run_pip_install(packages, description):
    """Run pip install with real-time output"""
    print_header(description)
    
    cmd = [sys.executable, "-m", "pip", "install"] + packages
    print(f"Command: {' '.join(cmd)}\n")
    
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
            print(f"\n✅ {description} - SUCCESS")
            return True
        else:
            print(f"\n❌ {description} - FAILED")
            return False
            
    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        return False

def download_embedding_model():
    """Download and test bge-m3 model"""
    print_header("Downloading bge-m3 Embedding Model")
    print("Model size: ~2.3GB")
    print("This may take several minutes...\n")
    
    try:
        from sentence_transformers import SentenceTransformer
        
        print("Loading BAAI/bge-m3...")
        model = SentenceTransformer('BAAI/bge-m3')
        
        # Test embedding
        print("\nTesting model...")
        test_text = "Survey Number 311/4B, Village: Thiruvanmiyur"
        embedding = model.encode(test_text)
        
        print(f"\n✅ Model loaded successfully!")
        print(f"   Model: BAAI/bge-m3")
        print(f"   Dimension: {len(embedding)}")
        print(f"   Device: {model.device}")
        
        return True
        
    except Exception as e:
        print(f"\n❌ Model download failed: {e}")
        return False

def main():
    print("""
╔════════════════════════════════════════════════════════════════╗
║         Embedding Model Installation                           ║
║         Installing PyTorch + sentence-transformers + bge-m3    ║
╚════════════════════════════════════════════════════════════════╝
""")
    
    steps_passed = []
    
    # Step 1: Upgrade pip
    print_header("Step 1: Upgrading pip")
    result = subprocess.run(
        [sys.executable, "-m", "pip", "install", "--upgrade", "pip"],
        capture_output=True,
        text=True
    )
    if result.returncode == 0:
        print("✅ pip upgraded")
        steps_passed.append(True)
    else:
        print("⚠️  pip upgrade skipped")
        steps_passed.append(False)
    
    # Step 2: Install PyTorch (CPU version for compatibility)
    success = run_pip_install(
        ["torch", "torchvision", "torchaudio", "--index-url", "https://download.pytorch.org/whl/cpu"],
        "Step 2: Installing PyTorch (CPU version)"
    )
    steps_passed.append(success)
    
    if not success:
        print("\n⚠️  PyTorch installation failed. Trying alternative method...")
        success = run_pip_install(
            ["torch", "torchvision", "torchaudio"],
            "Alternative: Installing PyTorch from PyPI"
        )
        steps_passed[-1] = success
    
    # Step 3: Install transformers
    success = run_pip_install(
        ["transformers"],
        "Step 3: Installing Hugging Face Transformers"
    )
    steps_passed.append(success)
    
    # Step 4: Install sentence-transformers
    success = run_pip_install(
        ["sentence-transformers"],
        "Step 4: Installing Sentence Transformers"
    )
    steps_passed.append(success)
    
    # Step 5: Download bge-m3 model
    if all(steps_passed):
        success = download_embedding_model()
        steps_passed.append(success)
    else:
        print("\n⚠️  Skipping model download due to previous failures")
        steps_passed.append(False)
    
    # Summary
    print_header("INSTALLATION SUMMARY")
    
    step_names = [
        "pip upgrade",
        "PyTorch",
        "Transformers",
        "Sentence Transformers",
        "bge-m3 Model"
    ]
    
    for name, passed in zip(step_names, steps_passed):
        status = "✅ SUCCESS" if passed else "❌ FAILED"
        print(f"{name:25s} : {status}")
    
    success_count = sum(steps_passed)
    total_count = len(steps_passed)
    
    print(f"\n{success_count}/{total_count} steps completed")
    
    if all(steps_passed):
        print("\n🎉 Embedding installation COMPLETE!")
        print("\nThe system now has:")
        print("  • PyTorch (deep learning framework)")
        print("  • sentence-transformers (embedding library)")
        print("  • BAAI/bge-m3 model (multilingual embeddings)")
        print("\nNext: Install other dependencies")
        print("  python install_other_dependencies.py")
    else:
        print("\n⚠️  Some steps failed")
        print("\nTroubleshooting:")
        print("  1. Check internet connection")
        print("  2. Try running as administrator")
        print("  3. Manual install: python -m pip install torch sentence-transformers")
    
    print("="*70)
    
    return all(steps_passed)

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
