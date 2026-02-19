"""
Install GPU-Enabled Embedding Model
For systems with NVIDIA GPU and CUDA support
"""

import sys
import subprocess
import platform

def print_header(title):
    print("\n" + "="*70)
    print(f" {title}")
    print("="*70)

def run_command(cmd, description):
    """Run command and return success status"""
    print(f"\n{description}...")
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
║     GPU-Enabled Embedding Installation                        ║
║     PyTorch with CUDA + sentence-transformers + bge-m3        ║
╚════════════════════════════════════════════════════════════════╝

This will install:
  • PyTorch with CUDA GPU support
  • sentence-transformers
  • BAAI/bge-m3 model (2.3GB)
  
GPU acceleration will significantly speed up embedding generation.
""")
    
    results = []
    
    # Step 1: Uninstall existing torch (if any)
    print_header("Step 1: Cleaning Previous Installation")
    subprocess.run(
        [sys.executable, "-m", "pip", "uninstall", "-y", "torch", "torchvision", "torchaudio"],
        capture_output=True
    )
    print("✅ Cleaned")
    
    # Step 2: Install PyTorch with CUDA
    print_header("Step 2: Installing PyTorch with CUDA GPU Support")
    print("This will download ~2GB...")
    
    # PyTorch with CUDA 12.1 (latest stable)
    success = run_command(
        [sys.executable, "-m", "pip", "install", 
         "torch", "torchvision", "torchaudio",
         "--index-url", "https://download.pytorch.org/whl/cu121"],
        "Installing PyTorch CUDA 12.1"
    )
    
    if not success:
        print("\n⚠️  CUDA 12.1 failed, trying CUDA 11.8...")
        success = run_command(
            [sys.executable, "-m", "pip", "install",
             "torch", "torchvision", "torchaudio",
             "--index-url", "https://download.pytorch.org/whl/cu118"],
            "Installing PyTorch CUDA 11.8"
        )
    
    results.append(("PyTorch GPU", success))
    
    if not success:
        print("\n❌ PyTorch GPU installation failed")
        print("\nTrying CPU version as fallback...")
        success = run_command(
            [sys.executable, "-m", "pip", "install", "torch", "torchvision", "torchaudio"],
            "Installing PyTorch CPU (fallback)"
        )
        results[-1] = ("PyTorch CPU", success)
    
    # Step 3: Install transformers
    success = run_command(
        [sys.executable, "-m", "pip", "install", "transformers"],
        "Step 3: Installing Transformers"
    )
    results.append(("Transformers", success))
    
    # Step 4: Install sentence-transformers (with --no-deps to avoid conflicts)
    print_header("Step 4: Installing Sentence Transformers")
    
    # First try normal install
    success = run_command(
        [sys.executable, "-m", "pip", "install", "sentence-transformers"],
        "Installing sentence-transformers"
    )
    
    if not success:
        print("\n⚠️  Trying with --no-cache-dir...")
        success = run_command(
            [sys.executable, "-m", "pip", "install", "--no-cache-dir", "sentence-transformers"],
            "Installing sentence-transformers (no cache)"
        )
    
    results.append(("Sentence Transformers", success))
    
    # Step 5: Test PyTorch GPU
    if results[0][1]:  # If PyTorch installed
        print_header("Step 5: Testing GPU Access")
        try:
            import torch
            print(f"PyTorch version: {torch.__version__}")
            print(f"CUDA available: {torch.cuda.is_available()}")
            
            if torch.cuda.is_available():
                print(f"CUDA version: {torch.version.cuda}")
                print(f"GPU count: {torch.cuda.device_count()}")
                print(f"GPU name: {torch.cuda.get_device_name(0)}")
                print(f"GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
                print("\n✅ GPU is ready!")
            else:
                print("\n⚠️  CUDA not available - will use CPU")
                print("   Make sure you have NVIDIA drivers installed")
                print("   Download from: https://www.nvidia.com/download/index.aspx")
        except Exception as e:
            print(f"⚠️  Could not test GPU: {e}")
    
    # Step 6: Download and test model
    if all(r[1] for r in results):
        print_header("Step 6: Downloading bge-m3 Model")
        print("Downloading 2.3GB model...")
        
        try:
            from sentence_transformers import SentenceTransformer
            import torch
            
            # Use GPU if available
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
            print(f"\nUsing device: {device}")
            
            model = SentenceTransformer('BAAI/bge-m3', device=device)
            
            # Test embedding
            test_texts = [
                "Survey Number 311/4B, Village: Thiruvanmiyur",
                "Mortgage document dated 15-03-2020"
            ]
            
            print("\nTesting model...")
            embeddings = model.encode(test_texts, show_progress_bar=False)
            
            print("\n✅ Model working!")
            print(f"   Model: BAAI/bge-m3")
            print(f"   Device: {device.upper()}")
            print(f"   Dimension: {len(embeddings[0])}")
            
            results.append(("bge-m3 Model", True))
            
        except Exception as e:
            print(f"\n❌ Model download failed: {e}")
            results.append(("bge-m3 Model", False))
    else:
        print("\n⚠️  Skipping model download due to previous failures")
        results.append(("bge-m3 Model", False))
    
    # Summary
    print_header("INSTALLATION SUMMARY")
    
    for name, success in results:
        status = "✅ SUCCESS" if success else "❌ FAILED"
        print(f"{name:25s} : {status}")
    
    success_count = sum(r[1] for r in results)
    total_count = len(results)
    
    print(f"\n{success_count}/{total_count} steps completed")
    
    if all(r[1] for r in results):
        print("\n🎉 GPU-enabled embedding installation COMPLETE!")
        print("\nYour system is configured with:")
        try:
            import torch
            if torch.cuda.is_available():
                print(f"  ✅ GPU: {torch.cuda.get_device_name(0)}")
                print(f"  ✅ CUDA: {torch.version.cuda}")
            else:
                print("  ⚠️  CPU mode (no CUDA detected)")
        except:
            pass
        print("  ✅ Model: BAAI/bge-m3")
        print("\nNext: Install other dependencies")
        print("  python install_other_dependencies.py")
    else:
        print("\n⚠️  Some installations failed")
        print("\nManual GPU installation:")
        print("  pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121")
        print("  pip install sentence-transformers")
    
    print("="*70)
    
    return all(r[1] for r in results)

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
