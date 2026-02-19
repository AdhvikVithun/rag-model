"""
Install Open Source Embedding Model
Downloads and sets up BAAI/bge-m3 (multilingual, open source)
"""

import sys
import subprocess
import os
from pathlib import Path

def print_header(title):
    print("\n" + "="*70)
    print(f" {title}")
    print("="*70)

def check_package(package_name):
    """Check if a package is installed"""
    try:
        __import__(package_name)
        return True
    except ImportError:
        return False

def install_package(package):
    """Install a single package"""
    print(f"\nInstalling {package}...")
    result = subprocess.run(
        [sys.executable, "-m", "pip", "install", package],
        capture_output=True,
        text=True
    )
    return result.returncode == 0

def main():
    print("""
╔════════════════════════════════════════════════════════════════╗
║     Open Source Embedding Model Installation                  ║
║     Model: BAAI/bge-m3 (Multilingual, Apache 2.0 License)    ║
╚════════════════════════════════════════════════════════════════╝

Model Details:
  • Name: BAAI/bge-m3
  • License: Apache 2.0 (Open Source)
  • Languages: 100+ including English and Tamil
  • Size: ~2.3GB
  • Dimension: 1024
  • Use Case: Best for multilingual retrieval
""")
    
    # Check prerequisites
    print_header("Checking Prerequisites")
    
    prerequisites = {
        'torch': 'PyTorch',
        'transformers': 'Hugging Face Transformers',
        'sentence_transformers': 'Sentence Transformers'
    }
    
    missing = []
    for package, name in prerequisites.items():
        if check_package(package):
            print(f"✅ {name} installed")
        else:
            print(f"❌ {name} not found")
            missing.append(package)
    
    # Install missing prerequisites
    if missing:
        print_header("Installing Missing Prerequisites")
        
        for package in missing:
            if package == 'torch':
                print("\nInstalling PyTorch (CPU version)...")
                print("This may take several minutes...\n")
                
                result = subprocess.run(
                    [sys.executable, "-m", "pip", "install", 
                     "torch", "torchvision", "torchaudio",
                     "--index-url", "https://download.pytorch.org/whl/cpu"],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True
                )
                
                if result.returncode == 0:
                    print("✅ PyTorch installed")
                else:
                    print("❌ PyTorch installation failed")
                    print(result.stdout)
                    return False
            
            elif package == 'transformers':
                if install_package('transformers'):
                    print("✅ Transformers installed")
                else:
                    print("❌ Transformers installation failed")
                    return False
            
            elif package == 'sentence_transformers':
                if install_package('sentence-transformers'):
                    print("✅ Sentence Transformers installed")
                else:
                    print("❌ Sentence Transformers installation failed")
                    return False
    
    # Download embedding model
    print_header("Downloading BAAI/bge-m3 Model")
    print("""
This will download the model files (~2.3GB) to:
  ~/.cache/huggingface/hub/ (Linux/Mac)
  C:\\Users\\<username>\\.cache\\huggingface\\hub\\ (Windows)

The model will be cached and reused across projects.
Download may take 5-15 minutes depending on internet speed...
""")
    
    try:
        from sentence_transformers import SentenceTransformer
        
        print("Starting download...")
        print("-" * 70)
        
        # Download model with progress
        model = SentenceTransformer('BAAI/bge-m3', device='cpu')
        
        print("-" * 70)
        print("\n✅ Model downloaded successfully!")
        
        # Test the model
        print_header("Testing Model")
        
        test_texts = [
            "Survey Number 311/4B, Village: Thiruvanmiyur",
            "சர்வே எண் 311/4B, கிராமம்: திருவான்மியூர்",
            "Mortgage document dated 15-03-2020"
        ]
        
        print("Generating embeddings for test texts...\n")
        for text in test_texts:
            embedding = model.encode(text, show_progress_bar=False)
            print(f"✅ '{text[:50]}...'")
            print(f"   Embedding dimension: {len(embedding)}")
        
        # Model info
        print_header("Model Information")
        print(f"Model name: BAAI/bge-m3")
        print(f"Embedding dimension: {model.get_sentence_embedding_dimension()}")
        print(f"Max sequence length: {model.max_seq_length}")
        print(f"Device: {model.device}")
        print(f"License: Apache 2.0 (Open Source)")
        
        # Save model info
        cache_dir = Path.home() / ".cache" / "huggingface" / "hub"
        print(f"\nModel cached at: {cache_dir}")
        
        print_header("Installation Complete!")
        print("""
✅ BAAI/bge-m3 is ready to use!

Key Features:
  • Multilingual: Supports 100+ languages
  • Hybrid: Dense + sparse retrieval
  • Context: 8192 tokens
  • License: Apache 2.0 (fully open source)

Usage in code:
  from sentence_transformers import SentenceTransformer
  model = SentenceTransformer('BAAI/bge-m3')
  embeddings = model.encode(["your text here"])

Next steps:
  1. Install other dependencies: python install_other_dependencies.py
  2. Test system: python test_system.py
  3. Start using: python app.py ingest your_pdfs/*.pdf
""")
        
        return True
        
    except Exception as e:
        print(f"\n❌ Model download failed: {e}")
        print("\nTroubleshooting:")
        print("  1. Check internet connection")
        print("  2. Check Hugging Face access: https://huggingface.co/BAAI/bge-m3")
        print("  3. Try manual download:")
        print("     from sentence_transformers import SentenceTransformer")
        print("     model = SentenceTransformer('BAAI/bge-m3')")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
