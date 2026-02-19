"""
Download and test BGE-M3 embedding model
"""

from sentence_transformers import SentenceTransformer
import torch

print("="*70)
print(" Downloading BAAI/bge-m3 Embedding Model")
print("="*70)
print(f"Model size: ~2.3GB")
print(f"This may take 5-10 minutes...\n")

# Check GPU
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    device = 'cuda'
else:
    print(f"Device: CPU")
    device = 'cpu'

print(f"\nUsing device: {device.upper()}")
print("\nDownloading model...")
print("-"*70)

# Download model
model = SentenceTransformer('BAAI/bge-m3', device=device)

print("-"*70)
print("\n✅ Model downloaded successfully!")

# Test embedding
print("\nTesting embeddings...")
test_texts = [
    "Survey Number 311/4B, Village: Thiruvanmiyur",
    "சர்வே எண் 311/4B, கிராமம்: திருவான்மியூர்",
    "Mortgage document dated 15-03-2020",
    "Sale deed registration number 2315/2015"
]

embeddings = model.encode(test_texts, show_progress_bar=False)

print(f"\n✅ Embeddings generated successfully!")
print(f"   Model: BAAI/bge-m3")
print(f"   Device: {device.upper()}")
print(f"   Dimension: {len(embeddings[0])}")
print(f"   Max seq length: {model.max_seq_length}")

print("\n" + "="*70)
print(" EMBEDDING MODEL READY!")
print("="*70)
print("\nKey Features:")
print("  • Multilingual: 100+ languages (Tamil + English)")
print("  • Dimension: 1024")
print("  • Context: 8192 tokens")
print("  • License: Apache 2.0 (Open Source)")
print(f"  • Device: {device.upper()}")

print("\n✅ All components installed successfully!")
print("\nNext steps:")
print("  1. Install other dependencies: python install_other_dependencies.py")
print("  2. Test system: python test_system.py")
print("="*70)
