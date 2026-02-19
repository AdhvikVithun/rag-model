"""
Test GPU compatibility with RTX 5090
"""
import torch

print("=" * 60)
print("GPU COMPATIBILITY TEST")
print("=" * 60)

print(f"\nPyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")

if torch.cuda.is_available():
    print(f"CUDA version: {torch.version.cuda}")
    print(f"GPU count: {torch.cuda.device_count()}")
    
    for i in range(torch.cuda.device_count()):
        print(f"\nGPU {i}:")
        print(f"  Name: {torch.cuda.get_device_name(i)}")
        print(f"  Capability: {torch.cuda.get_device_capability(i)}")
        print(f"  Memory: {torch.cuda.get_device_properties(i).total_memory / 1e9:.1f} GB")
    
    # Test actual tensor operations
    print("\n" + "=" * 60)
    print("TESTING TENSOR OPERATIONS")
    print("=" * 60)
    
    try:
        print("\nCreating tensor on GPU...")
        x = torch.randn(1000, 1000).cuda()
        print(f"✓ Tensor created: {x.shape} on {x.device}")
        
        print("\nTesting matrix multiplication...")
        y = torch.mm(x, x)
        print(f"✓ Matrix multiply successful: {y.shape}")
        
        print("\nTesting embedding operation (simulating sentence-transformers)...")
        # Simulate what sentence-transformers does
        embedding_model = torch.nn.Embedding(30522, 1024).cuda()
        input_ids = torch.randint(0, 30522, (8, 128)).cuda()  # batch size 8, seq len 128
        embeddings = embedding_model(input_ids)
        print(f"✓ Embedding successful: {embeddings.shape}")
        
        print("\n" + "=" * 60)
        print("✓ ALL TESTS PASSED - RTX 5090 IS WORKING!")
        print("=" * 60)
        
    except Exception as e:
        print(f"\n✗ GPU TEST FAILED: {e}")
        print("\nThis means the GPU is detected but cannot execute operations.")
        print("Falling back to CPU mode is recommended.")
        
else:
    print("\n✗ CUDA not available")
    print("Running on CPU only.")
