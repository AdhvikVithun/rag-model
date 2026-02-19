"""
Quick Test Script for Land Due Diligence RAG
"""

import sys
from pathlib import Path

# Add to path
sys.path.insert(0, str(Path(__file__).parent))

from app import LandDueDiligenceRAG

def test_system():
    """Test basic system functionality"""
    print("Initializing RAG system...")
    rag = LandDueDiligenceRAG()
    
    print("✓ System initialized")
    
    # Test LLM connection
    print("\nTesting LLM connection...")
    health = rag.llm_client.health_check()
    print(f"Status: {health.get('status')}")
    print(f"Model: {health.get('model')}")
    print(f"Connected: {health.get('connected')}")
    
    if health.get('latency_ms'):
        print(f"Latency: {health['latency_ms']}ms")
    
    if health.get('status') == 'healthy':
        print("\n✅ System is ready!")
        print("\nNext steps:")
        print("  1. Ingest documents: python app.py ingest path/to/*.pdf")
        print("  2. Ask questions: python app.py ask 'Your question'")
        print("  3. Start API: python api_server.py")
    else:
        print("\n⚠️ System has issues:")
        print(f"   {health.get('error', 'Unknown error')}")

if __name__ == "__main__":
    test_system()
