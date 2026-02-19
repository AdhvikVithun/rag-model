"""
Simple upload test - creates a text file and tests the upload
"""
import requests
import tempfile
from pathlib import Path

print("Testing document upload...")

# Test health
print("\n1. Checking server health...")
response = requests.get("http://localhost:8000/health")
print(f"   Status: {response.status_code}")
health = response.json()
print(f"   Chunks: {health['chunks_count']}")
print(f"   LLM: {health['llm_status']}")

# Create a simple test file (text, since we don't have a PDF)
print("\n2. Creating test file...")
test_file = Path("test_document.txt")
test_file.write_text("""
SALE DEED

Survey No: 123/4B
Village: Thiruvanmiyur
Taluk: Chennai
District: Chennai

This is a test document for the Land Due Diligence RAG System.
The property is located in Survey No 123/4B.
Total area: 1200 square feet.
Boundaries:
- North: Road
- South: Plot 124
- East: Plot 123/4A
- West: Plot 123/5

Sold by: Mr. Kumar
Bought by: Mr. Ravi
Date: January 10, 2024
""")
print(f"   Created: {test_file} ({test_file.stat().st_size} bytes)")

# Try to upload (note: server expects PDF, but let's see the error)
print("\n3. Testing upload endpoint...")
print("   Note: Uploading .txt file (server expects .pdf)")
try:
    with open(test_file, 'rb') as f:
        files = {'files': (test_file.name, f, 'text/plain')}
        response = requests.post(
            "http://localhost:8000/ingest",
            files=files,
            timeout=60
        )
        print(f"   Status: {response.status_code}")
        print(f"   Response: {response.text}")
        
        if response.status_code == 200:
            data = response.json()
            print(f"   ✓ Success!")
            print(f"     - Docs processed: {data['total_docs']}")
            print(f"     - Chunks created: {data['total_chunks']}")
except Exception as e:
    print(f"   ✗ Error: {e}")

# Check chunks again
print("\n4. Checking if chunks increased...")
response = requests.get("http://localhost:8000/health")
health = response.json()
print(f"   Chunks now: {health['chunks_count']}")

print("\n" + "="*60)
print("INSTRUCTIONS FOR TESTING IN BROWSER:")
print("="*60)
print("\n1. Open http://localhost:8000 in your browser")
print("2. Click 'Upload Documents' in the sidebar")
print("3. Select a PDF file")
print("4. Press F12 to open DevTools")
print("5. Go to Console tab")
print("6. Click 'Upload Selected Files' button")
print("7. Watch for:")
print("   - Any red error messages in Console")
print("   - Network tab → /ingest request")
print("   - Response preview in Network tab")
print("\n8. Common issues:")
print("   - 'Upload complete' message but no chunks → Check file type (must be .pdf)")
print("   - Long wait → Large PDF with OCR (3-5 seconds per page)")  
print("   - Button stays disabled → No files selected or wrong type")
print("   - Network error → Server might have crashed, check PowerShell window")
