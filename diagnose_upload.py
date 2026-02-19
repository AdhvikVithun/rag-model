"""
Document Upload Diagnostics
Tests the upload endpoint with detailed error reporting
"""
import requests
import sys
from pathlib import Path
import tempfile

API_BASE = "http://localhost:8000"

print("=" * 60)
print("DOCUMENT UPLOAD DIAGNOSTICS")
print("=" * 60)

# Test 1: Check server health
print("\n[TEST 1] Checking server health...")
try:
    response = requests.get(f"{API_BASE}/health", timeout=5)
    if response.status_code == 200:
        data = response.json()
        print(f"✓ Server is healthy")
        print(f"  - Index loaded: {data.get('index_loaded')}")
        print(f"  - Chunks: {data.get('chunks_count')}")
        print(f"  - LLM: {data.get('llm_status')}")
    else:
        print(f"✗ Server returned status: {response.status_code}")
        sys.exit(1)
except Exception as e:
    print(f"✗ Server not responding: {e}")
    sys.exit(1)

# Test 2: Create a test PDF
print("\n[TEST 2] Creating test PDF...")
try:
    from reportlab.pdfgen import canvas
    from reportlab.lib.pagesizes import letter
    
    test_file = Path(tempfile.gettempdir()) / "test_document.pdf"
    c = canvas.Canvas(str(test_file), pagesize=letter)
    c.drawString(100, 750, "Test Land Document")
    c.drawString(100, 730, "Survey No: 123/4B")
    c.drawString(100, 710, "Village: Thiruvanmiyur")
    c.drawString(100, 690, "This is a test document for the RAG system.")
    c.save()
    print(f"✓ Created test PDF: {test_file}")
    
except ImportError:
    print("⚠ reportlab not installed, using manual test")
    print("  Please provide a PDF file path:")
    test_file = input("  Path: ").strip()
    test_file = Path(test_file)
    if not test_file.exists():
        print(f"✗ File not found: {test_file}")
        sys.exit(1)

# Test 3: Upload the PDF
print("\n[TEST 3] Uploading PDF to /ingest endpoint...")
try:
    with open(test_file, 'rb') as f:
        files = {'files': (test_file.name, f, 'application/pdf')}
        print(f"  - File: {test_file.name}")
        print(f"  - Size: {test_file.stat().st_size} bytes")
        print(f"  - Sending request...")
        
        response = requests.post(
            f"{API_BASE}/ingest",
            files=files,
            timeout=120  # 2 minute timeout
        )
        
        print(f"  - Status code: {response.status_code}")
        print(f"  - Response headers: {dict(response.headers)}")
        
        if response.status_code == 200:
            data = response.json()
            print(f"\n✓ Upload successful!")
            print(f"  - Total docs: {data.get('total_docs')}")
            print(f"  - Successful: {data.get('successful')}")
            print(f"  - Failed: {data.get('failed')}")
            print(f"  - Total pages: {data.get('total_pages')}")
            print(f"  - Total chunks: {data.get('total_chunks')}")
        else:
            print(f"\n✗ Upload failed!")
            print(f"  - Status: {response.status_code}")
            print(f"  - Response: {response.text}")
            
except requests.exceptions.Timeout:
    print("\n✗ Request timed out!")
    print("  The server is taking too long to process the document.")
    print("  This could be due to:")
    print("    - Large PDF file")
    print("    - OCR processing of scanned documents")
    print("    - Server overloaded")
    
except requests.exceptions.ConnectionError as e:
    print(f"\n✗ Connection error: {e}")
    print("  Make sure the API server is running at http://localhost:8000")
    
except Exception as e:
    print(f"\n✗ Unexpected error: {e}")
    import traceback
    traceback.print_exc()

# Test 4: Check if chunks increased
print("\n[TEST 4] Checking if chunks were added...")
try:
    response = requests.get(f"{API_BASE}/health", timeout=5)
    if response.status_code == 200:
        data = response.json()
        print(f"✓ Current chunk count: {data.get('chunks_count')}")
except Exception as e:
    print(f"✗ Failed to check: {e}")

print("\n" + "=" * 60)
print("DIAGNOSIS COMPLETE")
print("=" * 60)

# Common issues and solutions
print("\n📋 COMMON ISSUES & SOLUTIONS:")
print("\n1. Upload button disabled:")
print("   - Make sure you selected PDF files")
print("   - Check browser console (F12) for errors")

print("\n2. Upload hangs/timeout:")
print("   - Large PDFs take longer (OCR can be 3s per page)")
print("   - Check the PowerShell window running api_server.py for errors")

print("\n3. Silent failure:")
print("   - Open browser DevTools (F12) → Network tab")
print("   - Try upload and check the /ingest request")
print("   - Look for error messages in Response tab")

print("\n4. Files not accepted:")
print("   - Only .pdf files are allowed")
print("   - File size reasonable (< 50MB recommended)")

print("\n5. CORS errors in browser:")
print("   - API server should have CORS enabled (it does)")
print("   - Make sure accessing from http://localhost:8000")

print("\n💡 DEBUGGING STEPS:")
print("  1. Open http://localhost:8000 in browser")
print("  2. Press F12 to open DevTools")
print("  3. Go to Console tab")
print("  4. Try uploading a PDF")
print("  5. Check for any red error messages")
print("  6. Go to Network tab → Find /ingest request")
print("  7. Check request/response details")
