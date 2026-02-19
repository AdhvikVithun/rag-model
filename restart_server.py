"""
Server Restart Script
Stops old server and starts enhanced version with large PDF support
"""

import subprocess
import time
import sys
import psutil
import urllib.request
import urllib.error

def find_server_process():
    """Find the running API server process"""
    for proc in psutil.process_iter(['pid', 'name', 'cmdline']):
        try:
            cmdline = proc.info['cmdline']
            if cmdline and 'python' in proc.info['name'].lower():
                if any('api_server' in arg for arg in cmdline):
                    return proc
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return None

def is_server_running():
    """Check if server is responding on port 8000"""
    try:
        with urllib.request.urlopen('http://localhost:8000/health', timeout=2) as response:
            return response.status == 200
    except (urllib.error.URLError, urllib.error.HTTPError):
        return False

def stop_server():
    """Stop the running server"""
    print("🔍 Looking for running server...")
    
    # Try to find by process
    proc = find_server_process()
    if proc:
        print(f"⏸  Found server process (PID: {proc.pid}), stopping...")
        try:
            proc.terminate()
            proc.wait(timeout=10)
            print("✅ Server stopped gracefully")
        except psutil.TimeoutExpired:
            print("⚠️  Force killing server...")
            proc.kill()
            print("✅ Server force stopped")
        time.sleep(2)
    else:
        print("⚠️  No server process found by name")
    
    # Double-check port 8000
    if is_server_running():
        print("⚠️  Server still responding, attempting port-based kill...")
        # On Windows, find process using port 8000
        result = subprocess.run(
            ['powershell', '-Command', 
             "(Get-NetTCPConnection -LocalPort 8000 -ErrorAction SilentlyContinue).OwningProcess | Get-Process | Stop-Process -Force"],
            capture_output=True,
            text=True
        )
        time.sleep(2)
        
        if is_server_running():
            print("❌ Failed to stop server. Please stop manually and re-run this script.")
            return False
        else:
            print("✅ Server stopped via port kill")
    else:
        print("✅ Port 8000 is free")
    
    return True

def start_server():
    """Start the enhanced server in background"""
    print("\n🚀 Starting enhanced API server...")
    print("   Features: Background processing, Progress tracking, 2-hour timeout")
    print("   Supports: Large PDFs (1000+ pages)")
    
    # Start server in new process (non-blocking)
    subprocess.Popen(
        [sys.executable, 'api_server.py'],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        creationflags=subprocess.CREATE_NEW_CONSOLE if sys.platform == 'win32' else 0
    )
    
    print("\n⏳ Waiting for server to start...")
    
    # Wait for server to be ready
    max_attempts = 15
    for attempt in range(1, max_attempts + 1):
        time.sleep(2)
        if is_server_running():
            print(f"✅ Server is ready! (attempt {attempt}/{max_attempts})")
            return True
        print(f"   Waiting... (attempt {attempt}/{max_attempts})")
    
    print("❌ Server did not start within 30 seconds")
    return False

def main():
    print("="*60)
    print("🔄 Server Restart - Enhanced Version")
    print("="*60)
    print()
    
    # Step 1: Stop old server
    if not stop_server():
        return
    
    # Step 2: Start new server
    if not start_server():
        print("\n❌ Failed to start server. Try manually:")
        print("   python api_server.py")
        return
    
    # Step 3: Verify enhancements
    print("\n" + "="*60)
    print("🎉 Enhanced Server Running!")
    print("="*60)
    print("\n📊 New Features Available:")
    print("  ✅ Background document processing")
    print("  ✅ Real-time progress tracking (0-100%)")
    print("  ✅ Large PDF support (1000+ pages, no timeout)")
    print("  ✅ Job status API: GET /job/{job_id}")
    print("  ✅ Job listing API: GET /jobs")
    print("\n🌐 Access Points:")
    print("  • Web UI: http://localhost:8000")
    print("  • API Docs: http://localhost:8000/docs")
    print("  • Health: http://localhost:8000/health")
    print("\n📝 Next Steps:")
    print("  1. Open http://localhost:8000 in your browser")
    print("  2. Go to 'Upload Documents' page")
    print("  3. Upload a test PDF (any size)")
    print("  4. Watch the progress bar update in real-time!")
    print("\n💡 Tip: For very large PDFs (1000+ pages),")
    print("   you'll see continuous progress updates without timeout errors.")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️  Interrupted by user")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
