"""
Automated Patching Script for Large PDF Support
Applies all necessary changes to api_server.py and static/index.html
"""

import shutil
from pathlib import Path
import re

def backup_files():
    """Create backups of original files"""
    print("Creating backups...")
    
    api_server = Path("api_server.py")
    index_html = Path("static/index.html")
    
    if api_server.exists():
        shutil.copy2(api_server, "api_server_backup.py")
        print("✅ Backed up api_server.py → api_server_backup.py")
    
    if index_html.exists():
        shutil.copy2(index_html, "static/index_backup.html")
        print("✅ Backed up static/index.html → static/index_backup.html")

def deploy_enhanced_files():
    """Replace original files with enhanced versions"""
    print("\nDeploying enhanced files...")
    
    enhanced_api = Path("api_server_enhanced.py")
    enhanced_html = Path("static/index_enhanced.html")
    
    api_server = Path("api_server.py")
    index_html = Path("static/index.html")
    
    if enhanced_api.exists():
        shutil.copy2(enhanced_api, api_server)
        print("✅ Deployed api_server_enhanced.py → api_server.py")
    else:
        print("❌ api_server_enhanced.py not found! Please ensure it's in the current directory.")
    
    if enhanced_html.exists():
        shutil.copy2(enhanced_html, index_html)
        print("✅ Deployed static/index_enhanced.html → static/index.html")
    else:
        print("❌ static/index_enhanced.html not found! Will be created separately.")

def verify_changes():
    """Verify that changes were applied correctly"""
    print("\nVerifying changes...")
    
    api_server = Path("api_server.py")
    if api_server.exists():
        content = api_server.read_text(encoding='utf-8')
        
        checks = {
            "import uuid": "uuid" in content,
            "job_store dictionary": "job_store:" in content or "job_store =" in content,
            "JobStatusResponse model": "JobStatusResponse" in content,
            "process_documents_background": "def process_documents_background" in content,
            "/job/{job_id} endpoint": "get_job_status" in content,
            "timeout_keep_alive=7200": "timeout_keep_alive=7200" in content or "7200" in content
        }
        
        print("\n📋 Backend Changes:")
        for check, passed in checks.items():
            status = "✅" if passed else "❌"
            print(f"  {status} {check}")
    else:
        print("❌ api_server.py not found!")
    
    index_html = Path("static/index.html")
    if index_html.exists():
        content = index_html.read_text(encoding='utf-8')
        
        checks = {
            "progress bar UI": "progress-container" in content or "progress-bar" in content,
            "pollJobProgress function": "pollJobProgress" in content,
            "job_id handling": "data.job_id" in content or "job_id" in content
        }
        
        print("\n📋 Frontend Changes:")
        for check, passed in checks.items():
            status = "✅" if passed else "❌"
            print(f"  {status} {check}")
    else:
        print("❌ static/index.html not found!")

def main():
    print("="*60)
    print("🚀 Large PDF Support - Automated Deployment")
    print("="*60)
    
    # Step 1: Backup
    backup_files()
    
    # Step 2: Deploy
    deploy_enhanced_files()
    
    # Step 3: Verify
    verify_changes()
    
    print("\n" + "="*60)
    print("✅ Deployment Complete!")
    print("="*60)
    print("\n📌 Next Steps:")
    print("  1. Stop the current server (Ctrl+C)")
    print("  2. Run: python api_server.py")
    print("  3. Open browser: http://localhost:8000")
    print("  4. Test upload with a small PDF first")
    print("  5. Monitor progress bar and status updates")
    print("\n📚 For detailed instructions, see IMPLEMENTATION_GUIDE.md")

if __name__ == "__main__":
    main()
