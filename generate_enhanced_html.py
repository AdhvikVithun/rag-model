"""
HTML Enhancement Generator
Generates index_enhanced.html with progress tracking for large PDFs
"""

from pathlib import Path

def generate_enhanced_html():
    """Generate enhanced HTML with progress tracking"""
    
    # Read original HTML
    original_html_path = Path("static/index.html")
    
    if not original_html_path.exists():
        print("❌ static/index.html not found!")
        return
    
    content = original_html_path.read_text(encoding='utf-8')
    
    # === CSS MODIFICATIONS ===
    
    # Add progress bar CSS (insert before closing </style> tag)
    progress_css = """
        /* Progress Bar for Upload */
        .progress-container {
            width: 100%;
            background: var(--gray-200);
            border-radius: 12px;
            height: 36px;
            overflow: hidden;
            margin: 20px 0;
            box-shadow: inset 0 2px 4px rgba(0,0,0,0.1);
        }
        
        .progress-bar {
            height: 100%;
            background: linear-gradient(90deg, var(--primary), var(--secondary));
            width: 0%;
            transition: width 0.5s ease;
            display: flex;
            align-items: center;
            justify-content: center;
            color: white;
            font-weight: 600;
            font-size: 0.95em;
            box-shadow: 0 2px 8px rgba(37, 99, 235, 0.3);
        }
        
        .progress-message {
            text-align: center;
            color: var(--gray-700);
            font-size: 0.9em;
            margin-top: 12px;
            font-weight: 500;
        }
        
        #upload-progress {
            margin-top: 24px;
        }
    """
    
    # Insert CSS before closing </style>
    content = content.replace('</style>', progress_css + '\n    </style>')
    
    # === HTML MODIFICATIONS ===
    
    # Replace the upload loading div with enhanced progress UI
    old_loading = '''                        <div class="alert alert-error" id="upload-error"></div>
                        <div class="loading" id="upload-loading">
                            <div class="spinner"></div>
                            <p>Processing documents... This may take a few moments</p>
                        </div>
                        <div class="alert alert-success" id="upload-success"></div>'''
    
    new_loading = '''                        <div class="alert alert-error" id="upload-error"></div>
                        <div class="loading" id="upload-loading">
                            <div class="spinner"></div>
                            <p>Uploading files to server...</p>
                        </div>
                        <div class="loading" id="upload-progress">
                            <div class="progress-container">
                                <div class="progress-bar" id="progress-bar">0%</div>
                            </div>
                            <p class="progress-message" id="progress-message">Initializing processing...</p>
                        </div>
                        <div class="alert alert-success" id="upload-success"></div>'''
    
    content = content.replace(old_loading, new_loading)
    
    # === JAVASCRIPT MODIFICATIONS ===
    
    # Add pollJobProgress function (insert before uploadDocuments function)
    poll_function = """
        // Progress Polling for Background Jobs
        async function pollJobProgress(jobId) {
            const progressBar = document.getElementById('progress-bar');
            const progressMessage = document.getElementById('progress-message');
            
            const intervalId = setInterval(async () => {
                try {
                    const response = await fetch(`${API_BASE}/job/${jobId}`);
                    
                    if (!response.ok) {
                        throw new Error('Failed to fetch job status');
                    }
                    
                    const job = await response.json();
                    
                    // Update progress bar
                    const percentage = Math.round(job.progress);
                    progressBar.style.width = percentage + '%';
                    progressBar.textContent = percentage + '%';
                    progressMessage.textContent = job.message || 'Processing...';
                    
                    console.log(`Job ${jobId}: ${job.status} - ${percentage}% - ${job.message}`);
                    
                    // Check if completed or failed
                    if (job.status === 'completed') {
                        clearInterval(intervalId);
                        hideLoading('upload-progress');
                        
                        const result = job.result || {};
                        const message = `✅ Success! Processed ${result.total_files || 0} file(s), indexed ${result.chunks_indexed || 0} chunks`;
                        showAlert('upload-success', message);
                        
                        clearFiles();
                        document.getElementById('step-1').classList.add('completed');
                        document.getElementById('step-2').classList.add('active');
                        
                        // Refresh dashboard stats
                        refreshDashboard();
                        
                    } else if (job.status === 'failed') {
                        clearInterval(intervalId);
                        hideLoading('upload-progress');
                        showAlert('upload-error', `❌ Processing failed: ${job.error || 'Unknown error'}`);
                    }
                    
                } catch (error) {
                    console.error('Error polling job status:', error);
                    clearInterval(intervalId);
                    hideLoading('upload-progress');
                    showAlert('upload-error', `❌ Failed to check processing status: ${error.message}`);
                }
            }, 3000); // Poll every 3 seconds
        }

"""
    
    # Insert pollJobProgress before uploadDocuments
    content = content.replace(
        '        async function uploadDocuments() {',
        poll_function + '        async function uploadDocuments() {'
    )
    
    # Replace uploadDocuments function body
    old_upload_function = '''        async function uploadDocuments() {
            if (selectedFiles.length === 0) return;

            showLoading('upload-loading');
            hideAlert('upload-error');
            hideAlert('upload-success');

            const formData = new FormData();
            selectedFiles.forEach(file => formData.append('files', file));

            try {
                const response = await fetch(`${API_BASE}/ingest`, {
                    method: 'POST',
                    body: formData
                });

                const data = await response.json();

                if (!response.ok) {
                    throw new Error(data.detail || 'Upload failed');
                }

                showAlert('upload-success', `✅ Success! Processed ${data.successful} documents (${data.total_chunks} chunks, ${data.total_pages} pages)`);
                clearFiles();
                document.getElementById('step-1').classList.add('completed');
                document.getElementById('step-2').classList.add('active');
            } catch (error) {
                showAlert('upload-error', error.message);
            } finally {
                hideLoading('upload-loading');
            }
        }'''
    
    new_upload_function = '''        async function uploadDocuments() {
            if (selectedFiles.length === 0) return;

            showLoading('upload-loading');
            hideLoading('upload-progress');
            hideAlert('upload-error');
            hideAlert('upload-success');

            const formData = new FormData();
            selectedFiles.forEach(file => formData.append('files', file));

            try {
                const response = await fetch(`${API_BASE}/ingest`, {
                    method: 'POST',
                    body: formData
                });

                const data = await response.json();

                if (!response.ok) {
                    throw new Error(data.detail || 'Upload failed');
                }

                // Hide upload spinner, show progress tracking
                hideLoading('upload-loading');
                showLoading('upload-progress');
                
                // Initialize progress bar
                const progressBar = document.getElementById('progress-bar');
                const progressMessage = document.getElementById('progress-message');
                progressBar.style.width = '0%';
                progressBar.textContent = '0%';
                progressMessage.textContent = `Queued ${selectedFiles.length} file(s) for processing...`;
                
                console.log(`Upload successful! Job ID: ${data.job_id}`);
                
                // Start polling for progress
                pollJobProgress(data.job_id);
                
            } catch (error) {
                hideLoading('upload-loading');
                hideLoading('upload-progress');
                showAlert('upload-error', `❌ Upload failed: ${error.message}`);
                console.error('Upload error:', error);
            }
        }'''
    
    # Replace the function
    content = content.replace(old_upload_function, new_upload_function)
    
    # === SAVE ENHANCED HTML ===
    
    output_path = Path("static/index_enhanced.html")
    output_path.write_text(content, encoding='utf-8')
    
    print(f"✅ Created {output_path}")
    print(f"📊 File size: {len(content):,} bytes ({len(content) / 1024:.1f} KB)")
    
    # Verify changes
    verify_enhancements(content)

def verify_enhancements(content):
    """Verify that all enhancements were applied"""
    print("\n🔍 Verifying enhancements...")
    
    checks = {
        "Progress bar CSS": ".progress-container" in content and ".progress-bar" in content,
        "Progress message CSS": ".progress-message" in content,
        "Progress HTML elements": 'id="progress-bar"' in content and 'id="progress-message"' in content,
        "pollJobProgress function": "async function pollJobProgress" in content,
        "Job ID handling": "data.job_id" in content,
        "Progress bar updates": "progressBar.style.width" in content,
        "Interval polling": "setInterval" in content and "3000" in content,
        "Status checks": '"completed"' in content and '"failed"' in content
    }
    
    all_passed = True
    for check, passed in checks.items():
        status = "✅" if passed else "❌"
        print(f"  {status} {check}")
        if not passed:
            all_passed = False
    
    if all_passed:
        print("\n🎉 All enhancements verified!")
    else:
        print("\n⚠️  Some enhancements may be missing. Manual review recommended.")

if __name__ == "__main__":
    print("="*60)
    print("🚀 Generating Enhanced HTML with Progress Tracking")
    print("="*60)
    print()
    
    generate_enhanced_html()
    
    print("\n" + "="*60)
    print("✅ Generation Complete!")
    print("="*60)
    print("\n📌 Next step: Run deploy_enhancements.py to apply all changes")
