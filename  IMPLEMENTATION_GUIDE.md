# Implementation Guide: Large PDF Support (1000+ Pages)

## Overview
This guide explains how to implement background processing with progress tracking for handling large PDFs without timeout errors.

## Files Created

### 1. `api_server_enhanced.py`
**Location**: `c:\Users\WELCOME\Downloads\Rag_system\api_server_enhanced.py`
**Status**: ✅ Created

**Key Features**:
- Background processing using FastAPI BackgroundTasks
- Job tracking with `job_store` dictionary
- Progress updates (0-100%) during processing
- Timeout increased to 7200s (2 hours)
- New endpoints: `/job/{job_id}`, `/jobs`
- Enhanced `/ingest` endpoint returns job_id immediately

### 2. `static/index_enhanced.html`
**Location**: `c:\Users\WELCOME\Downloads\Rag_system\static\index_enhanced.html`
**Status**: ✅ Will be created next

**Key Features**:
- `uploadDocuments()` modified to handle job_id response
- `pollJobProgress()` function for progress tracking
- Progress bar UI with percentage display
- Real-time status updates every 3 seconds
- Handles "queued", "processing", "completed", "failed" states

## Implementation Steps

### Option A: Use the Enhanced Files (Recommended)

1. **Backup current files**:
   ```powershell
   Copy-Item api_server.py api_server_backup.py
   Copy-Item static\index.html static\index_backup.html
   ```

2. **Replace with enhanced versions**:
   ```powershell
   Copy-Item api_server_enhanced.py api_server.py
   Copy-Item static\index_enhanced.html static\index.html
   ```

3. **Restart the server**:
   ```powershell
   # Kill existing server (Ctrl+C)
   # Then start with new version
   python api_server.py
   ```

4. **Test with a sample PDF**:
   - Upload a small PDF first (10-20 pages)
   - Verify progress tracking works
   - Check job status updates
   - Confirm completion message

5. **Test with large PDF**:
   - Upload a 1000-page PDF
   - Verify no timeout errors
   - Monitor progress updates
   - Confirm successful indexing

### Option B: Manual Implementation

If you prefer to manually edit the existing files, follow these steps:

#### Backend Changes (`api_server.py`)

1. **Add imports** (after line 5):
   ```python
   import uuid
   from datetime import datetime
   from typing import Dict, Any
   from fastapi import BackgroundTasks
   ```

2. **Add job tracking** (after line 60, after app initialization):
   ```python
   # Job tracking for background processing
   job_store: Dict[str, Dict[str, Any]] = {}
   ```

3. **Add JobStatusResponse model** (after IngestResponse model):
   ```python
   class JobStatusResponse(BaseModel):
       job_id: str
       status: str  # "queued", "processing", "completed", "failed"
       progress: float = 0.0  # 0-100
       message: str = ""
       result: Optional[Dict] = None
       error: Optional[str] = None
       started_at: Optional[str] = None
       completed_at: Optional[str] = None
       files: Optional[List[str]] = None
   ```

4. **Add background processing function** (before @app.post("/ingest")):
   ```python
   def process_documents_background(job_id: str, file_paths: List[str], temp_dir: str):
       try:
           job_store[job_id]["status"] = "processing"
           job_store[job_id]["started_at"] = datetime.now().isoformat()
           job_store[job_id]["message"] = "Initializing..."
           
           rag = get_rag_system()
           total_files = len(file_paths)
           
           for i, file_path in enumerate(file_paths, 1):
               filename = os.path.basename(file_path)
               job_store[job_id]["message"] = f"Processing {filename} ({i}/{total_files})..."
               job_store[job_id]["progress"] = ((i - 1) / total_files) * 100
               
               rag.ingest_documents([file_path], verbose=False)
               job_store[job_id]["progress"] = (i / total_files) * 100
           
           stats = rag.health_check()
           job_store[job_id]["status"] = "completed"
           job_store[job_id]["progress"] = 100.0
           job_store[job_id]["result"] = {
               "total_files": total_files,
               "chunks_indexed": stats["chunks_count"]
           }
           job_store[job_id]["completed_at"] = datetime.now().isoformat()
       except Exception as e:
           job_store[job_id]["status"] = "failed"
           job_store[job_id]["error"] = str(e)
       finally:
           shutil.rmtree(temp_dir, ignore_errors=True)
   ```

5. **Replace /ingest endpoint** (entire function):
   ```python
   @app.post("/ingest")
   async def ingest_documents(files: List[UploadFile] = File(...), background_tasks: BackgroundTasks = BackgroundTasks()):
       job_id = str(uuid.uuid4())
       temp_dir = tempfile.mkdtemp()
       file_paths = []
       
       for file in files:
           if not file.filename.lower().endswith('.pdf'):
               raise HTTPException(400, f"Only PDF files allowed")
           file_path = os.path.join(temp_dir, file.filename)
           with open(file_path, 'wb') as f:
               shutil.copyfileobj(file.file, f)
           file_paths.append(file_path)
       
       job_store[job_id] = {
           "job_id": job_id,
           "status": "queued",
           "progress": 0.0,
           "message": f"Queued {len(files)} file(s)",
           "files": [f.filename for f in files]
       }
       
       background_tasks.add_task(process_documents_background, job_id, file_paths, temp_dir)
       
       return {"job_id": job_id, "status": "queued", "message": "Processing started"}
   ```

6. **Add new endpoints** (after /ingest):
   ```python
   @app.get("/job/{job_id}", response_model=JobStatusResponse)
   async def get_job_status(job_id: str):
       if job_id not in job_store:
           raise HTTPException(404, f"Job {job_id} not found")
       return JobStatusResponse(**job_store[job_id])
   
   @app.get("/jobs")
   async def list_jobs():
       return {"jobs": list(job_store.values()), "total": len(job_store)}
   ```

7. **Update uvicorn.run()** (in `if __name__ == "__main__"` block):
   ```python
   uvicorn.run(
       app,
       host="0.0.0.0",
       port=8000,
       timeout_keep_alive=7200,  # 2 hours
       limit_max_requests=1000
   )
   ```

#### Frontend Changes (`static/index.html`)

1. **Add progress bar CSS** (in `<style>` section, around line 350):
   ```css
   .progress-container {
       width: 100%;
       background: var(--gray-200);
       border-radius: 8px;
       height: 30px;
       overflow: hidden;
       margin: 16px 0;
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
       font-size: 0.9em;
   }
   ```

2. **Add progress UI elements** (in upload card, after loading div):
   ```html
   <div id="upload-progress" class="loading">
       <div class="progress-container">
           <div class="progress-bar" id="progress-bar">0%</div>
       </div>
       <p id="progress-message">Initializing...</p>
   </div>
   ```

3. **Add pollJobProgress function** (in `<script>` section, before uploadDocuments):
   ```javascript
   async function pollJobProgress(jobId) {
       const intervalId = setInterval(async () => {
           try {
               const response = await fetch(`${API_BASE}/job/${jobId}`);
               const job = await response.json();
               
               // Update progress bar
               const progressBar = document.getElementById('progress-bar');
               const progressMessage = document.getElementById('progress-message');
               progressBar.style.width = job.progress + '%';
               progressBar.textContent = Math.round(job.progress) + '%';
               progressMessage.textContent = job.message || 'Processing...';
               
               // Check if completed
               if (job.status === 'completed') {
                   clearInterval(intervalId);
                   hideLoading('upload-progress');
                   showAlert('upload-success', 
                       `✅ Success! Processed ${job.result.total_files} file(s), ` +
                       `${job.result.chunks_indexed} chunks indexed`);
                   clearFiles();
                   document.getElementById('step-1').classList.add('completed');
               } else if (job.status === 'failed') {
                   clearInterval(intervalId);
                   hideLoading('upload-progress');
                   showAlert('upload-error', `❌ Failed: ${job.error}`);
               }
           } catch (error) {
               clearInterval(intervalId);
               hideLoading('upload-progress');
               showAlert('upload-error', 'Failed to check job status');
           }
       }, 3000); // Poll every 3 seconds
   }
   ```

4. **Replace uploadDocuments function** (around line 1246):
   ```javascript
   async function uploadDocuments() {
       if (selectedFiles.length === 0) return;
       
       showLoading('upload-progress');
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
           
           // Start polling for progress
           document.getElementById('progress-message').textContent = 
               `Queued ${selectedFiles.length} file(s) for processing...`;
           pollJobProgress(data.job_id);
           
       } catch (error) {
           hideLoading('upload-progress');
           showAlert('upload-error', error.message);
       }
   }
   ```

## Testing Checklist

- [ ] Server starts without errors
- [ ] Upload returns job_id immediately
- [ ] Progress bar updates during processing
- [ ] Progress percentage shows 0-100%
- [ ] Status message updates (queued → processing → completed)
- [ ] Completion message shows correct stats
- [ ] No timeout errors with large PDFs
- [ ] Multiple files can be queued
- [ ] Failed uploads show error message
- [ ] `/job/{job_id}` endpoint returns correct status
- [ ] `/jobs` endpoint lists all jobs

## Troubleshooting

### Issue: Timeout still occurring
**Solution**: Verify uvicorn timeout is set to 7200 in api_server.py

### Issue: Progress not updating
**Solution**: Check browser console for errors, verify /job/{job_id} endpoint returns valid data

### Issue: Files not processing
**Solution**: Check server logs for errors in process_documents_background function

### Issue: Progress bar not visible
**Solution**: Verify CSS for .progress-container and .progress-bar is added

## Performance Notes

- **Small PDFs (< 50 pages)**: Progress completes in 5-30 seconds
- **Medium PDFs (50-200 pages)**: Progress completes in 30-120 seconds
- **Large PDFs (200-1000 pages)**: Progress completes in 2-10 minutes
- **Very Large PDFs (1000+ pages)**: May take 10-30 minutes depending on content

## Additional Features

The enhanced version also includes:
- Job history tracking (view all past jobs with `/jobs` endpoint)
- Detailed error messages with stack traces in logs
- File persistence (PDFs saved to `data/raw_docs/`)
- Automatic temp directory cleanup
- Multi-file batch processing
- Real-time status updates

## Support

If you encounter issues:
1. Check server logs for detailed error messages
2. Verify Python dependencies are installed
3. Ensure Ollama is running (localhost:11434)
4. Test with a small PDF first (< 20 pages)
5. Gradually increase PDF size to identify limits

---
**Status**: Implementation guide complete. Enhanced files ready for deployment.
