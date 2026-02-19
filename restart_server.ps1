# Simple Server Restart Script
# Stops the old server and starts the enhanced version

Write-Host "=" -NoNewline -ForegroundColor Cyan
Write-Host ("="*59) -ForegroundColor Cyan
Write-Host "🔄 Server Restart - Enhanced Version" -ForegroundColor Yellow
Write-Host "=" -NoNewline -ForegroundColor Cyan
Write-Host ("="*59) -ForegroundColor Cyan
Write-Host ""

# Step 1: Stop old server
Write-Host "🔍 Looking for running server on port 8000..." -ForegroundColor Cyan

# Get process using port 8000
$serverProcess = Get-NetTCPConnection -LocalPort 8000 -ErrorAction SilentlyContinue | Select-Object -First 1

if ($serverProcess) {
    $pid = $serverProcess.OwningProcess
    Write-Host "⏸  Found server (PID: $pid), stopping..." -ForegroundColor Yellow
    
    Stop-Process -Id $pid -Force -ErrorAction SilentlyContinue
    Start-Sleep -Seconds 3
    
    # Verify stopped
    $stillRunning = Get-NetTCPConnection -LocalPort 8000 -ErrorAction SilentlyContinue
    if (-not $stillRunning) {
        Write-Host "✅ Server stopped successfully" -ForegroundColor Green
    } else {
        Write-Host "⚠️  Server may still be running" -ForegroundColor Red
    }
} else {
    Write-Host "ℹ️  No server running on port 8000" -ForegroundColor Gray
}

Write-Host ""

# Step 2: Start enhanced server
Write-Host "🚀 Starting enhanced API server..." -ForegroundColor Cyan
Write-Host "   Features: Background processing, Progress tracking, 2-hour timeout" -ForegroundColor Gray
Write-Host "   Supports: Large PDFs (1000+ pages)" -ForegroundColor Gray
Write-Host ""

# Start server in new window
$startInfo = New-Object System.Diagnostics.ProcessStartInfo
$startInfo.FileName = "python"
$startInfo.Arguments = "api_server.py"
$startInfo.UseShellExecute = $true
$startInfo.CreateNoWindow = $false
$startInfo.WorkingDirectory = (Get-Location).Path

$process = [System.Diagnostics.Process]::Start($startInfo)

Write-Host "⏳ Waiting for server to start (will check health endpoint)..." -ForegroundColor Cyan

# Wait and check if server is responding
$maxAttempts = 15
$serverReady = $false

for ($i = 1; $i -le $maxAttempts; $i++) {
    Start-Sleep -Seconds 2
    
    try {
        $response = Invoke-RestMethod -Uri "http://localhost:8000/health" -Method Get -TimeoutSec 2 -ErrorAction Stop
        if ($response.status -eq "healthy") {
            Write-Host "✅ Server is ready! (attempt $i/$maxAttempts)" -ForegroundColor Green
            $serverReady = $true
            break
        }
    } catch {
        Write-Host "   Waiting... (attempt $i/$maxAttempts)" -ForegroundColor Gray
    }
}

Write-Host ""

if ($serverReady) {
    Write-Host "=" -NoNewline -ForegroundColor Green
    Write-Host ("="*59) -ForegroundColor Green
    Write-Host "🎉 Enhanced Server Running!" -ForegroundColor Yellow
    Write-Host "=" -NoNewline -ForegroundColor Green
    Write-Host ("="*59) -ForegroundColor Green
    Write-Host ""
    Write-Host "📊 New Features Available:" -ForegroundColor Cyan
    Write-Host "  ✅ Background document processing" -ForegroundColor Green
    Write-Host "  ✅ Real-time progress tracking (0-100%)" -ForegroundColor Green
    Write-Host "  ✅ Large PDF support (1000+ pages, no timeout)" -ForegroundColor Green
    Write-Host "  ✅ Job status API: GET /job/{job_id}" -ForegroundColor Green
    Write-Host "  ✅ Job listing API: GET /jobs" -ForegroundColor Green
    Write-Host ""
    Write-Host "🌐 Access Points:" -ForegroundColor Cyan
    Write-Host "  • Web UI: " -NoNewline -ForegroundColor Gray
    Write-Host "http://localhost:8000" -ForegroundColor Blue
    Write-Host "  • API Docs: " -NoNewline -ForegroundColor Gray
    Write-Host "http://localhost:8000/docs" -ForegroundColor Blue
    Write-Host "  • Health: " -NoNewline -ForegroundColor Gray
    Write-Host "http://localhost:8000/health" -ForegroundColor Blue
    Write-Host ""
    Write-Host "📝 Next Steps:" -ForegroundColor Cyan
    Write-Host "  1. Open http://localhost:8000 in your browser" -ForegroundColor White
    Write-Host "  2. Go to 'Upload Documents' page" -ForegroundColor White
    Write-Host "  3. Upload a test PDF (any size)" -ForegroundColor White
    Write-Host "  4. Watch the progress bar update in real-time!" -ForegroundColor White
    Write-Host ""
    Write-Host "💡 Tip: For very large PDFs (1000+ pages)," -ForegroundColor Yellow
    Write-Host "   you'll see continuous progress updates without timeout errors." -ForegroundColor Yellow
} else {
    Write-Host "❌ Server did not start within 30 seconds" -ForegroundColor Red
    Write-Host "   Try starting manually: python api_server.py" -ForegroundColor Gray
}
