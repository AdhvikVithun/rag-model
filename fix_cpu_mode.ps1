# Quick Fix: Use CPU mode temporarily for testing enhancements
# This allows testing background processing without CUDA torch

$configPath = "config\settings.py"

Write-Host "🔧 Applying temporary CPU mode fix..." -ForegroundColor Cyan
Write-Host ""

# Read config
$content = Get-Content $configPath -Raw

# Check if already using CPU
if ($content -match 'device: str = "cpu"') {
    Write-Host "✅ Already using CPU mode" -ForegroundColor Green
    exit 0
}

# Backup
Copy-Item $configPath "${configPath}.cuda_backup"
Write-Host "✅ Backup saved: config\settings.py.cuda_backup" -ForegroundColor Green

# Replace cuda with cpu
$content = $content -replace 'device: str = "cuda"', 'device: str = "cpu"'

# Save
Set-Content -Path $configPath -Value $content

Write-Host "✅ Config updated to use CPU mode" -ForegroundColor Green
Write-Host ""
Write-Host "📌 Note: This is temporary for testing. To restore GPU mode:" -ForegroundColor Yellow
Write-Host "   1. Install CUDA-enabled PyTorch:" -ForegroundColor Gray
Write-Host "      python -m pip install torch --index-url https://download.pytorch.org/whl/cu128" -ForegroundColor Gray
Write-Host "   2. Restore config:" -ForegroundColor Gray
Write-Host "      Copy-Item config\settings.py.cuda_backup config\settings.py" -ForegroundColor Gray
