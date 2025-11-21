# Activate-Venv.ps1
# 自动激活 OpenAvatarChat 的 .venv

$venvPath = "E:\zzg\OpenAvatarChat\.venv\Scripts\Activate.ps1"

if (Test-Path $venvPath) {
    Write-Host "Activating virtual environment from $venvPath..." -ForegroundColor Green
    & $venvPath
} else {
    Write-Host "Virtual environment not found at $venvPath" -ForegroundColor Red
}
