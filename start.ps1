# ClassAgent startup script
# Usage: .\start.ps1

param(
    [switch]$NoBrowser
)

$ErrorActionPreference = "Stop"

$ScriptDir = $PSScriptRoot
if ([string]::IsNullOrWhiteSpace($ScriptDir) -and $PSCommandPath) {
    $ScriptDir = Split-Path -Parent $PSCommandPath
}
if ([string]::IsNullOrWhiteSpace($ScriptDir) -and $MyInvocation.MyCommand.Path) {
    $ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
}
if ([string]::IsNullOrWhiteSpace($ScriptDir)) {
    $ScriptDir = (Get-Location).Path
}

# 1. Check dependencies
Write-Host ""
Write-Host "[CHECK] Checking dependencies..." -ForegroundColor Yellow

$requiredPkgs = @("openai", "langchain", "chromadb", "langchain-chroma")
$previousErrorActionPreference = $ErrorActionPreference
$ErrorActionPreference = "Continue"
try {
    foreach ($pkg in $requiredPkgs) {
        $installed = pip show $pkg 2>$null | Select-String "^Name:"
        if (-not $installed) {
            Write-Host "[INSTALL] Installing $pkg..." -ForegroundColor Yellow
            pip install $pkg --quiet 2>$null
            if ($LASTEXITCODE -eq 0) {
                Write-Host "  [OK] $pkg installed" -ForegroundColor Green
            }
        }
        else {
            Write-Host "  [OK] $pkg already installed" -ForegroundColor Green
        }
    }
}
finally {
    $ErrorActionPreference = $previousErrorActionPreference
}

# 2. Check config files
$configDir = Join-Path $ScriptDir "config"
if (-not (Test-Path $configDir)) {
    New-Item -ItemType Directory -Path $configDir | Out-Null
}

$envFile = Join-Path $configDir ".env"
$modelsFile = Join-Path $configDir "models.json"

if (-not (Test-Path $envFile)) {
    Write-Host "[WARN] config/.env not found, creating template..." -ForegroundColor Yellow
    "API_KEY = `"your-api-key-here`"" | Out-File -FilePath $envFile -Encoding utf8
}

if (-not (Test-Path $modelsFile)) {
    Write-Host "[WARN] config/models.json not found, creating template..." -ForegroundColor Yellow
    @"
{
    "MODEL_NAME": "your-model-name",
    "URL": "https://api.openai.com/v1",
    "EMBEDDING_MODEL_NAME": "your-embedding-model",
    "EMBEDDING_MODEL_URL": "https://api.openai.com/v1"
}
"@ | Out-File -FilePath $modelsFile -Encoding utf8
}

# 3. Start main program
Write-Host ""
Write-Host "[START] Starting ClassAgent..." -ForegroundColor Green
Write-Host ""

Set-Location $ScriptDir
python main.py

if ($LASTEXITCODE -ne 0 -and $LASTEXITCODE -ne $null) {
    Write-Host ""
    Write-Host "[ERROR] Program exited with code: $LASTEXITCODE" -ForegroundColor Red
    Read-Host "Press Enter to exit"
}
