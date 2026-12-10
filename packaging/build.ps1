<#
.SYNOPSIS
  Build dist\InterviewAssistant\InterviewAssistant.exe, self-test it, and zip it.

.PARAMETER BundleModel
  Also copy the Whisper models already downloaded on this PC into dist\InterviewAssistant\models
  (offline build: no download on first start). Run the app once first so they are cached.

.PARAMETER NoZip
  Skip creating dist\InterviewAssistant-<version>-win64.zip.

.PARAMETER SkipSelfTest
  Skip running the built exe with --self-test (e.g. on a build machine without audio devices).

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File packaging\build.ps1
#>
param([switch]$BundleModel, [switch]$NoZip, [switch]$SkipSelfTest)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$Py = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $Py)) { throw "No .venv found. Create it first (see README: Development setup)." }

$Version = & $Py -c "import sys; sys.path.insert(0, 'src'); import interview_assistant as m; print(m.__version__)"
Write-Host "== Building Interview Assistant $Version" -ForegroundColor Cyan
$started = Get-Date

& $Py -m PyInstaller packaging\interview_assistant.spec --noconfirm --clean `
    --distpath dist --workpath build\pyinstaller --log-level WARN
if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed (exit $LASTEXITCODE)" }

$App = Join-Path $Root "dist\InterviewAssistant"
$Exe = Join-Path $App "InterviewAssistant.exe"
if (-not (Test-Path $Exe)) { throw "Build produced no $Exe" }

if ($BundleModel) {
    $cache = Join-Path $env:LOCALAPPDATA "InterviewAssistant\models"
    $models = Get-ChildItem $cache -Directory -Filter "models--Systran--faster-whisper-*" -ErrorAction SilentlyContinue
    if (-not $models) { throw "No downloaded models in $cache. Start the app once so it downloads one." }
    $dest = Join-Path $App "models"
    New-Item -ItemType Directory -Force $dest | Out-Null
    foreach ($m in $models) {
        Write-Host "   bundling $($m.Name)"
        Copy-Item $m.FullName $dest -Recurse -Force
    }
}

if (-not $SkipSelfTest) {
    Write-Host "== Self-test" -ForegroundColor Cyan
    $report = Join-Path $env:TEMP "InterviewAssistant-selftest.txt"
    Remove-Item $report -ErrorAction SilentlyContinue
    $p = Start-Process -FilePath $Exe -ArgumentList "--self-test", "--report", "`"$report`"" -Wait -PassThru
    if (Test-Path $report) { Get-Content $report -Encoding UTF8 | ForEach-Object { Write-Host "   $_" } }
    if ($p.ExitCode -ne 0) { throw "Self-test failed (exit $($p.ExitCode)). Details: %LOCALAPPDATA%\InterviewAssistant\logs\app.log" }
}

$sizeMB = [math]::Round(((Get-ChildItem $App -Recurse -File | Measure-Object Length -Sum).Sum) / 1MB)
Write-Host "== $Exe ($sizeMB MB folder)" -ForegroundColor Green

if (-not $NoZip) {
    $zip = Join-Path $Root "dist\InterviewAssistant-$Version-win64.zip"
    Remove-Item $zip -ErrorAction SilentlyContinue
    & tar.exe -a -c -f $zip -C (Join-Path $Root "dist") InterviewAssistant
    if ($LASTEXITCODE -ne 0) { throw "Zip failed (exit $LASTEXITCODE)" }
    Write-Host "== $zip ($([math]::Round((Get-Item $zip).Length / 1MB)) MB)" -ForegroundColor Green
}
Write-Host ("Done in {0:n0}s" -f ((Get-Date) - $started).TotalSeconds)
