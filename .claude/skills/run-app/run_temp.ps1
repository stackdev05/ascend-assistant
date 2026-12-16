<#
.SYNOPSIS
  Run Interview Assistant from source on a throwaway data folder.

.DESCRIPTION
  Settings, logs, usage.json and interviews.json go to %TEMP%\ia-run-<time>, so the real ones
  are untouched. The Whisper models already downloaded are reused through a junction, so no
  download is needed. The API key is still read from Windows Credential Manager.
  The script refuses to start while another copy of the app is running, because a second
  launch only brings that window to the front. It never stops that copy.

.PARAMETER KeepData
  Keep the data folder after the app exits (to read its logs).

.PARAMETER DebugLog
  Start the app with --debug (verbose log).
#>
param([switch]$KeepData, [switch]$DebugLog)

$ErrorActionPreference = "Stop"
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..\..\..")).Path
$Py = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $Py)) { throw "No .venv in $Root (see README: Development setup)" }

$exe = @(Get-Process InterviewAssistant -ErrorAction SilentlyContinue)
$fromSource = @(Get-CimInstance Win32_Process -Filter "Name='python.exe' OR Name='pythonw.exe'" |
    Where-Object { $_.CommandLine -match "interview_assistant" -and $_.CommandLine -notmatch "pytest" })
if ($exe.Count -or $fromSource.Count) {
    $ids = @($exe | ForEach-Object Id) + @($fromSource | ForEach-Object ProcessId)
    Write-Host "Another copy of Interview Assistant is running (PID $($ids -join ', '))."
    Write-Host "A second launch would only bring that window to the front. Close it first."
    exit 2
}

$data = Join-Path $env:TEMP ("ia-run-" + (Get-Date -Format "yyyyMMdd-HHmmss"))
$roaming = Join-Path $data "roaming"
$local = Join-Path $data "local"
$appLocal = Join-Path $local "InterviewAssistant"
New-Item -ItemType Directory -Force (Join-Path $roaming "InterviewAssistant"), $appLocal | Out-Null

$models = Join-Path $env:LOCALAPPDATA "InterviewAssistant\models"
$link = Join-Path $appLocal "models"
if (Test-Path $models) {
    New-Item -ItemType Junction -Path $link -Target $models | Out-Null
}

Write-Host "Data folder: $data"
$env:APPDATA = $roaming
$env:LOCALAPPDATA = $local
$env:PYTHONPATH = Join-Path $Root "src"
$appArgs = @("-m", "interview_assistant")
if ($DebugLog) { $appArgs += "--debug" }
try {
    & $Py @appArgs
    $code = $LASTEXITCODE
} finally {
    # Remove the junction itself first: rmdir on a junction never touches the real models.
    if (Test-Path $link) { cmd /c rmdir "$link" | Out-Null }
    if ($KeepData) {
        Write-Host "Kept: $data (logs in $appLocal\logs)"
    } elseif (-not (Test-Path $link)) {
        Remove-Item -Recurse -Force $data
    }
}
exit $code
