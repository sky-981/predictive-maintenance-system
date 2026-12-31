param(
    [switch]$SmokeTest
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root '.venv/Scripts/python.exe'
$processes = @()

function Start-ServiceProcess($Name, $Arguments, $Port) {
    $listener = [Net.Sockets.TcpListener]::new([Net.IPAddress]::Loopback, $Port)
    try { $listener.Start() }
    catch { throw "Port $Port is already in use. Stop the existing service before starting $Name." }
    finally { $listener.Stop() }
    $outFile = Join-Path $root ".local-run/$Name.out.log"
    $errFile = Join-Path $root ".local-run/$Name.err.log"
    Start-Process -FilePath $python -ArgumentList $Arguments -WorkingDirectory $root `
        -RedirectStandardOutput $outFile -RedirectStandardError $errFile -WindowStyle Hidden -PassThru
}

function Wait-ForHealth($Service, $Process, $Url) {
    $deadline = [DateTime]::UtcNow.AddSeconds(90)
    do {
        if ($Process.HasExited) { throw "$Service exited. See .local-run logs." }
        try {
            $response = Invoke-WebRequest -UseBasicParsing -Uri $Url -TimeoutSec 2
            if ($response.StatusCode -eq 200) { return }
        } catch {
            Start-Sleep -Milliseconds 500
        }
    } while ([DateTime]::UtcNow -lt $deadline)
    throw "$Service did not become ready. See .local-run logs and check the model configuration."
}

Push-Location $root
try {
    if (-not (Test-Path -LiteralPath $python)) { throw "Create and install the project .venv first." }
    if (-not $env:FAILURE_MODEL_URI) { throw "Set FAILURE_MODEL_URI to your saved classifier run." }
    if (-not (Test-Path -LiteralPath 'mlflow.db' -PathType Leaf)) {
        throw "Train the models into the local mlflow.db before starting the stack."
    }
    if (-not $env:DATABASE_URL) { $env:DATABASE_URL = 'sqlite:///./predictive_maintenance.db' }
    $env:MLFLOW_TRACKING_URI = 'sqlite:///./mlflow.db'
    $env:API_BASE_URL = 'http://127.0.0.1:8000'
    $artifactRoot = ([uri]::new((Join-Path $root 'mlartifacts'))).AbsoluteUri
    New-Item -ItemType Directory -Force -Path '.local-run' | Out-Null

    $tracking = Start-ServiceProcess 'mlflow' @(
        '-m', 'mlflow', 'server', '--backend-store-uri', 'sqlite:///./mlflow.db',
        '--default-artifact-root', $artifactRoot, '--host', '127.0.0.1', '--port', '5000',
        '--workers', '1'
    ) 5000
    $processes += $tracking
    Wait-ForHealth 'MLflow' $tracking 'http://127.0.0.1:5000/health'

    $api = Start-ServiceProcess 'api' @(
        '-m', 'uvicorn', 'predictive_maintenance.serving.main:app',
        '--host', '127.0.0.1', '--port', '8000'
    ) 8000
    $processes += $api
    Wait-ForHealth 'FastAPI' $api 'http://127.0.0.1:8000/api/health'

    $ui = Start-ServiceProcess 'streamlit' @(
        '-m', 'streamlit', 'run', 'ui/app.py', '--server.headless', 'true',
        '--server.address', '127.0.0.1', '--server.port', '8501', '--browser.gatherUsageStats', 'false'
    ) 8501
    $processes += $ui
    Wait-ForHealth 'Streamlit' $ui 'http://127.0.0.1:8501/_stcore/health'

    Write-Host 'Ready: MLflow http://127.0.0.1:5000 | API http://127.0.0.1:8000/docs | UI http://127.0.0.1:8501'
    if (-not $SmokeTest) {
        Write-Host 'Press Ctrl+C to stop the stack.'
        while ($true) {
            foreach ($process in $processes) {
                if ($process.HasExited) { throw "A stack process exited. See .local-run logs." }
            }
            Start-Sleep -Seconds 1
        }
    }
} finally {
    foreach ($process in $processes) {
        if (-not $process.HasExited) {
            & taskkill.exe /PID $process.Id /T /F | Out-Null
        }
    }
    Pop-Location
}
