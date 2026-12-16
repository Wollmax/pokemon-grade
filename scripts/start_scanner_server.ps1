param(
    [int]$Port = 8000,
    [string]$BindHost = "",
    [ValidateSet("tailscale", "localtunnel", "cloudflare", "localhostrun")]
    [string]$TunnelMode = "tailscale"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

if ([string]::IsNullOrWhiteSpace($BindHost)) {
    $BindHost = if ($TunnelMode -eq "tailscale") { "0.0.0.0" } else { "127.0.0.1" }
}
$ProbeHost = if ($BindHost -eq "0.0.0.0") { "127.0.0.1" } else { $BindHost }

function Resolve-CloudflaredPath {
    $cmd = Get-Command cloudflared -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    $candidates = @(
        "$env:LOCALAPPDATA\cloudflared\cloudflared.exe",
        "$env:ProgramFiles\cloudflared\cloudflared.exe",
        "${env:ProgramFiles(x86)}\cloudflared\cloudflared.exe",
        "$env:LOCALAPPDATA\Microsoft\WinGet\Links\cloudflared.exe"
    )
    foreach ($candidate in $candidates) {
        if (Test-Path $candidate) { return $candidate }
    }
    throw "cloudflared.exe not found. Install via: winget install --id Cloudflare.cloudflared --exact"
}

Write-Host "Starting PokeGrader Scanner FastAPI server on http://${BindHost}:${Port} ..." -ForegroundColor Cyan
$ApiProc = Start-Process -FilePath "python" `
    -ArgumentList "-m", "uvicorn", "backend.app.api:app", "--host", $BindHost, "--port", "$Port" `
    -WorkingDirectory $RepoRoot `
    -PassThru `
    -NoNewWindow

try {
    $Healthy = $false
    for ($i = 0; $i -lt 45; $i++) {
        Start-Sleep -Seconds 1
        if ($ApiProc.HasExited) {
            throw "FastAPI server exited early with code $($ApiProc.ExitCode)."
        }
        try {
            $Resp = Invoke-RestMethod -Uri "http://${ProbeHost}:${Port}/health" -TimeoutSec 2
            if ($Resp.status -eq "ok") {
                Write-Host "FastAPI ready: catalog=$($Resp.catalog_count), device=$($Resp.device)" -ForegroundColor Green
                $Healthy = $true
                break
            }
        } catch {
            # Waiting for model warm-up
        }
    }
    if (-not $Healthy) {
        throw "FastAPI server did not become healthy within 45s."
    }

    Write-Host ""
    if ($TunnelMode -eq "tailscale") {
        $TailscaleCmd = Get-Command tailscale -ErrorAction SilentlyContinue
        $TsIp = $null
        if ($TailscaleCmd) {
            $TsIp = (& $TailscaleCmd.Source ip -4 2>$null | Select-Object -First 1).Trim()
        }
        $DisplayUrl = if ($TsIp) { "http://${TsIp}:${Port}" } else { "http://100.110.133.119:${Port}" }
        Write-Host "Tailscale mode active! Open PokeGrader Scanner APK and use:" -ForegroundColor Green
        Write-Host "  $DisplayUrl" -ForegroundColor Yellow
        Write-Host "Press Ctrl+C to stop the server." -ForegroundColor Yellow
        Write-Host ""
        Wait-Process -Id $ApiProc.Id
    } else {
        Write-Host "Starting public HTTPS tunnel ($TunnelMode)..." -ForegroundColor Cyan
        Write-Host "Copy the HTTPS URL below and paste it into PokeGrader Scanner APK settings if it changed." -ForegroundColor Yellow
        Write-Host "Press Ctrl+C to stop both tunnel and server." -ForegroundColor Yellow
        Write-Host ""

        switch ($TunnelMode) {
            "localtunnel" {
                npx --yes localtunnel --port $Port
            }
            "cloudflare" {
                $CloudflaredExe = Resolve-CloudflaredPath
                & $CloudflaredExe tunnel --url "http://${ProbeHost}:${Port}" --protocol http2 --no-autoupdate
            }
            "localhostrun" {
                ssh -o StrictHostKeyChecking=no -o ServerAliveInterval=30 -R "80:${ProbeHost}:${Port}" nokey@localhost.run
            }
        }
    }
}
finally {
    if ($ApiProc -and -not $ApiProc.HasExited) {
        Write-Host "Stopping FastAPI server (PID $($ApiProc.Id))..." -ForegroundColor Cyan
        Stop-Process -Id $ApiProc.Id -Force
    }
}
