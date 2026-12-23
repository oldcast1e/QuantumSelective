# Run the four preregistered S40 dumps and verify each one before advancing.
param(
    [Parameter(Mandatory = $true)][string]$Python,
    [Parameter(Mandatory = $true)][string]$Snapshot,
    [Parameter(Mandatory = $true)][string]$Placement
)

$ErrorActionPreference = 'Stop'
$root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..\..\..')).ProviderPath
Set-Location -LiteralPath $root
$pythonPath = (Resolve-Path -LiteralPath $Python).ProviderPath
$snapshotPath = (Resolve-Path -LiteralPath $Snapshot).ProviderPath
$placementPath = (Resolve-Path -LiteralPath $Placement).ProviderPath
$runner = 'scripts/10_experiments/run_device_noise_dump.py'
$work = Join-Path $root 'results/device_noise'
New-Item -Path $work -ItemType Directory -Force | Out-Null
$status = Join-Path $work 'log_s40_main.txt'
$exclusive = [System.IO.File]::Open($status, [System.IO.FileMode]::CreateNew)
$exclusive.Dispose()

function Write-Status([string]$message) {
    Add-Content -LiteralPath $status -Value ('{0:o} {1}' -f (Get-Date), $message) -Encoding UTF8
}

function Invoke-Step([string]$tag, [string]$step, [string]$extra) {
    $out = Join-Path $work ("log_s40_{0}_{1}.txt" -f $tag, $step)
    $err = Join-Path $work ("log_s40_{0}_{1}.err.txt" -f $tag, $step)
    if ((Test-Path -LiteralPath $out) -or (Test-Path -LiteralPath $err)) {
        throw "Step logs already exist for $tag $step"
    }
    $argsForStep = "-B -u $runner --tag $tag --seeds 0-19 --snapshot `"$snapshotPath`" --placement `"$placementPath`" $extra"
    Write-Status "$tag $step started"
    $process = Start-Process -FilePath $pythonPath -ArgumentList $argsForStep -WorkingDirectory $root `
        -WindowStyle Hidden -RedirectStandardOutput $out -RedirectStandardError $err -PassThru -Wait
    Write-Status "$tag $step PID $($process.Id) exit $($process.ExitCode)"
    if ($process.ExitCode -ne 0) { throw "$tag $step failed with exit $($process.ExitCode)" }
}

$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONDONTWRITEBYTECODE = '1'
try {
    Write-Status "S40 main started PID $PID, workers 2"
    foreach ($file in @($snapshotPath, $placementPath, $runner, 'scripts/10_experiments/qpu_circuit.py',
        'scripts/10_experiments/device_noise_sim.py', 'docs/03_protocols/06_audit_response_plan_v18c.md')) {
        $hash = (Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash.ToLowerInvariant()
        Write-Status "sha256 $hash  $file"
    }
    foreach ($tag in 'sb_ts_dn1', 'sb_ts_dn3', 'mg_ts_dn1', 'mg_ts_dn3') {
        Invoke-Step $tag 'dump' '--workers 2'
        Invoke-Step $tag 'verify' '--verify'
    }
    Write-Status 'all four dumps verified'
} catch {
    Write-Status "stopped: $($_.Exception.Message)"
    throw
}
