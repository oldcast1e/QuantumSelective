# Resume the preregistered S40 dumps after the run of 2026-12-09 ended without an exit record
# (mg_ts_dn1 had written seeds 0-18; mg_ts_dn3 had not started).
# Same runner, snapshot, placement and worker count as run_dumps.ps1. The runner verifies and skips
# seeds that already exist, so only the missing seeds are simulated.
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
$firstStatus = Join-Path $work 'log_s40_main.txt'
$status = Join-Path $work 'log_s40_main_resume1.txt'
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
    Write-Status "S40 resume1 started PID $PID, workers 2"

    # The inputs and the code must be the ones the first run logged.
    $logged = @{}
    foreach ($line in [System.IO.File]::ReadAllLines($firstStatus, [System.Text.Encoding]::UTF8)) {
        if ($line -match ' sha256 ([0-9a-f]{64})  (.+)$') { $logged[$Matches[2].Trim()] = $Matches[1] }
    }
    foreach ($file in @($snapshotPath, $placementPath, $runner, 'scripts/10_experiments/qpu_circuit.py',
        'scripts/10_experiments/device_noise_sim.py', 'docs/03_protocols/06_audit_response_plan_v18c.md')) {
        $hash = (Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash.ToLowerInvariant()
        Write-Status "sha256 $hash  $file"
        if (-not $logged.ContainsKey($file)) { throw "No hash for $file in the first status log" }
        if ($logged[$file] -ne $hash) { throw "Hash of $file differs from the first run ($($logged[$file]))" }
    }
    Write-Status 'six hashes equal the first run'

    # A lock left by the interrupted run is removed only when no dump process is alive.
    $alive = @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
        Where-Object { $_.CommandLine -match 'run_device_noise_dump' })
    if ($alive.Count -gt 0) { throw "A dump process is alive: PID $($alive[0].ProcessId)" }
    foreach ($tag in 'mg_ts_dn1', 'mg_ts_dn3') {
        $lock = Join-Path $work (Join-Path $tag 'LOCK')
        if (Test-Path -LiteralPath $lock) {
            $content = [System.IO.File]::ReadAllText($lock, [System.Text.Encoding]::UTF8).Trim()
            Write-Status "$tag stale lock removed, content: $content"
            Remove-Item -LiteralPath $lock -Confirm:$false
        }
    }

    Invoke-Step 'mg_ts_dn1' 'dump_resume1' '--workers 2'
    Invoke-Step 'mg_ts_dn1' 'verify' '--verify'
    Invoke-Step 'mg_ts_dn3' 'dump' '--workers 2'
    Invoke-Step 'mg_ts_dn3' 'verify' '--verify'
    Invoke-Step 'sb_ts_dn1' 'verify_resume1' '--verify'
    Invoke-Step 'sb_ts_dn3' 'verify_resume1' '--verify'
    Write-Status 'all four dumps verified'
} catch {
    Write-Status "stopped: $($_.Exception.Message)"
    throw
}
