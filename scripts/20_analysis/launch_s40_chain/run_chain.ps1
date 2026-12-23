# Official S40 analysis (plan v18c section 2): tests, the sb_ts stored-alpha regression gate, the chain on the four
# device-noise tags (one run per tag), the schedule sensitivity and the evidence document.
# A non-zero exit stops the run (no retry). A stop request is the file results\STOP_S40_CHAIN.
param(
    [Parameter(Mandatory = $true)][string]$Python,
    [Parameter(Mandatory = $true)][string]$QiskitPython,
    [Parameter(Mandatory = $true)][string]$Snapshot,
    [Parameter(Mandatory = $true)][string]$Placement,
    [Parameter(Mandatory = $true)][string]$LowMarginThreshold,
    [int]$Workers = 2
)

$ErrorActionPreference = 'Stop'
$root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..\..\..')).ProviderPath
Set-Location -LiteralPath $root
$py = (Resolve-Path -LiteralPath $Python).ProviderPath
$qpy = (Resolve-Path -LiteralPath $QiskitPython).ProviderPath
$snapshotPath = (Resolve-Path -LiteralPath $Snapshot).ProviderPath
$placementPath = (Resolve-Path -LiteralPath $Placement).ProviderPath
$results = Join-Path $root 'results'
$status = Join-Path $results 'log_s40_chain_main.txt'
$stopFile = Join-Path $results 'STOP_S40_CHAIN'
$exclusive = [System.IO.File]::Open($status, [System.IO.FileMode]::CreateNew)
$exclusive.Dispose()

function Write-Status([string]$message) {
    Add-Content -LiteralPath $status -Value ('{0:yyyy-MM-dd HH:mm:ss}  {1}' -f (Get-Date), $message) -Encoding UTF8
}

function Get-HeadroomGb {
    $os = Get-CimInstance Win32_OperatingSystem
    return [math]::Round($os.FreeVirtualMemory / 1MB, 2)
}

function Invoke-Step([string]$name, [string]$exe, [string]$arguments) {
    if (Test-Path -LiteralPath $stopFile) { throw "stop file present before $name" }
    $out = Join-Path $results ("log_s40_chain_main_{0}.txt" -f $name)
    $err = Join-Path $results ("log_s40_chain_main_{0}.err.txt" -f $name)
    if ((Test-Path -LiteralPath $out) -or (Test-Path -LiteralPath $err)) { throw "step logs already exist for $name" }
    $waited = 0
    while ((Get-HeadroomGb) -lt 6.0) {
        if ($waited -ge 60) { throw "commit headroom below 6 GB for 30 minutes before $name" }
        Start-Sleep -Seconds 30
        $waited++
    }
    Write-Status ("{0}: commit headroom {1} GB" -f $name, (Get-HeadroomGb))
    Write-Status "${name}: start  $arguments"
    $process = Start-Process -FilePath $exe -ArgumentList $arguments -WorkingDirectory $root `
        -WindowStyle Hidden -RedirectStandardOutput $out -RedirectStandardError $err -PassThru -Wait
    Write-Status "${name}: PID $($process.Id) exit $($process.ExitCode)"
    if ($process.ExitCode -ne 0) { throw "$name failed with exit $($process.ExitCode)" }
}

$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONDONTWRITEBYTECODE = '1'
try {
    Write-Status "S40 chain main started PID $PID, workers $Workers, low-margin threshold $LowMarginThreshold"
    foreach ($file in @('scripts/20_analysis/run_s40_chain.py', 'scripts/20_analysis/cc_s40_schedule_sensitivity.py',
        'scripts/20_analysis/cc_s40_doc.py', 'tests/20_analysis/test_run_s40_chain.py',
        'tests/20_analysis/test_cc_s40_doc.py', 'tests/20_analysis/test_cc_s40_schedule_sensitivity.py',
        'docs/03_protocols/06_audit_response_plan_v18c.md', $snapshotPath, $placementPath)) {
        $hash = (Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash.ToLowerInvariant()
        Write-Status "sha256 $hash  $file"
    }
    $base = Join-Path $env:TEMP ("s40_chain_pytest_{0}" -f $PID)
    Invoke-Step '0tests' $py ("-B -u -m pytest tests/20_analysis/test_run_s40_chain.py tests/20_analysis/test_cc_s40_doc.py -p no:cacheprovider --basetemp `"$base`" -q")
    Invoke-Step '0tests_sensitivity' $qpy ("-B -u -m pytest tests/20_analysis/test_cc_s40_schedule_sensitivity.py -p no:cacheprovider --basetemp `"${base}_q`" -q")
    Invoke-Step '1regression' $py "-B -u scripts\20_analysis\run_s40_chain.py --stage regression --workers $Workers"
    foreach ($tag in 'sb_ts_dn1', 'sb_ts_dn3', 'mg_ts_dn1', 'mg_ts_dn3') {
        Invoke-Step ("2chain_{0}" -f $tag) $py "-B -u scripts\20_analysis\run_s40_chain.py --stage chain --tag $tag --workers $Workers --low-margin-threshold $LowMarginThreshold"
    }
    Invoke-Step '3sensitivity' $qpy "-B -u scripts\20_analysis\cc_s40_schedule_sensitivity.py --snapshot `"$snapshotPath`" --placement `"$placementPath`" --workers $Workers"
    Invoke-Step '4doc' $py '-B -u scripts\20_analysis\cc_s40_doc.py'
    Write-Status 'all steps ok'
} catch {
    Write-Status "stopped: $($_.Exception.Message)"
    throw
}
