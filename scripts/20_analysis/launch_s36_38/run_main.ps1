# S36 to S38 (plan docs/03_protocols/06_audit_response_plan_v18.md): run the unit tests and then the main steps once,
# without depending on an interactive session.
#
# Order (plan section 6, item 3): S36 synthetic check -> S36 five tags -> S36 unit population (three main tags),
# S37 five tags, S38 five tags. Each analysis runs once. The last step builds the evidence document from the results.
# Step 0 runs the four test files; the main steps start only if every test passes.
# A step that exits with a non-zero code stops the chain (no retry; the cause is examined by hand).
# This script refuses to start if its status log exists already, and a step whose log exists already is not run again.
# Nothing here reads a result value; it only starts processes and records exit codes.
# Stop request: create results\STOP_S36_38 (checked between steps). Status log: results\log_s36_38_main.txt.
# Step logs: results\log_s36_38_main_<step>.txt (+ .err.txt).
param(
    [int]$Workers = 2,
    [double]$MinHeadroomGB = 4.0,
    [int]$HeadroomPollSec = 60
)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..\..\..')).Path
$py = $env:S36_38_PYTHON
if (-not $py) { $py = 'python' }
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONDONTWRITEBYTECODE = '1'
$log = Join-Path $root 'results\log_s36_38_main.txt'
$stop = Join-Path $root 'results\STOP_S36_38'

function Write-Log([string]$msg) {
    Add-Content -Path $log -Value ("{0}  {1}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $msg) -Encoding ascii
}

function Get-HeadroomGB {
    $pm = Get-CimInstance Win32_PerfFormattedData_PerfOS_Memory
    return ($pm.CommitLimit - $pm.CommittedBytes) / 1GB
}

function Wait-Headroom([string]$name) {
    $told = $false
    while ($true) {
        if (Test-Path $stop) { return $false }
        $head = $null
        try { $head = Get-HeadroomGB } catch { $head = $null }
        if ($null -ne $head -and $head -ge $MinHeadroomGB) {
            Write-Log ("{0}: commit headroom {1:N2} GB" -f $name, $head)
            return $true
        }
        if (-not $told) {
            Write-Log ("{0}: waiting for commit headroom of {1} GB" -f $name, $MinHeadroomGB)
            $told = $true
        }
        Start-Sleep -Seconds $HeadroomPollSec
    }
}

function Invoke-Step([string]$name, [string]$arguments) {
    $out = Join-Path $root ("results\log_s36_38_main_{0}.txt" -f $name)
    $err = Join-Path $root ("results\log_s36_38_main_{0}.err.txt" -f $name)
    if (Test-Path $out) { Write-Log "$name : step log exists already; not run again"; return 98 }
    Write-Log ("{0}: start  python {1}" -f $name, $arguments)
    $p = Start-Process -FilePath $py -ArgumentList $arguments -WorkingDirectory $root -RedirectStandardOutput $out `
        -RedirectStandardError $err -NoNewWindow -Wait -PassThru
    Write-Log ("{0}: exit {1}" -f $name, $p.ExitCode)
    return $p.ExitCode
}

if (Test-Path $log) { exit 4 }
if (-not (Test-Path $py)) { Write-Log "python not found: $py"; exit 3 }
Write-Log ("main run started (pid {0}): workers {1}, min commit headroom {2} GB" -f $PID, $Workers, $MinHeadroomGB)
foreach ($f in 'scripts\20_analysis\cc_s36_fallback.py', 'scripts\20_analysis\cc_s36_fwer_check.py',
        'scripts\20_analysis\cc_s37_regime_map.py', 'scripts\20_analysis\cc_s38_calibration_budget.py',
        'scripts\20_analysis\run_s36_s38.py', 'scripts\20_analysis\cc_s36_s38_doc.py',
        'docs\03_protocols\06_audit_response_plan_v18.md') {
    Write-Log ("sha256 {0}  {1}" -f (Get-FileHash (Join-Path $root $f) -Algorithm SHA256).Hash.ToLower(), $f)
}

$bt = Join-Path ([System.IO.Path]::GetTempPath()) ("s36_38_pytest_{0}" -f $PID)
$tags5 = 'q12_ts sb_ts mg_ts q12_ts_cf sb_ts_cf'
$tags3 = 'q12_ts sb_ts mg_ts'
$run = '-u scripts\20_analysis\run_s36_s38.py'
$steps = @(
    @('0tests', ("-u -m pytest tests/20_analysis/test_cc_s36_fallback.py tests/20_analysis/test_cc_s37_regime_map.py " +
            "tests/20_analysis/test_cc_s38_calibration_budget.py tests/20_analysis/test_cc_s36_s38_doc.py " +
            "-p no:cacheprovider --basetemp `"$bt`" -q")),
    @('1s36fwer_synthetic', "$run --analysis s36fwer --tags synthetic"),
    @('2s36', "$run --analysis s36 --tags $tags5 --workers $Workers"),
    @('3s36fwer_population', "$run --analysis s36fwer --tags $tags3 --workers $Workers"),
    @('4s37', "$run --analysis s37 --tags $tags5 --workers $Workers"),
    @('5s38', "$run --analysis s38 --tags $tags5 --workers $Workers"),
    @('6doc', '-u scripts\20_analysis\cc_s36_s38_doc.py')
)

$failed = $null
foreach ($s in $steps) {
    $name = $s[0]
    try {
        if (Test-Path $stop) { Write-Log 'stop file found; exit'; $failed = 'stop'; break }
        if (-not (Wait-Headroom $name)) { Write-Log 'stop file found; exit'; $failed = 'stop'; break }
        $rc = Invoke-Step $name $s[1]
    } catch {
        Write-Log ("{0}: error in the launcher: {1}" -f $name, $_.Exception.Message)
        $rc = 97
    }
    if ($rc -ne 0) { $failed = $name; Write-Log "$name : stopped after a failed step (no retry)"; break }
}
if ($null -eq $failed) { Write-Log 'all steps ok' }
