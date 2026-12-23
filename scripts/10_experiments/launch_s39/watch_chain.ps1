# S39: run the fixed post-training steps of a finished tag once, without depending on an interactive session.
#
# Plan docs/03_protocols/06_audit_response_plan_v18b.md (viewing rule: a tag is analysed once, after its 20 seeds and
# --verify) and decision log D64 (run order). For each tag in -Tags, when the tag is finished (20 dumps, 20 pieces, no lock
# file, no training process of that tag alive), this script runs, once and in this order:
#   1. run_cw_train.py --verify --tag <tag>
#   2. run_cw_train.py --merge  --tag <tag>
#   3. run_s39_chain.py --tag <tag> --regress-record <record> --workers 2      (A1, S8, S39 of the new tag)
# A step that exits with a non-zero code stops that tag (no retry; the cause is examined by hand). A tag whose first step
# log already exists is skipped. Nothing here opens a dump or a piece; it only counts files by name.
# Stop request: create results\STOP_S39_AUTO. Status log: results\log_s39_auto_chain.txt.
# Step logs: results\log_s39_auto_<tag>_{1verify,2merge,3chain}.txt (+ .err.txt).
param(
    [Parameter(Mandatory = $true)][string]$RegressRecord,
    [string[]]$Tags = @('mg_tsw', 'sb_tsw', 'q12_tsw'),
    [int]$IntervalSec = 120,
    [double]$MinHeadroomGB = 4.0,
    [int]$MaxHours = 48
)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..\..\..')).Path
$py = $env:S39_PYTHON
if (-not $py) { $py = 'python' }
$env:PYTHONIOENCODING = 'utf-8'
$log = Join-Path $root 'results\log_s39_auto_chain.txt'
$stop = Join-Path $root 'results\STOP_S39_AUTO'

function Write-Log([string]$msg) {
    Add-Content -Path $log -Value ("{0}  {1}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $msg) -Encoding ascii
}

function Get-TagState([string]$tag) {
    $rx = '^cc_' + [regex]::Escape($tag) + '_seed\d+\.npz$'
    $rj = '^cc_' + [regex]::Escape($tag) + '_seed\d+\.json$'
    $dumps = @(Get-ChildItem (Join-Path $root 'results\instances') -Filter "cc_${tag}_seed*.npz" -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -match $rx }).Count
    $pieces = @(Get-ChildItem (Join-Path $root 'results\_pieces') -Filter "cc_${tag}_seed*.json" -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -match $rj }).Count
    $locks = @(Get-ChildItem (Join-Path $root 'results\_pieces') -Filter "cc_${tag}_seed*.lock" -ErrorAction SilentlyContinue).Count
    $alive = @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
        Where-Object { $_.CommandLine -match 'run_cw_train' -and $_.CommandLine -match ('--tag ' + [regex]::Escape($tag) + ' --seeds') }).Count
    return [pscustomobject]@{ Dumps = $dumps; Pieces = $pieces; Locks = $locks; Alive = $alive }
}

function Invoke-Step([string]$tag, [string]$name, [string]$arguments) {
    $out = Join-Path $root ("results\log_s39_auto_{0}_{1}.txt" -f $tag, $name)
    $err = Join-Path $root ("results\log_s39_auto_{0}_{1}.err.txt" -f $tag, $name)
    Write-Log ("{0} {1}: start  python {2}" -f $tag, $name, $arguments)
    $p = Start-Process -FilePath $py -ArgumentList $arguments -WorkingDirectory $root -RedirectStandardOutput $out `
        -RedirectStandardError $err -NoNewWindow -Wait -PassThru
    Write-Log ("{0} {1}: exit {2}" -f $tag, $name, $p.ExitCode)
    return $p.ExitCode
}

if (-not (Test-Path $py)) { Write-Log "python not found: $py"; exit 3 }
if (-not (Test-Path $RegressRecord)) { Write-Log "regression record not found: $RegressRecord"; exit 3 }
Write-Log ("auto chain started (pid {0}): tags {1}, poll {2} s, min commit headroom {3} GB" -f $PID, ($Tags -join ' '), $IntervalSec, $MinHeadroomGB)
$done = @{}
$t0 = Get-Date
while ($true) {
    if (Test-Path $stop) { Write-Log 'stop file found; exit'; break }
    if (((Get-Date) - $t0).TotalHours -ge $MaxHours) { Write-Log 'time limit reached; exit'; break }
    foreach ($tag in $Tags) {
      try {
        if ($done.ContainsKey($tag)) { continue }
        if (Test-Path (Join-Path $root ("results\log_s39_auto_{0}_1verify.txt" -f $tag))) {
            Write-Log "$tag : first step log exists already; skipped"
            $done[$tag] = 'skipped'
            continue
        }
        $s = Get-TagState $tag
        if ($s.Dumps -ne 20 -or $s.Pieces -ne 20 -or $s.Locks -ne 0 -or $s.Alive -ne 0) { continue }
        $pm = Get-CimInstance Win32_PerfFormattedData_PerfOS_Memory
        $head = ($pm.CommitLimit - $pm.CommittedBytes) / 1GB
        if ($head -lt $MinHeadroomGB) {
            Write-Log ("{0}: finished, but commit headroom {1:N2} GB is below {2} GB; waiting" -f $tag, $head, $MinHeadroomGB)
            continue
        }
        Write-Log ("{0}: finished (20 dumps, 20 pieces, no lock, no process); commit headroom {1:N2} GB" -f $tag, $head)
        $rc = Invoke-Step $tag '1verify' ("-u scripts\10_experiments\run_cw_train.py --verify --tag {0}" -f $tag)
        if ($rc -eq 0) { $rc = Invoke-Step $tag '2merge' ("-u scripts\10_experiments\run_cw_train.py --merge --tag {0}" -f $tag) }
        if ($rc -eq 0) {
            $rc = Invoke-Step $tag '3chain' ("-u scripts\20_analysis\run_s39_chain.py --tag {0} --regress-record `"{1}`" --workers 2" -f $tag, $RegressRecord)
        }
        if ($rc -eq 0) { $done[$tag] = 'ok'; Write-Log "$tag : all three steps ok" }
        else { $done[$tag] = 'failed'; Write-Log "$tag : stopped after a failed step (no retry)" }
      } catch {
        # a transient query failure must not end the watcher; a tag whose first step log exists is never started again
        Write-Log ("{0}: error in the watcher loop: {1}" -f $tag, $_.Exception.Message)
      }
    }
    if ($done.Count -eq $Tags.Count) { Write-Log ('all tags handled: ' + (($Tags | ForEach-Object { "$_=$($done[$_])" }) -join ', ')); break }
    Start-Sleep -Seconds $IntervalSec
}
