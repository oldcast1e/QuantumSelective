# S39: commit guard for Credit Card process B (tag q12_tsw, seeds 10..19).
#
# Purpose: on 2026-11-16 two 12-qubit training processes died together when the system commit charge hit the commit
# limit. Process B was started under the memory rule of plan v18b (commit headroom >= 2.5 c at the check), but other
# sessions on this PC change their commit by several GB. If the system commit headroom falls below -MinHeadroomGB for
# -Consecutive samples in a row, this guard stops process B only (its own python process, checked by command line), so
# that process A, the 8-qubit slots and the jobs of other projects keep their memory. It never touches another process.
#
# A stopped seed is rerun later with the same runner and thread count (plan v18b section 3, missing case (ba)): its lock
# files are removed by hand after checking that no dump or piece exists. Results are not affected by a stop.
# Log: results\log_s39_guard.txt (start, lowest headroom every 10 minutes, stop or normal end).
param(
    [Parameter(Mandatory = $true)][int]$BPid,
    [double]$MinHeadroomGB = 2.5,
    [int]$Consecutive = 2,
    [int]$IntervalSec = 15
)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..\..\..')).Path
$log = Join-Path $root 'results\log_s39_guard.txt'

function Write-Log([string]$msg) {
    Add-Content -Path $log -Value ("{0}  {1}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $msg) -Encoding ascii
}

function Get-ProcB {
    $b = Get-CimInstance Win32_Process -Filter "ProcessId=$BPid"
    if ($b -and $b.Name -eq 'python.exe' -and $b.CommandLine -match 'q12_tsw --seeds 10') { return $b }
    return $null
}

Write-Log "guard started (pid $PID): B python pid $BPid, stop B if commit headroom < $MinHeadroomGB GB for $Consecutive samples ($IntervalSec s apart)"
$low = 0
$minSeen = [double]::MaxValue
$lastReport = Get-Date
while ($true) {
    if (-not (Get-ProcB)) { Write-Log 'B has ended; guard done'; break }
    $pm = Get-CimInstance Win32_PerfFormattedData_PerfOS_Memory
    $head = ($pm.CommitLimit - $pm.CommittedBytes) / 1GB
    if ($head -lt $minSeen) { $minSeen = $head }
    if ($head -lt $MinHeadroomGB) { $low += 1 } else { $low = 0 }
    if ($low -ge $Consecutive) {
        $b = Get-ProcB
        if ($b) {
            Write-Log ("commit headroom {0:N2} GB (limit {1:N1} GB) below {2} GB for {3} samples: stopping B python pid {4}" -f `
                $head, ($pm.CommitLimit / 1GB), $MinHeadroomGB, $Consecutive, $BPid)
            Stop-Process -Id $BPid -Force
            Write-Log 'B stopped by the guard; rerun its unfinished seeds later (locks to be removed by hand)'
        }
        break
    }
    if (((Get-Date) - $lastReport).TotalMinutes -ge 10) {
        Write-Log ("lowest commit headroom in the last 10 min: {0:N2} GB" -f $minSeen)
        $minSeen = [double]::MaxValue
        $lastReport = Get-Date
    }
    Start-Sleep -Seconds $IntervalSec
}
