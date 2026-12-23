# S39: launch Credit Card process B (tag q12_tsw, seeds 10..19) by the memory rule of plan v18b section 1
# (docs/03_protocols/06_audit_response_plan_v18b.md, execution steps (3) and (4); audit 39, change R8).
#
# Checks: 5 minutes after A started, when the first Spambase log appears (MAGIC to Spambase switch), then every 60
# minutes. B is launched at the first check where
#     commit headroom (commit limit - committed) >= 2.5 c   and   available physical memory >= 1.5 w,
# with c, w = PeakPageFileUsage and PeakWorkingSetSize of process A, or as soon as A has ended.
# The launch time of B does not affect the results (same seeds, same thread count).
# Every measurement is appended to results\log_s39_launch_B.txt. This script starts nothing but proc_B_q12_tsw.cmd
# and touches no other process.
param(
    [Parameter(Mandatory = $true)][int]$APid,
    [Parameter(Mandatory = $true)][string]$AStart
)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..\..\..')).Path
$log = Join-Path $root 'results\log_s39_launch_B.txt'
$procB = Join-Path $PSScriptRoot 'proc_B_q12_tsw.cmd'
$logB = Join-Path $root 'results\log_q12_tsw_p2.txt'
$sbLogs = Join-Path $root 'results\log_sb_tsw_p*.txt'

function Write-Log([string]$msg) {
    Add-Content -Path $log -Value ("{0}  {1}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $msg) -Encoding ascii
}

function Get-ProcA {
    $a = Get-CimInstance Win32_Process -Filter "ProcessId=$APid"
    if ($a -and $a.Name -eq 'python.exe' -and $a.CommandLine -match 'q12_tsw') { return $a }
    return $null
}

function Start-ProcB([string]$why) {
    if (Test-Path $logB) {
        Write-Log "B not launched ($why): results\log_q12_tsw_p2.txt already exists"
        return
    }
    $si = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{ ShowWindow = [uint16]0 }
    $r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
        CommandLine = ('cmd.exe /c "{0}"' -f $procB); CurrentDirectory = $root; ProcessStartupInformation = $si }
    Write-Log ("B launched ($why): cmd pid {0}, return value {1}" -f $r.ProcessId, $r.ReturnValue)
}

function Test-Rule([string]$label) {
    $a = Get-ProcA
    if (-not $a) { return 'ended' }
    $pm = Get-CimInstance Win32_PerfFormattedData_PerfOS_Memory
    $c = $a.PeakPageFileUsage / 1MB
    $w = $a.PeakWorkingSetSize / 1MB
    $headroom = ($pm.CommitLimit - $pm.CommittedBytes) / 1GB
    $avail = $pm.AvailableBytes / 1GB
    $ok = ($headroom -ge 2.5 * $c) -and ($avail -ge 1.5 * $w)
    $verdict = 'wait'
    if ($ok) { $verdict = 'go' }
    Write-Log ("check [{0}]: c {1:N2} GB, w {2:N2} GB, commit headroom {3:N2} GB (need {4:N2}), available physical {5:N2} GB (need {6:N2}) -> {7}" -f `
        $label, $c, $w, $headroom, (2.5 * $c), $avail, (1.5 * $w), $verdict)
    return $verdict
}

$t0 = [datetime]::ParseExact($AStart, 'yyyy-MM-dd HH:mm:ss', $null)
Write-Log "watcher started (pid $PID): A python pid $APid, A start $AStart"
$next = $t0.AddMinutes(5)
$label = '5 min after A'
$sbSeen = $false
while ($true) {
    if (-not (Get-ProcA)) { Start-ProcB 'A has ended'; break }
    $due = $false
    if (-not $sbSeen -and (Test-Path $sbLogs)) {
        $sbSeen = $true
        $due = $true
        $label = 'MAGIC to Spambase switch'
    } elseif ((Get-Date) -ge $next) {
        $due = $true
    }
    if ($due) {
        $r = Test-Rule $label
        if ($r -eq 'go') { Start-ProcB "rule met at check [$label]"; break }
        if ($r -eq 'ended') { Start-ProcB 'A has ended'; break }
        if ($sbSeen) {
            $next = (Get-Date).AddMinutes(60)
            $label = 'hourly'
        } else {
            $next = [datetime]::MaxValue
        }
    }
    Start-Sleep -Seconds 30
}
Write-Log 'watcher done'
