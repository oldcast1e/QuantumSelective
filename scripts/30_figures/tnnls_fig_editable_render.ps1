param(
    [Parameter(Mandatory = $true)][string]$Path,
    [Parameter(Mandatory = $true)][string]$OutPng,
    [double]$PxPerPt = 12.0
)
# Render slide 1 of a pptx to PNG with PowerPoint. Leaves a PowerPoint that was already running alone.
$ErrorActionPreference = 'Stop'
$wasRunning = @(Get-Process -Name POWERPNT -ErrorAction SilentlyContinue).Count -gt 0
$app = $null
for ($try = 1; $try -le 6 -and $app -eq $null; $try++) {
    # A PowerPoint that is still shutting down from the previous render refuses new COM clients for a moment.
    try { $app = New-Object -ComObject PowerPoint.Application } catch { Start-Sleep -Seconds 3 }
}
if ($app -eq $null) { throw 'PowerPoint COM server is not available' }
$pres = $null
try {
    $pres = $app.Presentations.Open($Path, $true, $false, $false)
    $w = [int][math]::Round($pres.PageSetup.SlideWidth * $PxPerPt)
    $h = [int][math]::Round($pres.PageSetup.SlideHeight * $PxPerPt)
    $pres.Slides.Item(1).Export($OutPng, 'PNG', $w, $h)
    Write-Output ("rendered {0} x {1} px, slide {2:N3} x {3:N3} pt, shapes {4}" -f $w, $h, $pres.PageSetup.SlideWidth, $pres.PageSetup.SlideHeight, $pres.Slides.Item(1).Shapes.Count)
}
finally {
    if ($pres -ne $null) { $pres.Close() }
    if (-not $wasRunning -and $app.Presentations.Count -eq 0) { $app.Quit() }
    [void][System.Runtime.InteropServices.Marshal]::ReleaseComObject($app)
}
