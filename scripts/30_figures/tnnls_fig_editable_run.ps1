param(
    [Parameter(Mandatory = $true)][string]$Pdf,
    [Parameter(Mandatory = $true)][string]$Out,
    [string]$Work = '',
    [int]$Iter = 3,
    [switch]$List
)
# Convert one TikZ figure PDF into an editable PowerPoint file and check it against the PDF.
# Needs PowerPoint (rendering through COM) and two Python environments. ASCII only.
#   AIMLAB_PY_PYMUPDF : python with PyMuPDF, numpy, Pillow     (default: miniconda env aimlab)
#   AIMLAB_PY_PPTX    : python with python-pptx, numpy, Pillow (default: miniconda env SD-RDS-ENV)
# Example:
#   .\tnnls_fig_editable_run.ps1 -Pdf <Figure\fig2_design_concept.pdf> -Out <Figure\fig2_design_concept_editable.pptx>
$ErrorActionPreference = 'Stop'
$py1 = $env:AIMLAB_PY_PYMUPDF
if (-not $py1) { $py1 = Join-Path $env:USERPROFILE 'miniconda3\envs\aimlab\python.exe' }
$py2 = $env:AIMLAB_PY_PPTX
if (-not $py2) { $py2 = Join-Path $env:USERPROFILE 'miniconda3\envs\SD-RDS-ENV\python.exe' }
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONDONTWRITEBYTECODE = '1'
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$gen = Join-Path $here 'tnnls_fig_editable_pptx.py'
$render = Join-Path $here 'tnnls_fig_editable_render.ps1'
$Pdf = (Resolve-Path $Pdf).Path
$name = [System.IO.Path]::GetFileNameWithoutExtension($Pdf)
if (-not $Work) { $Work = Join-Path $env:TEMP ('tnnls_fig_editable\' + $name) }
New-Item -ItemType Directory -Force $Work | Out-Null
$p = Join-Path $Work 'fig'
Remove-Item "$p`_corr.json" -ErrorAction SilentlyContinue

& $py1 -B $gen extract $Pdf $p 24
for ($i = 1; $i -le $Iter; $i++) {
    & $py2 -B $gen build $p "$p.pptx" | Out-Null
    & $py2 -B $gen build $p "$p`_t.pptx" --text-only
    & $render -Path "$p`_t.pptx" -OutPng "$p`_t.png" -PxPerPt 24 | Out-Null
    Write-Output ("-- registration pass {0}" -f $i)
    & $py2 -B $gen measure $p "$p`_t.png" | Select-Object -First 1
}
if ($List) { & $py2 -B $gen build $p "$p.pptx" --list } else { & $py2 -B $gen build $p "$p.pptx" }
& $py2 -B $gen build $p "$p`_t.pptx" --text-only
& $render -Path "$p`_t.pptx" -OutPng "$p`_t.png" -PxPerPt 24 | Out-Null
Write-Output '-- final check (no update)'
& $py2 -B $gen measure $p "$p`_t.png" --no-update | Select-Object -First 4
& $render -Path "$p.pptx" -OutPng "$p`_r.png" -PxPerPt 24
& $py2 -B $gen compare $p "$p`_r.png" "$p`_cmp.png" 8
if (Test-Path $Out) { throw "output already exists, choose another name or remove it first: $Out" }
Copy-Item "$p.pptx" $Out
Write-Output ("saved {0}" -f $Out)
Write-Output ("work files and the overlay fig_cmp.png are in {0}" -f $Work)
