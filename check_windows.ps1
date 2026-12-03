$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$candidates = @(
    "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe",
    "$PSScriptRoot\.venv\Scripts\python.exe"
)
$command = Get-Command python.exe -ErrorAction SilentlyContinue
if ($command) { $candidates += $command.Source }
$labPython = $null
foreach ($candidate in $candidates) {
    if (Test-Path -LiteralPath $candidate) {
        & $candidate -S -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)'
        if ($LASTEXITCODE -eq 0) { $labPython = $candidate; break }
    }
}
if (-not $labPython) { throw 'Python 3.10+ was not found. Run python -S run_all.py --smoke with your interpreter.' }
& $labPython -S -u run_all.py --smoke
if ($LASTEXITCODE -ne 0) { throw 'Smoke run failed. Inspect the console and smoke/logs.' }
& $labPython -S -m unittest -v test_gustafson
if ($LASTEXITCODE -ne 0) { throw 'Correctness tests failed.' }
Write-Host 'Windows correctness check passed. Full Windows run: python -S -u run_all.py'
