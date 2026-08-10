# Bootstrap Auto-Local-GPT on Windows (PowerShell)
#   powershell -ExecutionPolicy Bypass -File .\install.ps1
param(
    [switch]$WithLlama,
    [switch]$WithOptional,
    [switch]$Dev,
    [switch]$ForceVenv,
    [switch]$VerifyOnly
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$py = $null
foreach ($candidate in @("py", "python", "python3")) {
    if (Get-Command $candidate -ErrorAction SilentlyContinue) {
        $py = $candidate
        break
    }
}
if (-not $py) {
    Write-Error "Python 3.10+ is required. Install from https://www.python.org/downloads/"
}

$argsList = @()
if ($WithLlama) { $argsList += "--with-llama" }
if ($WithOptional) { $argsList += "--with-optional" }
if ($Dev) { $argsList += "--dev" }
if ($ForceVenv) { $argsList += "--force-venv" }
if ($VerifyOnly) { $argsList += "--verify-only" }

if ($py -eq "py") {
    & py -3 .\install.py @argsList
} else {
    & $py .\install.py @argsList
}
