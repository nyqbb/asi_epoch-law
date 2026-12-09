# Build the separated source/ and bin/ release trees (Python + Zig).
# Python-only compatibility entry point; existing documentation links keep working.
$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
python (Join-Path $PSScriptRoot "build_release.py") @args
if ($LASTEXITCODE -ne 0) { throw "release build failed" }
Write-Output ("python_artifact={0}" -f (Join-Path $repo "bin\superintelligence.pyz"))
Write-Output ("client_artifact={0}" -f (Join-Path $repo "bin\client.pyz"))
