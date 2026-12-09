# Build the separated source/ and bin/ release trees (Python + Zig).
# Zig compatibility entry point; the unified builder also verifies resources.
$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
python (Join-Path $PSScriptRoot "build_release.py") @args
if ($LASTEXITCODE -ne 0) { throw "release build failed" }
Write-Output ("zig_artifact={0}" -f (Join-Path $repo "bin\superintelligence-zig.exe"))
