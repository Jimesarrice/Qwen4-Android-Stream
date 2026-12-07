param([string]$Harness = (Join-Path $PSScriptRoot '../AndroidAIHarness'))
$ErrorActionPreference = 'Stop'
$source = (Resolve-Path "$Harness/references/BigMoeOnEdge").Path
& docker run --rm --platform linux/amd64 -v "${source}:/src:ro" -v "${PSScriptRoot}:/project" -v qwen4-hex-build:/cache ghcr.io/snapdragon-toolchain/arm64-android:v0.8 bash /project/build-hexagon.sh
if ($LASTEXITCODE) { throw 'Hexagon build failed' }
