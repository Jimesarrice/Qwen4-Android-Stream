param(
    [Parameter(Mandatory, Position=0)][ValidateSet('install','plan','serve','baseline','npu','npu-wide','hybrid','stop')][string]$Action,
    [string]$Sdk = $env:ANDROID_HOME,
    [string]$Models = (Join-Path $PSScriptRoot 'models')
)
$ErrorActionPreference = 'Stop'
if (!$Sdk) { $Sdk = 'D:\Program Files\Android\Sdk' }
$adb = Join-Path $Sdk 'platform-tools/adb.exe'
$remote = '/data/local/tmp/qwen4-stream'
$manifest = Get-Content -Raw (Join-Path $PSScriptRoot model.json) | ConvertFrom-Json
$first = Split-Path -Leaf $manifest[0].Path
function Invoke-Adb {
    & $adb @args
    if ($LASTEXITCODE) { throw "adb failed ($LASTEXITCODE)" }
}
if ($Action -eq 'install') {
    Invoke-Adb shell "mkdir -p $remote/models"
    # Refuse to replace executable mappings while a server in this directory is live.
    Invoke-Adb shell ('for p in $(pidof libbmoe-server.so); do [ "$(readlink /proc/$p/exe)" != ' + "$remote/libbmoe-server.so" + ' ] || { echo "Stop this server before installing"; exit 1; }; done; exit 0')
    foreach ($entry in $manifest) {
        $name = Split-Path -Leaf $entry.Path
        $target = "$remote/models/$name"
        & $adb shell "test -f $target"
        if ($LASTEXITCODE -ne 0) {
            $source = Get-Item (Join-Path $Models $name)
            if ($source.Length -ne $entry.Size) { throw "Incorrect model length: $source" }
            Invoke-Adb push $source.FullName "$target.partial"
            $digest = Invoke-Adb shell "sha256sum $target.partial"
            if (($digest -split '\s+')[0] -ne $entry.Sha256) { throw "Checksum mismatch: $target.partial" }
            Invoke-Adb shell "mv $target.partial $target"
        } else {
            $digest = Invoke-Adb shell "sha256sum $target"
            if (($digest -split '\s+')[0] -ne $entry.Sha256) { throw "Existing model checksum mismatch: $target" }
        }
    }
    Invoke-Adb push "$PSScriptRoot/dist/arm64-v8a/." "$remote/"
    Invoke-Adb shell "chmod 755 $remote/qwen4-stream $remote/libbmoe-server.so"
} elseif ($Action -eq 'stop') {
    Invoke-Adb shell ('for p in $(pidof libbmoe-server.so); do if [ "$(readlink /proc/$p/exe)" = ' + "$remote/libbmoe-server.so" + ' ]; then kill "$p"; fi; done')
} else {
    $command = if ($Action -eq 'plan') { 'plan' } else { 'serve' }
    $flag = if ($Action -eq 'baseline') { ' --baseline' } elseif ($Action -in 'npu','npu-wide','hybrid') { " --$Action" } else { '' }
    Invoke-Adb shell "cd $remote && export LD_LIBRARY_PATH=$remote && exec ./qwen4-stream $command models/$first$flag"
}

