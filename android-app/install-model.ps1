param(
    [string]$Sdk = $env:ANDROID_HOME,
    [string]$Models = (Join-Path (Split-Path $PSScriptRoot) 'models'),
    [string]$Device,
    [switch]$MiniCPM
)
$ErrorActionPreference = 'Stop'
if (!$Sdk) { $Sdk = 'D:\Program Files\Android\Sdk' }
$adb = Join-Path $Sdk 'platform-tools/adb.exe'
$selector = if ($Device) { @('-s', $Device) } else { @() }
$package = 'dev.qwen4.streamchat'
$dest = "/sdcard/Android/data/$package/files/models"
$catalog = if ($MiniCPM) { 'minicpm.json' } else { 'model.json' }
if ($MiniCPM) {
    $dest += '/minicpm'
    if (!$PSBoundParameters.ContainsKey('Models')) { $Models = Join-Path $Models 'minicpm' }
}
$manifest = Get-Content -Raw (Join-Path (Split-Path $PSScriptRoot) $catalog) | ConvertFrom-Json

function Invoke-Adb {
    & $adb @selector @args
    if ($LASTEXITCODE) { throw "adb failed ($LASTEXITCODE)" }
}

Invoke-Adb shell "pm path $package | grep -q '^package:'"
Invoke-Adb shell "test -d $dest || { echo 'Open the app and select the target model to prepare its directory'; exit 1; }"
foreach ($entry in $manifest) {
    $name = Split-Path -Leaf $entry.Path
    $target = "$dest/$name"
    $pending = "$target.adb-partial"
    $seed = "/data/local/tmp/qwen4-stream/models/$name"
    & $adb @selector shell "test -f $target"
    if (!$LASTEXITCODE) {
        $checksum = Invoke-Adb shell "sha256sum $target"
        if (($checksum -split '\s+')[0] -eq $entry.Sha256) {
            Write-Host "$name verified"
            continue
        }
        throw "Existing model checksum mismatch: $target"
    }
    Write-Host "Installing $name"
    try {
        & $adb @selector shell "test -f $seed"
        if (!$LASTEXITCODE) {
            Invoke-Adb shell "cp $seed $pending"
        } else {
            $local = Get-Item (Join-Path $Models $name)
            if ($local.Length -ne $entry.Size) { throw "Incorrect shard length: $local" }
            Invoke-Adb push $local.FullName $pending
        }
        $checksum = Invoke-Adb shell "sha256sum $pending"
        if (($checksum -split '\s+')[0] -ne $entry.Sha256) { throw "Checksum mismatch: $name" }
        Invoke-Adb shell "mv $pending $target"
    } finally {
        Invoke-Adb shell "rm -f $pending"
    }
}
Write-Host 'Both verified shards are ready. Reopen the app.'
