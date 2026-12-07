param(
    [string]$Sdk = $env:ANDROID_HOME,
    [string]$SigningKey = (Join-Path $env:USERPROFILE '.android/debug.keystore')
)
$ErrorActionPreference = 'Stop'
if (!$Sdk) { $Sdk = 'D:\Program Files\Android\Sdk' }
$root = $PSScriptRoot
$engine = Split-Path $root
$tools = Join-Path $Sdk 'build-tools/36.0.0'
$platform = Join-Path $Sdk 'platforms/android-36/android.jar'
$work = Join-Path $root 'build'
$native = Join-Path $engine 'dist/arm64-v8a'
$out = Join-Path $root 'dist/Qwen4-Stream-Chat-arm64.apk'

function Invoke-Checked {
    $program = $args[0]
    $arguments = $args[1..($args.Count - 1)]
    & $program @arguments
    if ($LASTEXITCODE) { throw "$Program failed ($LASTEXITCODE)" }
}

New-Item -Force -ItemType Directory "$work/classes", "$work/dex", "$root/dist" | Out-Null
Invoke-Checked "$tools/aapt2.exe" compile --dir "$root/res" -o "$work/resources.zip"
Invoke-Checked "$tools/aapt2.exe" link -I $platform --manifest "$root/AndroidManifest.xml" -o "$work/resources.apk" "$work/resources.zip"
$sources = @(Get-ChildItem "$root/src" -Filter '*.java' -Recurse | ForEach-Object FullName)
Invoke-Checked javac --release 11 -encoding UTF-8 -classpath $platform -d "$work/classes" @sources
$classes = @(Get-ChildItem "$work/classes" -Filter '*.class' -Recurse | ForEach-Object FullName)
Invoke-Checked "$tools/d8.bat" --lib $platform --min-api 29 --output "$work/dex" @classes
Invoke-Checked python "$root/package.py" $engine $work $native
Invoke-Checked "$tools/zipalign.exe" -f -P 16 4 "$work/unsigned.apk" "$work/aligned.apk"
Invoke-Checked "$tools/apksigner.bat" sign --ks $SigningKey --ks-pass pass:android --key-pass pass:android --ks-key-alias androiddebugkey --v4-signing-enabled false --out $out "$work/aligned.apk"
Invoke-Checked "$tools/apksigner.bat" verify --verbose $out
Get-Item $out | Select-Object FullName, Length
