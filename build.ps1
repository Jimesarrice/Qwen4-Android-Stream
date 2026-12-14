param([string]$Sdk = $env:ANDROID_HOME, [string]$Harness = (Join-Path $PSScriptRoot '../AndroidAIHarness'), [int]$Jobs = 12, [switch]$ProfileApkNpu, [switch]$Sm8850OpenMp)
$ErrorActionPreference = 'Stop'
if (!$Sdk) { $Sdk = 'D:\Program Files\Android\Sdk' }
$ndk = Join-Path $Sdk 'ndk/27.0.12077973'
$cmake = Join-Path $Sdk 'cmake/3.22.1/bin/cmake.exe'
$toolchain = Join-Path $ndk 'toolchains/llvm/prebuilt/windows-x86_64'
$build = Join-Path $PSScriptRoot build-native
$out = Join-Path $PSScriptRoot 'dist/arm64-v8a'
& $cmake -S "$Harness/references/BigMoeOnEdge" -B $build -G Ninja "-DQ4_PROFILE_APK_NPU=$($ProfileApkNpu.IsPresent)" "-DQ4_GLSLC=$ndk/shader-tools/windows-x86_64/glslc.exe" "-DCMAKE_MAKE_PROGRAM=$Sdk/cmake/3.22.1/bin/ninja.exe" `
  "-DCMAKE_TOOLCHAIN_FILE=$ndk/build/cmake/android.toolchain.cmake" "-DCMAKE_PROJECT_INCLUDE=$PSScriptRoot/qwen4.cmake" `
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-29 -DANDROID_STL=c++_shared -DCMAKE_BUILD_TYPE=Release `
  '-DCMAKE_CXX_STANDARD_LIBRARIES=-latomic -lm -lc++_shared' '-DCMAKE_SHARED_LINKER_FLAGS=-Wl,-z,max-page-size=16384' `
  '-DCMAKE_MODULE_LINKER_FLAGS=-Wl,-z,max-page-size=16384' '-DCMAKE_EXE_LINKER_FLAGS=-Wl,-z,max-page-size=16384' `
  -DBMOE_BUILD_SERVER=ON -DBMOE_BUILD_CLI=OFF -DBMOE_BUILD_TESTS=OFF -DBMOE_BUILD_TOOLS=OFF -DBMOE_BUILD_DESKTOP=OFF `
  "-DQ4_SM8850_OPENMP=$($Sm8850OpenMp.IsPresent)" -DBMOE_BACKEND_MODULES=ON -DBMOE_ANDROID_HOST_APP=ON -DGGML_NATIVE=OFF -DGGML_OPENCL=OFF -DGGML_OPENMP=OFF -DGGML_VULKAN=OFF
if ($LASTEXITCODE) { throw 'CMake configuration failed' }
& $cmake --build $build --target bmoe-server qwen4-stream qwen4-service -j $Jobs
if ($LASTEXITCODE) { throw 'NDK build failed' }
$appLib = Join-Path $PSScriptRoot 'dist/app/libqwen4-service.so'
New-Item -ItemType Directory -Force (Split-Path $appLib) | Out-Null
Copy-Item "$build/app/libqwen4-service.so" $appLib -Force
& "$toolchain/bin/llvm-strip.exe" --strip-unneeded $appLib
if ($LASTEXITCODE) { throw 'strip failed for the Android service' }
New-Item -ItemType Directory -Force $out | Out-Null
$server = Get-Item "$build/bin/bmoe-server"
Copy-Item $server.FullName "$out/libbmoe-server.so" -Force
Copy-Item "$($server.DirectoryName)/*.so" $out -Force
Copy-Item "$build/bin/qwen4-stream" $out -Force
Copy-Item "$toolchain/sysroot/usr/lib/aarch64-linux-android/libc++_shared.so" $out -Force
Get-ChildItem $out -File | ForEach-Object {
    & "$toolchain/bin/llvm-strip.exe" --strip-unneeded $_.FullName
    if ($LASTEXITCODE) { throw "strip failed for $_" }
}
Copy-Item "$Harness/engine/bmoe/src/main/assets/bmoe/*.txt" (Split-Path $out) -Force


