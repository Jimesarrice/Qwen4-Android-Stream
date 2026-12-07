#!/usr/bin/env bash
# Build the DSP modules from the same llama.cpp revision as the Android server.
set -eu
b=/cache/build
cmake -S /src -B "$b" -G Ninja \
  -DCMAKE_TOOLCHAIN_FILE="$ANDROID_NDK_ROOT/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-29 -DANDROID_STL=c++_shared \
  -DCMAKE_BUILD_TYPE=Release -DBMOE_ANDROID_HOST_APP=ON -DBMOE_BACKEND_MODULES=ON \
  -DBMOE_BUILD_TESTS=OFF -DBMOE_BUILD_DESKTOP=OFF -DBMOE_BUILD_CLI=OFF -DBMOE_BUILD_SERVER=OFF \
  -DGGML_HEXAGON=ON -DHEXAGON_SDK_ROOT="$HEXAGON_SDK_ROOT" -DHEXAGON_TOOLS_ROOT="$HEXAGON_TOOLS_ROOT" \
  -DPREBUILT_LIB_DIR=android_aarch64 -DGGML_OPENMP=OFF -DGGML_NATIVE=OFF
cmake --build "$b" --target ggml-hexagon htp-v73 htp-v75 htp-v79 htp-v81 -j 10
out=/project/dist/arm64-v8a/npu
mkdir -p "$out"
cp "$b/bin/libggml-hexagon.so" "$out/"
"$ANDROID_NDK_ROOT/toolchains/llvm/prebuilt/linux-x86_64/bin/llvm-strip" --strip-unneeded "$out/libggml-hexagon.so"
for v in v73 v75 v79 v81; do
  cp "$b/third_party/llama.cpp/ggml/src/ggml-hexagon/libggml-htp-$v.so" "$out/"
done
