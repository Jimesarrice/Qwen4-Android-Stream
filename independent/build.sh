set -eu
cd /work
build_dir=${QSTREAM_BUILD_DIR:-build}
mkdir -p "$build_dir"
cd "$build_dir"
sdk=$HEXAGON_SDK_ROOT
hex=$HEXAGON_TOOLS_ROOT/Tools
inc="-I. -I$sdk/incs -I$sdk/incs/stddef"
"$sdk/ipc/fastrpc/qaic/bin/qaic" $inc ../qstream.idl
dsp="$hex/bin/hexagon-clang"
pool="$sdk/libs/worker_pool"
for rev in 73 75 79 81; do
    qurt="$sdk/rtos/qurt/computev$rev/include"
    includes="$inc -I$pool/inc -I$qurt/qurt -I$qurt/qube"
    mkdir -p "v$rev"
    "$hex/bin/hexagon-clang++" -O2 "-mv$rev" -fPIC $includes -c "$pool/src/worker_pool.cpp" -o "v$rev/pool.o"
    $dsp "-mv$rev" -mhmx -mhvx -mhvx-length=128B -O3 -fPIC $includes -shared \
        -Wl,-soname,libqstream_skel.so ../experts.c ../hmx.c qstream_skel.c "v$rev/pool.o" \
        -o "v$rev/libqstream_skel.so" -lm
done
cp v81/libqstream_skel.so .
arm="$ANDROID_NDK_ROOT/toolchains/llvm/prebuilt/linux-x86_64/bin"
"$arm/aarch64-linux-android29-clang" -O3 $inc ../probe.c qstream_stub.c -L"$sdk/ipc/fastrpc/remote/ship/android_aarch64" -lcdsprpc -lm -o qstream-probe
"$arm/aarch64-linux-android29-clang" -O2 $inc -c qstream_stub.c -o stub.o
"$arm/aarch64-linux-android29-clang++" -O3 -ffp-contract=fast -march=armv8.2-a+dotprod+fp16 -fopenmp -static-openmp -static-libstdc++ $inc ../engine.cpp stub.o -L"$sdk/ipc/fastrpc/remote/ship/android_aarch64" -lcdsprpc -ldl -o qstream.next
mv -f qstream.next qstream
"$arm/aarch64-linux-android29-clang++" -O3 -ffp-contract=fast -march=armv8.2-a+dotprod+fp16 -fopenmp -static-openmp -static-libstdc++ $inc ../candidate-check.cpp stub.o -L"$sdk/ipc/fastrpc/remote/ship/android_aarch64" -lcdsprpc -ldl -o candidate-check
"$arm/aarch64-linux-android29-clang++" -O3 -march=armv8.2-a+dotprod+fp16 -fopenmp -static-openmp -static-libstdc++ $inc ../hmx-check.cpp stub.o -L"$sdk/ipc/fastrpc/remote/ship/android_aarch64" -lcdsprpc -ldl -o hmx-check
"$arm/aarch64-linux-android29-clang++" -O3 -march=armv8.2-a+fp16 -static-libstdc++ ../pack.cpp -o qstream-pack
"$arm/aarch64-linux-android29-clang++" -O3 -march=armv8.2-a+fp16 -static-libstdc++ $inc ../group-check.cpp stub.o -L"$sdk/ipc/fastrpc/remote/ship/android_aarch64" -lcdsprpc -o group-check
"$arm/aarch64-linux-android29-clang++" -O3 -march=armv8.2-a+fp16 -static-libstdc++ $inc ../expert-rows-check.cpp stub.o -L"$sdk/ipc/fastrpc/remote/ship/android_aarch64" -lcdsprpc -o expert-rows-check
