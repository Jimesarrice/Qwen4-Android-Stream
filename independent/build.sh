#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
out=${QSTREAM_BUILD_DIR:-$root/build}
[[ "$out" = /* ]] || out="$root/$out"
sdk=${HEXAGON_SDK_ROOT:-/opt/hexagon/6.7.0.0}
tools=${HEXAGON_TOOLS_ROOT:-$sdk/tools/HEXAGON_Tools/19.0.04}
hex="$tools/Tools"
[[ -x "$tools/bin/hexagon-clang" ]] && hex="$tools"
ndk=${ANDROID_NDK_ROOT:-/opt/android-ndk-r29}
arm="$ndk/toolchains/llvm/prebuilt/linux-x86_64/bin"
for required in "$sdk/ipc/fastrpc/qaic/bin/qaic" "$hex/bin/hexagon-clang" "$arm/aarch64-linux-android29-clang++"; do
    [[ -x "$required" ]] || { echo "Missing tool: $required" >&2; exit 1; }
done
mkdir -p "$out"
cd "$out"
inc=(-I. "-I$root" "-I$sdk/incs" "-I$sdk/incs/stddef")
"$sdk/ipc/fastrpc/qaic/bin/qaic" "${inc[@]}" "$root/qstream.idl"
# Match measured v81 kernels. Legacy builds gate these features.
read -r -a defs <<< "${QSTREAM_DSP_DEFS:--DQSTREAM_GQA_ASYNC=1 -DQSTREAM_GQA_UDMA_GATHER=1}"
profile=()
if [[ "${QSTREAM_PROFILE_STAGES:-0}" = 1 ]]; then
    profile=(-DQSTREAM_PROFILE_STAGES=1)
    defs+=("${profile[@]}")
fi
pool="$sdk/libs/worker_pool"
for rev in 73 75 79 81; do
    qurt="$sdk/rtos/qurt/computev$rev/include"
    includes=("${inc[@]}" "-I$pool/inc" "-I$qurt/qurt" "-I$qurt/qube")
    mkdir -p "v$rev"
    "$hex/bin/hexagon-clang++" -O2 "-mv$rev" -fPIC "${includes[@]}" -c "$pool/src/worker_pool.cpp" -o "v$rev/pool.o"
    "$hex/bin/hexagon-clang" "-mv$rev" "${defs[@]}" -mhmx -mhvx -mhvx-length=128B -O3 -fPIC "${includes[@]}" -shared \
        -Wl,-soname,libqstream_skel.so "$root/experts.c" "$root/hmx.c" qstream_skel.c "v$rev/pool.o" \
        -o "v$rev/libqstream_skel.so" -lm
done
# run.py explicitly selects v<arch>/. Root copy supports older tools.
cp v81/libqstream_skel.so .
link=("-L$sdk/ipc/fastrpc/remote/ship/android_aarch64" -lcdsprpc)
"$arm/aarch64-linux-android29-clang" -O3 "${inc[@]}" "$root/probe.c" qstream_stub.c "${link[@]}" -lm -o qstream-probe
"$arm/aarch64-linux-android29-clang" -O2 "${inc[@]}" -c qstream_stub.c -o stub.o
cxx="$arm/aarch64-linux-android29-clang++"
flags=(-O3 -ffp-contract=fast -march=armv8.2-a+dotprod+fp16 -fopenmp -static-openmp -static-libstdc++)
"$cxx" "${flags[@]}" "${profile[@]}" "${inc[@]}" "$root/engine.cpp" stub.o "${link[@]}" -ldl -o qstream.next
mv -f qstream.next qstream
for check in candidate-check hmx-check group-check expert-rows-check; do
    "$cxx" "${flags[@]}" "${inc[@]}" "$root/$check.cpp" stub.o "${link[@]}" -ldl -o "$check"
done
"$cxx" -O3 -march=armv8.2-a+fp16 -static-libstdc++ "$root/pack.cpp" -o qstream-pack
"$cxx" "${flags[@]}" "$root/gqa-two-check.cpp" -o gqa-two-check
sha256sum qstream qstream-pack v*/libqstream_skel.so > BUILD-SHA256SUMS
echo "Build complete: $out"
