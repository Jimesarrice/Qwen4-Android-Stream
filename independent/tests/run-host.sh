#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
out=${QSTREAM_TEST_DIR:-$root/build-tests}
mkdir -p "$out"
for test in draft-policy-check omp-policy-check platform-policy-check; do
    "${CXX:-clang++}" -std=c++17 -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer \
        -I"$root" "$root/tests/$test.cpp" -o "$out/$test"
    "$out/$test"
done
python3 "$root/tests/check-source.py"
