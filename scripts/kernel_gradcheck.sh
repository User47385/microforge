#!/usr/bin/env bash
# Compile the CUDA kernel source as plain C++ (with tiny CUDA shims) and check
# its analytic gradients against finite differences.  This validates the kernel
# math without needing a GPU.
set -euo pipefail
cd "$(dirname "$0")/.."
CXX="${CXX:-g++}"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
"$CXX" -O2 -std=c++17 scripts/kernel_gradcheck.cpp -o "$TMP/kernel_gradcheck"
"$TMP/kernel_gradcheck"
