#!/usr/bin/env bash
# Generate the MUSA device binary (cubin) from src/gpu/kernel.cu.
#
# Requires the Moore Threads MUSA SDK (mcc).  The kernel is plain CUDA C, so
# the same source compiles for both NVIDIA (nvcc -> PTX) and MUSA (mcc -> cubin).
#
# The result is embedded into the binary at the next `--features gpu` build
# (build.rs detects src/gpu/kernel_musa/mlp.cubin).  Runtime does NOT need mcc.
set -euo pipefail
cd "$(dirname "$0")/.."

if ! command -v mcc >/dev/null 2>&1; then
  echo "mcc not found; install the Moore Threads MUSA SDK to generate the cubin" >&2
  exit 1
fi

mkdir -p src/gpu/kernel_musa
out="src/gpu/kernel_musa/mlp.cubin"
echo "mcc -> $out"
# `-cubin` (or `--fatbin`) emits a loadable device binary; adjust the target
# architecture flag (e.g. `--march=...`) for your specific MUSA GPU if needed.
mcc -cubin -o "$out" src/gpu/kernel.cu

echo "MUSA cubin generated. Rebuild with --features gpu."
