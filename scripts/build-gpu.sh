#!/usr/bin/env bash
# Build the vendor-neutral GPU backend (NVIDIA CUDA + MUSA).
#
# The result is one executable file: all code and PTX are linked in, but the OS
# provides glibc and the GPU vendor driver (libcuda.so / libmusa.so) at runtime.
# A fully static GPU binary is impossible without embedding the driver.
#
# To enable the MUSA cubin, first run: ./scripts/gen_musa_cubin.sh
set -euo pipefail
cd "$(dirname "$0")/.."
cargo build --release --features gpu "$@"

mkdir -p dist
install -m 755 target/release/mforge dist/mforge-gpu
echo
if command -v file >/dev/null 2>&1; then file dist/mforge-gpu; fi
if command -v ldd >/dev/null 2>&1; then ldd dist/mforge-gpu | head -6 || true; fi
ls -lh dist/mforge-gpu
echo "built target/release/mforge with GPU support (NVIDIA libcuda + MUSA libmusa)"
