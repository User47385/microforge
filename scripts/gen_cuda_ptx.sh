#!/usr/bin/env bash
# Regenerate the embedded PTX variants from src/gpu/kernel.cu.
# Requires CUDA Toolkit 12.4+ (nvcc).  Runtime does NOT need nvcc.
set -euo pipefail
cd "$(dirname "$0")/.."

if ! command -v nvcc >/dev/null 2>&1; then
  echo "nvcc not found; install CUDA Toolkit 12.4+ to regenerate PTX" >&2
  exit 1
fi

for pair in "52 compute_52" "60 compute_60" "70 compute_70" "75 compute_75" \
            "80 compute_80" "86 compute_86" "89 compute_89" "90 compute_90"; do
  set -- $pair
  out="src/gpu/ptx/mlp_sm$1.ptx"
  echo "nvcc -> $out"
  nvcc -ptx -arch="$2" -o "$out" src/gpu/kernel.cu
done
echo "PTX regenerated. Rebuild with --features gpu."
