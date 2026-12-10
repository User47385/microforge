#!/usr/bin/env bash
# Smoke test on a machine that actually has an NVIDIA GPU.
# Requires: cargo build --release --features gpu
set -euo pipefail
cd "$(dirname "$0")/.."

BIN="${BIN:-./dist/mforge-gpu}"
GPU="${GPU:-0}"
CKPT="${CKPT:-runs/gpu_smoke.ckpt}"

if [[ ! -x "$BIN" ]]; then
  echo "missing $BIN; run: ./scripts/build-gpu.sh" >&2
  exit 1
fi

echo "[gpu-smoke:nvidia] device probe"
"$BIN" info --device "cuda:$GPU"
if ! "$BIN" info --device "cuda:$GPU" | grep -q "可用设备: CUDA"; then
  echo "[gpu-smoke:nvidia] FAILED: NVIDIA device unavailable" >&2
  exit 1
fi

echo "[gpu-smoke:nvidia] train on cuda:$GPU"
"$BIN" train \
  --data data/circle.bin --ckpt "$CKPT" \
  --hidden 32,32 --epochs 20 --lr 0.05 \
  --round-samples 64 --save-every 10 --log-every 100 \
  --device "cuda:$GPU"

echo "[gpu-smoke:nvidia] evaluate on cuda:$GPU"
"$BIN" run --ckpt "$CKPT" --data data/circle.bin --device "cuda:$GPU"

echo "[gpu-smoke:nvidia] PASS"
