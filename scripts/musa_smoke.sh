#!/usr/bin/env bash
# Smoke test on a machine that actually has a Moore Threads MUSA GPU.
# Requires: ./scripts/gen_musa_cubin.sh && cargo build --release --features gpu
set -euo pipefail
cd "$(dirname "$0")/.."

BIN="${BIN:-./dist/mforge-gpu}"
GPU="${GPU:-0}"
CKPT="${CKPT:-runs/musa_smoke.ckpt}"

if [[ ! -x "$BIN" ]]; then
  echo "missing $BIN; run: ./scripts/gen_musa_cubin.sh && ./scripts/build-gpu.sh" >&2
  exit 1
fi

echo "[gpu-smoke:musa] device probe"
"$BIN" info --device "musa:$GPU"
if ! "$BIN" info --device "musa:$GPU" | grep -q "可用设备: MUSA"; then
  echo "[gpu-smoke:musa] FAILED: MUSA device unavailable" >&2
  exit 1
fi

echo "[gpu-smoke:musa] train on musa:$GPU"
"$BIN" train \
  --data data/circle.bin --ckpt "$CKPT" \
  --hidden 32,32 --epochs 20 --lr 0.05 \
  --round-samples 64 --save-every 10 --log-every 100 \
  --device "musa:$GPU"

echo "[gpu-smoke:musa] evaluate on musa:$GPU"
"$BIN" run --ckpt "$CKPT" --data data/circle.bin --device "musa:$GPU"

echo "[gpu-smoke:musa] PASS"
