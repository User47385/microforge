#!/usr/bin/env bash
# P0 + P1 end-to-end smoke (CPU):
#   text -> BPE -> dedup -> u16 shard -> Transformer train -> generate
set -euo pipefail
cd "$(dirname "$0")/.."

BIN="${BIN:-./dist/mforge}"
WORK="${WORK:-runs/lm_smoke}"
mkdir -p "$WORK"

if [[ ! -f "$WORK/corpus.bin" ]]; then
  BIN="$BIN" ./scripts/p0_data_smoke.sh
  mkdir -p "$WORK"
  cp runs/p0/corpus.bpe "$WORK/corpus.bpe"
  cp runs/p0/corpus.bin "$WORK/corpus.bin"
fi

echo "[lm] train"
"$BIN" lm-train \
  --bpe "$WORK/corpus.bpe" --data "$WORK/corpus.bin" --ckpt "$WORK/lm.mflm" \
  --d-model 64 --heads 4 --layers 2 --d-ff 128 \
  --seq 16 --max-seq 128 --batch 8 --workers 2 \
  --steps "${STEPS:-120}" --lr 0.001 --warmup 10 --save-every 60 --log-every 20

echo "[lm] generate"
"$BIN" lm-generate --ckpt "$WORK/lm.mflm" --bpe "$WORK/corpus.bpe" \
  --text "the small model" --max-new 24 --temperature 0.7 --top-k 20 --seed 2

echo "[lm] PASS"
