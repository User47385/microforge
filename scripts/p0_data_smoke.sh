#!/usr/bin/env bash
# End-to-end P0 data pipeline smoke:
#   text -> BPE -> dedup -> tokenized u16 shard -> mmap/prefetch sanity
set -euo pipefail
cd "$(dirname "$0")/.."

BIN="${BIN:-./dist/mforge}"
CORPUS="${CORPUS:-data/corpus.txt}"
WORK="${WORK:-runs/p0}"
mkdir -p "$WORK"

echo "[p0] BPE train"
"$BIN" bpe-train --in "$CORPUS" --out "$WORK/corpus.bpe" --vocab "${VOCAB:-512}"

echo "[p0] dedup"
"$BIN" dedup --in "$CORPUS" --out "$WORK/clean.txt" \
  --threshold 0.9 --ngram 5 --hashes 64 --bands 8 --per-line

echo "[p0] tokenize"
"$BIN" tokenize --model "$WORK/corpus.bpe" --in "$WORK/clean.txt" \
  --out "$WORK/corpus.bin" --dtype u16 --per-line

echo "[p0] corpus info"
"$BIN" corpus-info --data "$WORK/corpus.bin" --verify

echo "[p0] PASS"
