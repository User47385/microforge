#!/usr/bin/env bash
# End-to-end cluster smoke test:
#   master + 2 workers, train, SIGKILL one worker mid-run, verify the master
#   still finishes and writes a checkpoint.
#
# Usage: ./scripts/cluster_smoke.sh [PORT]
set -euo pipefail
cd "$(dirname "$0")/.."

BIN="${BIN:-./target/release/mforge}"
PORT="${1:-${PORT:-17890}}"
DATA="${DATA:-data/circle.bin}"
CKPT="${CKPT:-runs/smoke.ckpt}"
TOKEN="${TOKEN:-smoke-token}"
EPOCHS="${EPOCHS:-300}"
LOG_DIR="runs/logs"
mkdir -p "$LOG_DIR"

if [[ ! -x "$BIN" ]]; then
  echo "missing $BIN; run: cargo build --release" >&2
  exit 1
fi

rm -f "$CKPT" "$LOG_DIR/smoke_master.log" "$LOG_DIR/smoke_a.log" "$LOG_DIR/smoke_b.log"

PIDS=()
cleanup() {
  for p in "${PIDS[@]:-}"; do
    kill "$p" 2>/dev/null || true
  done
}
trap cleanup EXIT

echo "[smoke] master on 127.0.0.1:$PORT"
"$BIN" serve \
  --data "$DATA" --ckpt "$CKPT" \
  --hidden 128,128 --epochs "$EPOCHS" --lr 0.02 \
  --round-samples 256 --lanes 1 \
  --bind "127.0.0.1:$PORT" --token "$TOKEN" \
  --timeout-ms 700 --save-every 100 --log-every 50 \
  --wait-workers 2 --wait-secs 20 \
  > "$LOG_DIR/smoke_master.log" 2>&1 &
MPID=$!
PIDS+=("$MPID")
sleep 0.4

echo "[smoke] worker a"
"$BIN" worker --master "127.0.0.1:$PORT" --id smoke-a --lanes 2 --token "$TOKEN" \
  > "$LOG_DIR/smoke_a.log" 2>&1 &
W1=$!
PIDS+=("$W1")

echo "[smoke] worker b"
"$BIN" worker --master "127.0.0.1:$PORT" --id smoke-b --lanes 2 --token "$TOKEN" \
  > "$LOG_DIR/smoke_b.log" 2>&1 &
W2=$!
PIDS+=("$W2")

# Wait until both workers joined, then kill b while it is busy.
for _ in $(seq 1 100); do
  if grep -q "开始分布式训练" "$LOG_DIR/smoke_master.log" 2>/dev/null; then
    break
  fi
  sleep 0.1
done
sleep 1.2
echo "[smoke] SIGKILL worker b (pid $W2)"
kill -9 "$W2" 2>/dev/null || true

if ! wait "$MPID"; then
  echo "[smoke] FAILED: master exited non-zero" >&2
  tail -30 "$LOG_DIR/smoke_master.log" >&2
  exit 1
fi

# Worker a should have been told to shut down.
wait "$W1" 2>/dev/null || true

if [[ ! -f "$CKPT" ]]; then
  echo "[smoke] FAILED: no checkpoint written" >&2
  exit 1
fi
if ! grep -q "分布式训练完成" "$LOG_DIR/smoke_master.log"; then
  echo "[smoke] FAILED: no completion line" >&2
  tail -30 "$LOG_DIR/smoke_master.log" >&2
  exit 1
fi

echo "[smoke] PASS"
echo "  master: $LOG_DIR/smoke_master.log"
echo "  worker: $LOG_DIR/smoke_a.log"
echo "  ckpt:   $CKPT"
"$BIN" inspect --data "$DATA" | head -6
"$BIN" run --ckpt "$CKPT" --data "$DATA" | head -4
