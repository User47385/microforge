#!/usr/bin/env bash
# Build a fully static, single-file Linux executable (musl).
#
#   ./scripts/build-single.sh          # host architecture
#   TARGET=x86_64-unknown-linux-musl ./scripts/build-single.sh
#
# Output: dist/mforge (host) and dist/mforge-<target>.
# The binary has no shared-library dependencies at all (ldd says "not a
# dynamic executable").  The GPU backend is intentionally rejected here: libcuda/libmusa are
# driver shared libraries loaded with dlopen, and static musl does not support
# dlopen.  Use scripts/build-gpu.sh for the GPU build.
set -euo pipefail
cd "$(dirname "$0")/.."

HOST="$(rustc -vV | sed -n 's/^host: //p')"
case "$HOST" in
  *-linux-gnu) HOST_MUSL="${HOST%-gnu}-musl" ;;
  *-linux-musl) HOST_MUSL="$HOST" ;;
  *)
    echo "unsupported host $HOST (need a Linux glibc/musl host)" >&2
    exit 1
    ;;
esac

for arg in "$@"; do
  case "$arg" in
    *gpu*) echo "--features gpu cannot be part of a fully static binary (dlopen); use scripts/build-gpu.sh" >&2; exit 1 ;;
  esac
done

TARGET="${TARGET:-$HOST_MUSL}"
case "$TARGET" in
  *-linux-musl) ;;
  *)
    echo "TARGET must be a *-linux-musl triple (got $TARGET)" >&2
    exit 1
    ;;
esac

if ! rustup target list --installed 2>/dev/null | grep -qx "$TARGET"; then
  echo "target $TARGET is not installed; run: rustup target add $TARGET" >&2
  exit 1
fi

echo "[static] target=$TARGET profile=release-static"
cargo build --profile release-static --target "$TARGET" "$@"

SRC="target/$TARGET/release-static/mforge"
mkdir -p dist
if [[ "$TARGET" == "$HOST_MUSL" ]]; then
  OUT="dist/mforge"
else
  OUT="dist/mforge-$TARGET"
fi
install -m 755 "$SRC" "$OUT"

echo
if command -v file >/dev/null 2>&1; then file "$OUT"; fi
if command -v ldd >/dev/null 2>&1; then ldd "$OUT" 2>&1 | head -3 || true; fi
ls -lh "$OUT" | sed 's/^/  /'
if command -v sha256sum >/dev/null 2>&1; then sha256sum "$OUT" | sed 's/^/  sha256 /'; fi
echo "[static] done: $OUT"
