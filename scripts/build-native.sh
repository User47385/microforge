#!/usr/bin/env bash
# Build with host-specific AVX/AVX2 code generation.  Do NOT copy this binary
# to machines with a different CPU generation.
set -euo pipefail
cd "$(dirname "$0")/.."
RUSTFLAGS="-C target-cpu=native" cargo build --release "$@"
echo "built target/release/mforge with -C target-cpu=native"
