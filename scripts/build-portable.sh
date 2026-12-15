#!/usr/bin/env bash
# Build a static-glibc release binary for older cloud GPU containers.
# Usage: ./scripts/build-portable.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export CARGO_HOME="${CARGO_HOME:-$PWD/.toolchain/cargo}"
export RUSTUP_HOME="${RUSTUP_HOME:-$PWD/.toolchain/rustup}"
export PATH="$CARGO_HOME/bin:$PATH"
RUSTFLAGS='-C target-feature=+crt-static' cargo build --release --target x86_64-unknown-linux-gnu
echo "portable: target/x86_64-unknown-linux-gnu/release/mforge"
