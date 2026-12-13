#!/bin/sh
# Fastest edit-test cycle: opt-level 3, no LTO, 16 codegen units, incremental.
# Do NOT ship this binary; shipping uses scripts/build-release.sh (fat LTO).
set -eu
cd "$(dirname "$0")/.."
export CARGO_HOME="$PWD/.toolchain/cargo"
export RUSTUP_HOME="$PWD/.toolchain/rustup"
export PATH="$PWD/.toolchain/cargo/bin:$PATH"
export RUSTFLAGS="-C target-cpu=x86-64-v3 -C panic=abort -C relocation-model=static -C link-arg=-no-pie -C strip=symbols"
exec cargo build --profile fast "$@"
