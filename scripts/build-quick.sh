#!/bin/sh
# Fast local build: same opt-level as release (3), thin LTO + 16 codegen units.
# Never use this binary for shipping; use scripts/build-release.sh for that.
set -eu
cd "$(dirname "$0")/.."
export CARGO_HOME="$PWD/.toolchain/cargo"
export RUSTUP_HOME="$PWD/.toolchain/rustup"
export PATH="$PWD/.toolchain/cargo/bin:$PATH"
TARGET_CPU="${TARGET_CPU:-x86-64-v3}"
export RUSTFLAGS="-C target-cpu=${TARGET_CPU} -C panic=abort -C relocation-model=static -C link-arg=-no-pie -C strip=symbols"
exec cargo build --profile quick "$@"
