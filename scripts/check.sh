#!/bin/sh
# Fast syntax/type check without linking.
set -eu
cd "$(dirname "$0")/.."
export CARGO_HOME="$PWD/.toolchain/cargo"
export RUSTUP_HOME="$PWD/.toolchain/rustup"
export PATH="$PWD/.toolchain/cargo/bin:$PATH"
exec cargo check --profile quick "$@"
