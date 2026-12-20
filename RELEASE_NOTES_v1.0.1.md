# microforge v1.0.1 (patch)

Fixes the interactive-menu crash reported on some hosts and adds model-size
selection by parameter count.

## Fixes

- **Menu GPU probe isolation.** The interactive menu no longer calls vendor
  GPU/OpenCL enumeration in-process. It spawns the same binary with the
  internal `MFO_GPU_PROBE=1` helper, reads the device lines, and falls back to
  a CPU-only status if the child crashes (SIGFPE/SIGSEGV), hangs, or fails.
  This addresses `Floating point exception (core dumped)` after the banner on
  hosts where a vendor OpenCL/driver is broken.
- If the menu still crashes, run `gdb -batch -ex run -ex bt --args ./mforge`
  and report the backtrace; the GPU probe is no longer in the parent path.

## Features

- **`lm-train --params <size>`** derives `d_model / heads / layers / d_ff` from
  the BPE vocabulary for a target parameter count. Units are decimal:
  `K=1000`, `M=1,000,000`, `B=1,000,000,000`; decimals such as `1.5M` work.
  `--params` overrides explicit `--d-model/--heads/--layers/--d-ff`; the
  derived actual parameter count is printed.
- **Interactive menu** now asks for `模型参数量 [K/M/B]` when training a
  Transformer LM. Leave it empty to keep the old manual dimension prompts.
- `train-txt --params` already had these units; its docs now match.

## Validation

- `cargo test --release`: 101 passed.
- Local menu: `MFO_GPU_PROBE=1` child probe works; full menu starts with the
  GPU lines and exits cleanly.
- Menu path with `100K` derived `d_model=64 / heads=1 / layers=2 / d_ff=256`
  (actual ~196,928) and completed 1 step.
- CLI `lm-train --params 100K` derived the same shape and completed 1 step.
- All-platform rebuild: Linux GPU, Linux static-glibc, musl CPU, Windows x86-64.

## Assets

- `mforge-linux-x86_64-gpu`
- `mforge-linux-x86_64-glibc-static`
- `mforge-linux-x86_64-musl-cpu`
- `mforge-windows-x86_64.exe`
- `mforge-cloud.tar.gz`
- `mforge-source-v1.0.1.tar.gz`
- `SHA256SUMS`

The earlier v1.0.0 release and its known limits remain unchanged (5000 tok/s
not reached; CUDA/HIP BF16 GEMM and packed attention are still pending).
