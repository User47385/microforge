# microforge v1.0.0 (Pre-release)

GPU-resident training optimizations for 1.7B Transformer LM (d2048 / 16 heads / 32 layers / d_ff 5632,
batch 8 × seq 256), plus the existing CPU, GGUF, Ctrl+C auto-save and text-training features.

## Highlights

- **MUSA (MTT S4000, tested):** 1.7B training reached **2100 tok/s** (5-step average, synthetic corpus)
  from the same-card 988 tok/s baseline. Device-resident forward + backward, BF16 linear/attention,
  BF16 activation conversion cache, vectorized BF16 AdamW, sumsq cap, parallel host embedding.
- **CUDA (RTX 3080 Ti 12GB, tested):** ported device forward/backward, `xin`/`xmid` caches, device
  RMSNorm backward kernels, vectorized BF16 AdamW, sumsq cap. `cuda-check` and `resident-check`
  (`MFO_DEV_LAYERS=0/1`) pass; tiny device-layer `dparam` 3.7e-9. Small model (d256/4 layers)
  loss matches the legacy path epoch-for-epoch.
- **ROCm/HIP:** the same first-batch port is compiled but **not yet run on AMD hardware**.
- 101 Rust tests pass (`cargo test --release`).

## Known limits (read before using)

- The 5000 tok/s target was **not reached**. Measured BF16 GEMM peak is 57.2T (muBLAS); 5000 requires
  ~50T effective and leaves essentially no budget for attention/optimizer. WMMA baseline 5.77T;
  best MUTLASS config tested 32.48T; mublasLt BF16 unsupported, FP16 41.3T.
- CUDA/HIP **BF16 GEMM and packed attention are not ported yet**; those backends currently run FP32
  linear/attention. CUDA/HIP BF16 weight copies and AdamW `wb` writeback are also pending.
- 12GB RTX 3080 Ti cannot run 1.7B resident training; CUDA validation used small models. 1.7B
  validation needs ≥24–48GB VRAM.
- Linux GPU binaries need the vendor driver at runtime (`libcuda` / `libhip` / `libmusa`); the musl
  single-file build is CPU-only by design.
- Aarch64 artifacts were not rebuilt in this release (x86-64 Linux and x86-64 Windows only).

## Assets

| File | Notes |
|---|---|
| `mforge-linux-x86_64-gpu` | Linux ELF, GPU backend (CUDA/HIP/MUSA via dlopen), dynamic glibc |
| `mforge-linux-x86_64-glibc-static` | Linux ELF, statically linked glibc, GPU backend |
| `mforge-linux-x86_64-musl-cpu` | Fully static musl single file, CPU only (no dlopen/GPU) |
| `mforge-windows-x86_64.exe` | Windows x86-64 PE, static UCRT, no VC++ runtime |
| `mforge-cloud.tar.gz` | Linux portable directory (binary + launcher + lib/data) |
| `mforge-source-v1.0.0.tar.gz` | Source tree at tag `v1.0.0` |
| `SHA256SUMS` | SHA-256 of all assets |

Verify Linux binaries:

```sh
sha256sum -c SHA256SUMS
ldd ./mforge-linux-x86_64-gpu     # vendor GPU libraries are dlopen'ed at runtime
./mforge-linux-x86_64-musl-cpu --no-admin version
```

Build verification on the release host:

```sh
cargo test --release
# Linux GPU release:
./scripts/build-release.sh
# static glibc portable:
./scripts/build-portable.sh
# musl CPU single file:
./scripts/build-single.sh
# Windows (llvm-mingw; add .toolchain/mingw-extra to link libgcc):
RUSTFLAGS="-C target-cpu=x86-64-v3 -C panic=abort -C target-feature=+crt-static -C strip=symbols -C link-arg=-L$PWD/.toolchain/mingw-extra" \
  CARGO_TARGET_X86_64_PC_WINDOWS_GNU_LINKER="$PWD/.toolchain/llvm-mingw-20261117-ucrt-ubuntu-22.04-x86_64/bin/x86_64-w64-mingw32-gcc" \
  cargo build --release --target x86_64-pc-windows-gnu
```

## CUDA verification environment

RTX 3080 Ti 12GB, driver 535.104.05 (CUDA 12.2), no system CUDA toolkit. CUDA 12.2 pip libraries
were used; CAS 12.9 libraries segfault with this driver.

```
nvidia-cuda-nvrtc-cu12==12.2.140
nvidia-cublas-cu12==12.2.5.6
nvidia-cuda-runtime-cu12==12.2.140
MFO_CUDA_LIB_DIR=<...>/nvidia/cublas/lib
MFO_CUDA_INCLUDE=<...>/nvidia/cuda_runtime/include
MFO_NVRTC_LIB=<...>/nvidia/cuda_nvrtc/lib/libnvrtc.so.12
```
