# microforge v2.0.0

Major ROCm/HIP optimization release, plus all-platform rebuilds.

## Highlights

### ROCm/HIP (Radeon PRO W7900D 48GB, ROCm 7.2.4, gfx1100)

- Native resident 1.7B training (`d2048 / 32 heads / 32 layers / d_ff 5632`, actual ~1.68B,
  225 resident tensors, params+grads+Adam ~19.83GB):
  - **batch8×seq256**: 3-step cumulative **2731 tok/s**, steady-state ≈ **3840 tok/s**
    (`fwd≈150ms / bwd≈308ms / opt≈75ms`; gnorm≈20ms, devopt≈53.5ms).
  - **batch16×seq256**: 2-step cumulative **3214 tok/s**, steady-state ≈ **4335 tok/s**
    (VRAM ~94.4%; current fastest configuration).
  - FP32 baseline: 3-step cumulative 1591 tok/s.
  - BF16 loss sequence `8.821630 → 8.722692 → 8.572148` vs FP32
    `8.822468 → 8.721880 → 8.576451` (BF16 rounding only).
- Key ROCm-specific work:
  - `hipblasGemmEx` BF16→F32 output is slow on gfx1100 (10.6T at 2048³, 11.2T at 4096³),
    so BF16 GEMM/attention compute into BF16 output then convert to F32.
  - BF16→BF16 NN reaches **67.2T (2048³)** / **87.0T (4096³)**; TN 52.7T at 4096³.
    PyTorch 4096³ BF16 measured 82.9T and FP16 94.1T, so the GEMM library headroom is small.
  - Forward linear GEMMs (`gemm_nt`) transpose resident BF16 weights to NN (`gemm_nn`).
  - BF16 packed attention: BF16 scores feed softmax/ds directly; BF16 outputs unpack directly
    to F32; softmax/ds process 8 rows per block; pack/unpack are float4/64-bit vectorized.
  - All norm gammas are uploaded once per step (no per-layer H2D queue drain).
  - AdamW skips the unnecessary `wb` read; `wb` is written during the optimizer step.
  - Optional `MFO_ATTN_PROFILE=1` prints attention substage timings.
  - Default: `MFO_HIP_BF16=1` (BF16); `MFO_HIP_BF16=0` falls back to FP32.

### CUDA / MUSA

- CUDA: device forward/backward, caches, BF16 Adam moments, sumsq cap (first batch) — validated
  on RTX 3080 Ti 12GB. CUDA BF16 GEMM/packed attention still FP32 (pending).
- MUSA: 1.7B S4000 batch8 5-step average **2100 tok/s** (baseline 988), unchanged.
- `mforge --no-admin version` now reports plain `microforge 2.0.0` (no longer "(pre-release)").

## Known limits

- **5000 tok/s not reached.** batch16 needs 0.819s/step; measured ≈0.945s. At 87T GEMM the
  41.2 TFLOP/step floor is ≈0.474s; optimizer ≈0.075s; remaining attention/non-GEMM overhead is
  ≈0.43s. Realistic current ceiling on W7900D is **4300–4700 tok/s**.
- batch16 uses ~94.4% of 48GB VRAM; batch8 is the safe default for other 48GB workloads.
- ROCm validation is on W7900D/gfx1100 only; other AMD GPUs and ROCm versions are untested.
- CUDA 3080 Ti 12GB cannot run 1.7B resident training; 1.7B CUDA is untested.
- No activation checkpointing / CPU offload / ZeRO; distributed is minimal data parallel.
- No CI; Windows cross build needs manual `libgcc` search path. aarch64 not rebuilt; macOS unsupported.

## Verification

```bash
cargo test --release          # 101 passed, 1 ignored
./target/release/mforge --no-admin version   # microforge 2.0.0
# ROCm:
MFO_GPU_BACKEND=hip MFO_HIP_ARCH=gfx1100 ./mforge --no-admin hip-check
MFO_GPU_BACKEND=hip MFO_HIP_ARCH=gfx1100 MFO_DEV_LAYERS=0/1 ./mforge --no-admin resident-check
```

## Assets

| File | Notes |
|---|---|
| `mforge-linux-x86_64-gpu` | Linux ELF, GPU (CUDA/HIP/MUSA via dlopen), dynamic glibc |
| `mforge-linux-x86_64-glibc-static` | Linux ELF, static glibc, GPU backend |
| `mforge-linux-x86_64-musl-cpu` | Static musl single file, CPU only |
| `mforge-windows-x86_64.exe` | Windows x86-64 PE, static UCRT |
| `mforge-cloud.tar.gz` | Linux portable package (binary + launcher + lib/data) |
| `mforge-source-v2.0.0.tar.gz` | Source tree at tag `v2.0.0` |
| `SHA256SUMS` | SHA-256 of all assets |

SHA-256 of the binary/package assets:

```
e4aa52554834995d5587cb7f548a92a840df98adb73153115d8830badc07e8bb  mforge-linux-x86_64-gpu
c5af1be2090c268e344a86d94b52d0ce00e8d6652bb16c1078cc144d440fff12  mforge-linux-x86_64-glibc-static
1b4a775f59fdaaadf2945187492073d319b20709b9dfb709a74d430f536d99ea  mforge-linux-x86_64-musl-cpu
b95c0e2fb5d6a8d1a626085ab2afdfd6a475b86d3a0f4d976ee2388a878f365e  mforge-windows-x86_64.exe
6a7a3ac2cca6998a1edea3f83272e0f63116373d6070dbc5ac5adcfaa9e9da74  mforge-cloud.tar.gz
```
