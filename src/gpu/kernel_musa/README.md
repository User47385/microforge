# MUSA self-developed GEMM prototype

`gemm_wmma.mu` is a standalone MUSA WMMA BF16 GEMM (C = A·Bᵀ) for MTT S4000
(`mp_22`). It uses +mma.h+ / `mtmusa::wmma` fragments, 16×16×16 BF16→F32
accumulate, a 128×256×32 block tile, 16 warps (warp tile 32×64) and shared
memory staging.

Build on a MUSA host:

```sh
/usr/local/musa/bin/mcc -O3 -arch=mp_22 -I/usr/local/musa/include \
  src/gpu/kernel_musa/gemm_wmma.mu -o /tmp/gemm_wmma
LD_LIBRARY_PATH=/usr/local/musa/lib:/usr/lib/x86_64-linux-gnu /tmp/gemm_wmma
```

It checks correctness on 128×256×64 and benchmarks 2048×5632×2048, the same
shape where muBLAS BF16 measured 57.2 TFLOPS.

Status (validated on a real S4000, MUSA 5.2.0):

- The compiler flag is `--offload-arch=mp_22` (not `-arch`).
- WMMA `load_matrix_sync` reads global memory; using shared memory with WMMA
  produced wrong results. Shared-memory tiling must use SQMMA/TME.
- With one warp per 16x16 tile and one warp per block (`block=32`), the
  correctness check passed (max_abs_err=0) and the kernel reached **5.77 TFLOPS**
  on 2048x5632x2048. A 256-thread block only produced warp-0 tiles correctly,
  so multiple warps/block are not usable with this WMMA path as-is.
- 5.77T is far below muBLAS BF16 (57.2T) and cannot replace it. The next step
  for a competitive self-developed GEMM is **SQMMA/TME** (shared-memory tiles +
  async barrier) or **mutlass**; `mutlass` is not installed on the instance.
- Not wired into `musa_resident.rs`; the shipping muBLAS backend is unaffected.

## MUTLASS and WMMA benchmark results on this S4000

All runs: 2048x5632x2048, BF16 A/B, f32 C/D, MUSA 5.2.0, `--offload-arch=mp_22`.

| Kernel | Build | TFLOPS |
|---|---|---:|
| muBLAS `mublasGemmEx` BF16 | production | **57.2** |
| MUTLASS `collective_builder`, tile 128x128x32 | `-O3` | 22.75 |
| MUTLASS `collective_builder`, tile 128x128x32 | **`-Od3`** | **32.48** |
| MUTLASS `collective_builder`, tile 256x128x32 | `-O3` | 20.7 |
| MUTLASS `collective_builder`, tile 256x256x64 | `-O3` | 17.5 |
| MUTLASS `collective_builder`, FP16 | `-O3` | 20.7 |
| self-written WMMA (global loads, 1 warp/block) | `-O3` | 5.77 |

- The MUTLASS CMake build uses `-Od3`; without it the MUTLASS kernel loses
  ~30%. Even with `-Od3` the tested MUTLASS configuration is still below muBLAS.
- WMMA shared-memory staging was invalid on this SDK; multi-warp blocks only
  produced warp-0 tiles. The global-load WMMA path is memory-bound at 5.77T.
- Conclusion: muBLAS remains the fastest BF16 GEMM on this S4000 stack.
  Beating 57T would require deeper MUTLASS/TCE tuning with a different
  architecture/threadblock/collective configuration, which was not found.
