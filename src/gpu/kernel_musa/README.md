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
