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

Status: written and committed without a live S4000 (all instances went offline
when the balance ran out). It is not wired into `musa_resident.rs` yet, so the
shipping backend is unaffected. Before replacing muBLAS, verify both the
correctness check and the TFLOPS number on a real S4000.
