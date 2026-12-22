# microforge v2.0.1

Focused performance release on top of v2.0.0: **gradient accumulation + handwritten x86-64 assembly + 500B planning**.
Unfinished WIP (MoE, ZeRO-1, TP/PP main-path integration) is intentionally not included.

## Highlights

### Gradient accumulation (`--grad-accum N`)
- One optimizer step consumes N micro-batches: micro-batch 0 overwrites gradients, later ones accumulate;
  clipping uses mean gnorm, update uses `1/(batch*N)`; LR/step semantics unchanged.
- W7900D 1.7B (d2048/32L/ff5632, seq256):
  - batch16 single step: ~4290 tok/s steady.
  - batch16 + accum2: step2 cumulative 3817 tok/s, steady ≈4460.
  - batch16 + accum4: step2 cumulative 4176 tok/s, steady ≈4550 (effective batch 64).
- HIP resident dW and output-head paths follow `fresh_grads`; MoE-style multi-producer accumulation is not in this release.
  CUDA/MUSA resident dW paths are not yet wired for accumulation.

### Handwritten x86-64 assembly
- `src/asm_kernels.rs`: AVX2+FMA and optional AVX-512F kernels for dot/sumsq/axpy/scaled_add/mul_assign,
  runtime feature detection + scalar fallback.
- Wired into `src/kernels.rs` x86_64 `dot`, `sumsq_f64`, `scaled_add`, `mul_assign`; aarch64 keeps NEON.
- 10/10 asm tests pass; host uses `avx2+fma` (no AVX-512F on this host). 16K dot: ~4.8µs vs 82µs scalar.
  GPU main path remains HIP kernels; asm accelerates CPU fallback/data pipeline only.

### 500B shape/memory planner (`lm-plan`)
- `--params` derivation extended to d_model up to 24576, layers up to 256 (500B with vocab 32000 →
  d16384/heads256/layers116/ff65536, actual 499.269B).
- `lm-plan` estimates per-rank training state and activations for TP/PP/ZeRO planning; e.g. world=1024,
  tp8×pp8, ZeRO-3, batch1×seq4096 → state 6.8GB + activation ≈10.6GB per GPU. This is planning only:
  500B training state is ~7TB and requires a multi-node cluster; 1×48GB is impossible.

## Verification
- `cargo test --profile fast`: 114 passed, 0 failed, 1 ignored (release worktree; no WIP modules).
- Remote W7900D: release build ~30s; gradient-accumulation runs and asm/planner smoke checks passed before WIP stripping.
- `asm_kernels`: 10/10; `large_model` planner tests: 4/4.
- Dense path remains v2.0.0 stable: 4096³ BF16→BF16 NN 87.0T, TN 52.7T; batch16 fwd 281.8ms / bwd 597.0ms / opt 75.5ms.
- No 5000 tok/s: best measured steady ~4550 with effective batch 64; 5000 needs further per-token fwd/bwd work.

## Assets
| File | Notes |
|---|---|
| `mforge-linux-x86_64-gpu` | Linux ELF, GPU (CUDA/HIP/MUSA via dlopen), dynamic glibc |
| `mforge-linux-x86_64-glibc-static` | Linux ELF, static glibc |
| `mforge-linux-x86_64-musl-cpu` | static musl CPU single file |
| `mforge-windows-x86_64.exe` | Windows x86-64 PE |
| `mforge-cloud.tar.gz` | Linux portable package |
| `mforge-source-v2.0.1.tar.gz` | source at tag v2.0.1 |
| `SHA256SUMS` | hashes |

SHA-256 of the binary/package assets:

```
72bcf71539b2c2e122602742f3db19fc9e611c98b100c1a73979790870fdc4f8  mforge-linux-x86_64-gpu
901e2c829b301f531787ac682f52b933048270d1e862c7c13757a9202bc0941a  mforge-linux-x86_64-glibc-static
3f002a3f1fe03a1415f53332ab9f84879f7cc63a93d2de7341a73cf3e6228887  mforge-linux-x86_64-musl-cpu
983086bb874cfe47ddba71d6560f04f9bf8a510a43ab581946ff26da290ca90f  mforge-windows-x86_64.exe
93ae5583fe4dd9b624ecf34639e8f73686c6608a0b46e2e806d504965ac69ae6  mforge-cloud.tar.gz
```

Source tar and `SHA256SUMS` are attached to the GitHub release; source hash is in `SHA256SUMS`.
