//! Compact decoder-only Transformer language model with hand-written forward
//! and backward passes (no dynamic autograd).
//!
//! This is the "one flat parameter vector, explicit math" path in the same
//! spirit as [`crate::mlp`]: every tensor is a flat `Vec<f32>`, the layout is
//! fixed and documented below, and backpropagation is written out by hand with
//! a reusable [`Workspace`] of scratch buffers.  A caller (checkpointing,
//! optimiser, distributed trainer) can treat `Transformer::params` /
//! `Transformer::grads` as plain slices: the optimiser step is *not* part of
//! this module.
//!
//! # Architecture
//!
//! Token ids -> token embedding (no learned positional table: positions are
//! injected with RoPE) -> `n_layers` pre-norm blocks
//!
//! ```text
//! x = x + causal_mha(rmsnorm(x))     // multi-head self-attention + RoPE
//! x = x + swiglu(rmsnorm(x))         // gated FFN
//! ```
//!
//! -> final RMSNorm -> output projection `[vocab, d_model]` (untied).
//!
//! * RMSNorm: `y = x * rsqrt(mean(x^2) + 1e-5) * g`.
//! * RoPE: rotate-half (GPT-NeoX style) inside each head, applied to `q` and
//!   `k` at absolute positions, frequency `theta^(-2i/head_dim)`.
//! * Causal attention: `softmax(q kᵀ / sqrt(head_dim))` with the mask applied
//!   implicitly by only summing over `j <= t`; softmax is f32.
//! * SwiGLU: `silu(x W1) * (x W3)` (elementwise) then `W2`.  Gate and up
//!   projections have shape `[d_ff, d_model]`, down has `[d_model, d_ff]`.
//!
//! # Flat parameter layout
//!
//! All matrices are row-major `[out_features, in_features]`, so row `i` of a
//! projection is `w[i*in .. (i+1)*in]` and `y_i = dot(row_i, x)`.  This is the
//! same convention as `mlp.rs`.
//!
//! ```text
//! offset 0                       token embedding      [vocab, d_model]
//! offset V*D                     layer 0              (see below)
//! offset V*D + 1*layer_stride    layer 1
//! ...
//! offset V*D + L*layer_stride    final RMSNorm gain   [d_model]
//! offset ... + d_model           output projection    [vocab, d_model]
//! ```
//!
//! with `layer_stride = 2*d_model + 4*d_model^2 + 3*d_model*d_ff` and, relative
//! to the layer base (`D = d_model`, `F = d_ff`):
//!
//! ```text
//! +0                    attn RMSNorm gain   [D]
//! +D                    Wq                 [D, D]
//! +D + 1*D*D            Wk                 [D, D]
//! +D + 2*D*D            Wv                 [D, D]
//! +D + 3*D*D            Wo                 [D, D]   (attention output)
//! +D + 4*D*D            ffn RMSNorm gain   [D]
//! +2D + 4*D*D           W1 (gate)          [F, D]
//! +2D + 4*D*D + 1*F*D   W3 (up)            [F, D]
//! +2D + 4*D*D + 2*F*D   W2 (down)          [D, F]
//! ```
//!
//! There are no biases anywhere (RMSNorm + bias-free linears are standard in
//! modern small LMs and keep the gradient code small).
//!
//! # Backward
//!
//! `loss_and_backward` runs the forward pass once, keeping just the
//! activations needed for the backward pass (O(L*T*D), no O(T^2) attention
//! matrix is stored: attention probabilities are recomputed during backward
//! from the stored post-RoPE `q` and the K/V cache).  Gradients are
//! **accumulated** into `self.grads`; call [`Transformer::zero_grads`] between
//! optimiser steps.  The loss is teacher-forced next-token cross-entropy,
//! averaged over the `T` positions, so `dlogits[t] = (softmax(logits[t]) -
//! onehot(target[t])) / T`.
//!
//! `loss_and_backward_batch` does the same for a whole batch of sequences in
//! one pass: rows are chunked across threads, every gemv uses the NEON `dot`
//! kernel, and after the first step nothing is allocated (the [`Workspace`] is
//! reused).
//!
//! # KV cache
//!
//! [`Transformer::generate`] keeps a real per-layer K/V cache.  Positions are
//! absolute: a single new token is processed at position `p`, RoPE is applied
//! with angle `p * frequency`, the new K/V row is appended, and attention for
//! that token reads cache rows `0..=p`.  Attention/scores/softmax use exactly
//! the same code as the full pass, so cached logits match
//! [`Transformer::forward_logits`] bit for bit.

#![allow(clippy::needless_range_loop)]
#![allow(clippy::too_many_arguments)]

use crate::error::{Error, Result};
use crate::kernels::{
    add_into, argmax, dot, dot4, dot8, dq_from_ds, dkdv_from_rows, outer_acc8, outer_acc8_cont, fast_exp, with_scratch, par_mut1, par_mut2, par_mut3, par_threads, silu_backward, silu_mul,
    rope_apply, rmsnorm_apply, rmsnorm_bwd_row, rmsnorm_inv, mul_assign, scaled_add, scaled_add4,
    softmax_ce_row, softmax_inplace,
};
use crate::rng::Rng;
#[cfg(feature = "gpu")]
use std::sync::OnceLock;
#[cfg(test)]
use crate::kernels::softmax_row;

/// RMSNorm epsilon, fixed by the architecture contract.
const RMS_EPS: f32 = 1e-5;
/// `i`-blocking factor for the gemv kernels (keeps one `y` row in L1).
/// L1 budget (bytes) for a panel of rows in the backward gemv kernels.
const PANEL_BYTES: usize = 32 * 1024;

/// Panel height so that `panel * i * 4` bytes stay L1-resident; the paneled
/// loops reuse the shared operand (`x` in `linear_bwd_w`, `w` rows in
/// `linear_bwd_x*`) across the panel instead of re-streaming it from L2/L3
/// for every output/input row.
#[inline]
fn panel_size(i: usize) -> usize {
    (PANEL_BYTES / (4 * i)).clamp(1, 64)
}
// ---------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------

/// Shape hyper-parameters of a [`Transformer`].
#[derive(Clone, Debug)]
pub struct TransformerConfig {
    pub vocab_size: usize,
    pub d_model: usize,
    pub n_heads: usize,
    pub n_layers: usize,
    pub d_ff: usize,
    pub max_seq: usize,
    /// RoPE base frequency (`10000.0` in most models).
    pub rope_theta: f32,
    /// Tie the output projection to the token embedding matrix.  This saves
    /// `vocab_size * d_model` parameters (spent on extra layers) and usually
    /// improves small models.  Checkpoints store the flag in the MFLM header.
    pub tie_embeddings: bool,
}

impl TransformerConfig {
    /// Check the architectural invariants.
    ///
    /// Required: every dimension is non-zero, `n_layers >= 1`,
    /// `d_model % n_heads == 0`, an even `head_dim` (RoPE pairs must line up)
    /// and `vocab_size <= 65535`.  A few generous upper bounds are also
    /// enforced so that the flat layout arithmetic cannot overflow `usize`
    /// and obviously impossible allocations fail early.
    pub fn validate(&self) -> Result<()> {
        if self.vocab_size == 0 {
            return Err(Error::msg("transformer: vocab_size must be > 0"));
        }
        if self.vocab_size > 65_535 {
            return Err(Error::msg(format!(
                "transformer: vocab_size {} exceeds the 65535 limit",
                self.vocab_size
            )));
        }
        if self.d_model == 0 {
            return Err(Error::msg("transformer: d_model must be > 0"));
        }
        if self.n_heads == 0 {
            return Err(Error::msg("transformer: n_heads must be > 0"));
        }
        if self.n_layers == 0 {
            return Err(Error::msg("transformer: n_layers must be >= 1"));
        }
        if self.d_ff == 0 {
            return Err(Error::msg("transformer: d_ff must be > 0"));
        }
        if self.max_seq == 0 {
            return Err(Error::msg("transformer: max_seq must be > 0"));
        }
        if !self.d_model.is_multiple_of(self.n_heads) {
            return Err(Error::msg(format!(
                "transformer: d_model {} is not divisible by n_heads {}",
                self.d_model, self.n_heads
            )));
        }
        let head_dim = self.d_model / self.n_heads;
        if !head_dim.is_multiple_of(2) {
            return Err(Error::msg(format!(
                "transformer: head_dim {} must be even for RoPE",
                head_dim
            )));
        }
        if !self.rope_theta.is_finite() || self.rope_theta <= 0.0 {
            return Err(Error::msg(format!(
                "transformer: rope_theta {} must be finite and > 0",
                self.rope_theta
            )));
        }
        // Defensive upper bounds (not architectural): keep the `usize` layout
        // arithmetic far away from overflow.
        const MAX_D_MODEL: usize = 1 << 16;
        const MAX_D_FF: usize = 1 << 20;
        const MAX_SEQ: usize = 1 << 20;
        const MAX_LAYERS: usize = 1 << 10;
        if self.d_model > MAX_D_MODEL
            || self.d_ff > MAX_D_FF
            || self.max_seq > MAX_SEQ
            || self.n_layers > MAX_LAYERS
        {
            return Err(Error::msg(
                "transformer: dimension exceeds the supported upper bound",
            ));
        }
        Ok(())
    }

    /// Number of f32 parameters in the whole model (embedding + layers +
    /// final norm + output projection).  Must equal [`Transformer::param_count`].
    pub fn param_count(&self) -> usize {
        total_params(self)
    }
}

// ---------------------------------------------------------------------------
// Flat layout helpers
// ---------------------------------------------------------------------------

/// Per-layer block size in f32 elements.
#[inline]
fn layer_stride(cfg: &TransformerConfig) -> usize {
    let d = cfg.d_model;
    2 * d + 4 * d * d + 3 * d * cfg.d_ff
}

/// Byte-offset-free start of layer `l` inside `params`.
#[inline]
fn layer_offset(cfg: &TransformerConfig, l: usize) -> usize {
    cfg.vocab_size * cfg.d_model + l * layer_stride(cfg)
}

/// Offset of the final RMSNorm gain.
static FRESH_GRADS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// True when the gradient buffer was prepared by [`Transformer::zero_grads_fast`],
/// i.e. every weight gradient will be written (not accumulated) this step.
pub(crate) fn fresh_grads() -> bool {
    FRESH_GRADS.load(std::sync::atomic::Ordering::Relaxed)
}

#[inline]
fn final_norm_off(cfg: &TransformerConfig) -> usize {
    cfg.vocab_size * cfg.d_model + cfg.n_layers * layer_stride(cfg)
}

/// Offset of the untied output projection `[vocab, d_model]`.
#[inline]
fn wout_off(cfg: &TransformerConfig) -> usize {
    if cfg.tie_embeddings {
        0
    } else {
        final_norm_off(cfg) + cfg.d_model
    }
}

/// Total parameter count implied by the layout.
#[inline]
fn total_params(cfg: &TransformerConfig) -> usize {
    if cfg.tie_embeddings {
        final_norm_off(cfg) + cfg.d_model
    } else {
        wout_off(cfg) + cfg.vocab_size * cfg.d_model
    }
}

/// One tensor of the flat parameter vector, described in GGML/GGUF layout
/// (`dims[0]` is the innermost, contiguous dimension).
pub struct TensorSpec {
    pub name: String,
    pub dims: Vec<usize>,
    pub offset: usize,
}

/// Describe every parameter tensor of `cfg` for GGUF export.
pub fn tensor_specs(cfg: &TransformerConfig) -> Vec<TensorSpec> {
    let d = cfg.d_model;
    let f = cfg.d_ff;
    let v = cfg.vocab_size;
    let mut out = Vec::new();
    out.push(TensorSpec {
        name: "token_embd.weight".into(),
        dims: vec![d, v],
        offset: 0,
    });
    for l in 0..cfg.n_layers {
        let o = LayerOffsets::new(cfg, l);
        let p = format!("blk.{l}");
        out.push(TensorSpec { name: format!("{p}.attn_norm.weight"), dims: vec![d], offset: o.n1 });
        out.push(TensorSpec { name: format!("{p}.attn_q.weight"), dims: vec![d, d], offset: o.wq });
        out.push(TensorSpec { name: format!("{p}.attn_k.weight"), dims: vec![d, d], offset: o.wk });
        out.push(TensorSpec { name: format!("{p}.attn_v.weight"), dims: vec![d, d], offset: o.wv });
        out.push(TensorSpec { name: format!("{p}.attn_output.weight"), dims: vec![d, d], offset: o.wo });
        out.push(TensorSpec { name: format!("{p}.ffn_norm.weight"), dims: vec![d], offset: o.n2 });
        out.push(TensorSpec { name: format!("{p}.ffn_gate.weight"), dims: vec![d, f], offset: o.w1 });
        out.push(TensorSpec { name: format!("{p}.ffn_up.weight"), dims: vec![d, f], offset: o.w3 });
        out.push(TensorSpec { name: format!("{p}.ffn_down.weight"), dims: vec![f, d], offset: o.w2 });
    }
    out.push(TensorSpec {
        name: "output_norm.weight".into(),
        dims: vec![d],
        offset: final_norm_off(cfg),
    });
    if !cfg.tie_embeddings {
        out.push(TensorSpec {
            name: "output.weight".into(),
            dims: vec![d, v],
            offset: wout_off(cfg),
        });
    }
    out
}

/// Parameter ranges (offset, len) whose GEMMs may live in device memory.
///
/// Embedding rows stay on the host (input lookup is CPU), while all projection
/// matrices and the output head can be registered as resident.
pub fn resident_ranges(cfg: &TransformerConfig) -> Vec<(usize, usize)> {
    tensor_specs(cfg)
        .into_iter()
        .filter(|t| t.dims.len() == 2 && t.name != "token_embd.weight")
        .map(|t| (t.offset, t.dims.iter().product()))
        .collect()
}

/// Offsets of every matrix/gain inside one layer block./// Offsets of every matrix/gain inside one layer block.
#[derive(Clone, Copy, Debug)]
struct LayerOffsets {
    n1: usize,
    wq: usize,
    wk: usize,
    wv: usize,
    wo: usize,
    n2: usize,
    w1: usize,
    w3: usize,
    w2: usize,
}

impl LayerOffsets {
    fn new(cfg: &TransformerConfig, l: usize) -> Self {
        let d = cfg.d_model;
        let d_ff = cfg.d_ff;
        let n1 = layer_offset(cfg, l);
        let wq = n1 + d;
        let wk = wq + d * d;
        let wv = wk + d * d;
        let wo = wv + d * d;
        let n2 = wo + d * d;
        let w1 = n2 + d;
        let w3 = w1 + d_ff * d;
        let w2 = w3 + d_ff * d;
        Self {
            n1,
            wq,
            wk,
            wv,
            wo,
            n2,
            w1,
            w3,
            w2,
        }
    }
}

// ---------------------------------------------------------------------------
// Gemv kernels (batched, blocked, parallel)
// ---------------------------------------------------------------------------

/// `y[n, o] = sum_i w[o, i] * x[n, i]`, rows chunked across threads, `i`
/// blocked so each `y` row stays cache-resident.
#[inline]
fn scaled_row_add(acc: &mut [f32], r: usize, i: usize, scale: f32, w: &[f32]) {
    scaled_add(&mut acc[r * i..(r + 1) * i], scale, w);
}

/// Blocked forward projection: computes output columns `oi0..oi1` for all
/// `rows` rows.  The weight block stays hot in L2 while row groups stream past,
/// so the full weight matrix is pulled from DRAM once per chunk instead of once
/// per 8-row group.
#[inline]
#[allow(clippy::too_many_arguments)]
fn fwd_block(
    w: &[f32], x: &[f32], y: &mut [f32], res: Option<&[f32]>,
    rows: usize, o: usize, i: usize, oi0: usize, oi1: usize,
) {
    let mut rel = 0usize;
    while rel + 8 <= rows {
        let xs = row8(x, rel, i);
        for oi in oi0..oi1 {
            let d = dot8(&w[oi * i..(oi + 1) * i], &xs);
            for k in 0..8 {
                let idx = (rel + k) * o + oi;
                y[idx] = match res { Some(r) => d[k] + r[idx], None => d[k] };
            }
        }
        rel += 8;
    }
    while rel + 4 <= rows {
        let x0 = &x[rel * i..(rel + 1) * i];
        let x1 = &x[(rel + 1) * i..(rel + 2) * i];
        let x2 = &x[(rel + 2) * i..(rel + 3) * i];
        let x3 = &x[(rel + 3) * i..(rel + 4) * i];
        for oi in oi0..oi1 {
            let d = dot4(&w[oi * i..(oi + 1) * i], x0, x1, x2, x3);
            for k in 0..4 {
                let idx = (rel + k) * o + oi;
                y[idx] = match res { Some(r) => d[k] + r[idx], None => d[k] };
            }
        }
        rel += 4;
    }
    while rel < rows {
        let xr = &x[rel * i..(rel + 1) * i];
        for oi in oi0..oi1 {
            let d = dot(&w[oi * i..(oi + 1) * i], xr);
            let idx = rel * o + oi;
            y[idx] = match res { Some(r) => d + r[idx], None => d };
        }
        rel += 1;
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn fwd2_block(
    w1: &[f32], w2: &[f32], x: &[f32], c1: &mut [f32], c2: &mut [f32],
    rows: usize, o: usize, i: usize, oi0: usize, oi1: usize,
) {
    let mut rel = 0usize;
    while rel + 8 <= rows {
        let xs = row8(x, rel, i);
        for oi in oi0..oi1 {
            let d1 = dot8(&w1[oi * i..(oi + 1) * i], &xs);
            let d2 = dot8(&w2[oi * i..(oi + 1) * i], &xs);
            for k in 0..8 {
                let idx = (rel + k) * o + oi;
                c1[idx] = d1[k]; c2[idx] = d2[k];
            }
        }
        rel += 8;
    }
    while rel + 4 <= rows {
        let x0 = &x[rel * i..(rel + 1) * i];
        let x1 = &x[(rel + 1) * i..(rel + 2) * i];
        let x2 = &x[(rel + 2) * i..(rel + 3) * i];
        let x3 = &x[(rel + 3) * i..(rel + 4) * i];
        for oi in oi0..oi1 {
            let d1 = dot4(&w1[oi * i..(oi + 1) * i], x0, x1, x2, x3);
            let d2 = dot4(&w2[oi * i..(oi + 1) * i], x0, x1, x2, x3);
            for k in 0..4 {
                let idx = (rel + k) * o + oi;
                c1[idx] = d1[k]; c2[idx] = d2[k];
            }
        }
        rel += 4;
    }
    while rel < rows {
        let xr = &x[rel * i..(rel + 1) * i];
        for oi in oi0..oi1 {
            let idx = rel * o + oi;
            c1[idx] = dot(&w1[oi * i..(oi + 1) * i], xr);
            c2[idx] = dot(&w2[oi * i..(oi + 1) * i], xr);
        }
        rel += 1;
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn fwd3_block(
    w1: &[f32], w2: &[f32], w3: &[f32], x: &[f32],
    c1: &mut [f32], c2: &mut [f32], c3: &mut [f32],
    rows: usize, o: usize, i: usize, oi0: usize, oi1: usize,
) {
    let mut rel = 0usize;
    while rel + 8 <= rows {
        let xs = row8(x, rel, i);
        for oi in oi0..oi1 {
            let d1 = dot8(&w1[oi * i..(oi + 1) * i], &xs);
            let d2 = dot8(&w2[oi * i..(oi + 1) * i], &xs);
            let d3 = dot8(&w3[oi * i..(oi + 1) * i], &xs);
            for k in 0..8 {
                let idx = (rel + k) * o + oi;
                c1[idx] = d1[k]; c2[idx] = d2[k]; c3[idx] = d3[k];
            }
        }
        rel += 8;
    }
    while rel + 4 <= rows {
        let x0 = &x[rel * i..(rel + 1) * i];
        let x1 = &x[(rel + 1) * i..(rel + 2) * i];
        let x2 = &x[(rel + 2) * i..(rel + 3) * i];
        let x3 = &x[(rel + 3) * i..(rel + 4) * i];
        for oi in oi0..oi1 {
            let d1 = dot4(&w1[oi * i..(oi + 1) * i], x0, x1, x2, x3);
            let d2 = dot4(&w2[oi * i..(oi + 1) * i], x0, x1, x2, x3);
            let d3 = dot4(&w3[oi * i..(oi + 1) * i], x0, x1, x2, x3);
            for k in 0..4 {
                let idx = (rel + k) * o + oi;
                c1[idx] = d1[k]; c2[idx] = d2[k]; c3[idx] = d3[k];
            }
        }
        rel += 4;
    }
    while rel < rows {
        let xr = &x[rel * i..(rel + 1) * i];
        for oi in oi0..oi1 {
            let idx = rel * o + oi;
            c1[idx] = dot(&w1[oi * i..(oi + 1) * i], xr);
            c2[idx] = dot(&w2[oi * i..(oi + 1) * i], xr);
            c3[idx] = dot(&w3[oi * i..(oi + 1) * i], xr);
        }
        rel += 1;
    }
}

#[inline]
fn oi_block(i: usize) -> usize {
    (131072 / (i.max(1) * 4)).max(8)
}


#[inline]
fn row8(x: &[f32], base: usize, i: usize) -> [&[f32]; 8] {
    [
        &x[base * i..(base + 1) * i],
        &x[(base + 1) * i..(base + 2) * i],
        &x[(base + 2) * i..(base + 3) * i],
        &x[(base + 3) * i..(base + 4) * i],
        &x[(base + 4) * i..(base + 5) * i],
        &x[(base + 5) * i..(base + 6) * i],
        &x[(base + 6) * i..(base + 7) * i],
        &x[(base + 7) * i..(base + 8) * i],
    ]
}

/// Multi-GEMM batching is opt-in until its end-to-end numerics are validated.
#[cfg(feature = "gpu")]
fn gpu_multi_enabled() -> bool {
    // Opt-in: real-shape multi-GEMM is not yet validated on every driver.
    std::env::var("MFO_GPU_MULTI")
        .map(|v| v == "1")
        .unwrap_or(false)
}

/// Fraction of rows handed to the GPU when CPU and GPU run concurrently.
/// `MFO_GPU_SPLIT=0.0` forces GPU-only; `1.0` forces the CPU path.
#[cfg(feature = "gpu")]
fn gpu_split_fraction() -> f32 {
    static FRAC: OnceLock<f32> = OnceLock::new();
    *FRAC.get_or_init(|| {
        if let Some(v) = std::env::var("MFO_GPU_SPLIT")
            .ok()
            .and_then(|v| v.parse::<f32>().ok())
        {
            return v.clamp(0.0, 1.0);
        }
        // Auto-tune: time one representative projection on CPU vs GPU and
        // hand each device the share it is actually faster at.
        let (n, o, i) = (64usize, 512usize, 512usize);
        let w: Vec<f32> = (0..o * i).map(|k| ((k * 17 % 97) as f32) * 0.001 - 0.05).collect();
        let x: Vec<f32> = (0..n * i).map(|k| ((k * 13 % 89) as f32) * 0.001 - 0.04).collect();
        let mut y = vec![0.0f32; n * o];
        // Warm up once, then take the best of 3 runs to suppress noise.
        let _ = crate::gpu::gemm::linear_fwd(&w, &x, &mut y, n, o, i);
        linear_fwd_cpu(&w, &x, &mut y, n, o, i);
        let mut t_cpu = f64::INFINITY;
        let mut t_gpu = f64::INFINITY;
        for _ in 0..3 {
            let t = std::time::Instant::now();
            linear_fwd_cpu(&w, &x, &mut y, n, o, i);
            t_cpu = t_cpu.min(t.elapsed().as_secs_f64());
            let t = std::time::Instant::now();
            if !crate::gpu::gemm::linear_fwd(&w, &x, &mut y, n, o, i) {
                return 0.0;
            }
            t_gpu = t_gpu.min(t.elapsed().as_secs_f64());
        }
        if !(t_cpu.is_finite() && t_gpu.is_finite()) || t_cpu + t_gpu <= 0.0 {
            return 0.5;
        }
        let gpu_slower = t_gpu > t_cpu;
        let frac = if gpu_slower {
            // Weak/old device: per-kernel sync overhead dominates, so cap its
            // share low and keep backward GEMMs on the CPU.
            (t_cpu / (t_cpu + t_gpu)).clamp(0.10, 0.25)
        } else {
            (t_cpu / (t_cpu + t_gpu)).clamp(0.5, 0.95)
        };
        crate::gpu::gemm::set_auto_bwd_cpu(t_gpu > t_cpu * 1.2);
        eprintln!(
            "GPU/CPU 自动切分: cpu {:.2}ms gpu {:.2}ms -> GPU 占比 {:.2}，反向 {}",
            t_cpu * 1e3,
            t_gpu * 1e3,
            frac,
            if t_gpu > t_cpu * 1.2 { "回 CPU" } else { "用 GPU" }
        );
        frac as f32
    })
}

#[cfg(feature = "gpu")]
fn hybrid_rows(n: usize) -> Option<usize> {
    if n < 32 {
        return None;
    }
    let g = (n as f32 * gpu_split_fraction()) as usize;
    if g >= 8 && g + 8 <= n {
        Some(g)
    } else {
        None
    }
}

#[inline]
fn tile_bounds(len: usize, tiles: usize, idx: usize) -> (usize, usize) {
    let q = len / tiles;
    let rem = len % tiles;
    let lo = idx * q + idx.min(rem);
    let hi = lo + q + usize::from(idx < rem);
    (lo, hi)
}

#[derive(Clone, Copy)]
struct YMutPtr(*mut f32);
unsafe impl Send for YMutPtr {}
unsafe impl Sync for YMutPtr {}

/// Write-only forward projection for one output tile (no `&mut` aliasing).
#[allow(clippy::too_many_arguments)]
unsafe fn fwd_tile_raw(
    w: &[f32],
    x: &[f32],
    y: YMutPtr,
    n: usize,
    r0: usize,
    r1: usize,
    o: usize,
    i: usize,
    o0: usize,
    o1: usize,
) {
    let mut rel = r0;
    while rel + 8 <= r1 {
        let xs = row8(x, rel, i);
        for oi in o0..o1 {
            let d = dot8(&w[oi * i..(oi + 1) * i], &xs);
            for k in 0..8 {
                *y.0.add((rel + k) * o + oi) = d[k];
            }
        }
        rel += 8;
    }
    while rel + 4 <= r1 {
        let x0 = &x[rel * i..(rel + 1) * i];
        let x1 = &x[(rel + 1) * i..(rel + 2) * i];
        let x2 = &x[(rel + 2) * i..(rel + 3) * i];
        let x3 = &x[(rel + 3) * i..(rel + 4) * i];
        for oi in o0..o1 {
            let d = dot4(&w[oi * i..(oi + 1) * i], x0, x1, x2, x3);
            for k in 0..4 {
                *y.0.add((rel + k) * o + oi) = d[k];
            }
        }
        rel += 4;
    }
    while rel < r1 {
        let xr = &x[rel * i..(rel + 1) * i];
        for oi in o0..o1 {
            *y.0.add(rel * o + oi) = dot(&w[oi * i..(oi + 1) * i], xr);
        }
        rel += 1;
    }
    let _ = n;
}

/// 2-D (row tile × output tile) forward GEMM for many-core machines.
fn fwd_2d(w: &[f32], x: &[f32], y: &mut [f32], n: usize, o: usize, i: usize) -> bool {
    // Opt-in until validated on many-core hosts.
    if std::env::var("MFO_2D").map(|v| v == "1").unwrap_or(false) == false {
        return false;
    }
    let total = crate::kernels::par_threads();
    if total < 4 || n < 64 || o < 64 {
        return false;
    }
    // Balance replicated weight vs activation traffic.
    let mut rt = ((total as f32) * (n as f32) / (o as f32))
        .sqrt()
        .round() as usize;
    rt = rt.clamp(2, total.min(n / 32));
    let ot = (total / rt).max(2).min(o / 32);
    if rt < 2 || ot < 2 {
        return false;
    }
    let units = rt * ot;
    let yptr = YMutPtr(y.as_mut_ptr());
    let wref = w;
    let xref = x;
    let _ = crate::kernels::par_units(units, move |u| {
        let rb = u / ot;
        let ob = u % ot;
        let (r0, r1) = tile_bounds(n, rt, rb);
        let (o0, o1) = tile_bounds(o, ot, ob);
        unsafe { fwd_tile_raw(wref, xref, yptr, n, r0, r1, o, i, o0, o1) };
    });
    true
}

fn linear_fwd(w: &[f32], x: &[f32], y: &mut [f32], n: usize, o: usize, i: usize) {
    #[cfg(feature = "gpu")]
    {
        if crate::gpu::gemm::enabled() {
            if let Some(g) = hybrid_rows(n) {
                let (x0, x1) = x.split_at(g * i);
                let (y0, y1) = y.split_at_mut(g * o);
                let gpu_ok = std::thread::scope(|s| {
                    let h = s.spawn(|| crate::gpu::gemm::linear_fwd(w, x0, y0, g, o, i));
                    linear_fwd_cpu(w, x1, y1, n - g, o, i);
                    h.join().unwrap_or(false)
                });
                if gpu_ok && y[..g * o].iter().all(|v| v.is_finite()) {
                    return;
                }
            }
            if crate::gpu::gemm::linear_fwd(w, x, y, n, o, i) {
                return;
            }
        }
    }
    linear_fwd_cpu(w, x, y, n, o, i);
}


fn linear_fwd_cpu(w: &[f32], x: &[f32], y: &mut [f32], n: usize, o: usize, i: usize) {
    if fwd_2d(w, x, y, n, o, i) {
        return;
    }
    let ob = oi_block(i);
    par_mut1(y, n, o, |_, lo, hi, chunk| {
        let rows = hi - lo;
        let xc = &x[lo * i..hi * i];
        let mut oi0 = 0usize;
        while oi0 < o {
            let oi1 = (oi0 + ob).min(o);
            fwd_block(w, xc, chunk, None, rows, o, i, oi0, oi1);
            oi0 = oi1;
        }
    });
}

/// `y[n, o] = sum_i w[o, i] * x[n, i] + res[n, o]` — fused residual add.
fn linear_fwd_add(w: &[f32], x: &[f32], y: &mut [f32], res: &[f32], n: usize, o: usize, i: usize) {
    #[cfg(feature = "gpu")]
    {
        if crate::gpu::gemm::enabled() {
            if let Some(g) = hybrid_rows(n) {
                let (x0, x1) = x.split_at(g * i);
                let (y0, y1) = y.split_at_mut(g * o);
                let (r0, r1) = res.split_at(g * o);
                let gpu_ok = std::thread::scope(|s| {
                    let h = s.spawn(|| {
                        crate::gpu::gemm::linear_fwd(w, x0, y0, g, o, i) && {
                            add_into(y0, r0);
                            true
                        }
                    });
                    linear_fwd_add_cpu(w, x1, y1, r1, n - g, o, i);
                    h.join().unwrap_or(false)
                });
                if gpu_ok && y[..g * o].iter().all(|v| v.is_finite()) {
                    return;
                }
            }
            if crate::gpu::gemm::linear_fwd(w, x, y, n, o, i) {
                par_mut1(y, n, o, |_, lo, hi, chunk| {
                    add_into(chunk, &res[lo * o..hi * o]);
                });
                return;
            }
        }
    }
    linear_fwd_add_cpu(w, x, y, res, n, o, i);
}


fn linear_fwd_add_cpu(w: &[f32], x: &[f32], y: &mut [f32], res: &[f32], n: usize, o: usize, i: usize) {
    let ob = oi_block(i);
    par_mut1(y, n, o, |_, lo, hi, chunk| {
        let rows = hi - lo;
        let xc = &x[lo * i..hi * i];
        let rc = &res[lo * o..hi * o];
        let mut oi0 = 0usize;
        while oi0 < o {
            let oi1 = (oi0 + ob).min(o);
            fwd_block(w, xc, chunk, Some(rc), rows, o, i, oi0, oi1);
            oi0 = oi1;
        }
    });
}

/// Two independent projections sharing `x`: `y1 = W1·x`, `y2 = W2·x`.
fn linear_fwd2(
    w1: &[f32],
    w2: &[f32],
    x: &[f32],
    y1: &mut [f32],
    y2: &mut [f32],
    n: usize,
    o: usize,
    i: usize,
) {
    #[cfg(feature = "gpu")]
    {
        if crate::gpu::gemm::enabled() {
            if let Some(g) = hybrid_rows(n) {
                let (x0, x1) = x.split_at(g * i);
                let (a0, a1) = y1.split_at_mut(g * o);
                let (b0, b1) = y2.split_at_mut(g * o);
                let gpu_ok = std::thread::scope(|s| {
                    let h = s.spawn(|| {
                        crate::gpu::gemm::linear_fwd(w1, x0, a0, g, o, i)
                            && crate::gpu::gemm::linear_fwd(w2, x0, b0, g, o, i)
                    });
                    linear_fwd2_cpu(w1, w2, x1, a1, b1, n - g, o, i);
                    h.join().unwrap_or(false)
                });
                if gpu_ok && y1[..g * o].iter().chain(&y2[..g * o]).all(|v| v.is_finite()) {
                    return;
                }
            }
            if gpu_multi_enabled() {
                if crate::gpu::gemm::linear_fwd_multi(
                    &[w1, w2],
                    x,
                    &mut [&mut *y1, &mut *y2],
                    n,
                    o,
                    i,
                ) {
                    return;
                }
            } else if crate::gpu::gemm::linear_fwd(w1, x, y1, n, o, i)
                && crate::gpu::gemm::linear_fwd(w2, x, y2, n, o, i)
            {
                return;
            }
        }
    }
    linear_fwd2_cpu(w1, w2, x, y1, y2, n, o, i);
}


fn linear_fwd2_cpu(
    w1: &[f32], w2: &[f32], x: &[f32], y1: &mut [f32], y2: &mut [f32],
    n: usize, o: usize, i: usize,
) {
    let ob = oi_block(i);
    par_mut2(y1, o, y2, o, n, |_, lo, hi, c1, c2| {
        let rows = hi - lo;
        let xc = &x[lo * i..hi * i];
        let mut oi0 = 0usize;
        while oi0 < o {
            let oi1 = (oi0 + ob).min(o);
            fwd2_block(w1, w2, xc, c1, c2, rows, o, i, oi0, oi1);
            oi0 = oi1;
        }
    });
}

/// Three independent projections sharing `x` (Q/K/V): `y = W·x`.
fn linear_fwd3(
    w1: &[f32],
    w2: &[f32],
    w3: &[f32],
    x: &[f32],
    y1: &mut [f32],
    y2: &mut [f32],
    y3: &mut [f32],
    n: usize,
    o: usize,
    i: usize,
) {
    #[cfg(feature = "gpu")]
    {
        if crate::gpu::gemm::enabled() {
            if let Some(g) = hybrid_rows(n) {
                let (x0, x1) = x.split_at(g * i);
                let (a0, a1) = y1.split_at_mut(g * o);
                let (b0, b1) = y2.split_at_mut(g * o);
                let (c0, c1) = y3.split_at_mut(g * o);
                let gpu_ok = std::thread::scope(|s| {
                    let h = s.spawn(|| {
                        crate::gpu::gemm::linear_fwd(w1, x0, a0, g, o, i)
                            && crate::gpu::gemm::linear_fwd(w2, x0, b0, g, o, i)
                            && crate::gpu::gemm::linear_fwd(w3, x0, c0, g, o, i)
                    });
                    linear_fwd3_cpu(w1, w2, w3, x1, a1, b1, c1, n - g, o, i);
                    h.join().unwrap_or(false)
                });
                if gpu_ok
                    && y1[..g * o]
                        .iter()
                        .chain(&y2[..g * o])
                        .chain(&y3[..g * o])
                        .all(|v| v.is_finite())
                {
                    return;
                }
            }
            if gpu_multi_enabled() {
                if crate::gpu::gemm::linear_fwd_multi(
                    &[w1, w2, w3],
                    x,
                    &mut [&mut *y1, &mut *y2, &mut *y3],
                    n,
                    o,
                    i,
                ) {
                    return;
                }
            } else if crate::gpu::gemm::linear_fwd(w1, x, y1, n, o, i)
                && crate::gpu::gemm::linear_fwd(w2, x, y2, n, o, i)
                && crate::gpu::gemm::linear_fwd(w3, x, y3, n, o, i)
            {
                return;
            }
        }
    }
    linear_fwd3_cpu(w1, w2, w3, x, y1, y2, y3, n, o, i);
}


fn linear_fwd3_cpu(
    w1: &[f32], w2: &[f32], w3: &[f32], x: &[f32],
    y1: &mut [f32], y2: &mut [f32], y3: &mut [f32],
    n: usize, o: usize, i: usize,
) {
    let ob = oi_block(i);
    par_mut3(y1, o, y2, o, y3, o, n, |_, lo, hi, c1, c2, c3| {
        let rows = hi - lo;
        let xc = &x[lo * i..hi * i];
        let mut oi0 = 0usize;
        while oi0 < o {
            let oi1 = (oi0 + ob).min(o);
            fwd3_block(w1, w2, w3, xc, c1, c2, c3, rows, o, i, oi0, oi1);
            oi0 = oi1;
        }
    });
}

/// Fused RMSNorm + three projections: normalised activations never leave the
/// thread registers (no `n*d` round-trip through memory).
#[allow(clippy::too_many_arguments)]
fn linear_fwd3_norm(
    w1: &[f32], w2: &[f32], w3: &[f32], gamma: &[f32], x: &[f32],
    y1: &mut [f32], y2: &mut [f32], y3: &mut [f32],
    n: usize, o: usize, i: usize,
) {
    #[cfg(feature = "gpu")]
    if crate::gpu::gemm::enabled() {
        let mut xn = vec![0.0f32; n * i];
        rmsnorm_rows_batch(x, gamma, &mut xn, n, i);
        linear_fwd3(w1, w2, w3, &xn, y1, y2, y3, n, o, i);
        return;
    }
    let inv_d = 1.0 / i as f32;
    let ob = oi_block(i);
    par_mut3(y1, o, y2, o, y3, o, n, |_, lo, hi, c1, c2, c3| {
        let rows = hi - lo;
        let xc = &x[lo * i..hi * i];
        with_scratch(rows * i, |xn| {
            for r in 0..rows {
                let xr = &xc[r * i..(r + 1) * i];
                let inv = rmsnorm_inv(xr, inv_d, RMS_EPS);
                let dst = &mut xn[r * i..(r + 1) * i];
                for t in 0..i { dst[t] = xr[t] * inv * gamma[t]; }
            }
            let mut oi0 = 0usize;
            while oi0 < o {
                let oi1 = (oi0 + ob).min(o);
                fwd3_block(w1, w2, w3, xn, c1, c2, c3, rows, o, i, oi0, oi1);
                oi0 = oi1;
            }
        });
    });
}

/// Fused RMSNorm + two projections (FFN gate/up).
#[allow(clippy::too_many_arguments)]
fn linear_fwd2_norm(
    w1: &[f32], w2: &[f32], gamma: &[f32], x: &[f32],
    y1: &mut [f32], y2: &mut [f32], n: usize, o: usize, i: usize,
) {
    #[cfg(feature = "gpu")]
    if crate::gpu::gemm::enabled() {
        let mut xn = vec![0.0f32; n * i];
        rmsnorm_rows_batch(x, gamma, &mut xn, n, i);
        linear_fwd2(w1, w2, &xn, y1, y2, n, o, i);
        return;
    }
    let inv_d = 1.0 / i as f32;
    let ob = oi_block(i);
    par_mut2(y1, o, y2, o, n, |_, lo, hi, c1, c2| {
        let rows = hi - lo;
        let xc = &x[lo * i..hi * i];
        with_scratch(rows * i, |xn| {
            for r in 0..rows {
                let xr = &xc[r * i..(r + 1) * i];
                let inv = rmsnorm_inv(xr, inv_d, RMS_EPS);
                let dst = &mut xn[r * i..(r + 1) * i];
                for t in 0..i { dst[t] = xr[t] * inv * gamma[t]; }
            }
            let mut oi0 = 0usize;
            while oi0 < o {
                let oi1 = (oi0 + ob).min(o);
                fwd2_block(w1, w2, xn, c1, c2, rows, o, i, oi0, oi1);
                oi0 = oi1;
            }
        });
    });
}

/// `gw[o, :] += sum_n dy[n, o] * x[n, :]`, output rows chunked across threads,
/// `n` paneled so each `x` panel is fetched once per output row instead of
/// re-streamed from memory `o` times.  Per-row accumulation order is the same
/// ascending `row` sequence, so results are bit-identical to the unpaneled
/// loop.
fn linear_bwd_w(gw: &mut [f32], dy: &[f32], x: &[f32], n: usize, o: usize, i: usize) {
    #[cfg(feature = "gpu")]
    if crate::gpu::gemm::linear_bwd_w(gw, dy, x, n, o, i) {
        return;
    }
    let nb = panel_size(i);
    par_mut1(gw, o, i, |_, lo, hi, chunk| {
        let mut start = 0usize;
        while start < n {
            let end = (start + nb).min(n);
            for oi in lo..hi {
                let rel = oi - lo;
                let gr = &mut chunk[rel * i..(rel + 1) * i];
                let mut row = start;
                if row == 0 && fresh_grads() {
                    mul_assign(gr, dy[oi], &x[..i]);
                    row = 1;
                }
                while row + 4 <= end {
                    scaled_add4(
                        gr,
                        dy[row * o + oi],
                        &x[row * i..(row + 1) * i],
                        dy[(row + 1) * o + oi],
                        &x[(row + 1) * i..(row + 2) * i],
                        dy[(row + 2) * o + oi],
                        &x[(row + 2) * i..(row + 3) * i],
                        dy[(row + 3) * o + oi],
                        &x[(row + 3) * i..(row + 4) * i],
                    );
                    row += 4;
                }
                while row < end {
                    scaled_add(gr, dy[row * o + oi], &x[row * i..(row + 1) * i]);
                    row += 1;
                }
            }
            start = end;
        }
    });
}

/// Two weight gradients sharing the same `x`: `gw1 += dy1ᵀ·x`, `gw2 += dy2ᵀ·x`.
fn linear_bwd_w2(
    gw1: &mut [f32],
    gw2: &mut [f32],
    dy1: &[f32],
    dy2: &[f32],
    x: &[f32],
    n: usize,
    o: usize,
    i: usize,
) {
    #[cfg(feature = "gpu")]
    if gpu_multi_enabled() {
        if crate::gpu::gemm::linear_bwd_w_multi(
            &mut [&mut *gw1, &mut *gw2],
            &[dy1, dy2],
            x,
            n,
            o,
            i,
        ) {
            return;
        }
    } else if crate::gpu::gemm::linear_bwd_w(gw1, dy1, x, n, o, i)
        && crate::gpu::gemm::linear_bwd_w(gw2, dy2, x, n, o, i)
    {
        return;
    }
    let nb = panel_size(i);
    par_mut2(gw1, i, gw2, i, o, |_, lo, hi, c1, c2| {
        let mut start = 0usize;
        while start < n {
            let end = (start + nb).min(n);
            for oi in lo..hi {
                let rel = oi - lo;
                let g1 = &mut c1[rel * i..(rel + 1) * i];
                let g2 = &mut c2[rel * i..(rel + 1) * i];
                let mut row = start;
                if row == 0 && fresh_grads() {
                    mul_assign(g1, dy1[oi], &x[..i]);
                    mul_assign(g2, dy2[oi], &x[..i]);
                    row = 1;
                }
                while row + 4 <= end {
                    scaled_add4(
                        g1,
                        dy1[row * o + oi],
                        &x[row * i..(row + 1) * i],
                        dy1[(row + 1) * o + oi],
                        &x[(row + 1) * i..(row + 2) * i],
                        dy1[(row + 2) * o + oi],
                        &x[(row + 2) * i..(row + 3) * i],
                        dy1[(row + 3) * o + oi],
                        &x[(row + 3) * i..(row + 4) * i],
                    );
                    scaled_add4(
                        g2,
                        dy2[row * o + oi],
                        &x[row * i..(row + 1) * i],
                        dy2[(row + 1) * o + oi],
                        &x[(row + 1) * i..(row + 2) * i],
                        dy2[(row + 2) * o + oi],
                        &x[(row + 2) * i..(row + 3) * i],
                        dy2[(row + 3) * o + oi],
                        &x[(row + 3) * i..(row + 4) * i],
                    );
                    row += 4;
                }
                while row < end {
                    let xr = &x[row * i..(row + 1) * i];
                    scaled_add(g1, dy1[row * o + oi], xr);
                    scaled_add(g2, dy2[row * o + oi], xr);
                    row += 1;
                }
            }
            start = end;
        }
    });
}

/// Three weight gradients sharing the same `x` (Q/K/V).
#[allow(clippy::too_many_arguments)]
fn linear_bwd_w3(
    gw1: &mut [f32],
    gw2: &mut [f32],
    gw3: &mut [f32],
    dy1: &[f32],
    dy2: &[f32],
    dy3: &[f32],
    x: &[f32],
    n: usize,
    o: usize,
    i: usize,
) {
    #[cfg(feature = "gpu")]
    if gpu_multi_enabled() {
        if crate::gpu::gemm::linear_bwd_w_multi(
            &mut [&mut *gw1, &mut *gw2, &mut *gw3],
            &[dy1, dy2, dy3],
            x,
            n,
            o,
            i,
        ) {
            return;
        }
    } else if crate::gpu::gemm::linear_bwd_w(gw1, dy1, x, n, o, i)
        && crate::gpu::gemm::linear_bwd_w(gw2, dy2, x, n, o, i)
        && crate::gpu::gemm::linear_bwd_w(gw3, dy3, x, n, o, i)
    {
        return;
    }
    let nb = panel_size(i);
    par_mut3(gw1, i, gw2, i, gw3, i, o, |_, lo, hi, c1, c2, c3| {
        let mut start = 0usize;
        while start < n {
            let end = (start + nb).min(n);
            for oi in lo..hi {
                let rel = oi - lo;
                let g1 = &mut c1[rel * i..(rel + 1) * i];
                let g2 = &mut c2[rel * i..(rel + 1) * i];
                let g3 = &mut c3[rel * i..(rel + 1) * i];
                let mut row = start;
                if row == 0 && fresh_grads() {
                    mul_assign(g1, dy1[oi], &x[..i]);
                    mul_assign(g2, dy2[oi], &x[..i]);
                    mul_assign(g3, dy3[oi], &x[..i]);
                    row = 1;
                }
                while row + 4 <= end {
                    scaled_add4(
                        g1,
                        dy1[row * o + oi],
                        &x[row * i..(row + 1) * i],
                        dy1[(row + 1) * o + oi],
                        &x[(row + 1) * i..(row + 2) * i],
                        dy1[(row + 2) * o + oi],
                        &x[(row + 2) * i..(row + 3) * i],
                        dy1[(row + 3) * o + oi],
                        &x[(row + 3) * i..(row + 4) * i],
                    );
                    scaled_add4(
                        g2,
                        dy2[row * o + oi],
                        &x[row * i..(row + 1) * i],
                        dy2[(row + 1) * o + oi],
                        &x[(row + 1) * i..(row + 2) * i],
                        dy2[(row + 2) * o + oi],
                        &x[(row + 2) * i..(row + 3) * i],
                        dy2[(row + 3) * o + oi],
                        &x[(row + 3) * i..(row + 4) * i],
                    );
                    scaled_add4(
                        g3,
                        dy3[row * o + oi],
                        &x[row * i..(row + 1) * i],
                        dy3[(row + 1) * o + oi],
                        &x[(row + 1) * i..(row + 2) * i],
                        dy3[(row + 2) * o + oi],
                        &x[(row + 2) * i..(row + 3) * i],
                        dy3[(row + 3) * o + oi],
                        &x[(row + 3) * i..(row + 4) * i],
                    );
                    row += 4;
                }
                while row < end {
                    let xr = &x[row * i..(row + 1) * i];
                    scaled_add(g1, dy1[row * o + oi], xr);
                    scaled_add(g2, dy2[row * o + oi], xr);
                    scaled_add(g3, dy3[row * o + oi], xr);
                    row += 1;
                }
            }
            start = end;
        }
    });
}

/// `dx[n, :] = sum_o dy[n, o] * w[o, :]`, rows chunked across threads, `o`
/// paneled so a panel of `w` rows is fetched once per input row instead of
/// re-streamed `n` times.  Per-row accumulation order is the same ascending
/// `o` sequence, so results are bit-identical to the unpaneled loop.
fn linear_bwd_x(w: &[f32], dy: &[f32], dx: &mut [f32], n: usize, o: usize, i: usize) {
    #[cfg(feature = "gpu")]
    if crate::gpu::gemm::linear_bwd_x(w, dy, dx, n, o, i) {
        return;
    }
    let ob = panel_size(i);
    par_mut1(dx, n, i, |_, lo, hi, chunk| {
        for row in lo..hi {
            let rel = row - lo;
            let dr = &mut chunk[rel * i..(rel + 1) * i];
            dr.fill(0.0);
        }
        let mut start = 0usize;
        while start < o {
            let end = (start + ob).min(o);
            for oi in start..end {
                let wrow = &w[oi * i..(oi + 1) * i];
                for row in lo..hi {
                    let rel = row - lo;
                    let dr = &mut chunk[rel * i..(rel + 1) * i];
                    scaled_add(dr, dy[row * o + oi], wrow);
                }
            }
            start = end;
        }
    });
}

/// `dx[n, :] = sum_o dy1[n, o] * w1[o, :] + dy2[n, o] * w2[o, :]` (FFN gate+up).
fn linear_bwd_x2(
    w1: &[f32],
    dy1: &[f32],
    w2: &[f32],
    dy2: &[f32],
    dx: &mut [f32],
    n: usize,
    o: usize,
    i: usize,
) {
    let ob = panel_size(i);
    par_mut1(dx, n, i, |_, lo, hi, chunk| {
        for row in lo..hi {
            let rel = row - lo;
            let dr = &mut chunk[rel * i..(rel + 1) * i];
            dr.fill(0.0);
        }
        let mut start = 0usize;
        while start < o {
            let end = (start + ob).min(o);
            for oi in start..end {
                let w1r = &w1[oi * i..(oi + 1) * i];
                let w2r = &w2[oi * i..(oi + 1) * i];
                for row in lo..hi {
                    let rel = row - lo;
                    let dr = &mut chunk[rel * i..(rel + 1) * i];
                    scaled_add(dr, dy1[row * o + oi], w1r);
                    scaled_add(dr, dy2[row * o + oi], w2r);
                }
            }
            start = end;
        }
    });
}

/// `dx[n, :] = Wq^T dq + Wk^T dk + Wv^T dv` per row (attention input grad).
fn linear_bwd_x3(
    wq: &[f32],
    dq: &[f32],
    wk: &[f32],
    dk: &[f32],
    wv: &[f32],
    dv: &[f32],
    dx: &mut [f32],
    n: usize,
    o: usize,
    i: usize,
) {
    let ob = panel_size(i);
    par_mut1(dx, n, i, |_, lo, hi, chunk| {
        for row in lo..hi {
            let rel = row - lo;
            let dr = &mut chunk[rel * i..(rel + 1) * i];
            dr.fill(0.0);
        }
        let mut start = 0usize;
        while start < o {
            let end = (start + ob).min(o);
            for oi in start..end {
                let wqr = &wq[oi * i..(oi + 1) * i];
                let wkr = &wk[oi * i..(oi + 1) * i];
                let wvr = &wv[oi * i..(oi + 1) * i];
                for row in lo..hi {
                    let rel = row - lo;
                    let dr = &mut chunk[rel * i..(rel + 1) * i];
                    scaled_add(dr, dq[row * o + oi], wqr);
                    scaled_add(dr, dk[row * o + oi], wkr);
                    scaled_add(dr, dv[row * o + oi], wvr);
                }
            }
            start = end;
        }
    });
}

/// Fused `dh = Wᵀ·dy` + RMSNorm backward (output projection / final norm).
#[allow(clippy::too_many_arguments)]
fn linear_bwd_x1_rmsnorm(
    w: &[f32],
    dy: &[f32],
    x: &[f32],
    gamma: &[f32],
    dx_out: &mut [f32],
    dgamma: &mut [f32],
    n: usize,
    o: usize,
    i: usize,
) {
    #[cfg(feature = "gpu")]
    if crate::gpu::gemm::enabled() {
        let mut tmp = vec![0.0f32; n * i];
        linear_bwd_x(w, dy, &mut tmp, n, o, i);
        rmsnorm_bwd_batch(x, gamma, &tmp, dx_out, dgamma, n, i);
        return;
    }
    let inv_d = 1.0 / i as f32;
    let parts = par_mut1(dx_out, n, i, |_, lo, hi, chunk| {
        let rows = hi - lo;
        let mut dwp = vec![0.0f32; i];
        with_scratch(rows * i + i, |mem| {
            let (acc, xh) = mem.split_at_mut(rows * i);
            acc.fill(0.0);
            // Row-blocked outer product: keep `rb` accumulation rows in
            // L1/L2 while streaming each weight row once per block, instead of
            // re-reading the whole accumulation buffer for every `oi`.
            let mut r0 = 0usize;
            while r0 + 8 <= rows {
                outer_acc8_cont(
                    w,
                    &dy[(lo + r0) * o..],
                    o,
                    &mut acc[r0 * i..(r0 + 8) * i],
                    8,
                    i,
                    o,
                    true,
                );
                r0 += 8;
            }
            while r0 < rows {
                let row = lo + r0;
                for oi in 0..o {
                    scaled_row_add(acc, r0, i, dy[row * o + oi], &w[oi * i..(oi + 1) * i]);
                }
                r0 += 1;
            }
            for r in 0..rows {
                let row = lo + r;
                let xr = &x[row * i..(row + 1) * i];
                let accr = &acc[r * i..(r + 1) * i];
                let out = &mut chunk[r * i..(r + 1) * i];
                let inv = rmsnorm_inv(xr, inv_d, RMS_EPS);
                rmsnorm_bwd_row(xr, gamma, accr, out, &mut dwp, xh, inv, inv_d);
            }
        });
        dwp
    });
    if fresh_grads() && !parts.is_empty() {
        dgamma.copy_from_slice(&parts[0]);
        for part in &parts[1..] {
            add_into(dgamma, part);
        }
    } else {
        for part in parts {
            add_into(dgamma, &part);
        }
    }
}

/// Fused `dx = W1ᵀ·dy1 + W2ᵀ·dy2` + RMSNorm backward + residual add.
#[allow(clippy::too_many_arguments)]
fn linear_bwd_x2_rmsnorm_add(
    w1: &[f32],
    dy1: &[f32],
    w2: &[f32],
    dy2: &[f32],
    x: &[f32],
    gamma: &[f32],
    res: &[f32],
    dx_out: &mut [f32],
    dgamma: &mut [f32],
    n: usize,
    o: usize,
    i: usize,
) {
    #[cfg(feature = "gpu")]
    if crate::gpu::gemm::enabled() {
        let mut tmp = vec![0.0f32; n * i];
        linear_bwd_x2(w1, dy1, w2, dy2, &mut tmp, n, o, i);
        rmsnorm_bwd_batch(x, gamma, &tmp, dx_out, dgamma, n, i);
        par_mut1(dx_out, n, i, |_, lo, hi, chunk| {
            add_into(chunk, &res[lo * i..hi * i]);
        });
        return;
    }
    let inv_d = 1.0 / i as f32;
    let parts = par_mut1(dx_out, n, i, |_, lo, hi, chunk| {
        let rows = hi - lo;
        let mut dwp = vec![0.0f32; i];
        with_scratch(rows * i + i, |mem| {
            let (acc, xh) = mem.split_at_mut(rows * i);
            acc.fill(0.0);
            let mut r0 = 0usize;
            while r0 + 8 <= rows {
                let sl = &mut acc[r0 * i..(r0 + 8) * i];
                outer_acc8(w1, &dy1[(lo + r0) * o..], o, sl, 8, i, o, true);
                outer_acc8(w2, &dy2[(lo + r0) * o..], o, sl, 8, i, o, false);
                r0 += 8;
            }
            while r0 < rows {
                let row = lo + r0;
                for oi in 0..o {
                    scaled_row_add(acc, r0, i, dy1[row * o + oi], &w1[oi * i..(oi + 1) * i]);
                    scaled_row_add(acc, r0, i, dy2[row * o + oi], &w2[oi * i..(oi + 1) * i]);
                }
                r0 += 1;
            }
            for r in 0..rows {
                let row = lo + r;
                let xr = &x[row * i..(row + 1) * i];
                let accr = &acc[r * i..(r + 1) * i];
                let out = &mut chunk[r * i..(r + 1) * i];
                let inv = rmsnorm_inv(xr, inv_d, RMS_EPS);
                rmsnorm_bwd_row(xr, gamma, accr, out, &mut dwp, xh, inv, inv_d);
                add_into(out, &res[row * i..(row + 1) * i]);
            }
        });
        dwp
    });
    if fresh_grads() && !parts.is_empty() {
        dgamma.copy_from_slice(&parts[0]);
        for part in &parts[1..] {
            add_into(dgamma, part);
        }
    } else {
        for part in parts {
            add_into(dgamma, &part);
        }
    }
}

/// Fused `dx = Wqᵀ·dq + Wkᵀ·dk + Wvᵀ·dv` + RMSNorm backward + residual add.
#[allow(clippy::too_many_arguments)]
fn linear_bwd_x3_rmsnorm_add(
    wq: &[f32],
    dq: &[f32],
    wk: &[f32],
    dk: &[f32],
    wv: &[f32],
    dv: &[f32],
    x: &[f32],
    gamma: &[f32],
    res: &[f32],
    dx_out: &mut [f32],
    dgamma: &mut [f32],
    n: usize,
    o: usize,
    i: usize,
) {
    #[cfg(feature = "gpu")]
    if crate::gpu::gemm::enabled() {
        let mut tmp = vec![0.0f32; n * i];
        linear_bwd_x3(wq, dq, wk, dk, wv, dv, &mut tmp, n, o, i);
        rmsnorm_bwd_batch(x, gamma, &tmp, dx_out, dgamma, n, i);
        par_mut1(dx_out, n, i, |_, lo, hi, chunk| {
            add_into(chunk, &res[lo * i..hi * i]);
        });
        return;
    }
    let inv_d = 1.0 / i as f32;
    let parts = par_mut1(dx_out, n, i, |_, lo, hi, chunk| {
        let rows = hi - lo;
        let mut dwp = vec![0.0f32; i];
        with_scratch(rows * i + i, |mem| {
            let (acc, xh) = mem.split_at_mut(rows * i);
            acc.fill(0.0);
            let mut r0 = 0usize;
            while r0 + 8 <= rows {
                let sl = &mut acc[r0 * i..(r0 + 8) * i];
                outer_acc8(wq, &dq[(lo + r0) * o..], o, sl, 8, i, o, true);
                outer_acc8(wk, &dk[(lo + r0) * o..], o, sl, 8, i, o, false);
                outer_acc8(wv, &dv[(lo + r0) * o..], o, sl, 8, i, o, false);
                r0 += 8;
            }
            while r0 < rows {
                let row = lo + r0;
                for oi in 0..o {
                    scaled_row_add(acc, r0, i, dq[row * o + oi], &wq[oi * i..(oi + 1) * i]);
                    scaled_row_add(acc, r0, i, dk[row * o + oi], &wk[oi * i..(oi + 1) * i]);
                    scaled_row_add(acc, r0, i, dv[row * o + oi], &wv[oi * i..(oi + 1) * i]);
                }
                r0 += 1;
            }
            for r in 0..rows {
                let row = lo + r;
                let xr = &x[row * i..(row + 1) * i];
                let accr = &acc[r * i..(r + 1) * i];
                let out = &mut chunk[r * i..(r + 1) * i];
                let inv = rmsnorm_inv(xr, inv_d, RMS_EPS);
                rmsnorm_bwd_row(xr, gamma, accr, out, &mut dwp, xh, inv, inv_d);
                add_into(out, &res[row * i..(row + 1) * i]);
            }
        });
        dwp
    });
    if fresh_grads() && !parts.is_empty() {
        dgamma.copy_from_slice(&parts[0]);
        for part in &parts[1..] {
            add_into(dgamma, part);
        }
    } else {
        for part in parts {
            add_into(dgamma, &part);
        }
    }
}

/// Batched row-wise RMSNorm forward: `out = rmsnorm(x) * w` for `n` rows.
fn rmsnorm_rows_batch(x: &[f32], w: &[f32], out: &mut [f32], n: usize, d: usize) {
    let inv_d = 1.0 / d as f32;
    par_mut1(out, n, d, |_, lo, hi, chunk| {
        for row in lo..hi {
            let rel = row - lo;
            let xr = &x[row * d..(row + 1) * d];
            let or = &mut chunk[rel * d..(rel + 1) * d];
            let inv = rmsnorm_inv(xr, inv_d, RMS_EPS);
            rmsnorm_apply(xr, w, or, inv);
        }
    });
}

/// Batched row-wise RMSNorm backward: `dx` assigned, `dw` accumulated (via
/// per-chunk partials so the row parallelism stays race-free).
pub(crate) fn rmsnorm_bwd_batch(
    x: &[f32],
    w: &[f32],
    dy: &[f32],
    dx: &mut [f32],
    dw: &mut [f32],
    n: usize,
    d: usize,
) {
    let inv_d = 1.0 / d as f32;
    let parts = par_mut1(dx, n, d, |_, lo, hi, dx_c| {
        let mut dwp = vec![0.0f32; d];
        with_scratch(d, |xh| {
            for row in lo..hi {
                let rel = row - lo;
                let xr = &x[row * d..(row + 1) * d];
                let dyr = &dy[row * d..(row + 1) * d];
                let dxr = &mut dx_c[rel * d..(rel + 1) * d];
                let inv = rmsnorm_inv(xr, inv_d, RMS_EPS);
                rmsnorm_bwd_row(xr, w, dyr, dxr, &mut dwp, xh, inv, inv_d);
            }
        });
        dwp
    });
    if fresh_grads() && !parts.is_empty() {
        dw.copy_from_slice(&parts[0]);
        for part in &parts[1..] {
            add_into(dw, part);
        }
    } else {
        for part in parts {
            add_into(dw, &part);
        }
    }
}

/// In-place per-row softmax + cross-entropy gradient:
/// `logits[row] <- (softmax(logits[row]) - onehot(targets[row])) * inv_t`.
/// Returns per-chunk f64 loss partials (the caller applies the `1/T` mean).
fn softmax_ce_rows(logits: &mut [f32], targets: &[u32], vocab: usize, inv_t: f32) -> Vec<f64> {
    let n = targets.len();
    par_mut1(logits, n, vocab, |_, lo, hi, chunk| {
        let mut acc = 0.0f64;
        for row in lo..hi {
            let rel = row - lo;
            let r = &mut chunk[rel * vocab..(rel + 1) * vocab];
            let tgt = targets[row] as usize;
            let (lse, tlog) = softmax_ce_row(r, tgt);
            acc += (lse - tlog) as f64;
            for j in 0..vocab {
                let onehot = if j == tgt { 1.0f32 } else { 0.0 };
                r[j] = (r[j] - onehot) * inv_t;
            }
        }
        acc
    })
}

// ---------------------------------------------------------------------------
// Attention kernels (per-sequence units, SIMD inner loops)
// ---------------------------------------------------------------------------

/// Fused `dh = W2ᵀ·dcur` + SiLU backward: the `dh` row stays in a thread-local
/// scratch row instead of round-tripping through the `n × d_ff` workspace.
#[allow(clippy::too_many_arguments)]
fn linear_bwd_x_silu(
    w: &[f32],
    dcur: &[f32],
    gate: &[f32],
    up: &[f32],
    da: &mut [f32],
    dup: &mut [f32],
    n: usize,
    d: usize,
    f: usize,
) {
    #[cfg(feature = "gpu")]
    if crate::gpu::gemm::enabled() {
        let mut dh = vec![0.0f32; n * f];
        linear_bwd_x(w, dcur, &mut dh, n, d, f);
        par_mut2(da, f, dup, f, n, |_, lo, hi, cda, cdup| {
            for row in lo..hi {
                let rel = row - lo;
                silu_backward(
                    &mut cda[rel * f..(rel + 1) * f],
                    &mut cdup[rel * f..(rel + 1) * f],
                    &dh[row * f..(row + 1) * f],
                    &gate[row * f..(row + 1) * f],
                    &up[row * f..(row + 1) * f],
                );
            }
        });
        return;
    }
    par_mut2(da, f, dup, f, n, |_, lo, hi, cda, cdup| {
        let rows = hi - lo;
        with_scratch(8 * f, |dhb| {
            let mut r0 = 0usize;
            while r0 + 8 <= rows {
                outer_acc8(w, &dcur[(lo + r0) * d..], d, &mut dhb[..8 * f], 8, f, d, true);
                for r in 0..8 {
                    silu_backward(
                        &mut cda[(r0 + r) * f..(r0 + r + 1) * f],
                        &mut cdup[(r0 + r) * f..(r0 + r + 1) * f],
                        &dhb[r * f..(r + 1) * f],
                        &gate[(lo + r0 + r) * f..(lo + r0 + r + 1) * f],
                        &up[(lo + r0 + r) * f..(lo + r0 + r + 1) * f],
                    );
                }
                r0 += 8;
            }
            while r0 < rows {
                let dh = &mut dhb[..f];
                dh.fill(0.0);
                for j in 0..d {
                    scaled_add(dh, dcur[(lo + r0) * d + j], &w[j * f..(j + 1) * f]);
                }
                silu_backward(
                    &mut cda[r0 * f..(r0 + 1) * f],
                    &mut cdup[r0 * f..(r0 + 1) * f],
                    dh,
                    &gate[(lo + r0) * f..(lo + r0 + 1) * f],
                    &up[(lo + r0) * f..(lo + r0 + 1) * f],
                );
                r0 += 1;
            }
        });
    });
}

/// Causal multi-head attention for a whole batch.  `q_l` is the layer's
/// post-RoPE `q` block `[B*T, D]`; K/V live in the per-layer cache slices
/// (`B` sequences of `cap` rows).  Each sequence is one parallel unit with
/// its own score buffer in `scr` (`B * cap` floats).
#[allow(clippy::too_many_arguments)]
fn attention_forward_batch(
    q_l: &[f32],
    ctx_l: &mut [f32],
    kv_k: &[f32],
    kv_v: &[f32],
    scr: &mut [f32],
    b: usize,
    t: usize,
    cap: usize,
    d: usize,
    nh: usize,
    hd: usize,
    pos_start: usize,
    scale: f32,
) {
    #[cfg(feature = "gpu")]
    if pos_start == 0
        && crate::gpu::gemm::attention_fwd(q_l, ctx_l, kv_k, kv_v, b, t, cap, d, nh, hd, scale)
    {
        return;
    }
    let _ = &mut *scr;
    par_mut1(ctx_l, b * t, d, |_, lo, hi, ctx_c| {
        with_scratch(cap, |scores| {
            for abs_row in lo..hi {
                let rel = abs_row - lo;
                let bi = abs_row / t;
                let tr = abs_row % t;
                let pos = pos_start + tr;
                for h in 0..nh {
                    let qoff = bi * t * d + tr * d + h * hd;
                    let qr = &q_l[qoff..qoff + hd];
                    for j in 0..=pos {
                        let ko = (bi * cap + j) * d + h * hd;
                        scores[j] = dot(qr, &kv_k[ko..ko + hd]) * scale;
                    }
                    softmax_inplace(&mut scores[..=pos]);
                    let co = rel * d + h * hd;
                    ctx_c[co..co + hd].fill(0.0);
                    for j in 0..=pos {
                        let vo = (bi * cap + j) * d + h * hd;
                        scaled_add(&mut ctx_c[co..co + hd], scores[j], &kv_v[vo..vo + hd]);
                    }
                }
            }
        })
    });
}

/// Two-pass head backward: pass 1 recomputes p/ds and accumulates `dq` in
/// registers; pass 2 reduces `dk`/`dv` with one store per row (instead of
/// read-modify-writing them for every `(row, j)` pair).
#[allow(clippy::too_many_arguments)]
unsafe fn attention_bwd_head_fast(
    q_l: &[f32],
    d_ctx: &[f32],
    kv_k: &[f32],
    kv_v: &[f32],
    dq: *mut f32,
    dk: *mut f32,
    dv: *mut f32,
    bi: usize,
    h: usize,
    t: usize,
    cap: usize,
    d: usize,
    hd: usize,
    scale: f32,
    p_buf: &mut [f32],
    ds_buf: &mut [f32],
) {
    let q_off = bi * t * d;
    let kv_base = bi * cap * d + h * hd;
    for row in 0..t {
        let qo = q_off + row * d + h * hd;
        let qr = &q_l[qo..qo + hd];
        let p = &mut p_buf[row * cap..(row + 1) * cap];
        let ds = &mut ds_buf[row * cap..(row + 1) * cap];
        let mut j = 0usize;
        while j + 4 <= row + 1 {
            let k0 = kv_base + j * d;
            let k1 = kv_base + (j + 1) * d;
            let k2 = kv_base + (j + 2) * d;
            let k3 = kv_base + (j + 3) * d;
            let sc = dot4(qr, &kv_k[k0..k0 + hd], &kv_k[k1..k1 + hd], &kv_k[k2..k2 + hd], &kv_k[k3..k3 + hd]);
            p[j] = sc[0] * scale;
            p[j + 1] = sc[1] * scale;
            p[j + 2] = sc[2] * scale;
            p[j + 3] = sc[3] * scale;
            j += 4;
        }
        while j <= row {
            let ko = kv_base + j * d;
            p[j] = dot(qr, &kv_k[ko..ko + hd]) * scale;
            j += 1;
        }
        softmax_inplace(&mut p[..=row]);
        let dcr = &d_ctx[qo..qo + hd];
        let mut j = 0usize;
        while j + 4 <= row + 1 {
            let v0 = kv_base + j * d;
            let v1 = kv_base + (j + 1) * d;
            let v2 = kv_base + (j + 2) * d;
            let v3 = kv_base + (j + 3) * d;
            let dp = dot4(dcr, &kv_v[v0..v0 + hd], &kv_v[v1..v1 + hd], &kv_v[v2..v2 + hd], &kv_v[v3..v3 + hd]);
            ds[j] = dp[0];
            ds[j + 1] = dp[1];
            ds[j + 2] = dp[2];
            ds[j + 3] = dp[3];
            j += 4;
        }
        while j <= row {
            let vo = kv_base + j * d;
            ds[j] = dot(dcr, &kv_v[vo..vo + hd]);
            j += 1;
        }
        let mean = dot(&p[..=row], &ds[..=row]);
        for j in 0..=row {
            ds[j] = p[j] * (ds[j] - mean) * scale;
        }
        // dq accumulated over j in registers and stored once.
        let dq_row = std::slice::from_raw_parts_mut(dq.add(qo), hd);
        dq_from_ds(&ds[..=row], kv_k, kv_base, d, hd, dq_row);
    }
    // Pass 2: dk/dv per cached row j, accumulated in registers.
    let qb = &q_l[q_off..];
    let dcb = &d_ctx[q_off..];
    for j in 0..t {
        let doff = (bi * t + j) * d + h * hd;
        let dk_row = std::slice::from_raw_parts_mut(dk.add(doff), hd);
        let dv_row = std::slice::from_raw_parts_mut(dv.add(doff), hd);
        dkdv_from_rows(&p_buf, &ds_buf, cap, qb, dcb, h * hd, j, t, d, hd, dk_row, dv_row);
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn attention_bwd_head(
    q_l: &[f32],
    d_ctx: &[f32],
    kv_k: &[f32],
    kv_v: &[f32],
    dq: *mut f32,
    dk: *mut f32,
    dv: *mut f32,
    bi: usize,
    h: usize,
    t: usize,
    cap: usize,
    d: usize,
    hd: usize,
    scale: f32,
    p_arr: &mut [f32],
    dp_arr: &mut [f32],
) {
    let base_q = bi * t * d + h * hd;
    let base_kv = bi * cap * d + h * hd;
    for row in 0..t {
        let qo = base_q + row * d;
        let qr = &q_l[qo..qo + hd];
        let mut j = 0usize;
        while j + 4 <= row + 1 {
            let k0 = base_kv + j * d;
            let k1 = base_kv + (j + 1) * d;
            let k2 = base_kv + (j + 2) * d;
            let k3 = base_kv + (j + 3) * d;
            let sc = dot4(
                qr,
                &kv_k[k0..k0 + hd],
                &kv_k[k1..k1 + hd],
                &kv_k[k2..k2 + hd],
                &kv_k[k3..k3 + hd],
            );
            p_arr[j] = sc[0] * scale;
            p_arr[j + 1] = sc[1] * scale;
            p_arr[j + 2] = sc[2] * scale;
            p_arr[j + 3] = sc[3] * scale;
            j += 4;
        }
        while j <= row {
            let ko = base_kv + j * d;
            p_arr[j] = dot(qr, &kv_k[ko..ko + hd]) * scale;
            j += 1;
        }
        softmax_inplace(&mut p_arr[..=row]);

        let dcr = &d_ctx[qo..qo + hd];
        let mut j = 0usize;
        while j + 4 <= row + 1 {
            let v0 = base_kv + j * d;
            let v1 = base_kv + (j + 1) * d;
            let v2 = base_kv + (j + 2) * d;
            let v3 = base_kv + (j + 3) * d;
            let dp = dot4(
                dcr,
                &kv_v[v0..v0 + hd],
                &kv_v[v1..v1 + hd],
                &kv_v[v2..v2 + hd],
                &kv_v[v3..v3 + hd],
            );
            dp_arr[j] = dp[0];
            dp_arr[j + 1] = dp[1];
            dp_arr[j + 2] = dp[2];
            dp_arr[j + 3] = dp[3];
            for k in 0..4 {
                let jj = j + k;
                let doff = (bi * t + jj) * d + h * hd;
                let dvs = std::slice::from_raw_parts_mut(dv.add(doff), hd);
                scaled_add(dvs, p_arr[jj], dcr);
            }
            j += 4;
        }
        while j <= row {
            let vo = base_kv + j * d;
            dp_arr[j] = dot(dcr, &kv_v[vo..vo + hd]);
            let doff = (bi * t + j) * d + h * hd;
            let dvs = std::slice::from_raw_parts_mut(dv.add(doff), hd);
            scaled_add(dvs, p_arr[j], dcr);
            j += 1;
        }
        let mean = dot(&p_arr[..=row], &dp_arr[..=row]);
        for j in 0..=row {
            p_arr[j] = p_arr[j] * (dp_arr[j] - mean) * scale;
        }
        let dq_row = std::slice::from_raw_parts_mut(dq.add(qo), hd);
        let k0 = base_kv;
        mul_assign(dq_row, p_arr[0], &kv_k[k0..k0 + hd]);
        for j in 1..=row {
            let ko = base_kv + j * d;
            scaled_add(dq_row, p_arr[j], &kv_k[ko..ko + hd]);
        }
        for j in 0..=row {
            let doff = (bi * t + j) * d + h * hd;
            let dks = std::slice::from_raw_parts_mut(dk.add(doff), hd);
            scaled_add(dks, p_arr[j], qr);
        }
    }
}

/// Backward of [`attention_forward_batch`] for the training path
/// (`pos_start == 0`, positions `0..t`).
///
/// Recomputes the softmax probabilities from `q_l` and the cached K/V, then
/// backprops through the softmax and the weighted value sum.  Parallel units
/// are whole sequences, so `dq`/`dk`/`dv` accumulation can never race.
/// `scr` holds `B` units of `2 * cap` floats (`p`, `dp`).
#[allow(clippy::too_many_arguments)]
fn attention_backward_batch(
    q_l: &[f32],
    d_ctx: &[f32],
    kv_k: &[f32],
    kv_v: &[f32],
    dq: &mut [f32],
    dk: &mut [f32],
    dv: &mut [f32],
    scr: &mut [f32],
    b: usize,
    t: usize,
    cap: usize,
    d: usize,
    nh: usize,
    hd: usize,
    scale: f32,
) {
    #[cfg(feature = "gpu")]
    if crate::gpu::gemm::attention_bwd(
        q_l, d_ctx, kv_k, kv_v, dq, dk, dv, b, t, cap, d, nh, hd, scale,
    ) {
        return;
    }
    struct OutPtrs {
        dq: *mut f32,
        dk: *mut f32,
        dv: *mut f32,
    }
    unsafe impl Send for OutPtrs {}
    unsafe impl Sync for OutPtrs {}

    let ptrs = OutPtrs {
        dq: dq.as_mut_ptr(),
        dk: dk.as_mut_ptr(),
        dv: dv.as_mut_ptr(),
    };
    let out = &ptrs;
    let units = b * nh;
    let _ = &mut *scr;
    // The two-pass variant only pays off when the per-head dk/dv working set
    // exceeds cache; small / medium contexts are faster in one pass.
    let use_fast = std::env::var("MFO_ATTN_FAST").is_ok()
        || (t >= 256 && t.saturating_mul(cap) <= 65536);
    let work = |u: usize| {
        let bi = u / nh;
        let h = u % nh;
        if use_fast {
            with_scratch(2 * t * cap, |mem| {
                let (p_buf, ds_buf) = mem.split_at_mut(t * cap);
                unsafe {
                    attention_bwd_head_fast(
                        q_l, d_ctx, kv_k, kv_v, out.dq, out.dk, out.dv, bi, h, t, cap, d, hd,
                        scale, p_buf, ds_buf,
                    );
                }
            });
        } else {
            with_scratch(2 * cap, |mem| {
                let (p_arr, dp_arr) = mem.split_at_mut(cap);
                unsafe {
                    attention_bwd_head(
                        q_l, d_ctx, kv_k, kv_v, out.dq, out.dk, out.dv, bi, h, t, cap, d, hd,
                        scale, p_arr, dp_arr,
                    );
                }
            });
        }
    };
    // Head-parallel path (bit-identical to the sequential loop, verified).
    let _ = crate::kernels::par_units(units, work);
}

// ---------------------------------------------------------------------------
// Transformer
// ---------------------------------------------------------------------------

/// Decoder-only Transformer LM over a flat `f32` parameter vector.
///
/// The optimiser is the caller's responsibility: apply it to `params` using
/// `grads` (e.g. AdamW in the training loop outside this module).
#[derive(Clone, Debug)]
pub struct Transformer {
    pub cfg: TransformerConfig,
    pub params: Vec<f32>,
    pub grads: Vec<f32>,
    ws: Workspace,
}

/// Reusable forward/backward scratch.  Buffers grow to the largest
/// `(batch, seq, kv cap)` seen and are then reused forever, so steady-state
/// training does not allocate.
#[derive(Clone, Debug, Default)]
struct Workspace {
    b: usize,
    t: usize,
    cap: usize,
    kv_len: usize,
    /// RoPE frequencies `theta^(-2i/head_dim)`, one per half-dim index.
    freq: Vec<f64>,
    /// Cached cos/sin tables for positions `0..max_seq`.
    rope_cos_tab: Vec<f32>,
    rope_sin_tab: Vec<f32>,
    rope_tab_half: usize,
    rope_tab_theta: f32,
    /// `(L+1)` blocks of `[B, T, D]`: block 0 = embeddings, block l+1 =
    /// output of layer l.
    xs: Vec<f32>,
    /// `L` blocks of `[B, T, D]`: x after the attention residual.
    xmid: Vec<f32>,
    /// `L` blocks of `[B, T, D]`: post-RoPE q.
    q: Vec<f32>,
    /// `L` blocks of `[B, T, D]`: attention output (before Wo).
    ctx: Vec<f32>,
    /// `L` blocks of `[B, T, F]`: pre-silu gate activation `a = x W1`.
    gate: Vec<f32>,
    /// `L` blocks of `[B, T, F]`: up projection `x W3`.
    up: Vec<f32>,
    /// `[T, half]` RoPE cosines for the current call's positions.
    cos: Vec<f32>,
    /// `[T, half]` RoPE sines for the current call's positions.
    sin: Vec<f32>,
    /// Per-layer K/V cache: `L` blocks of `[B, cap, D]` (post-RoPE keys,
    /// values).  Training uses `cap = T`; generation grows it to `max_seq`.
    kv_k: Vec<f32>,
    kv_v: Vec<f32>,
    /// Forward scratch rows `[B*T, D]` / `[B*T, F]`.
    xn1: Vec<f32>,
    xn2: Vec<f32>,
    h: Vec<f32>,
    ktmp: Vec<f32>,
    vtmp: Vec<f32>,
    xh: Vec<f32>,
    /// Backward scratch rows `[B*T, D]` / `[B*T, F]`.
    dcur: Vec<f32>,
    d_xmid: Vec<f32>,
    d_ctx: Vec<f32>,
    dq: Vec<f32>,
    dk: Vec<f32>,
    dv: Vec<f32>,
    da: Vec<f32>,
    dup: Vec<f32>,
    dh: Vec<f32>,
    /// `[B*T, vocab]` logits (overwritten in place with `dl` during backward).
    logits: Vec<f32>,
    /// Attention scratch: `B * cap` forward score rows, then `B * 2*cap`
    /// backward (probs, dp) rows.
    attn_scr: Vec<f32>,
    /// True when the last forward ran fully on device (MUSA).
    device_forward: bool,
}

impl Workspace {
    /// Build the position cos/sin tables once per (half, theta).
    fn ensure_rope_table(&mut self, cfg: &TransformerConfig, half: usize) {
        const ROPE_TAB_CAP: usize = 16384;
        if cfg.max_seq > ROPE_TAB_CAP {
            self.rope_cos_tab.clear();
            self.rope_sin_tab.clear();
            return;
        }
        if self.rope_tab_half == half
            && self.rope_tab_theta == cfg.rope_theta
            && self.rope_cos_tab.len() == cfg.max_seq * half
        {
            return;
        }
        let theta = cfg.rope_theta as f64;
        let freq: Vec<f64> = (0..half)
            .map(|i| theta.powf(-2.0 * (i as f64) / (2 * half) as f64))
            .collect();
        self.rope_cos_tab = vec![0.0f32; cfg.max_seq * half];
        self.rope_sin_tab = vec![0.0f32; cfg.max_seq * half];
        for pos in 0..cfg.max_seq {
            let p = pos as f64;
            for i in 0..half {
                let ang = p * freq[i];
                self.rope_cos_tab[pos * half + i] = ang.cos() as f32;
                self.rope_sin_tab[pos * half + i] = ang.sin() as f32;
            }
        }
        self.rope_tab_half = half;
        self.rope_tab_theta = cfg.rope_theta;
    }

    /// Grow every buffer to fit `(b, t, cap)` (maxima are kept).
    fn ensure(&mut self, cfg: &TransformerConfig, b: usize, t: usize, cap: usize) {
        let half_rope = (cfg.d_model / cfg.n_heads) / 2;
        self.ensure_rope_table(cfg, half_rope);
        if b <= self.b && t <= self.t && cap <= self.cap {
            return;
        }
        let d = cfg.d_model;
        let f = cfg.d_ff;
        let l = cfg.n_layers;
        let nh = cfg.n_heads;
        let half = (d / nh) / 2;
        let nb = b.max(self.b);
        let nt = t.max(self.t);
        let ncap = cap.max(self.cap);
        let n = nb * nt;

        let theta = cfg.rope_theta as f64;
        self.freq = (0..half)
            .map(|i| theta.powf(-2.0 * (i as f64) / (2 * half) as f64))
            .collect();

        self.xs = vec![0.0; (l + 1) * n * d];
        self.xmid = vec![0.0; l * n * d];
        self.q = vec![0.0; l * n * d];
        self.ctx = vec![0.0; l * n * d];
        self.gate = vec![0.0; l * n * f];
        self.up = vec![0.0; l * n * f];
        self.cos = vec![0.0; nt * half];
        self.sin = vec![0.0; nt * half];
        self.kv_k = vec![0.0; l * nb * ncap * d];
        self.kv_v = vec![0.0; l * nb * ncap * d];
        self.xn1 = vec![0.0; n * d];
        self.xn2 = vec![0.0; n * d];
        self.h = vec![0.0; l * n * f];
        self.ktmp = vec![0.0; n * d];
        self.vtmp = vec![0.0; n * d];
        self.xh = vec![0.0; n * d];
        self.dcur = vec![0.0; n * d];
        self.d_xmid = vec![0.0; n * d];
        self.d_ctx = vec![0.0; n * d];
        self.dq = vec![0.0; n * d];
        self.dk = vec![0.0; n * d];
        self.dv = vec![0.0; n * d];
        self.da = vec![0.0; n * f];
        self.dup = vec![0.0; n * f];
        self.dh = vec![0.0; n * f];
        self.logits = vec![0.0; n * cfg.vocab_size];
        self.attn_scr = vec![0.0; nb * ncap * (1 + 2 * nh)];
        self.b = nb;
        self.t = nt;
        self.cap = ncap;
    }
}

impl Transformer {
    /// Allocate a model and initialise it deterministically from `rng`.
    ///
    /// Init is Xavier/He-uniform, matching `mlp.rs` conventions:
    /// * token embedding and output projection: `U(-sqrt(3/d), sqrt(3/d))`
    /// * `Wq, Wk, Wv, Wo`: Xavier-uniform `U(-sqrt(3/d), sqrt(3/d))`
    /// * `W1, W3` (gate/up): He-uniform `U(-sqrt(6/d), sqrt(6/d))`
    /// * `W2` (down): He-uniform `U(-sqrt(6/d_ff), sqrt(6/d_ff))`
    /// * every RMSNorm gain: `1.0`
    pub fn new(cfg: TransformerConfig, rng: &mut Rng) -> Result<Self> {
        cfg.validate()?;
        let total = total_params(&cfg);
        let mut params = vec![0.0f32; total];
        let d = cfg.d_model;
        let d_ff = cfg.d_ff;

        // Token embedding.
        let lim_emb = (3.0f32 / d as f32).sqrt();
        for p in params[..cfg.vocab_size * d].iter_mut() {
            *p = rng.range_f32(-lim_emb, lim_emb);
        }

        let lim_attn = (3.0f32 / d as f32).sqrt();
        let lim_gate = (6.0f32 / d as f32).sqrt();
        let lim_down = (6.0f32 / d_ff as f32).sqrt();

        for l in 0..cfg.n_layers {
            let o = LayerOffsets::new(&cfg, l);
            for i in 0..d {
                params[o.n1 + i] = 1.0;
                params[o.n2 + i] = 1.0;
            }
            for p in params[o.wq..o.wq + d * d].iter_mut() {
                *p = rng.range_f32(-lim_attn, lim_attn);
            }
            for p in params[o.wk..o.wk + d * d].iter_mut() {
                *p = rng.range_f32(-lim_attn, lim_attn);
            }
            for p in params[o.wv..o.wv + d * d].iter_mut() {
                *p = rng.range_f32(-lim_attn, lim_attn);
            }
            for p in params[o.wo..o.wo + d * d].iter_mut() {
                *p = rng.range_f32(-lim_attn, lim_attn);
            }
            for p in params[o.w1..o.w1 + d_ff * d].iter_mut() {
                *p = rng.range_f32(-lim_gate, lim_gate);
            }
            for p in params[o.w3..o.w3 + d_ff * d].iter_mut() {
                *p = rng.range_f32(-lim_gate, lim_gate);
            }
            for p in params[o.w2..o.w2 + d * d_ff].iter_mut() {
                *p = rng.range_f32(-lim_down, lim_down);
            }
        }

        let fn_off = final_norm_off(&cfg);
        for i in 0..d {
            params[fn_off + i] = 1.0;
        }
        let wo_off = wout_off(&cfg);
        for p in params[wo_off..wo_off + cfg.vocab_size * d].iter_mut() {
            *p = rng.range_f32(-lim_emb, lim_emb);
        }

        Ok(Self {
            cfg,
            grads: vec![0.0; total],
            params,
            ws: Workspace::default(),
        })
    }

    /// Rebuild a model from an existing flat parameter vector (checkpoints,
    /// worker processes).  Gradients start at zero.
    pub fn from_params(cfg: TransformerConfig, params: Vec<f32>) -> Result<Self> {
        cfg.validate()?;
        let want = total_params(&cfg);
        if params.len() != want {
            return Err(Error::msg(format!(
                "transformer: got {} params, layout needs {}",
                params.len(),
                want
            )));
        }
        if let Some((i, v)) = params.iter().enumerate().find(|(_, v)| !v.is_finite()) {
            return Err(Error::msg(format!(
                "transformer: parameter {i} is not finite ({v})"
            )));
        }
        Ok(Self {
            grads: vec![0.0; want],
            cfg,
            params,
            ws: Workspace::default(),
        })
    }

    /// Zero every accumulated gradient.
    #[allow(dead_code)]
    pub fn zero_grads(&mut self) {
        FRESH_GRADS.store(false, std::sync::atomic::Ordering::Relaxed);
        let n = self.grads.len();
        let nt = par_threads().min(n);
        if nt > 1 && n >= 65536 {
            let c = n.div_ceil(nt);
            std::thread::scope(|s| {
                for part in self.grads.chunks_mut(c) {
                    s.spawn(move || part.fill(0.0));
                }
            });
        } else {
            self.grads.fill(0.0);
        }
    }

    /// Training-step variant: only clear the token-embedding gradients (the
    /// only ones accumulated by scatter-add); every weight/norm gradient is
    /// written from scratch by its single producer this step, saving a full
    /// `n_params`-sized write per step.
    pub fn zero_grads_fast(&mut self) {
        let emb = (self.cfg.vocab_size * self.cfg.d_model).min(self.grads.len());
        self.grads[..emb].fill(0.0);
        FRESH_GRADS.store(true, std::sync::atomic::Ordering::Relaxed);
    }

    /// Gradient accumulation: after the first micro-batch, norm gradients and
    /// embedding scatter-adds must accumulate rather than overwrite.
    pub fn mark_accumulating(&mut self) {
        FRESH_GRADS.store(false, std::sync::atomic::Ordering::Relaxed);
    }

    #[allow(dead_code)]
    pub fn scale_grads(&mut self, scale: f32) {
        let n = self.grads.len();
        let nt = par_threads().min(n);
        if nt > 1 && n >= 65536 {
            let c = n.div_ceil(nt);
            std::thread::scope(|s| {
                for part in self.grads.chunks_mut(c) {
                    s.spawn(move || {
                        for g in part.iter_mut() {
                            *g *= scale;
                        }
                    });
                }
            });
        } else {
            for g in self.grads.iter_mut() {
                *g *= scale;
            }
        }
    }

    /// Number of f32 parameters (equals `params.len()`).
    pub fn param_count(&self) -> usize {
        self.params.len()
    }

    /// Full (non-cached) forward pass, returning `T * vocab_size` logits in
    /// row-major `[T, vocab]` order.  Intended for evaluation and for
    /// teacher-forced loss; generation should use [`Self::generate`], which
    /// keeps a KV cache.
    #[allow(dead_code)] // required public API; the CLI currently prefers generate
    pub fn forward_logits(&self, tokens: &[u32]) -> Result<Vec<f32>> {
        self.cfg.validate()?;
        if tokens.is_empty() {
            return Err(Error::msg("transformer: forward_logits needs T >= 1"));
        }
        let seq = tokens.len();
        if seq > self.cfg.max_seq {
            return Err(Error::msg(format!(
                "transformer: sequence {seq} exceeds max_seq {}",
                self.cfg.max_seq
            )));
        }
        let vocab = self.cfg.vocab_size;
        if let Some((i, &t)) = tokens
            .iter()
            .enumerate()
            .find(|(_, &t)| t as usize >= vocab)
        {
            return Err(Error::msg(format!(
                "transformer: token[{i}] = {t} outside vocab {vocab}"
            )));
        }
        let mut ws = Workspace::default();
        ws.ensure(&self.cfg, 1, seq, seq);
        ws.kv_len = 0;
        forward_batch(&self.cfg, &self.params, &mut ws, tokens, 1, seq, 0, false)?;
        Ok(ws.logits.clone())
    }

    /// Teacher-forced next-token cross-entropy and backpropagation.
    ///
    /// `tokens` and `targets` are aligned sequences of length `T <= max_seq`
    /// (normally `targets[t] == tokens[t + 1]`).  The loss is the mean over
    /// the `T` positions.  Gradients are **accumulated** into `self.grads`;
    /// call [`Self::zero_grads`] before each step.
    #[allow(dead_code)] // single-sequence entry point; the trainer uses the batch version
    pub fn loss_and_backward(&mut self, tokens: &[u32], targets: &[u32]) -> Result<f32> {
        self.cfg.validate()?;
        if tokens.is_empty() {
            return Err(Error::msg("transformer: loss needs T >= 1"));
        }
        if tokens.len() != targets.len() {
            return Err(Error::msg(format!(
                "transformer: tokens {} != targets {}",
                tokens.len(),
                targets.len()
            )));
        }
        self.loss_and_backward_batch(tokens, targets, 1, tokens.len())
    }

    /// Teacher-forced loss + backward for a whole batch in one pass.
    ///
    /// `tokens`/`targets` hold `batch * seq` ids in row-major `[batch, seq]`
    /// order; each row is a complete causal sequence (positions start at 0).
    /// The loss is the mean over `batch * seq` positions; gradients are
    /// accumulated into `self.grads` (summed over the batch — the caller
    /// divides by `batch` exactly like the per-item loop did).
    pub fn loss_and_backward_batch(
        &mut self,
        tokens: &[u32],
        targets: &[u32],
        batch: usize,
        seq: usize,
    ) -> Result<f32> {
        self.cfg.validate()?;
        if batch == 0 || seq == 0 {
            return Err(Error::msg("transformer: batch and seq must be > 0"));
        }
        if seq > self.cfg.max_seq {
            return Err(Error::msg(format!(
                "transformer: sequence {0} exceeds max_seq {1}",
                seq, self.cfg.max_seq
            )));
        }
        let want = batch
            .checked_mul(seq)
            .ok_or_else(|| Error::msg("transformer: batch*seq overflow"))?;
        if tokens.len() != want || targets.len() != want {
            return Err(Error::msg(format!(
                "transformer: batch {} x seq {} needs {want} ids, got {}/{}",
                batch,
                seq,
                tokens.len(),
                targets.len()
            )));
        }
        let vocab = self.cfg.vocab_size;
        if let Some((i, &t)) = tokens
            .iter()
            .enumerate()
            .find(|(_, &t)| t as usize >= vocab)
        {
            return Err(Error::msg(format!(
                "transformer: token[{i}] = {t} outside vocab {vocab}"
            )));
        }
        if let Some((i, &t)) = targets
            .iter()
            .enumerate()
            .find(|(_, &t)| t as usize >= vocab)
        {
            return Err(Error::msg(format!(
                "transformer: target[{i}] = {t} outside vocab {vocab}"
            )));
        }

        self.ws.ensure(&self.cfg, batch, seq, seq);
        self.ws.kv_len = 0;
        let t0 = std::time::Instant::now();
        let skip_logits = crate::gpu::hip::resident_ready() && !self.cfg.tie_embeddings;
        let mut device_forward = false;
        #[cfg(feature = "gpu")]
        if skip_logits && std::env::var("MFO_DEV_FWD").ok().as_deref() != Some("0") {
            let d = self.cfg.d_model;
            let n = batch * seq;
            let half = (d / self.cfg.n_heads) / 2;
            // RoPE tables + token embedding rows (same as forward_batch).
            if !self.ws.rope_cos_tab.is_empty() {
                for row in 0..seq {
                    let src = row * half;
                    self.ws.cos[row * half..(row + 1) * half]
                        .copy_from_slice(&self.ws.rope_cos_tab[src..src + half]);
                    self.ws.sin[row * half..(row + 1) * half]
                        .copy_from_slice(&self.ws.rope_sin_tab[src..src + half]);
                }
            } else {
                for row in 0..seq {
                    let pos = row as f64;
                    for i in 0..half {
                        let ang = pos * self.ws.freq[i];
                        self.ws.cos[row * half + i] = ang.cos() as f32;
                        self.ws.sin[row * half + i] = ang.sin() as f32;
                    }
                }
            }
            {
                let xs = &mut self.ws.xs[..n * d];
                let params = &self.params;
                for row in 0..n {
                    let tok = tokens[row] as usize;
                    xs[row * d..(row + 1) * d].copy_from_slice(&params[tok * d..(tok + 1) * d]);
                }
            }
            if let Some(xf) = crate::gpu::hip::forward_layers_device(
                &self.cfg,
                &self.params,
                &self.ws.xs[..n * d],
                &self.ws.cos,
                &self.ws.sin,
                n,
                batch,
                seq,
            ) {
                let off = self.cfg.n_layers * n * d;
                self.ws.xs[off..off + n * d].copy_from_slice(&xf);
                self.ws.kv_len = seq;
                device_forward = true;
            }
        }
        if !device_forward {
            forward_batch(&self.cfg, &self.params, &mut self.ws, tokens, batch, seq, 0, skip_logits)?;
        }
        self.ws.device_forward = device_forward;
        let tf = t0.elapsed();
        let t1 = std::time::Instant::now();
        let r = self.backward_batch(tokens, targets, batch, seq);
        if std::env::var_os("MFO_TIME").is_some() {
            eprintln!("[time] fwd {:?} bwd {:?}", tf, t1.elapsed());
        }
        r
    }

    /// Autoregressive generation with a per-layer KV cache.
    ///
    /// Returns the prompt followed by up to `max_new` sampled tokens, never
    /// exceeding `max_seq` in total.  `temperature <= 0` (or NaN) means greedy
    /// decoding; `top_k == 0` (or `top_k >= vocab_size`) means sampling from
    /// the full distribution.
    pub fn generate(
        &self,
        prompt: &[u32],
        max_new: usize,
        temperature: f32,
        top_k: usize,
        rng: &mut Rng,
    ) -> Result<Vec<u32>> {
        self.cfg.validate()?;
        if prompt.is_empty() {
            return Err(Error::msg("transformer: generate needs a non-empty prompt"));
        }
        if prompt.len() > self.cfg.max_seq {
            return Err(Error::msg(format!(
                "transformer: prompt {} exceeds max_seq {}",
                prompt.len(),
                self.cfg.max_seq
            )));
        }
        let vocab = self.cfg.vocab_size;
        if let Some((i, &t)) = prompt
            .iter()
            .enumerate()
            .find(|(_, &t)| t as usize >= vocab)
        {
            return Err(Error::msg(format!(
                "transformer: prompt[{i}] = {t} outside vocab {vocab}"
            )));
        }

        let target_len = prompt.len().saturating_add(max_new).min(self.cfg.max_seq);
        let mut out = prompt.to_vec();
        if out.len() >= target_len {
            return Ok(out);
        }

        let mut ws = Workspace::default();
        ws.ensure(&self.cfg, 1, prompt.len(), self.cfg.max_seq);
        ws.kv_len = 0;
        forward_batch(&self.cfg, &self.params, &mut ws, prompt, 1, prompt.len(), 0, false)?;
        let mut logits = ws.logits[(prompt.len() - 1) * vocab..].to_vec();

        while out.len() < target_len {
            let next = sample_from_logits(&logits, temperature, top_k, rng);
            out.push(next);
            if out.len() >= target_len {
                break;
            }
            // Feed the token we just produced so the next prediction sees it.
            let pos = out.len() - 1;
            forward_batch(&self.cfg, &self.params, &mut ws, &out[pos..pos + 1], 1, 1, pos, false)?;
            // The workspace logits buffer is sized for the prompt; a T=1 call
            // only fills the first row.
            logits = ws.logits[..vocab].to_vec();
        }
        Ok(out)
    }

    /// Like [`Transformer::generate`] but invokes `on_token` as soon as each
    /// token is sampled, which enables character-by-character streaming UIs.
    pub fn generate_stream(
        &self,
        prompt: &[u32],
        max_new: usize,
        temperature: f32,
        top_k: usize,
        rng: &mut Rng,
        mut on_token: impl FnMut(u32),
    ) -> Result<Vec<u32>> {
        self.cfg.validate()?;
        if prompt.is_empty() {
            return Err(Error::msg("transformer: generate_stream needs a non-empty prompt"));
        }
        if prompt.len() > self.cfg.max_seq {
            return Err(Error::msg(format!(
                "transformer: prompt {} exceeds max_seq {}",
                prompt.len(),
                self.cfg.max_seq
            )));
        }
        let vocab = self.cfg.vocab_size;
        if let Some((i, &t)) = prompt
            .iter()
            .enumerate()
            .find(|(_, &t)| t as usize >= vocab)
        {
            return Err(Error::msg(format!(
                "transformer: prompt[{i}] = {t} outside vocab {vocab}"
            )));
        }
        let target_len = prompt.len().saturating_add(max_new).min(self.cfg.max_seq);
        let mut out = prompt.to_vec();
        if out.len() >= target_len {
            return Ok(out);
        }
        let mut ws = Workspace::default();
        ws.ensure(&self.cfg, 1, prompt.len(), self.cfg.max_seq);
        ws.kv_len = 0;
        forward_batch(&self.cfg, &self.params, &mut ws, prompt, 1, prompt.len(), 0, false)?;
        let mut logits = ws.logits[(prompt.len() - 1) * vocab..].to_vec();
        while out.len() < target_len {
            let next = sample_from_logits(&logits, temperature, top_k, rng);
            out.push(next);
            on_token(next);
            if out.len() >= target_len {
                break;
            }
            let pos = out.len() - 1;
            forward_batch(&self.cfg, &self.params, &mut ws, &out[pos..pos + 1], 1, 1, pos, false)?;
            logits = ws.logits[..vocab].to_vec();
        }
        Ok(out)
    }

    // -----------------------------------------------------------------------
    // Forward pass
    // -----------------------------------------------------------------------    // -----------------------------------------------------------------------
    // Forward pass
    // -----------------------------------------------------------------------

    /// Test-only: cross-entropy of already-computed logits, using exactly the
    /// same f32 softmax as the backward pass.
    #[cfg(test)]
    fn loss_from_logits(&self, logits: &[f32], targets: &[u32]) -> f32 {
        let vocab = self.cfg.vocab_size;
        let mut probs = vec![0.0f32; vocab];
        let mut sum = 0.0f32;
        for row in 0..targets.len() {
            let lrow = &logits[row * vocab..(row + 1) * vocab];
            let lse = softmax_row(lrow, &mut probs);
            sum += lse - lrow[targets[row] as usize];
        }
        sum / targets.len() as f32
    }

    /// Test-only: run the model one token at a time through a KV cache and
    /// return the logits of the last fed token.
    #[cfg(test)]
    fn cached_last_logits(&self, tokens: &[u32]) -> Result<Vec<f32>> {
        if tokens.is_empty() {
            return Err(Error::msg("cached_last_logits: empty input"));
        }
        let mut ws = Workspace::default();
        ws.ensure(&self.cfg, 1, 1, self.cfg.max_seq);
        ws.kv_len = 0;
        let mut last = Vec::new();
        for (i, &tok) in tokens.iter().enumerate() {
            forward_batch(&self.cfg, &self.params, &mut ws, &[tok], 1, 1, i, false)?;
            last = ws.logits.clone();
        }
        Ok(last)
    }
}

/// Forward over `tokens` (`batch` rows of `t` ids) starting at absolute
/// position `pos_start`, appending K/V rows for the new positions.
///
/// `ws.cap` must be at least `pos_start + t`, `ws.kv_len` must equal
/// `pos_start` (the cache holds exactly the past), and `ws` must fit
/// `(batch, t)`.  Training calls this once with `pos_start == 0` and a fresh
/// cache; generation calls it per token with `t == 1`.
fn forward_batch(
    cfg: &TransformerConfig,
    params: &[f32],
    ws: &mut Workspace,
    tokens: &[u32],
    batch: usize,
    t: usize,
    pos_start: usize,
    skip_logits: bool,
) -> Result<()> {
    let d = cfg.d_model;
    let nh = cfg.n_heads;
    let half = (d / nh) / 2;
    let n = batch * t;
    if t == 0 || n != tokens.len() {
        return Err(Error::msg("transformer: forward needs T >= 1"));
    }
    if batch > ws.b || t > ws.t {
        return Err(Error::msg("transformer: workspace too small"));
    }
    let end = pos_start
        .checked_add(t)
        .ok_or_else(|| Error::msg("transformer: position overflow"))?;
    if end > ws.cap || end > cfg.max_seq {
        return Err(Error::msg(format!(
            "transformer: positions {pos_start}..{end} exceed cache/max_seq"
        )));
    }
    if ws.kv_len != pos_start {
        return Err(Error::msg(format!(
            "transformer: cache length {} != pos_start {}",
            ws.kv_len, pos_start
        )));
    }
    debug_assert!(tokens.iter().all(|&x| (x as usize) < cfg.vocab_size));

    // RoPE tables for the absolute positions of this call.
    if !ws.rope_cos_tab.is_empty() {
        for row in 0..t {
            let src = (pos_start + row) * half;
            ws.cos[row * half..(row + 1) * half]
                .copy_from_slice(&ws.rope_cos_tab[src..src + half]);
            ws.sin[row * half..(row + 1) * half]
                .copy_from_slice(&ws.rope_sin_tab[src..src + half]);
        }
    } else {
        for row in 0..t {
            let pos = (pos_start + row) as f64;
            for i in 0..half {
                let ang = pos * ws.freq[i];
                ws.cos[row * half + i] = ang.cos() as f32;
                ws.sin[row * half + i] = ang.sin() as f32;
            }
        }
    }

    // Token embedding rows (gather).
    {
        let xs = &mut ws.xs[..n * d];
        par_mut1(xs, n, d, |_, lo, hi, chunk| {
            for row in lo..hi {
                let rel = row - lo;
                let tok = tokens[row] as usize;
                chunk[rel * d..(rel + 1) * d]
                    .copy_from_slice(&params[tok * d..(tok + 1) * d]);
            }
        });
    }

    for l in 0..cfg.n_layers {
        layer_forward_batch(cfg, params, l, ws, pos_start, batch, t);
    }
    ws.kv_len = end;
    if skip_logits {
        return Ok(());
    }

    // Final RMSNorm and the untied output projection.
    let vocab = cfg.vocab_size;
    let fn_off = final_norm_off(cfg);
    rmsnorm_rows_batch(
        &ws.xs[cfg.n_layers * n * d..(cfg.n_layers + 1) * n * d],
        &params[fn_off..fn_off + d],
        &mut ws.xh,
        n,
        d,
    );
    let wo_off = wout_off(cfg);
    linear_fwd(
        &params[wo_off..wo_off + vocab * d],
        &ws.xh,
        &mut ws.logits,
        n,
        vocab,
        d,
    );
    Ok(())
}

/// One pre-norm block for a whole batch (positions `pos_start ..`), writing
/// K/V rows, `ws.xs[(l+1)]` and the backward activations.
fn layer_forward_batch(
    cfg: &TransformerConfig,
    params: &[f32],
    l: usize,
    ws: &mut Workspace,
    pos_start: usize,
    b: usize,
    t: usize,
) {
    let d = cfg.d_model;
    let f = cfg.d_ff;
    let nh = cfg.n_heads;
    let hd = d / nh;
    let half = hd / 2;
    let cap = ws.cap;
    let n = b * t;
    let scale = 1.0f32 / (hd as f32).sqrt();
    let p = params;
    let o = LayerOffsets::new(cfg, l);

    // Split `xs` so the input and output blocks can be borrowed at the same
    // time.
    let (in_block, out_block) = {
        let (head, tail) = ws.xs.split_at_mut(l * n * d);
        let _ = head;
        let (inb, outb) = tail.split_at_mut(n * d);
        (inb, &mut outb[..n * d])
    };

    let attn_required = pos_start == 0 && cap == t;
    #[cfg(feature = "gpu")]
    let attn_resident = attn_required && crate::gpu::hip::resident_ready();
    #[cfg(not(feature = "gpu"))]
    let attn_resident = false;
    #[cfg(feature = "gpu")]
    if attn_resident {
        if crate::gpu::hip::attention_forward_resident(
            l,
            cfg.n_layers,
            in_block,
            &mut ws.xmid[l * n * d..(l + 1) * n * d],
            &ws.cos,
            &ws.sin,
            n,
            d,
            nh,
            hd,
            b,
            t,
            cap,
            &p[o.wq..o.wq + d * d],
            &p[o.wk..o.wk + d * d],
            &p[o.wv..o.wv + d * d],
            &p[o.wo..o.wo + d * d],
            &p[o.n1..o.n1 + d],
        ) {
            // attention activations now live in VRAM; FFN path follows.
        } else {
            eprintln!("显存常驻: attention device 前向失败");
            std::process::exit(2);
        }
    }
    if !attn_resident {
    let t_qkv = std::time::Instant::now();
    // --- attention RMSNorm -> q/k/v (norm fused into the projections) ---
    linear_fwd3_norm(
        &p[o.wq..o.wq + d * d],
        &p[o.wk..o.wk + d * d],
        &p[o.wv..o.wv + d * d],
        &p[o.n1..o.n1 + d],
        in_block,
        &mut ws.q[l * n * d..(l + 1) * n * d],
        &mut ws.ktmp,
        &mut ws.vtmp,
        n,
        d,
        d,
    );

    if std::env::var_os("MFO_TIME").is_some() {
        eprintln!("[time] F{l} qkv {:?}", t_qkv.elapsed());
    }
    let t_rope = std::time::Instant::now();
    // RoPE on q and k at their absolute positions.
    {
        let cos = &ws.cos;
        let sin = &ws.sin;
        let q_l = &mut ws.q[l * n * d..(l + 1) * n * d];
        let ktmp = &mut ws.ktmp;
        par_mut2(q_l, d, ktmp, d, n, |_, lo, hi, qc, kc| {
            for row in lo..hi {
                let rel = row - lo;
                let r = row % t;
                let c = &cos[r * half..(r + 1) * half];
                let s = &sin[r * half..(r + 1) * half];
                rope_apply(&mut qc[rel * d..(rel + 1) * d], nh, half, c, s, false);
                rope_apply(&mut kc[rel * d..(rel + 1) * d], nh, half, c, s, false);
            }
        });
    }

    // Append post-RoPE K/V into the cache (rows are strided by `cap`).
    {
        let kv_base = l * b * cap * d;
        let kv_k = &mut ws.kv_k[kv_base..kv_base + b * cap * d];
        let kv_v = &mut ws.kv_v[kv_base..kv_base + b * cap * d];
        let ktmp = &ws.ktmp;
        let vtmp = &ws.vtmp;
        par_mut2(kv_k, cap * d, kv_v, cap * d, b, |_, lo, hi, k_c, v_c| {
            for bi in lo..hi {
                let rel = bi - lo;
                let dst = rel * cap * d + pos_start * d;
                k_c[dst..dst + t * d].copy_from_slice(&ktmp[bi * t * d..(bi + 1) * t * d]);
                v_c[dst..dst + t * d].copy_from_slice(&vtmp[bi * t * d..(bi + 1) * t * d]);
            }
        });
    }

    if std::env::var_os("MFO_TIME").is_some() {
        eprintln!("[time] F{l} rope_kv {:?}", t_rope.elapsed());
    }
    let t_att = std::time::Instant::now();
    // --- causal attention ---------------------------------------------
    {
        let q_l = &ws.q[l * n * d..(l + 1) * n * d];
        let ctx_l = &mut ws.ctx[l * n * d..(l + 1) * n * d];
        let kv_base = l * b * cap * d;
        let kv_k = &ws.kv_k[kv_base..kv_base + b * cap * d];
        let kv_v = &ws.kv_v[kv_base..kv_base + b * cap * d];
        let scr = &mut ws.attn_scr[..b * cap];
        attention_forward_batch(
            q_l,
            ctx_l,
            kv_k,
            kv_v,
            scr,
            b,
            t,
            cap,
            d,
            nh,
            hd,
            pos_start,
            scale,
        );
    }

    if std::env::var_os("MFO_TIME").is_some() {
        eprintln!("[time] F{l} attn {:?}", t_att.elapsed());
    }
    let t_wo = std::time::Instant::now();
    // --- attention output projection + residual ------------------------
    {
        let xmid_l = &mut ws.xmid[l * n * d..(l + 1) * n * d];
        let ctx_l = &ws.ctx[l * n * d..(l + 1) * n * d];
        linear_fwd_add(
            &p[o.wo..o.wo + d * d],
            ctx_l,
            xmid_l,
            &*in_block,
            n,
            d,
            d,
        );
    }

    if std::env::var_os("MFO_TIME").is_some() {
        eprintln!("[time] F{l} wo {:?}", t_wo.elapsed());
    }
    }
    let xmid_l = &ws.xmid[l * n * d..(l + 1) * n * d];
    let t_ffn = std::time::Instant::now();
    #[cfg(feature = "gpu")]
    let ffn_resident = pos_start == 0 && cap == t && crate::gpu::hip::resident_ready();
    #[cfg(not(feature = "gpu"))]
    let ffn_resident = false;
    #[cfg(feature = "gpu")]
    if ffn_resident
        && crate::gpu::hip::ffn_forward(
            l,
            cfg.n_layers,
            xmid_l,
            out_block,
            n,
            f,
            d,
            &p[o.w1..o.w1 + f * d],
            &p[o.w3..o.w3 + f * d],
            &p[o.w2..o.w2 + d * f],
            &p[o.n2..o.n2 + d],
        )
    {
        if std::env::var_os("MFO_TIME").is_some() {
            eprintln!("[time] F{l} ffn {:?}", t_ffn.elapsed());
        }
        return;
    }
    #[cfg(feature = "gpu")]
    if ffn_resident {
        eprintln!("显存常驻: FFN device 路径失败（显存是否足够？）");
        std::process::exit(2);
    }
    // --- SwiGLU FFN (norm fused into W1/W3) ----------------------------
    let xmid_l = &ws.xmid[l * n * d..(l + 1) * n * d];
    linear_fwd2_norm(
        &p[o.w1..o.w1 + f * d],
        &p[o.w3..o.w3 + f * d],
        &p[o.n2..o.n2 + d],
        xmid_l,
        &mut ws.gate[l * n * f..(l + 1) * n * f],
        &mut ws.up[l * n * f..(l + 1) * n * f],
        n,
        f,
        d,
    );

    {
        let gate_l = &ws.gate[l * n * f..(l + 1) * n * f];
        let up_l = &ws.up[l * n * f..(l + 1) * n * f];
        let h = &mut ws.h[l * n * f..(l + 1) * n * f];
        par_mut1(h, n, f, |_, lo, hi, chunk| {
            for row in lo..hi {
                let rel = row - lo;
                silu_mul(
                    &mut chunk[rel * f..(rel + 1) * f],
                    &gate_l[row * f..(row + 1) * f],
                    &up_l[row * f..(row + 1) * f],
                );
            }
        });
    }

    linear_fwd_add(
        &p[o.w2..o.w2 + d * f],
        &ws.h[l * n * f..(l + 1) * n * f],
        out_block,
        xmid_l,
        n,
        d,
        f,
    );
    if std::env::var_os("MFO_TIME").is_some() {
        eprintln!("[time] F{l} ffn {:?}", t_ffn.elapsed());
    }
}

/// Backward for the training path (`pos_start == 0`).  Recomputes the
/// attention probabilities from stored q and cached K/V, so memory stays
/// O(L*T*D) instead of O(L*H*T^2).  Gradients are accumulated into
/// `self.grads`; `ws` must contain the forward activations.
impl Transformer {
    fn backward_batch(
        &mut self,
        tokens: &[u32],
        targets: &[u32],
        batch: usize,
        t: usize,
    ) -> Result<f32> {
        let cfg = &self.cfg;
        let d = cfg.d_model;
        let vocab = cfg.vocab_size;
        let n = batch * t;
        let inv_t = 1.0f32 / t as f32;

        let Self {
            params: p,
            grads: g,
            ws,
            ..
        } = self;

        // ---- final RMSNorm + output projection ---------------------------
        let t_b0 = std::time::Instant::now();
        let x_final = &ws.xs[cfg.n_layers * n * d..(cfg.n_layers + 1) * n * d];
        let fn_off = final_norm_off(cfg);
        let wo_off = wout_off(cfg);
        rmsnorm_rows_batch(x_final, &p[fn_off..fn_off + d], &mut ws.xh, n, d);

        // Device-resident path: keep logits/dlogits in VRAM, run CE on GPU.
        let mut loss = 0.0f32;
        let mut ce_done = false;
        #[cfg(feature = "gpu")]
        if crate::gpu::hip::resident_ready() && !cfg.tie_embeddings {
            if let Some(parts) = crate::gpu::hip::logits_ce_device(
                &ws.xh,
                &p[wo_off..wo_off + vocab * d],
                targets,
                n,
                vocab,
                d,
                inv_t,
            ) {
                loss = (parts.iter().sum::<f64>() as f32) * inv_t;
                if crate::gpu::hip::bwd_w_from_dlogits(
                    &mut g[wo_off..wo_off + vocab * d],
                    &ws.xh,
                    n,
                    vocab,
                    d,
                ) {
                    let mut tmp = vec![0.0f32; n * d];
                    if crate::gpu::hip::bwd_x_from_dlogits(
                        &p[wo_off..wo_off + vocab * d],
                        &mut tmp,
                        n,
                        vocab,
                        d,
                    ) {
                        rmsnorm_bwd_batch(
                            x_final,
                            &p[fn_off..fn_off + d],
                            &tmp,
                            &mut ws.dcur,
                            &mut g[fn_off..fn_off + d],
                            n,
                            d,
                        );
                        ce_done = true;
                    }
                }
            }
        }
        #[cfg(feature = "gpu")]
        if !ce_done && crate::gpu::hip::resident_ready() && !cfg.tie_embeddings {
            return Err(Error::msg(
                "显存常驻: device CE 路径失败（检查 hip-check 的 CE 自检 / 显存）",
            ));
        }
        if !ce_done {
            let loss_parts = softmax_ce_rows(&mut ws.logits, targets, vocab, inv_t);
            loss = (loss_parts.iter().sum::<f64>() as f32) * inv_t;
            linear_bwd_w(
                &mut g[wo_off..wo_off + vocab * d],
                &ws.logits,
                &ws.xh,
                n,
                vocab,
                d,
            );
            linear_bwd_x1_rmsnorm(
                &p[wo_off..wo_off + vocab * d],
                &ws.logits,
                x_final,
                &p[fn_off..fn_off + d],
                &mut ws.dcur,
                &mut g[fn_off..fn_off + d],
                n,
                vocab,
                d,
            );
        }

        let t_final = t_b0.elapsed();
        let t_l0 = std::time::Instant::now();
        // ---- layers, last to first ---------------------------------------
        let mut device_layers = false;
        #[cfg(feature = "gpu")]
        if crate::gpu::hip::resident_ready() {
            if let Some(dc) = crate::gpu::hip::backward_layers_device(
                cfg, p, g, &ws.dcur, &ws.cos, &ws.sin, n, batch, t,
            ) {
                ws.dcur.copy_from_slice(&dc);
                device_layers = true;
            }
        }
        if !device_layers {
            if ws.device_forward {
                return Err(Error::msg(
                    "设备前向已执行但设备反向失败（不能回退宿主激活）",
                ));
            }
            for l in (0..cfg.n_layers).rev() {
                layer_backward_batch(cfg, l, p, g, ws, batch, t);
            }
        }
        let t_layers = t_l0.elapsed();
        let t_e0 = std::time::Instant::now();

        // ---- token embedding gradients -----------------------------------
        // Repeated tokens accumulate into the same embedding row.
        for row in 0..n {
            let tok = tokens[row] as usize;
            let er = tok * d;
            add_into(&mut g[er..er + d], &ws.dcur[row * d..(row + 1) * d]);
        }
        if std::env::var_os("MFO_TIME").is_some() {
            eprintln!(
                "[time] final {:?} layers {:?} embed {:?}",
                t_final,
                t_layers,
                t_e0.elapsed()
            );
        }

        Ok(loss)
    }
}

/// Backward of one pre-norm block.  `p`/`g`/`ws` are the model params,
/// gradient accumulator and forward activations.
fn layer_backward_batch(
    cfg: &TransformerConfig,
    l: usize,
    p: &[f32],
    g: &mut [f32],
    ws: &mut Workspace,
    b: usize,
    t: usize,
) {
    let d = cfg.d_model;
    let f = cfg.d_ff;
    let nh = cfg.n_heads;
    let hd = d / nh;
    let half = hd / 2;
    let cap = ws.cap;
    let n = b * t;
    let scale = 1.0f32 / (hd as f32).sqrt();
    let o = LayerOffsets::new(cfg, l);

    let x_in = &ws.xs[l * n * d..(l + 1) * n * d];
    let xmid = &ws.xmid[l * n * d..(l + 1) * n * d];
    let q_l = &ws.q[l * n * d..(l + 1) * n * d];
    let ctx_l = &ws.ctx[l * n * d..(l + 1) * n * d];
    let gate_l = &ws.gate[l * n * f..(l + 1) * n * f];
    let up_l = &ws.up[l * n * f..(l + 1) * n * f];
    let dcur = &ws.dcur;

    // Recompute the two norm outputs (cheap, saves activations).
    rmsnorm_rows_batch(xmid, &p[o.n2..o.n2 + d], &mut ws.xn2, n, d);
    rmsnorm_rows_batch(x_in, &p[o.n1..o.n1 + d], &mut ws.xn1, n, d);

    let t_ffn = std::time::Instant::now();
    let mut ffn_done = false;
    #[cfg(feature = "gpu")]
    if crate::gpu::hip::resident_ready() {
        let (_g_head, g_tail) = g.split_at_mut(o.n2);
        let (g_dn2, g_rest) = g_tail.split_at_mut(d);
        let base = o.w1 - (o.n2 + d);
        let (gw1, rest) = g_rest[base..].split_at_mut(f * d);
        let (gw3, rest2) = rest.split_at_mut(f * d);
        let (gw2, _) = rest2.split_at_mut(d * f);
        ffn_done = crate::gpu::hip::ffn_backward(
            l,
            cfg.n_layers,
            dcur,
            &mut ws.d_xmid,
            g_dn2,
            n,
            f,
            d,
            xmid,
            &p[o.n2..o.n2 + d],
            &p[o.w1..o.w1 + f * d],
            &p[o.w3..o.w3 + f * d],
            &p[o.w2..o.w2 + d * f],
            gw1,
            gw3,
            gw2,
        );
    }
    #[cfg(feature = "gpu")]
    let overlap = crate::gpu::gemm::enabled();
    #[cfg(not(feature = "gpu"))]
    let overlap = false;
    #[cfg(feature = "gpu")]
    if !ffn_done && crate::gpu::hip::resident_ready() {
        eprintln!("显存常驻: FFN device 反向失败（前向激活不在 host，不能回退）");
        std::process::exit(2);
    }
    if !ffn_done {
    // ---- FFN branch -------------------------------------------------------
    // `h` was kept per layer by the forward pass, so no SiLU recomputation.
    let h_l = &ws.h[l * n * f..(l + 1) * n * f];
    // grad W2[j, k] += sum_t dcur[t, j] * h[t, k]
    linear_bwd_w(&mut g[o.w2..o.w2 + d * f], dcur, h_l, n, d, f);
    // dh = W2^T dcur fused with the SiLU backward (da / dup written directly)
    linear_bwd_x_silu(
        &p[o.w2..o.w2 + d * f],
        dcur,
        gate_l,
        up_l,
        &mut ws.da,
        &mut ws.dup,
        n,
        d,
        f,
    );

    // Weight grads (GPU) and input grads (CPU) run concurrently: disjoint
    // gradient ranges, shared read-only activations.
    #[cfg(feature = "gpu")]
    let overlap = crate::gpu::gemm::enabled();
    #[cfg(not(feature = "gpu"))]
    let overlap = false;
    if overlap {
        let da = &ws.da;
        let dup = &ws.dup;
        let xn2 = &ws.xn2;
        let d_xmid = &mut ws.d_xmid;
        let (_g_head, g_tail) = g.split_at_mut(o.n2);
        let (g_dn2, g_rest) = g_tail.split_at_mut(d);
        let wbase = o.w1 - o.n2 - d;
        let g_w13 = &mut g_rest[wbase..wbase + 2 * f * d];
        std::thread::scope(|s| {
            let w13 = g_w13;
            let h = s.spawn(move || {
                let (gw1, gw3) = w13.split_at_mut(f * d);
                linear_bwd_w2(gw1, &mut gw3[..f * d], da, dup, xn2, n, f, d);
            });
            linear_bwd_x2_rmsnorm_add(
                &p[o.w1..o.w1 + f * d],
                da,
                &p[o.w3..o.w3 + f * d],
                dup,
                xmid,
                &p[o.n2..o.n2 + d],
                dcur,
                d_xmid,
                g_dn2,
                n,
                f,
                d,
            );
            let _ = h.join();
        });
    } else {
        {
            let (_, gtail) = g.split_at_mut(o.w1);
            let (g1, g3) = gtail.split_at_mut(f * d);
            linear_bwd_w2(g1, &mut g3[..f * d], &ws.da, &ws.dup, &ws.xn2, n, f, d);
        }
        // d_xmid = dcur + norm2 backward(W1^T da + W3^T dup), all in one pass
        linear_bwd_x2_rmsnorm_add(
            &p[o.w1..o.w1 + f * d],
            &ws.da,
            &p[o.w3..o.w3 + f * d],
            &ws.dup,
            xmid,
            &p[o.n2..o.n2 + d],
            dcur,
            &mut ws.d_xmid,
            &mut g[o.n2..o.n2 + d],
            n,
            f,
            d,
        );
    }

    }
    if std::env::var_os("MFO_TIME").is_some() {
        eprintln!("[time] L{l} ffn {:?}", t_ffn.elapsed());
    }
    let t_attn = std::time::Instant::now();
    let mut attn_done = false;
    #[cfg(feature = "gpu")]
    if crate::gpu::hip::resident_ready() && cap == t {
        let (_g_head, g_tail) = g.split_at_mut(o.n1);
        let (g_dn1, rest) = g_tail.split_at_mut(d);
        let (gwq, rest) = rest.split_at_mut(d * d);
        let (gwk, rest) = rest.split_at_mut(d * d);
        let (gwv, rest) = rest.split_at_mut(d * d);
        let (gwo, _) = rest.split_at_mut(d * d);
        attn_done = crate::gpu::hip::attention_backward_resident(
            l,
            cfg.n_layers,
            &ws.d_xmid,
            &mut ws.dcur,
            g_dn1,
            &ws.cos,
            &ws.sin,
            n,
            d,
            nh,
            hd,
            b,
            t,
            cap,
            x_in,
            &p[o.n1..o.n1 + d],
            &p[o.wq..o.wq + d * d],
            &p[o.wk..o.wk + d * d],
            &p[o.wv..o.wv + d * d],
            &p[o.wo..o.wo + d * d],
            gwq,
            gwk,
            gwv,
            gwo,
        );
        if !attn_done {
            eprintln!("显存常驻: attention device 反向失败");
            std::process::exit(2);
        }
    }
    if !attn_done {
    // ---- attention branch ------------------------------------------------
    // grad Wo[i, j] += sum_t d_xmid[t, i] * ctx[t, j]
    // d_ctx[t, j]     = sum_i d_xmid[t, i] * Wo[i, j]
    linear_bwd_w(&mut g[o.wo..o.wo + d * d], &ws.d_xmid, ctx_l, n, d, d);
    linear_bwd_x(
        &p[o.wo..o.wo + d * d],
        &ws.d_xmid,
        &mut ws.d_ctx,
        n,
        d,
        d,
    );

    ws.dq.fill(0.0);
    ws.dk.fill(0.0);
    ws.dv.fill(0.0);
    {
        let d_ctx = &ws.d_ctx;
        let kv_base = l * b * cap * d;
        let kv_k = &ws.kv_k[kv_base..kv_base + b * cap * d];
        let kv_v = &ws.kv_v[kv_base..kv_base + b * cap * d];
        let dq = &mut ws.dq;
        let dk = &mut ws.dk;
        let dv = &mut ws.dv;
        let scr = &mut ws.attn_scr[b * cap..b * cap + b * 2 * cap];
        attention_backward_batch(
            q_l, d_ctx, kv_k, kv_v, dq, dk, dv, scr, b, t, cap, d, nh, hd, scale,
        );
    }

    // RoPE is an orthogonal rotation, so its transpose is the inverse
    // rotation: apply it to the q/k gradients.
    {
        let cos = &ws.cos;
        let sin = &ws.sin;
        let dq = &mut ws.dq;
        let dk = &mut ws.dk;
        par_mut2(dq, d, dk, d, n, |_, lo, hi, dq_c, dk_c| {
            for row in lo..hi {
                let rel = row - lo;
                let r = row % t;
                rope_apply(
                    &mut dq_c[rel * d..(rel + 1) * d],
                    nh,
                    half,
                    &cos[r * half..(r + 1) * half],
                    &sin[r * half..(r + 1) * half],
                    true,
                );
                rope_apply(
                    &mut dk_c[rel * d..(rel + 1) * d],
                    nh,
                    half,
                    &cos[r * half..(r + 1) * half],
                    &sin[r * half..(r + 1) * half],
                    true,
                );
            }
        });
    }

    // grad Wq/Wk/Wv (GPU) and d_xn1 (CPU) overlap on disjoint ranges.
    if overlap {
        let dq = &ws.dq;
        let dk = &ws.dk;
        let dv = &ws.dv;
        let xn1 = &ws.xn1;
        let d_xmid = &ws.d_xmid;
        let dcur_out = &mut ws.dcur;
        let (_g_head, g_tail) = g.split_at_mut(o.n1);
        let (g_dn1, g_rest) = g_tail.split_at_mut(d);
        let wbase = o.wq - o.n1 - d;
        let g_wqkv = &mut g_rest[wbase..wbase + 3 * d * d];
        std::thread::scope(|s| {
            let wqkv = g_wqkv;
            let h = s.spawn(move || {
                let (gq, rest) = wqkv.split_at_mut(d * d);
                let (gk, gv) = rest.split_at_mut(d * d);
                linear_bwd_w3(gq, gk, &mut gv[..d * d], dq, dk, dv, xn1, n, d, d);
            });
            linear_bwd_x3_rmsnorm_add(
                &p[o.wq..o.wq + d * d],
                dq,
                &p[o.wk..o.wk + d * d],
                dk,
                &p[o.wv..o.wv + d * d],
                dv,
                x_in,
                &p[o.n1..o.n1 + d],
                d_xmid,
                dcur_out,
                g_dn1,
                n,
                d,
                d,
            );
            let _ = h.join();
        });
    } else {
        // grad Wq/Wk/Wv and d_xn1 = Wq^T dq + Wk^T dk + Wv^T dv
        {
            let (_, gtail) = g.split_at_mut(o.wq);
            let (gq, gkv) = gtail.split_at_mut(d * d);
            let (gk, gv) = gkv.split_at_mut(d * d);
            linear_bwd_w3(
                gq,
                gk,
                &mut gv[..d * d],
                &ws.dq,
                &ws.dk,
                &ws.dv,
                &ws.xn1,
                n,
                d,
                d,
            );
        }
        linear_bwd_x3_rmsnorm_add(
            &p[o.wq..o.wq + d * d],
            &ws.dq,
            &p[o.wk..o.wk + d * d],
            &ws.dk,
            &p[o.wv..o.wv + d * d],
            &ws.dv,
            x_in,
            &p[o.n1..o.n1 + d],
            &ws.d_xmid,
            &mut ws.dcur,
            &mut g[o.n1..o.n1 + d],
            n,
            d,
            d,
        );
    }
    }
    if std::env::var_os("MFO_TIME").is_some() {
        eprintln!("[time] L{l} attn {:?}", t_attn.elapsed());
    }
}

// ---------------------------------------------------------------------------
// Small numeric helpers
// ---------------------------------------------------------------------------

/// Greedy for `temperature <= 0` (or NaN), temperature/top-k sampling
/// otherwise.  `logits` are the raw output-projection scores.
fn sample_from_logits(logits: &[f32], temperature: f32, top_k: usize, rng: &mut Rng) -> u32 {
    if temperature.is_nan() || temperature <= 0.0 {
        return argmax(logits) as u32;
    }
    let vocab = logits.len();
    let k = if top_k == 0 { vocab } else { top_k.min(vocab) };
    let mut idx: Vec<usize> = (0..vocab).collect();
    if k < vocab {
        // Highest logit first; ties resolved by index for determinism.
        idx.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]).then(a.cmp(&b)));
        idx.truncate(k);
    }

    let max = idx
        .iter()
        .map(|&i| logits[i])
        .fold(f32::NEG_INFINITY, f32::max);
    let weights: Vec<f32> = idx
        .iter()
        .map(|&i| fast_exp((logits[i] - max) / temperature))
        .collect();
    let sum: f32 = weights.iter().sum();
    if !sum.is_finite() || sum <= 0.0 {
        // Degenerate (all -inf): fall back to greedy rather than panicking.
        return argmax(logits) as u32;
    }
    let mut r = rng.next_f32() * sum;
    for (pos, &i) in idx.iter().enumerate() {
        r -= weights[pos];
        if r <= 0.0 {
            return i as u32;
        }
    }
    *idx.last().unwrap() as u32
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_cfg() -> TransformerConfig {
        TransformerConfig {
            vocab_size: 16,
            d_model: 8,
            n_heads: 2,
            n_layers: 2,
            d_ff: 16,
            max_seq: 8,
            rope_theta: 10_000.0,
            tie_embeddings: false,
        }
    }

    #[test]
    fn config_validation_and_param_count() {
        let good = tiny_cfg();
        assert!(good.validate().is_ok());

        let mut rng = Rng::new(1);
        let tr = Transformer::new(good.clone(), &mut rng).unwrap();
        assert_eq!(good.param_count(), tr.params.len());
        assert_eq!(good.param_count(), tr.param_count());
        assert_eq!(tr.grads.len(), tr.params.len());

        // Layout spot-check: token emb + L layers + final norm + output.
        let d = good.d_model;
        let expected =
            2 * good.vocab_size * d + good.n_layers * (2 * d + 4 * d * d + 3 * d * good.d_ff) + d;
        assert_eq!(good.param_count(), expected);

        let mut bad = good.clone();
        bad.n_heads = 3; // 8 % 3 != 0
        assert!(bad.validate().is_err());

        let mut bad = good.clone();
        bad.d_model = 6; // head_dim 3 is odd
        assert!(bad.validate().is_err());

        let mut bad = good.clone();
        bad.n_layers = 0;
        assert!(bad.validate().is_err());

        let mut bad = good.clone();
        bad.vocab_size = 0;
        assert!(bad.validate().is_err());

        let mut bad = good.clone();
        bad.vocab_size = 65_536;
        assert!(bad.validate().is_err());

        let mut bad = good.clone();
        bad.d_model = 0;
        assert!(bad.validate().is_err());

        let mut bad = good.clone();
        bad.d_ff = 0;
        assert!(bad.validate().is_err());

        let mut bad = good.clone();
        bad.max_seq = 0;
        assert!(bad.validate().is_err());

        let mut bad = good.clone();
        bad.n_heads = 0;
        assert!(bad.validate().is_err());

        let mut bad = good.clone();
        bad.rope_theta = 0.0;
        assert!(bad.validate().is_err());

        // from_params rejects wrong lengths.
        let mut rng = Rng::new(2);
        let tr = Transformer::new(good.clone(), &mut rng).unwrap();
        let mut short = tr.params.clone();
        short.pop();
        assert!(Transformer::from_params(good, short).is_err());
    }

    #[test]
    fn forward_logits_shape_and_finite() {
        let cfg = tiny_cfg();
        let mut rng = Rng::new(3);
        let tr = Transformer::new(cfg.clone(), &mut rng).unwrap();
        let tokens = [1u32, 5, 2, 15];
        let logits = tr.forward_logits(&tokens).unwrap();
        assert_eq!(logits.len(), tokens.len() * cfg.vocab_size);
        assert!(logits.iter().all(|v| v.is_finite()));

        // Invalid token ids and over-long sequences are errors, not panics.
        assert!(tr.forward_logits(&[cfg.vocab_size as u32]).is_err());
        let too_long: Vec<u32> = (0..cfg.max_seq + 1)
            .map(|i| (i % cfg.vocab_size) as u32)
            .collect();
        assert!(tr.forward_logits(&too_long).is_err());
        assert!(tr.forward_logits(&[]).is_err());

        // logits for prefix positions are causal: running the first k tokens
        // must reproduce the same rows.
        let prefix = tr.forward_logits(&tokens[..3]).unwrap();
        for i in 0..3 * cfg.vocab_size {
            assert!((prefix[i] - logits[i]).abs() < 1e-5);
        }
    }

    #[test]
    fn gradient_check_selected_params() {
        let cfg = tiny_cfg();
        let mut rng = Rng::new(1234);
        let mut tr = Transformer::new(cfg.clone(), &mut rng).unwrap();

        let tokens: Vec<u32> = vec![1, 4, 2, 9, 3, 7];
        let targets: Vec<u32> = vec![4, 2, 9, 3, 7, 1];

        tr.zero_grads();
        let loss = tr.loss_and_backward(&tokens, &targets).unwrap();
        assert!(loss.is_finite());
        assert!(loss > 0.0);
        assert!(tr.grads.iter().all(|g| g.is_finite()));

        // The reported loss must be exactly what the public forward + CE gives.
        let logits = tr.forward_logits(&tokens).unwrap();
        let ref_loss = tr.loss_from_logits(&logits, &targets);
        assert!(
            (loss - ref_loss).abs() < 1e-5,
            "loss mismatch: {loss} vs {ref_loss}"
        );

        let d = cfg.d_model;
        let d_ff = cfg.d_ff;
        let o0 = LayerOffsets::new(&cfg, 0);
        let o1 = LayerOffsets::new(&cfg, 1);

        // One parameter from every parameter group.
        let picks = vec![
            ("token_emb", 3 * d + 5),
            ("q_layer0", o0.wq + 2 * d + 3),
            ("k_layer0", o0.wk + d + 1),
            ("v_layer1", o1.wv + 3 * d + 2),
            ("o_layer1", o1.wo + 4),
            ("norm_attn_l0", o0.n1 + 2),
            ("norm_ffn_l1", o1.n2 + 5),
            ("w1_layer0", o0.w1 + 5 * d + 4),
            ("w3_layer0", o0.w3 + 7 * d + 6),
            ("w2_layer1", o1.w2 + 3 * d_ff + 7),
            ("final_norm", final_norm_off(&cfg) + 2),
            ("wout", wout_off(&cfg) + 5 * d + 6),
        ];

        let eps = 1e-2f32;
        for (name, idx) in picks {
            let orig = tr.params[idx];
            tr.params[idx] = orig + eps;
            let lp = {
                let lg = tr.forward_logits(&tokens).unwrap();
                tr.loss_from_logits(&lg, &targets)
            };
            tr.params[idx] = orig - eps;
            let lm = {
                let lg = tr.forward_logits(&tokens).unwrap();
                tr.loss_from_logits(&lg, &targets)
            };
            tr.params[idx] = orig;

            let numeric = (lp - lm) / (2.0 * eps);
            let analytic = tr.grads[idx];
            let tol = 1e-2 * (1.0 + numeric.abs());
            assert!(
                (numeric - analytic).abs() <= tol,
                "{name} (param {idx}): analytic {analytic}, numeric {numeric}, tol {tol}"
            );
        }
    }

    #[test]
    fn training_reduces_loss() {
        let cfg = TransformerConfig {
            vocab_size: 12,
            d_model: 16,
            n_heads: 2,
            n_layers: 2,
            d_ff: 32,
            max_seq: 16,
            rope_theta: 10_000.0,
            tie_embeddings: false,
        };
        let mut rng = Rng::new(99);
        let mut tr = Transformer::new(cfg, &mut rng).unwrap();

        // One fixed tiny "sentence"; the model has to memorise it.
        let tokens = [1u32, 4, 2, 8, 5, 3, 9, 6];
        let targets = [4u32, 2, 8, 5, 3, 9, 6, 1];

        tr.zero_grads();
        let first = tr.loss_and_backward(&tokens, &targets).unwrap();

        let lr = 0.15f32;
        for _ in 0..250 {
            tr.zero_grads();
            tr.loss_and_backward(&tokens, &targets).unwrap();
            for i in 0..tr.params.len() {
                tr.params[i] -= lr * tr.grads[i];
            }
        }

        tr.zero_grads();
        let last = tr.loss_and_backward(&tokens, &targets).unwrap();
        assert!(last.is_finite());
        assert!(
            last < first * 0.3,
            "loss did not drop enough: {first} -> {last}"
        );
    }

    #[test]
    fn kv_cache_matches_full_forward() {
        let cfg = tiny_cfg();
        let mut rng = Rng::new(21);
        let tr = Transformer::new(cfg.clone(), &mut rng).unwrap();
        let vocab = cfg.vocab_size;
        let tokens = [2u32, 7, 1, 5, 3, 6];

        let full = tr.forward_logits(&tokens).unwrap();
        let cached_last = tr.cached_last_logits(&tokens).unwrap();
        assert_eq!(cached_last.len(), vocab);
        for v in 0..vocab {
            let a = cached_last[v];
            let b = full[(tokens.len() - 1) * vocab + v];
            assert!(
                (a - b).abs() < 1e-4,
                "last-row logit {v}: cached {a} vs full {b}"
            );
        }

        // Stronger: every prefix's cached logits must match the corresponding
        // row of a single full forward pass.
        for k in 1..=tokens.len() {
            let cl = tr.cached_last_logits(&tokens[..k]).unwrap();
            for v in 0..vocab {
                let a = cl[v];
                let b = full[(k - 1) * vocab + v];
                assert!(
                    (a - b).abs() < 1e-4,
                    "prefix {k}, vocab {v}: cached {a} vs full {b}"
                );
            }
        }

        // Greedy generation through the KV cache must equal greedy decoding
        // with a full forward pass at every step.
        let prompt = [2u32, 7, 1];
        let mut g_rng = Rng::new(5);
        let gen = tr.generate(&prompt, 4, 0.0, 0, &mut g_rng).unwrap();
        let mut expect = prompt.to_vec();
        for _ in 0..4 {
            let lg = tr.forward_logits(&expect).unwrap();
            let last = &lg[(expect.len() - 1) * vocab..];
            expect.push(argmax(last) as u32);
        }
        assert_eq!(gen, expect);

        // Generation never exceeds max_seq.
        let long_prompt: Vec<u32> = (0..(cfg.max_seq - 1)).map(|i| (i % vocab) as u32).collect();
        let out = tr.generate(&long_prompt, 10, 0.0, 0, &mut g_rng).unwrap();
        assert_eq!(out.len(), cfg.max_seq);
    }

    #[test]
    fn full_gradient_check_all_params() {
        let cfg = tiny_cfg();
        let mut rng = Rng::new(4242);
        let mut tr = Transformer::new(cfg.clone(), &mut rng).unwrap();
        let tokens: Vec<u32> = vec![1, 4, 2, 9, 3, 7];
        let targets: Vec<u32> = vec![4, 2, 9, 3, 7, 1];
        tr.zero_grads();
        tr.loss_and_backward(&tokens, &targets).unwrap();
        let eps = 1e-3f32;
        let mut worst = 0.0f32;
        let mut worst_i = 0usize;
        let mut bad = 0usize;
        for i in 0..tr.params.len() {
            let orig = tr.params[i];
            tr.params[i] = orig + eps;
            let lp = {
                let lg = tr.forward_logits(&tokens).unwrap();
                tr.loss_from_logits(&lg, &targets)
            };
            tr.params[i] = orig - eps;
            let lm = {
                let lg = tr.forward_logits(&tokens).unwrap();
                tr.loss_from_logits(&lg, &targets)
            };
            tr.params[i] = orig;
            let numeric = (lp - lm) / (2.0 * eps);
            let analytic = tr.grads[i];
            let err = (numeric - analytic).abs() / (1.0 + numeric.abs());
            if err > worst {
                worst = err;
                worst_i = i;
            }
            if err > 5e-3 {
                bad += 1;
            }
        }
        eprintln!(
            "worst rel err {worst} at {worst_i}; bad {bad}/{}",
            tr.params.len()
        );
        assert!(worst < 5e-3, "worst {worst} at {worst_i}, bad {bad}");
    }

    #[test]
    fn tied_embeddings_gradcheck() {
        let mut cfg = tiny_cfg();
        cfg.tie_embeddings = true;
        let mut rng = Rng::new(777);
        let mut tr = Transformer::new(cfg.clone(), &mut rng).unwrap();
        assert_eq!(tr.params.len(), cfg.param_count());
        let tokens: Vec<u32> = vec![1, 4, 2, 9, 3, 7];
        let targets: Vec<u32> = vec![4, 2, 9, 3, 7, 1];
        tr.zero_grads();
        tr.loss_and_backward(&tokens, &targets).unwrap();
        let eps = 1e-3f32;
        let mut worst = 0.0f32;
        for i in 0..tr.params.len() {
            let orig = tr.params[i];
            tr.params[i] = orig + eps;
            let lp = {
                let lg = tr.forward_logits(&tokens).unwrap();
                tr.loss_from_logits(&lg, &targets)
            };
            tr.params[i] = orig - eps;
            let lm = {
                let lg = tr.forward_logits(&tokens).unwrap();
                tr.loss_from_logits(&lg, &targets)
            };
            tr.params[i] = orig;
            let numeric = (lp - lm) / (2.0 * eps);
            let err = (numeric - tr.grads[i]).abs() / (1.0 + numeric.abs());
            worst = worst.max(err);
        }
        assert!(worst < 5e-3, "tied worst rel err {worst}");
    }

    #[test]
    fn alternate_config_gradients_and_cache() {
        let cfg = TransformerConfig {
            vocab_size: 23,
            d_model: 16,
            n_heads: 2, // head_dim 8
            n_layers: 3,
            d_ff: 24,
            max_seq: 10,
            rope_theta: 500.0,
            tie_embeddings: false,
        };
        let mut rng = Rng::new(31337);
        let mut tr = Transformer::new(cfg.clone(), &mut rng).unwrap();
        let tokens: Vec<u32> = vec![3, 1, 22, 7, 0, 19, 4, 12, 5, 9];
        let targets: Vec<u32> = vec![1, 22, 7, 0, 19, 4, 12, 5, 9, 2];
        tr.zero_grads();
        let loss = tr.loss_and_backward(&tokens, &targets).unwrap();
        let lg = tr.forward_logits(&tokens).unwrap();
        assert!((loss - tr.loss_from_logits(&lg, &targets)).abs() < 1e-5);
        let d = cfg.d_model;
        let d_ff = cfg.d_ff;
        let o0 = LayerOffsets::new(&cfg, 0);
        let o2 = LayerOffsets::new(&cfg, 2);
        let picks = vec![
            5 * d + 7,
            o0.wq + 3 * d + 2,
            o2.wk + 9 * d + 6,
            o2.wv + d + 1,
            o0.wo + 7 * d + 7,
            o2.n1 + 9,
            o0.n2 + 3,
            o2.w1 + 11 * d + 8,
            o0.w3 + 2 * d + 14,
            o2.w2 + 13 * d_ff + 3,
            final_norm_off(&cfg) + 9,
            wout_off(&cfg) + 17 * d + 5,
        ];
        let eps = 1e-2f32;
        for idx in picks {
            let orig = tr.params[idx];
            tr.params[idx] = orig + eps;
            let lp = {
                let l = tr.forward_logits(&tokens).unwrap();
                tr.loss_from_logits(&l, &targets)
            };
            tr.params[idx] = orig - eps;
            let lm = {
                let l = tr.forward_logits(&tokens).unwrap();
                tr.loss_from_logits(&l, &targets)
            };
            tr.params[idx] = orig;
            let numeric = (lp - lm) / (2.0 * eps);
            let analytic = tr.grads[idx];
            let tol = 1e-2 * (1.0 + numeric.abs());
            assert!(
                (numeric - analytic).abs() <= tol,
                "idx {idx}: {analytic} vs {numeric}"
            );
        }
        // Cache per-step vs full forward for every prefix.
        let full = tr.forward_logits(&tokens).unwrap();
        let vocab = cfg.vocab_size;
        for k in 1..=tokens.len() {
            let cl = tr.cached_last_logits(&tokens[..k]).unwrap();
            for v in 0..vocab {
                assert!((cl[v] - full[(k - 1) * vocab + v]).abs() < 1e-4);
            }
        }
        // generate with top_k
        let mut grng = Rng::new(9);
        let out = tr.generate(&tokens[..4], 5, 0.8, 7, &mut grng).unwrap();
        assert_eq!(out.len(), 9);
    }

    #[test]
    fn sampling_is_in_vocab_and_greedy_matches_argmax() {
        let cfg = tiny_cfg();
        let mut rng = Rng::new(77);
        let tr = Transformer::new(cfg.clone(), &mut rng).unwrap();
        let prompt = [3u32, 1, 4];
        let mut srng = Rng::new(8);
        for _ in 0..20 {
            let out = tr.generate(&prompt, 3, 0.7, 5, &mut srng).unwrap();
            assert_eq!(out.len(), 6);
            assert!(out.iter().all(|&t| (t as usize) < cfg.vocab_size));
        }
        let greedy = tr.generate(&prompt, 3, -1.0, 0, &mut srng).unwrap();
        let lg = tr.forward_logits(&greedy[..greedy.len() - 3]).unwrap();
        let last = &lg[(greedy.len() - 4) * cfg.vocab_size..];
        assert_eq!(greedy[greedy.len() - 3] as usize, argmax(last));
    }

    #[test]
    fn batch_matches_per_item_sum() {
        let cfg = tiny_cfg();
        let mut rng = Rng::new(555);
        let mut tr = Transformer::new(cfg.clone(), &mut rng).unwrap();
        let batch = 3usize;
        let seq = 5usize;
        let vocab = cfg.vocab_size as u32;
        let mut rng2 = Rng::new(9);
        let mut tokens = Vec::with_capacity(batch * seq);
        let mut targets = Vec::with_capacity(batch * seq);
        for _ in 0..batch {
            for _ in 0..seq {
                tokens.push(rng2.below(vocab as usize) as u32);
            }
            targets.extend_from_slice(&tokens[tokens.len() - seq + 1..]);
            targets.push(rng2.below(vocab as usize) as u32);
        }

        tr.zero_grads();
        let batch_loss = tr
            .loss_and_backward_batch(&tokens, &targets, batch, seq)
            .unwrap();
        let batch_grads = tr.grads.clone();

        // Reference: per-item accumulation.
        let mut ref_grads = vec![0.0f32; tr.params.len()];
        let mut ref_loss = 0.0f64;
        for b in 0..batch {
            tr.zero_grads();
            let lo = b * seq;
            let hi = lo + seq;
            let l = tr
                .loss_and_backward(&tokens[lo..hi], &targets[lo..hi])
                .unwrap();
            ref_loss += l as f64;
            for (a, x) in ref_grads.iter_mut().zip(tr.grads.iter()) {
                *a += *x;
            }
        }
        ref_loss /= batch as f64;
        assert!(
            ((batch_loss / batch as f32) as f64 - ref_loss).abs() < 1e-4,
            "loss {} vs {}",
            batch_loss / batch as f32,
            ref_loss
        );
        let mut worst = 0.0f32;
        for i in 0..tr.params.len() {
            let err = (batch_grads[i] - ref_grads[i]).abs() / (1.0 + ref_grads[i].abs());
            worst = worst.max(err);
        }
        eprintln!("batch-vs-per-item worst rel grad err {worst}");
        assert!(worst < 1e-4, "worst {worst}");
    }

    /// Compute-only benchmark (not part of `cargo test`): batches a full
    /// forward+backward until 10 s have passed and prints the per-iteration
    /// time.  Run with `cargo test --release bench_batch_backward -- --ignored
    /// --nocapture`.
    #[test]
    #[ignore]
    fn bench_batch_backward() {
        use std::time::{Duration, Instant};
        let cfg = TransformerConfig {
            vocab_size: 512,
            d_model: 512,
            n_heads: 8,
            n_layers: 4,
            d_ff: 2048,
            max_seq: 64,
            rope_theta: 10_000.0,
            tie_embeddings: false,
        };
        let mut rng = Rng::new(1);
        let mut tr = Transformer::new(cfg, &mut rng).unwrap();
        let batch = 4usize;
        let seq = 32usize;
        let vocab = 512u32;
        let mut rng2 = Rng::new(3);
        let mut tokens = Vec::with_capacity(batch * seq);
        let mut targets = Vec::with_capacity(batch * seq);
        for _ in 0..batch {
            for _ in 0..seq {
                tokens.push(rng2.below(vocab as usize) as u32);
            }
            targets.extend_from_slice(&tokens[tokens.len() - seq + 1..]);
            targets.push(rng2.below(vocab as usize) as u32);
        }
        for _ in 0..3 {
            tr.zero_grads();
            tr.loss_and_backward_batch(&tokens, &targets, batch, seq)
                .unwrap();
        }
        let t0 = Instant::now();
        let mut iters = 0u64;
        while t0.elapsed() < Duration::from_secs(10) {
            tr.zero_grads();
            tr.loss_and_backward_batch(&tokens, &targets, batch, seq)
                .unwrap();
            iters += 1;
        }
        let secs = t0.elapsed().as_secs_f64();
        eprintln!(
            "bench: {iters} iters in {secs:.3}s = {:.2} ms/iter = {:.0} tok/s (compute-only)",
            1000.0 * secs / iters as f64,
            (iters as f64 * (batch * seq) as f64) / secs
        );
    }

    #[test]
    fn thread_count_does_not_change_results() {
        use crate::kernels::{force_max_par, reset_max_par};
        let cfg = TransformerConfig {
            vocab_size: 32,
            d_model: 32,
            n_heads: 4,
            n_layers: 2,
            d_ff: 64,
            max_seq: 16,
            rope_theta: 10_000.0,
            tie_embeddings: false,
        };
        let mut rng = Rng::new(616);
        let mut tr = Transformer::new(cfg.clone(), &mut rng).unwrap();
        let batch = 4usize;
        let seq = 9usize;
        let vocab = cfg.vocab_size as u32;
        let mut rng2 = Rng::new(42);
        let mut tokens = Vec::with_capacity(batch * seq);
        let mut targets = Vec::with_capacity(batch * seq);
        for _ in 0..batch {
            for _ in 0..seq {
                tokens.push(rng2.below(vocab as usize) as u32);
            }
            targets.extend_from_slice(&tokens[tokens.len() - seq + 1..]);
            targets.push(rng2.below(vocab as usize) as u32);
        }

        force_max_par(1);
        tr.zero_grads();
        let l1 = tr
            .loss_and_backward_batch(&tokens, &targets, batch, seq)
            .unwrap();
        let g1 = tr.grads.clone();

        force_max_par(4);
        tr.zero_grads();
        let l4 = tr
            .loss_and_backward_batch(&tokens, &targets, batch, seq)
            .unwrap();
        let g4 = tr.grads.clone();
        reset_max_par();

        assert!((l1 - l4).abs() < 1e-5, "loss {l1} vs {l4}");
        let mut worst = 0.0f32;
        for i in 0..tr.params.len() {
            let err = (g1[i] - g4[i]).abs() / (1.0 + g1[i].abs());
            worst = worst.max(err);
        }
        eprintln!("threads 1 vs 4 worst rel grad err {worst}");
        assert!(worst < 1e-4, "worst {worst}");
    }
}
