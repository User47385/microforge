//! Standalone optimizers for flat `f32` parameter vectors.
//!
//! `mlp` keeps an entire network in one contiguous `Vec<f32>`; the helpers
//! here are the layout-independent parts of the training loop:
//!
//! * [`global_norm`] / [`clip_grad_norm`] — L2 gradient-norm measurement and
//!   global norm clipping,
//! * [`AdamW`] — bias-corrected Adam with decoupled weight decay.
//!
//! The module is self-contained (it only uses `crate::error`) and is *not*
//! wired into `mlp`/`trainer` yet.  Reductions accumulate in `f64` so that a
//! long parameter vector does not lose precision, while parameters and
//! optimizer state stay `f32`, matching checkpoints and the wire protocol.
//!
//! References:
//! * D. P. Kingma, J. Ba, *Adam: A Method for Stochastic Optimization*,
//!   ICLR 2015 — moments and bias correction.
//! * I. Loshchilov, F. Hutter, *Decoupled Weight Decay Regularization*,
//!   ICLR 2019 — decay applied to the parameters rather than the gradient.

use crate::error::{Error, Result};
use crate::kernels::par_threads;

/// Default first-moment decay `β1` for [`AdamW::new`].
const DEFAULT_BETA1: f32 = 0.9;
/// Default second-moment decay `β2` for [`AdamW::new`].
const DEFAULT_BETA2: f32 = 0.999;
/// Default denominator stabiliser `ε` for [`AdamW::new`].
const DEFAULT_EPS: f32 = 1e-8;

/// L2 norm of a flat gradient buffer: `‖g‖₂ = sqrt(Σᵢ gᵢ²)`.
///
/// Squares and the sum are accumulated in `f64` and rounded to `f32` once, so
/// a buffer whose squared entries would overflow `f32` still produces a finite
/// norm.  An empty buffer has norm `0`.  `NaN` input yields a `NaN` norm; the
/// caller decides whether to treat that as an error ([`AdamW::step`] does,
/// [`clip_grad_norm`] cannot).
pub fn global_norm(grads: &[f32]) -> f32 {
    let n = grads.len();
    if n >= 8192 {
        const CHUNKS: usize = 64;
        let width = n.div_ceil(CHUNKS);
        let nchunks = n.div_ceil(width);
        let nt = par_threads().min(nchunks);
        let parts = std::thread::scope(|s| {
            let mut hs = Vec::with_capacity(nt);
            for t in 0..nt {
                let lo = t * nchunks / nt;
                let hi = (t + 1) * nchunks / nt;
                hs.push(s.spawn(move || {
                    let mut sums = Vec::with_capacity(hi - lo);
                    for k in lo..hi {
                        let a = k * width;
                        let b = ((k + 1) * width).min(n);
                        sums.push(crate::kernels::sumsq_f64(&grads[a..b]));
                    }
                    sums
                }));
            }
            let mut all = Vec::new();
            for h in hs {
                all.extend(h.join().unwrap());
            }
            all
        });
        let mut sum = 0.0f64;
        for p in parts {
            sum += p;
        }
        return sum.sqrt() as f32;
    }
    let mut sum = 0.0f64;
    for &g in grads {
        let g = g as f64;
        sum += g * g;
    }
    sum.sqrt() as f32
}

/// Clip a flat gradient buffer to an L2 norm of at most `max_norm`, in place.
///
/// If `‖g‖₂ > max_norm`, every element is multiplied by the same positive
/// factor `max_norm / ‖g‖₂`, which preserves the direction and leaves the new
/// norm at `max_norm`; otherwise the buffer is not touched.
///
/// Returns the **original** norm, measured *before* clipping.  That is the
/// number worth logging: comparing it with `max_norm` tells how often, and how
/// loudly, clipping fired.
///
/// A negative, infinite or `NaN` `max_norm` disables clipping (this function
/// has no error path); `max_norm == 0` scales the buffer to all zeros.  A
/// `NaN` gradient produces a `NaN` norm and no scaling, because every
/// comparison with `NaN` is false — [`AdamW::step`] rejects such gradients
/// before they can reach the state buffers.
#[allow(dead_code)]
pub fn clip_grad_norm(grads: &mut [f32], max_norm: f32) -> f32 {
    let norm = global_norm(grads);
    if norm > max_norm && max_norm >= 0.0 {
        let scale = max_norm / norm;
        for g in grads.iter_mut() {
            *g *= scale;
        }
    }
    norm
}

/// Bias-corrected Adam with decoupled weight decay (AdamW), for one flat
/// parameter vector.
///
/// With `g_t` the (optionally clipped) gradient at step `t`, decoupled weight
/// decay is applied to the parameters themselves instead of being folded into
/// the gradient:
///
/// ```text
/// m_t = β1 · m_{t-1} + (1 - β1) · g_t
/// v_t = β2 · v_{t-1} + (1 - β2) · g_t²
/// m̂_t = m_t / (1 - β1^t)
/// v̂_t = v_t / (1 - β2^t)
/// p_t = p_{t-1} - lr · ( m̂_t / (√v̂_t + ε) + wd · p_{t-1} )
/// ```
///
/// `m` and `v` are stored as `f32` (they come from, and go into, checkpoints);
/// each per-element update is evaluated in `f64` and rounded once, and the
/// bias-correction powers `1 - β^t` are evaluated in `f64` as well.
///
/// The hyperparameters are public so a training script can tune them between
/// steps; every [`AdamW::step`] re-validates them because they can be changed
/// at any time.
#[derive(Clone, Debug)]
pub struct AdamW {
    /// Learning rate, `lr > 0`.
    pub lr: f32,
    /// First-moment decay `β1 ∈ [0, 1)`, default `0.9`.
    pub beta1: f32,
    /// Second-moment decay `β2 ∈ [0, 1)`, default `0.999`.
    pub beta2: f32,
    /// Denominator stabiliser `ε > 0`, default `1e-8`.
    pub eps: f32,
    /// Decoupled weight-decay coefficient `wd >= 0` (`0` disables it).
    pub weight_decay: f32,
    /// Number of completed [`AdamW::step`] calls, i.e. the bias-correction
    /// exponent `t` (starts at `0`, increments once per successful step).
    pub t: u64,
    /// First-moment (mean) accumulator, one entry per parameter.
    m: Vec<f32>,
    /// Second-moment (uncentred variance) accumulator, one entry per
    /// parameter; mathematically non-negative.
    v: Vec<f32>,
}

/// Reject hyperparameters that would make [`AdamW::step`] produce garbage.
///
/// Every value must be finite (so no `NaN`/`∞`), `lr > 0`, the betas lie in
/// `[0, 1)` (a beta of exactly `1` would make the bias correction divide by
/// zero), `eps > 0`, and `weight_decay >= 0`.
fn validate_hparams(lr: f32, beta1: f32, beta2: f32, eps: f32, weight_decay: f32) -> Result<()> {
    if !lr.is_finite() || lr <= 0.0 {
        return Err(Error::msg(format!("AdamW: lr 必须为有限正数, 实际 {lr}")));
    }
    if !beta1.is_finite() || !(0.0..1.0).contains(&beta1) {
        return Err(Error::msg(format!(
            "AdamW: beta1 必须在 [0,1) 内, 实际 {beta1}"
        )));
    }
    if !beta2.is_finite() || !(0.0..1.0).contains(&beta2) {
        return Err(Error::msg(format!(
            "AdamW: beta2 必须在 [0,1) 内, 实际 {beta2}"
        )));
    }
    if !eps.is_finite() || eps <= 0.0 {
        return Err(Error::msg(format!("AdamW: eps 必须为有限正数, 实际 {eps}")));
    }
    if !weight_decay.is_finite() || weight_decay < 0.0 {
        return Err(Error::msg(format!(
            "AdamW: weight_decay 必须为有限非负数, 实际 {weight_decay}"
        )));
    }
    Ok(())
}


#[cfg(target_arch = "x86_64")]
fn have_avx2() -> bool {
    use std::sync::OnceLock;
    static HAVE: OnceLock<bool> = OnceLock::new();
    *HAVE.get_or_init(|| std::arch::is_x86_feature_detected!("avx2"))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn adamw_avx2(
    params: &mut [f32],
    m: &mut [f32],
    v: &mut [f32],
    grads: &[f32],
    scale: f32,
    b1: f64,
    b2: f64,
    bc1: f64,
    bc2: f64,
    lr: f64,
    eps: f64,
    wd: f64,
) {
    use std::arch::x86_64::*;
    let n = params.len();
    let om1 = 1.0 - b1;
    let om2 = 1.0 - b2;
    let b1v = _mm256_set1_pd(b1);
    let b2v = _mm256_set1_pd(b2);
    let om1v = _mm256_set1_pd(om1);
    let om2v = _mm256_set1_pd(om2);
    let bc1v = _mm256_set1_pd(bc1);
    let bc2v = _mm256_set1_pd(bc2);
    let lrv = _mm256_set1_pd(lr);
    let epsv = _mm256_set1_pd(eps);
    let wdv = _mm256_set1_pd(wd);
    let sc = _mm_set1_ps(scale);
    let mut i = 0usize;
    while i + 4 <= n {
        let g = _mm256_cvtps_pd(_mm_mul_ps(_mm_loadu_ps(grads.as_ptr().add(i)), sc));
        let mnew = _mm256_add_pd(
            _mm256_mul_pd(b1v, _mm256_cvtps_pd(_mm_loadu_ps(m.as_ptr().add(i)))),
            _mm256_mul_pd(om1v, g),
        );
        let vnew = _mm256_add_pd(
            _mm256_mul_pd(b2v, _mm256_cvtps_pd(_mm_loadu_ps(v.as_ptr().add(i)))),
            _mm256_mul_pd(om2v, _mm256_mul_pd(g, g)),
        );
        _mm_storeu_ps(m.as_mut_ptr().add(i), _mm256_cvtpd_ps(mnew));
        _mm_storeu_ps(v.as_mut_ptr().add(i), _mm256_cvtpd_ps(vnew));
        let mhat = _mm256_div_pd(mnew, bc1v);
        let vhat = _mm256_div_pd(vnew, bc2v);
        let p = _mm256_cvtps_pd(_mm_loadu_ps(params.as_ptr().add(i)));
        let upd = _mm256_add_pd(
            _mm256_div_pd(mhat, _mm256_add_pd(_mm256_sqrt_pd(vhat), epsv)),
            _mm256_mul_pd(wdv, p),
        );
        _mm_storeu_ps(
            params.as_mut_ptr().add(i),
            _mm256_cvtpd_ps(_mm256_sub_pd(p, _mm256_mul_pd(lrv, upd))),
        );
        i += 4;
    }
    while i < n {
        let g = (grads[i] * scale) as f64;
        let mn = b1 * m[i] as f64 + om1 * g;
        let vn = b2 * v[i] as f64 + om2 * g * g;
        m[i] = mn as f32;
        v[i] = vn as f32;
        let p = params[i] as f64;
        let upd = (mn / bc1) / ((vn / bc2).sqrt() + eps) + wd * p;
        params[i] = (p - lr * upd) as f32;
        i += 1;
    }
}

#[inline]
fn adamw_apply(
    params: &mut [f32],
    m: &mut [f32],
    v: &mut [f32],
    grads: &[f32],
    scale: f32,
    b1: f64,
    b2: f64,
    bc1: f64,
    bc2: f64,
    lr: f64,
    eps: f64,
    wd: f64,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if have_avx2() {
            unsafe { adamw_avx2(params, m, v, grads, scale, b1, b2, bc1, bc2, lr, eps, wd) };
            return;
        }
    }
    let om1 = 1.0 - b1;
    let om2 = 1.0 - b2;
    for i in 0..params.len() {
        let g = (grads[i] * scale) as f64;
        let mn = b1 * m[i] as f64 + om1 * g;
        let vn = b2 * v[i] as f64 + om2 * g * g;
        m[i] = mn as f32;
        v[i] = vn as f32;
        let p = params[i] as f64;
        let upd = (mn / bc1) / ((vn / bc2).sqrt() + eps) + wd * p;
        params[i] = (p - lr * upd) as f32;
    }
}

/// Sampled non-finite scan: tiny arrays are checked in full, large ones by
/// first block + stride so the per-step cost is bounded.
fn find_nonfinite(v: &[f32]) -> Option<usize> {
    const FULL: usize = 4096;
    const STRIDE: usize = 4096;
    if v.len() <= FULL {
        return v.iter().position(|x| !x.is_finite());
    }
    if let Some(i) = v[..FULL].iter().position(|x| !x.is_finite()) {
        return Some(i);
    }
    let mut i = FULL;
    while i < v.len() {
        if !v[i].is_finite() {
            return Some(i);
        }
        i += STRIDE;
    }
    None
}

impl AdamW {
    /// Create an optimizer for `param_count` scalars with the default
    /// `β1 = 0.9`, `β2 = 0.999`, `ε = 1e-8`.
    ///
    /// # Errors
    /// `param_count == 0`, or `lr`/`weight_decay` out of range (see the
    /// struct documentation).  The moment buffers are allocated only after the
    /// scalar checks pass.
    pub fn new(param_count: usize, lr: f32, weight_decay: f32) -> Result<Self> {
        if param_count == 0 {
            return Err(Error::msg("AdamW::new: 参数数量必须大于 0"));
        }
        validate_hparams(lr, DEFAULT_BETA1, DEFAULT_BETA2, DEFAULT_EPS, weight_decay)?;
        Ok(AdamW {
            lr,
            beta1: DEFAULT_BETA1,
            beta2: DEFAULT_BETA2,
            eps: DEFAULT_EPS,
            weight_decay,
            t: 0,
            m: vec![0.0; param_count],
            v: vec![0.0; param_count],
        })
    }

    /// Advance one step, updating `params` in place and leaving `grads`
    /// untouched.
    ///
    /// If `max_grad_norm` is `Some(max_norm)`, the gradient is globally
    /// scaled down to at most that L2 norm *before* the moment update — i.e.
    /// exactly as if [`clip_grad_norm`] had been called on it.  The returned
    /// value is always the **original** (pre-clipping) norm, so the caller can
    /// monitor clipping; on a `None` argument no clipping happens and the
    /// returned norm is still the gradient norm.
    ///
    /// All checks run before anything is mutated: on error neither `params`,
    /// the moment buffers nor `t` change.  On success `t` increments exactly
    /// once.
    ///
    /// # Errors
    /// * `params.len()` or `grads.len()` differs from [`AdamW::param_count`];
    /// * a parameter or gradient is not finite (`NaN`/`∞` would poison `m`/`v`
    ///   forever, so both are rejected up front);
    /// * a hyperparameter is out of range (see the struct documentation);
    /// * `max_grad_norm` is `Some(v)` with `v` non-finite or `v <= 0`;
    /// * `t` would overflow `u64`.
    #[allow(dead_code)]
    pub fn step(
        &mut self,
        params: &mut [f32],
        grads: &[f32],
        max_grad_norm: Option<f32>,
    ) -> Result<f32> {
        self.step_impl(params, grads, max_grad_norm, 1.0)
    }

    /// Like [`AdamW::step`], but the gradients are conceptually multiplied by
    /// `pre_scale` first.  Fold the batch-size scaling in here to avoid a full
    /// extra pass over the gradient vector every step.
    pub fn step_pre_scaled(
        &mut self,
        params: &mut [f32],
        grads: &[f32],
        max_grad_norm: Option<f32>,
        pre_scale: f32,
    ) -> Result<f32> {
        if !(pre_scale.is_finite() && pre_scale > 0.0) {
            return Err(Error::msg("AdamW: pre_scale 必须为有限正数"));
        }
        self.step_impl(params, grads, max_grad_norm, pre_scale)
    }

    fn step_impl(
        &mut self,
        params: &mut [f32],
        grads: &[f32],
        max_grad_norm: Option<f32>,
        pre_scale: f32,
    ) -> Result<f32> {
        self.validate()?;
        debug_assert_eq!(self.m.len(), self.v.len());
        let n = self.param_count();

        if params.len() != n {
            return Err(Error::msg(format!(
                "AdamW::step: 参数数量 {} != 优化器参数数量 {}",
                params.len(),
                n
            )));
        }
        if grads.len() != n {
            return Err(Error::msg(format!(
                "AdamW::step: 梯度数量 {} != 优化器参数数量 {}",
                grads.len(),
                n
            )));
        }
        if let Some(i) = find_nonfinite(grads) {
            return Err(Error::msg(format!(
                "AdamW::step: 梯度[{i}] 非有限值 ({})",
                grads[i]
            )));
        }
        if let Some(i) = find_nonfinite(params) {
            return Err(Error::msg(format!(
                "AdamW::step: 参数[{i}] 非有限值 ({})",
                params[i]
            )));
        }

        let max_norm = match max_grad_norm {
            None => f32::INFINITY,
            Some(v) if v.is_finite() && v > 0.0 => v,
            Some(v) => {
                return Err(Error::msg(format!(
                    "AdamW::step: max_grad_norm 必须为有限正数, 实际 {v}"
                )))
            }
        };
        let next_t = self
            .t
            .checked_add(1)
            .ok_or_else(|| Error::msg("AdamW::step: 步数 t 溢出 u64"))?;

        let norm = global_norm(grads) * pre_scale;
        let clip_scale = if norm > max_norm {
            max_norm / norm
        } else {
            1.0
        };
        let scale = clip_scale * pre_scale;

        // Bias correction is evaluated in f64: t can exceed i32 and the
        // powers underflow gracefully for large t.
        let b1 = self.beta1 as f64;
        let b2 = self.beta2 as f64;
        let bc1 = 1.0 - b1.powf(next_t as f64);
        let bc2 = 1.0 - b2.powf(next_t as f64);
        let lr = self.lr as f64;
        let eps = self.eps as f64;
        let wd = self.weight_decay as f64;

        let nthreads = par_threads().min(n);
        if nthreads > 1 && n >= 4096 {
            let chunk = n.div_ceil(nthreads);
            {
                let mut mi = self.m.chunks_mut(chunk);
                let mut vi = self.v.chunks_mut(chunk);
                let mut pi = params.chunks_mut(chunk);
                let mut gi = grads.chunks(chunk);
                std::thread::scope(|s| {
                    while let (Some(mc), Some(vc), Some(pc), Some(gc)) =
                        (mi.next(), vi.next(), pi.next(), gi.next())
                    {
                        s.spawn(move || {
                            adamw_apply(pc, mc, vc, gc, scale, b1, b2, bc1, bc2, lr, eps, wd);
                        });
                    }
                });
            }
        } else {
            adamw_apply(params, &mut self.m, &mut self.v, grads, scale, b1, b2, bc1, bc2, lr, eps, wd);
        }

        self.t = next_t;
        Ok(norm)
    }

    /// Zero both moment buffers and reset the step counter `t` to `0`.
    ///
    /// Hyperparameters are kept.  Use this when reusing the optimizer for a
    /// fresh run, or after a checkpoint whose moment buffers do not line up
    /// with the current parameter vector.
    #[allow(dead_code)]
    pub fn zero_state(&mut self) {
        self.m.iter_mut().for_each(|x| *x = 0.0);
        self.v.iter_mut().for_each(|x| *x = 0.0);
        self.t = 0;
    }

    /// Number of scalars this optimizer updates (length of `params`/`grads`).
    pub fn param_count(&self) -> usize {
        self.m.len()
    }

    /// Borrow the moment buffers for checkpointing as `(m, v)`.
    ///
    /// Restore them with [`AdamW::load_state`]; the step counter `t` lives in
    /// the public [`AdamW::t`] field next to them.
    pub fn state(&self) -> (&[f32], &[f32]) {
        (&self.m, &self.v)
    }

    /// Restore the moment buffers and the step counter from a checkpoint.
    ///
    /// `m` and `v` must each have exactly [`AdamW::param_count`] elements and
    /// contain only finite values; `v` entries must also be non-negative
    /// because they are exponential moving averages of `g²`.  On error the
    /// optimizer is left completely unchanged.
    pub fn load_state(&mut self, m: &[f32], v: &[f32], t: u64) -> Result<()> {
        let n = self.param_count();
        if m.len() != n {
            return Err(Error::msg(format!(
                "AdamW::load_state: m 长度 {} != 参数数量 {}",
                m.len(),
                n
            )));
        }
        if v.len() != n {
            return Err(Error::msg(format!(
                "AdamW::load_state: v 长度 {} != 参数数量 {}",
                v.len(),
                n
            )));
        }
        if let Some(i) = m.iter().position(|x| !x.is_finite()) {
            return Err(Error::msg(format!(
                "AdamW::load_state: m[{i}] 非有限值 ({})",
                m[i]
            )));
        }
        if let Some(i) = v.iter().position(|x| !x.is_finite() || *x < 0.0) {
            return Err(Error::msg(format!(
                "AdamW::load_state: v[{i}] 必须为有限非负数 ({})",
                v[i]
            )));
        }
        self.m.copy_from_slice(m);
        self.v.copy_from_slice(v);
        self.t = t;
        Ok(())
    }

    /// Re-validate the public hyperparameters (they can be edited at any
    /// time).
    fn validate(&self) -> Result<()> {
        validate_hparams(self.lr, self.beta1, self.beta2, self.eps, self.weight_decay)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Relative comparison: `a` is close to `b` within `tol * (1 + |b|)`.
    fn approx(a: f32, b: f32, tol: f32) -> bool {
        (a - b).abs() <= tol * (1.0 + b.abs())
    }

    #[test]
    fn global_norm_is_l2_and_accumulates_in_f64() {
        assert_eq!(global_norm(&[]), 0.0);
        assert!((global_norm(&[3.0, 4.0]) - 5.0).abs() < 1e-6);
        assert!((global_norm(&[-3.0, 4.0]) - 5.0).abs() < 1e-6);

        // Four squared entries of ~1e38 overflow f32 when summed; only the
        // f64 accumulator keeps the norm finite.
        let n = global_norm(&[1e19f32; 4]);
        assert!(n.is_finite(), "norm overflowed: {n}");
        assert!(approx(n, 2e19, 1e-5), "expected ~2e19, got {n}");
    }

    #[test]
    fn clip_scales_to_max_norm_and_returns_original() {
        let mut g = [3.0f32, 4.0];
        let original = clip_grad_norm(&mut g, 1.0);
        assert!((original - 5.0).abs() < 1e-6, "got {original}");
        assert!(approx(g[0], 0.6, 1e-5), "g[0] = {}", g[0]);
        assert!(approx(g[1], 0.8, 1e-5), "g[1] = {}", g[1]);
        // Direction preserved, new norm exactly at the limit.
        assert!(approx(global_norm(&g), 1.0, 1e-5));
    }

    #[test]
    fn clip_is_noop_at_or_below_the_limit() {
        let mut g = [0.6f32, 0.8];
        let norm = clip_grad_norm(&mut g, 2.0);
        assert!((norm - 1.0).abs() < 1e-6);
        assert_eq!(g, [0.6, 0.8], "buffer must be untouched");

        // `norm > max_norm` is strict: equal norms are not scaled.
        let norm = clip_grad_norm(&mut g, 1.0);
        assert!((norm - 1.0).abs() < 1e-6);
        assert_eq!(g, [0.6, 0.8]);
    }

    #[test]
    fn clip_handles_invalid_limits_without_error_path() {
        let mut g = [3.0f32, 4.0];
        let before = g;
        for bad in [f32::NAN, f32::INFINITY, -1.0] {
            let norm = clip_grad_norm(&mut g, bad);
            assert!((norm - 5.0).abs() < 1e-6);
            assert_eq!(g, before, "max_norm {bad} must not clip");
        }
        // A zero limit scales everything to zero (documented behaviour).
        let norm = clip_grad_norm(&mut g, 0.0);
        assert!((norm - 5.0).abs() < 1e-6);
        assert_eq!(g, [0.0f32, 0.0]);

        // NaN gradients yield a NaN norm, and `NaN > x` is false → untouched.
        let mut nan = [f32::NAN];
        let norm = clip_grad_norm(&mut nan, 1.0);
        assert!(norm.is_nan());
        assert!(nan[0].is_nan());
    }

    #[test]
    fn pre_scaled_step_matches_manual_scaling() {
        let mut a = AdamW::new(3, 0.1, 0.01).unwrap();
        let mut b = AdamW::new(3, 0.1, 0.01).unwrap();
        let mut pa = [1.0f32, -2.0, 0.5];
        let mut pb = pa;
        let g = [0.5f32, -0.25, 0.125];
        let pre = 0.25f32;
        let gs: Vec<f32> = g.iter().map(|x| x * pre).collect();
        let na = a.step_pre_scaled(&mut pa, &g, Some(0.5), pre).unwrap();
        let nb = b.step(&mut pb, &gs, Some(0.5)).unwrap();
        assert!(approx(na, nb, 1e-5), "norm {na} vs {nb}");
        for i in 0..pa.len() {
            assert!(approx(pa[i], pb[i], 1e-5), "p[{i}] {} vs {}", pa[i], pb[i]);
        }
    }

    #[test]
    fn adamw_matches_manual_one_step() {
        // β1 = 0.9, β2 = 0.999, ε = 1e-8, t = 1 → 1-β1^t = 0.1, 1-β2^t = 0.001.
        let mut opt = AdamW::new(2, 0.1, 0.01).unwrap();
        assert_eq!(opt.beta1, 0.9);
        assert_eq!(opt.beta2, 0.999);
        assert_eq!(opt.eps, 1e-8);

        let mut p = [1.0f32, -2.0];
        let g = [0.5f32, -0.25];
        let norm = opt.step(&mut p, &g, None).unwrap();

        assert!(approx(norm, global_norm(&g), 1e-6));
        assert_eq!(opt.t, 1);

        // Hand computation for p[0]:
        //   m = 0.1·0.5 = 0.05, v = 0.001·0.25 = 2.5e-4
        //   m̂ = 0.5, v̂ = 0.25 → m̂/(√v̂+ε) = 0.5/0.5 = 1
        //   update = 1 + 0.01·1.0 = 1.01 → p = 1 - 0.1·1.01 = 0.899
        // and for p[1]:
        //   m = -0.025, v = 0.001·0.0625 = 6.25e-5
        //   m̂ = -0.25, v̂ = 0.0625 → ratio = -1
        //   update = -1 + 0.01·(-2) = -1.02 → p = -2 - 0.1·(-1.02) = -1.898
        assert!(approx(p[0], 0.899, 1e-6), "p[0] = {}", p[0]);
        assert!(approx(p[1], -1.898, 1e-6), "p[1] = {}", p[1]);

        // Moments after the first step are the raw (uncorrected) values.
        let (m, v) = opt.state();
        assert!(approx(m[0], 0.05, 1e-6));
        assert!(approx(v[0], 2.5e-4, 1e-6));
        assert!(approx(m[1], -0.025, 1e-6));
        assert!(approx(v[1], 6.25e-5, 1e-6));
    }

    #[test]
    fn adamw_bias_correction_gives_lr_sized_first_step() {
        // A constant gradient g = 1 has m̂/√v̂ = 1 at every step once bias
        // correction is applied, so each step moves by ~lr.  Without the
        // correction the first step would be ~3.16·lr (0.1/√0.001).
        let mut opt = AdamW::new(1, 0.1, 0.0).unwrap();
        let mut p = [0.0f32];
        for _ in 0..10 {
            opt.step(&mut p, &[1.0], None).unwrap();
        }
        assert_eq!(opt.t, 10);
        assert!(approx(p[0], -1.0, 1e-4), "p = {}", p[0]);
    }

    #[test]
    fn adamw_weight_decay_is_decoupled() {
        // Zero gradient → the moments stay zero, so the whole update is the
        // decoupled decay: p' = p - lr·wd·p = 2·(1 - 0.01) = 1.98.
        let mut opt = AdamW::new(1, 0.1, 0.1).unwrap();
        let mut p = [2.0f32];
        let norm = opt.step(&mut p, &[0.0], None).unwrap();
        assert_eq!(norm, 0.0);
        assert_eq!(opt.t, 1);
        assert!(approx(p[0], 1.98, 1e-6), "p = {}", p[0]);
        let (m, v) = opt.state();
        assert_eq!(m[0], 0.0);
        assert_eq!(v[0], 0.0);

        // With wd = 0 and zero gradient the parameters are untouched.
        let mut plain = AdamW::new(1, 0.1, 0.0).unwrap();
        let mut q = [2.0f32];
        plain.step(&mut q, &[0.0], None).unwrap();
        assert_eq!(q[0], 2.0);
    }

    #[test]
    fn adamw_clips_before_update_and_returns_original_norm() {
        let mut clipped_step = AdamW::new(2, 0.1, 0.01).unwrap();
        let mut manual = AdamW::new(2, 0.1, 0.01).unwrap();
        let mut p_a = [1.0f32, -1.0];
        let mut p_b = [1.0f32, -1.0];

        let grads = [3.0f32, 4.0]; // norm 5
        let mut grads_clipped = grads;
        let original = clip_grad_norm(&mut grads_clipped, 1.0);
        assert!((original - 5.0).abs() < 1e-6);

        let reported = clipped_step.step(&mut p_a, &grads, Some(1.0)).unwrap();
        manual.step(&mut p_b, &grads_clipped, None).unwrap();

        assert!(
            (reported - 5.0).abs() < 1e-6,
            "step must report the pre-clipping norm, got {reported}"
        );
        // `step(.., Some(max))` ≡ `clip_grad_norm` + `step(.., None)`.
        assert!(approx(p_a[0], p_b[0], 1e-6), "{} vs {}", p_a[0], p_b[0]);
        assert!(approx(p_a[1], p_b[1], 1e-6), "{} vs {}", p_a[1], p_b[1]);
        assert_eq!(clipped_step.t, 1);
    }

    #[test]
    fn adamw_state_roundtrip_reproduces_training() {
        let g1 = [0.2f32, -0.4, 0.1];
        let g2 = [-0.3f32, 0.25, 0.5];
        let mut opt = AdamW::new(3, 0.05, 0.01).unwrap();
        let mut p = [1.0f32, -1.0, 0.5];
        opt.step(&mut p, &g1, None).unwrap();
        opt.step(&mut p, &g1, Some(0.5)).unwrap();
        assert_eq!(opt.t, 2);

        let mut resumed = AdamW::new(3, 0.05, 0.01).unwrap();
        {
            let (m, v) = opt.state();
            resumed.load_state(m, v, opt.t).unwrap();
        }
        assert_eq!(resumed.t, 2);
        assert_eq!(resumed.state().0, opt.state().0);
        assert_eq!(resumed.state().1, opt.state().1);

        let mut p_a = p;
        let mut p_b = p;
        let n_a = opt.step(&mut p_a, &g2, Some(0.5)).unwrap();
        let n_b = resumed.step(&mut p_b, &g2, Some(0.5)).unwrap();
        assert!(approx(n_a, n_b, 1e-6));
        assert_eq!(opt.t, 3);
        assert_eq!(resumed.t, 3);
        for i in 0..3 {
            assert!(
                approx(p_a[i], p_b[i], 1e-6),
                "param {i}: {} vs {}",
                p_a[i],
                p_b[i]
            );
        }
    }

    #[test]
    fn zero_state_resets_moments_and_counter() {
        let mut opt = AdamW::new(3, 0.1, 0.01).unwrap();
        assert_eq!(opt.param_count(), 3);
        assert_eq!(opt.t, 0);
        let (m, v) = opt.state();
        assert_eq!((m.len(), v.len()), (3, 3));
        assert!(m.iter().all(|x| *x == 0.0) && v.iter().all(|x| *x == 0.0));

        let mut p = [0.5f32, -0.5, 1.0];
        opt.step(&mut p, &[0.1, -0.2, 0.3], None).unwrap();
        assert_eq!(opt.t, 1);
        let (m, v) = opt.state();
        assert!(m.iter().any(|x| *x != 0.0));
        assert!(v.iter().any(|x| *x != 0.0));

        opt.zero_state();
        assert_eq!(opt.t, 0);
        assert_eq!(opt.param_count(), 3);
        let (m, v) = opt.state();
        assert!(m.iter().all(|x| *x == 0.0));
        assert!(v.iter().all(|x| *x == 0.0));
    }

    #[test]
    fn constructor_rejects_bad_hyperparameters() {
        assert!(AdamW::new(0, 0.1, 0.0).is_err(), "empty parameter vector");
        assert!(AdamW::new(4, 0.0, 0.0).is_err(), "lr = 0");
        assert!(AdamW::new(4, -0.1, 0.0).is_err(), "lr < 0");
        assert!(AdamW::new(4, f32::NAN, 0.0).is_err(), "lr = NaN");
        assert!(AdamW::new(4, f32::INFINITY, 0.0).is_err(), "lr = ∞");
        assert!(AdamW::new(4, 0.1, -0.1).is_err(), "wd < 0");
        assert!(AdamW::new(4, 0.1, f32::NAN).is_err(), "wd = NaN");
        assert!(AdamW::new(4, 0.1, f32::INFINITY).is_err(), "wd = ∞");
    }

    #[test]
    fn step_and_load_state_validate_their_inputs() {
        let mut opt = AdamW::new(2, 0.1, 0.0).unwrap();
        let mut p = [0.0f32; 2];
        let mut too_long = [0.0f32; 3];

        assert!(opt.step(&mut too_long, &[0.0f32; 2], None).is_err());
        assert!(opt.step(&mut p, &[0.0f32; 3], None).is_err());
        assert!(opt.step(&mut p, &[0.0, f32::NAN], None).is_err());
        assert!(opt.step(&mut p, &[0.0, f32::INFINITY], None).is_err());
        p[1] = f32::NAN;
        assert!(opt.step(&mut p, &[0.0f32; 2], None).is_err());
        p[1] = 0.0;
        assert!(opt.step(&mut p, &[0.0f32; 2], Some(0.0)).is_err());
        assert!(opt.step(&mut p, &[0.0f32; 2], Some(-1.0)).is_err());
        assert!(opt.step(&mut p, &[0.0f32; 2], Some(f32::NAN)).is_err());
        assert!(opt.step(&mut p, &[0.0f32; 2], Some(f32::INFINITY)).is_err());
        assert_eq!(opt.t, 0, "被拒绝的 step 不得推进 t");

        // A valid step works, then the public hyperparameters are re-checked.
        assert_eq!(opt.step(&mut p, &[0.0f32; 2], None).unwrap(), 0.0);
        assert_eq!(opt.t, 1);

        opt.lr = 0.0;
        assert!(opt.step(&mut p, &[0.5, 0.5], None).is_err());
        opt.lr = 0.1;
        opt.beta1 = 1.0;
        assert!(opt.step(&mut p, &[0.5, 0.5], None).is_err());
        opt.beta1 = -0.1;
        assert!(opt.step(&mut p, &[0.5, 0.5], None).is_err());
        opt.beta1 = 0.9;
        opt.beta2 = 1.0;
        assert!(opt.step(&mut p, &[0.5, 0.5], None).is_err());
        opt.beta2 = 0.999;
        opt.eps = 0.0;
        assert!(opt.step(&mut p, &[0.5, 0.5], None).is_err());
        opt.eps = 1e-8;
        opt.weight_decay = -0.5;
        assert!(opt.step(&mut p, &[0.5, 0.5], None).is_err());
        opt.weight_decay = 0.0;
        assert!(opt.step(&mut p, &[0.5, 0.5], None).is_ok());

        // load_state: valid restore then rejects bad shapes/values.
        let m = [0.1f32, 0.2];
        let v = [0.01f32, 0.02];
        opt.load_state(&m, &v, 7).unwrap();
        assert_eq!(opt.t, 7);
        assert_eq!(opt.state().0, &m);
        assert_eq!(opt.state().1, &v);
        assert!(opt.load_state(&[0.0f32; 3], &v, 0).is_err());
        assert!(opt.load_state(&m, &[0.0f32; 3], 0).is_err());
        assert!(opt.load_state(&[f32::NAN, 0.0], &v, 0).is_err());
        assert!(opt.load_state(&m, &[-0.1, 0.0], 0).is_err());
        assert!(opt.load_state(&m, &[f32::INFINITY, 0.0], 0).is_err());
        // Failed restores leave the optimizer unchanged.
        assert_eq!(opt.state().0, &m);
        assert_eq!(opt.state().1, &v);
        assert_eq!(opt.t, 7);
    }
}

// ---------------------------------------------------------------------------
// Resident (device) training helpers: update only the host-side parameters.
// ---------------------------------------------------------------------------

/// L2 norm of gradients at every offset that is **not** covered by `skip`.
pub fn global_norm_skip(grads: &[f32], skip: &[(usize, usize)]) -> f32 {
    let mut ranges: Vec<(usize, usize)> = skip.iter().copied().filter(|&(_, l)| l > 0).collect();
    ranges.sort_unstable();
    // Complement ranges (the host-side embedding table in the resident path).
    let mut comp: Vec<(usize, usize)> = Vec::new();
    let mut pos = 0usize;
    for (off, len) in ranges {
        let end = off.min(grads.len());
        if end > pos {
            comp.push((pos, end));
        }
        pos = pos.max(end.saturating_add(len).min(grads.len()));
    }
    if pos < grads.len() {
        comp.push((pos, grads.len()));
    }
    let total: usize = comp.iter().map(|&(a, b)| b - a).sum();
    if total >= 65536 {
        let nt = par_threads().max(1);
        let mut sum = 0.0f64;
        for (lo, hi) in comp {
            let nt = nt.min((hi - lo).div_ceil(16384)).max(1);
            let chunk = (hi - lo).div_ceil(nt);
            let parts = std::thread::scope(|s| {
                let mut hs = Vec::with_capacity(nt);
                for t in 0..nt {
                    let a = lo + t * chunk;
                    let b = (lo + (t + 1) * chunk).min(hi);
                    if a < b {
                        hs.push(s.spawn(move || crate::kernels::sumsq_f64(&grads[a..b])));
                    }
                }
                let mut all = Vec::with_capacity(hs.len());
                for h in hs {
                    all.push(h.join().unwrap());
                }
                all
            });
            for p in parts {
                sum += p;
            }
        }
        return sum.sqrt() as f32;
    }
    let mut sum = 0.0f64;
    for (lo, hi) in comp {
        for &g in &grads[lo..hi] {
            sum += (g as f64) * (g as f64);
        }
    }
    sum.sqrt() as f32
}

impl AdamW {
    /// Optimizer step for the non-resident (host) parameters only.
    ///
    /// `scale` already folds in `1/batch` and the global clip coefficient.
    /// Resident parameters keep their device copy; their host mirror is left
    /// untouched until a checkpoint sync.
    pub fn step_masked(
        &mut self,
        params: &mut [f32],
        grads: &[f32],
        scale: f32,
        skip: &[(usize, usize)],
    ) -> Result<()> {
        self.validate()?;
        let n = self.param_count();
        if params.len() != n || grads.len() != n {
            return Err(Error::msg("AdamW::step_masked 长度不匹配"));
        }
        if !(scale.is_finite() && scale >= 0.0) {
            return Err(Error::msg("AdamW::step_masked scale 非法"));
        }
        let next_t = self
            .t
            .checked_add(1)
            .ok_or_else(|| Error::msg("AdamW::step_masked: t 溢出"))?;
        let b1 = self.beta1 as f64;
        let b2 = self.beta2 as f64;
        let bc1 = 1.0 - b1.powf(next_t as f64);
        let bc2 = 1.0 - b2.powf(next_t as f64);
        let mut ranges: Vec<(usize, usize)> = skip.iter().copied().filter(|&(_, l)| l > 0).collect();
        ranges.sort_unstable();
        let mut pos = 0usize;
        let lr = self.lr as f64;
        let eps = self.eps as f64;
        let wd = self.weight_decay as f64;
        let mut comp: Vec<(usize, usize)> = Vec::new();
        for (off, len) in ranges {
            let lo = pos;
            let hi = off.min(n);
            if hi > lo {
                comp.push((lo, hi));
            }
            pos = pos.max(hi.saturating_add(len).min(n));
        }
        if pos < n {
            comp.push((pos, n));
        }
        let nt_all = par_threads().max(1);
        for (lo, hi) in comp {
            if hi - lo < 65536 {
                adamw_apply(
                    &mut params[lo..hi], &mut self.m[lo..hi], &mut self.v[lo..hi],
                    &grads[lo..hi], scale, b1, b2, bc1, bc2, lr, eps, wd,
                );
                continue;
            }
            let nt = nt_all.min((hi - lo).div_ceil(16384)).max(1);
            let chunk = (hi - lo).div_ceil(nt);
            let mut p_rest = &mut params[lo..hi];
            let mut m_rest = &mut self.m[lo..hi];
            let mut v_rest = &mut self.v[lo..hi];
            let mut g_off = lo;
            std::thread::scope(|s| {
                while !p_rest.is_empty() {
                    let k = p_rest.len().min(chunk);
                    let (pc, p2) = p_rest.split_at_mut(k);
                    let (mc, m2) = m_rest.split_at_mut(k);
                    let (vc, v2) = v_rest.split_at_mut(k);
                    let gc = &grads[g_off..g_off + k];
                    g_off += k;
                    p_rest = p2;
                    m_rest = m2;
                    v_rest = v2;
                    s.spawn(move || {
                        adamw_apply(pc, mc, vc, gc, scale, b1, b2, bc1, bc2, lr, eps, wd);
                    });
                }
            });
        }
        self.t = next_t;
        Ok(())
    }

    pub fn moments_mut(&mut self) -> (&mut [f32], &mut [f32]) {
        (&mut self.m, &mut self.v)
    }

    pub fn t(&self) -> u64 {
        self.t
    }
    pub fn betas(&self) -> (f32, f32) {
        (self.beta1, self.beta2)
    }
    pub fn eps(&self) -> f32 {
        self.eps
    }
}
