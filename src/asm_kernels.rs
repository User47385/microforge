//! Hand-written x86-64 assembly kernels with runtime CPU feature dispatch.
//!
//! This module is the lower-level counterpart to `crate::kernels`'s intrinsic
//! SIMD paths: the hot inner loops here are literal machine instructions
//! assembled from a `global_asm!` block (Intel syntax), selected at run time
//! with `is_x86_feature_detected!`:
//!
//! * `avx2+fma`  — 256-bit AVX2/FMA, four independent vector accumulators.
//! * `avx512f`   — 512-bit AVX-512F, **opt-in** via `MFO_AVX512=1` (same
//!   switch as `kernels.rs`), feature-detected and then self-checked against
//!   the scalar reference before it is trusted.  On this checkout's test host
//!   AVX-512 is not present, so that path is compiled and linked but not
//!   exercised by the tests.
//! * `scalar`    — pure-Rust fallback, used on non-x86-64/non-Linux targets
//!   or when the host lacks AVX2+FMA.
//!
//! # API
//!
//! ```text
//! dot_f32(a, b)               -> f32    sum(a[i] * b[i])
//! sumsq_f32(a)                -> f32    sum(a[i] * a[i])          (f32 accum)
//! sumsq_f64(a)                -> f64    sum(a[i] * a[i])          (f64 accum)
//! axpy_f32(alpha, x, y)                y[i] += alpha * x[i]
//! scaled_add_f32(dst, scale, src)      dst[i] += scale * src[i]   (alias of axpy_f32)
//! mul_assign_f32(dst, scale, src)      dst[i] = scale * src[i]
//! active_backend()            -> Backend
//! Backend::name()             -> &'static str
//! ```
//!
//! All public entry points assert that their slices have equal lengths (the
//! assembly reads exactly `len` elements, so a mismatch would otherwise be
//! out-of-bounds memory access rather than a panic).  Lengths may be zero.
//!
//! # Numeric contract
//!
//! * `dot_f32` and `sumsq_f32` accumulate in **f32** with FMA; they do *not*
//!   accumulate in f64.  The final horizontal reduction is also f32.  This
//!   matches `kernels::dot`'s f32 contract (existing AVX2/AVX-512 intrinsic
//!   kernels also accumulate in f32).
//! * `sumsq_f64` accumulates in **f64** (products are widened to f64 before
//!   squaring and FMA-accumulated in f64), matching `kernels::sumsq_f64`,
//!   which is used for gradient-norm clipping.  Prefer this over `sumsq_f32`
//!   wherever the existing call site wants `f64`.
//! * `axpy_f32` uses FMA (single rounding) rather than a rounded multiply
//!   followed by a rounded add; results can differ from a naive scalar
//!   `y[i] += alpha * x[i]` by at most a few ulps.
//! * `mul_assign_f32` performs exactly one f32 multiply per element.
//!
//! # Limitations
//!
//! * Assembly is only compiled for `x86_64` Linux (System V AMD64 ABI).  On
//!   every other target the same public API runs the scalar fallback.
//! * AVX2+FMA and AVX-512F use unaligned loads/stores (`vmovups`), so callers
//!   do not need to align slices.
//! * The assembly kernels are single-threaded; they do not parallelise over
//!   the slice.  Multi-threaded callers should split the slices themselves.
//! * Only the kernels listed above are implemented.  `dot4`/`dot8`,
//!   `rmsnorm_*`, and fused activation kernels remain in `kernels.rs`.
//! * AVX-512 is opt-in and unvalidated on the test host.  The AVX-512
//!   assembly is runtime self-checked before first use; if the self-check
//!   fails, dispatch falls back to AVX2+FMA.
//! * `MFO_AVX512` is read once, on the first kernel call.  Changing it after
//!   dispatch has been initialised has no effect.

// Not wired into the training hot paths yet; the module is compiled into the
// binary (and exercised by its tests) before the Lead switches call sites over.
#![allow(dead_code)]

use std::sync::OnceLock;

/// Kernel backend selected for this process.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backend {
    /// Portable pure-Rust fallback.
    Scalar,
    /// 256-bit AVX2 + FMA assembly (default on capable x86-64 hosts).
    Avx2Fma,
    /// 512-bit AVX-512F assembly (opt-in with `MFO_AVX512=1`).
    Avx512f,
}

impl Backend {
    /// Human-readable backend name, used in logs/tests.
    pub const fn name(self) -> &'static str {
        match self {
            Backend::Scalar => "scalar",
            Backend::Avx2Fma => "avx2+fma",
            Backend::Avx512f => "avx512f",
        }
    }
}

/// Whether this binary was compiled with the x86-64 assembly kernels.
///
/// Note that this only says the assembly object code is present; use
/// [`active_backend`] to see whether it is actually selected at run time.
pub const fn assembly_compiled() -> bool {
    cfg!(all(target_arch = "x86_64", target_os = "linux"))
}

/// Backend actually selected on this host (cached after the first call).
#[inline]
pub fn active_backend() -> Backend {
    static ACTIVE: OnceLock<Backend> = OnceLock::new();
    *ACTIVE.get_or_init(select_backend)
}

// ---------------------------------------------------------------------------
// Scalar fallbacks (also the numeric reference for the tests/self-check)
// ---------------------------------------------------------------------------

fn scalar_dot(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len();
    let mut i = 0usize;
    let (mut s0, mut s1, mut s2, mut s3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    while i + 4 <= n {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
        i += 4;
    }
    let mut s = (s0 + s1) + (s2 + s3);
    while i < n {
        s += a[i] * b[i];
        i += 1;
    }
    s
}

fn scalar_sumsq_f32(a: &[f32]) -> f32 {
    let n = a.len();
    let mut i = 0usize;
    let (mut s0, mut s1, mut s2, mut s3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    while i + 4 <= n {
        s0 += a[i] * a[i];
        s1 += a[i + 1] * a[i + 1];
        s2 += a[i + 2] * a[i + 2];
        s3 += a[i + 3] * a[i + 3];
        i += 4;
    }
    let mut s = (s0 + s1) + (s2 + s3);
    while i < n {
        s += a[i] * a[i];
        i += 1;
    }
    s
}

fn scalar_sumsq_f64(a: &[f32]) -> f64 {
    let mut acc = 0.0f64;
    for &x in a {
        let x = x as f64;
        acc += x * x;
    }
    acc
}

fn scalar_axpy(alpha: f32, x: &[f32], y: &mut [f32]) {
    for i in 0..x.len() {
        y[i] += alpha * x[i];
    }
}

fn scalar_mul_assign(dst: &mut [f32], scale: f32, src: &[f32]) {
    for i in 0..src.len() {
        dst[i] = scale * src[i];
    }
}

// ---------------------------------------------------------------------------
// Backend selection
// ---------------------------------------------------------------------------

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
fn select_backend() -> Backend {
    use std::arch::is_x86_feature_detected;
    let avx2_fma = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    if !avx2_fma {
        return Backend::Scalar;
    }
    let opt_in = std::env::var("MFO_AVX512")
        .map(|v| v == "1")
        .unwrap_or(false);
    if opt_in && avx512_selfcheck() {
        return Backend::Avx512f;
    }
    Backend::Avx2Fma
}

#[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
fn select_backend() -> Backend {
    Backend::Scalar
}

/// Validate every AVX-512F kernel against the scalar reference once before
/// trusting the AVX-512 backend.  This mirrors the safety net in `kernels.rs`
/// (`MFO_AVX512` opt-in + runtime self-check): the assembly is exercised on
/// this binary's actual CPU rather than assumed correct from cross-builds.
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
fn avx512_selfcheck() -> bool {
    use std::arch::is_x86_feature_detected;
    if !(is_x86_feature_detected!("avx512f")
        && is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("fma"))
    {
        return false;
    }
    static OK: OnceLock<bool> = OnceLock::new();
    *OK.get_or_init(|| {
        let mk = |n: usize, seed: u32| -> Vec<f32> {
            (0..n)
                .map(|i| {
                    let v = (i as u32).wrapping_mul(37).wrapping_add(seed) % 101;
                    v as f32 * 0.031 - 1.5
                })
                .collect()
        };
        for &n in &[1usize, 7, 15, 16, 17, 63, 64, 65, 777, 1003] {
            let a = mk(n, 1);
            let b = mk(n, 2);
            unsafe {
                let got = x86::dot_avx512(&a, &b);
                if !close_f32(got, scalar_dot(&a, &b), 1e-3) {
                    return false;
                }
                let got = x86::sumsq_f32_avx512(&a);
                if !close_f32(got, scalar_sumsq_f32(&a), 1e-3) {
                    return false;
                }
                let got = x86::sumsq_f64_avx512(&a);
                if !close_f64(got, scalar_sumsq_f64(&a), 1e-7) {
                    return false;
                }
                let mut y = mk(n, 3);
                let mut y_ref = y.clone();
                x86::axpy_avx512(0.75, &a, &mut y);
                scalar_axpy(0.75, &a, &mut y_ref);
                if !y.iter().zip(&y_ref).all(|(&p, &q)| close_f32(p, q, 1e-4)) {
                    return false;
                }
                let mut dst = mk(n, 4);
                let mut dst_ref = dst.clone();
                x86::mul_assign_avx512(&mut dst, -0.5, &a);
                scalar_mul_assign(&mut dst_ref, -0.5, &a);
                if !dst
                    .iter()
                    .zip(&dst_ref)
                    .all(|(&p, &q)| close_f32(p, q, 1e-5))
                {
                    return false;
                }
            }
        }
        true
    })
}

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
fn close_f32(got: f32, want: f32, rel: f32) -> bool {
    (got - want).abs() <= rel * (1.0 + want.abs())
}

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
fn close_f64(got: f64, want: f64, rel: f64) -> bool {
    (got - want).abs() <= rel * (1.0 + want.abs())
}

// ---------------------------------------------------------------------------
// Public kernels
// ---------------------------------------------------------------------------

/// `sum(a[i] * b[i])` using the best available backend.
///
/// Accumulation is f32 with FMA; see the module docs.
///
/// # Panics
/// Panics if `a.len() != b.len()`.
#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "dot_f32: slice length mismatch");
    dot_with(active_backend(), a, b)
}

/// `sum(a[i] * a[i])` with f32 accumulation using the best available backend.
///
/// For gradient-norm clipping or anything that needs the existing
/// `kernels::sumsq_f64` contract, use [`sumsq_f64`] instead.
#[inline]
pub fn sumsq_f32(a: &[f32]) -> f32 {
    sumsq_f32_with(active_backend(), a)
}

/// `sum(a[i] * a[i])` with **f64** accumulation using the best available
/// backend (f32 inputs are widened before squaring).
#[inline]
pub fn sumsq_f64(a: &[f32]) -> f64 {
    sumsq_f64_with(active_backend(), a)
}

/// `y[i] += alpha * x[i]` using the best available backend (FMA where
/// available).
///
/// # Panics
/// Panics if `x.len() != y.len()`.
#[inline]
pub fn axpy_f32(alpha: f32, x: &[f32], y: &mut [f32]) {
    assert_eq!(x.len(), y.len(), "axpy_f32: slice length mismatch");
    axpy_with(active_backend(), alpha, x, y);
}

/// `dst[i] += scale * src[i]` — alias for [`axpy_f32`] with the argument order
/// of `kernels::scaled_add(dst, scale, src)`.
///
/// # Panics
/// Panics if `dst.len() != src.len()`.
#[inline]
pub fn scaled_add_f32(dst: &mut [f32], scale: f32, src: &[f32]) {
    axpy_f32(scale, src, dst);
}

/// `dst[i] = scale * src[i]` using the best available backend.
///
/// The argument order matches `kernels::mul_assign(dst, scale, src)`.
///
/// # Panics
/// Panics if `dst.len() != src.len()`.
#[inline]
pub fn mul_assign_f32(dst: &mut [f32], scale: f32, src: &[f32]) {
    assert_eq!(dst.len(), src.len(), "mul_assign_f32: slice length mismatch");
    mul_assign_with(active_backend(), dst, scale, src);
}

// ---------------------------------------------------------------------------
// Dispatch (private; tests call it with an explicit backend)
// ---------------------------------------------------------------------------

#[inline]
fn dot_with(backend: Backend, a: &[f32], b: &[f32]) -> f32 {
    match backend {
        #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
        Backend::Avx2Fma => unsafe { x86::dot_avx2(a, b) },
        #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
        Backend::Avx512f => unsafe { x86::dot_avx512(a, b) },
        _ => scalar_dot(a, b),
    }
}

#[inline]
fn sumsq_f32_with(backend: Backend, a: &[f32]) -> f32 {
    match backend {
        #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
        Backend::Avx2Fma => unsafe { x86::sumsq_f32_avx2(a) },
        #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
        Backend::Avx512f => unsafe { x86::sumsq_f32_avx512(a) },
        _ => scalar_sumsq_f32(a),
    }
}

#[inline]
fn sumsq_f64_with(backend: Backend, a: &[f32]) -> f64 {
    match backend {
        #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
        Backend::Avx2Fma => unsafe { x86::sumsq_f64_avx2(a) },
        #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
        Backend::Avx512f => unsafe { x86::sumsq_f64_avx512(a) },
        _ => scalar_sumsq_f64(a),
    }
}

#[inline]
fn axpy_with(backend: Backend, alpha: f32, x: &[f32], y: &mut [f32]) {
    match backend {
        #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
        Backend::Avx2Fma => unsafe { x86::axpy_avx2(alpha, x, y) },
        #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
        Backend::Avx512f => unsafe { x86::axpy_avx512(alpha, x, y) },
        _ => scalar_axpy(alpha, x, y),
    }
}

#[inline]
fn mul_assign_with(backend: Backend, dst: &mut [f32], scale: f32, src: &[f32]) {
    match backend {
        #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
        Backend::Avx2Fma => unsafe { x86::mul_assign_avx2(dst, scale, src) },
        #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
        Backend::Avx512f => unsafe { x86::mul_assign_avx512(dst, scale, src) },
        _ => scalar_mul_assign(dst, scale, src),
    }
}

// ---------------------------------------------------------------------------
// x86-64 Linux assembly
// ---------------------------------------------------------------------------

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
mod x86 {
    use std::arch::global_asm;

    // System V AMD64 ABI:
    //   integer args: rdi, rsi, rdx, rcx, r8, r9
    //   float args:   xmm0..xmm7
    //   return:       eax / xmm0
    // All vector registers are caller-saved on this ABI, and the kernels touch
    // no callee-saved GPRs and never touch the stack.
    //
    // Kernel signatures (extern "C"):
    //   dot_avx2fma(a=rdi, b=rsi, n=rdx)        -> xmm0
    //   sumsq_f32_avx2fma(v=rdi, n=rsi)          -> xmm0
    //   sumsq_f64_avx2fma(v=rdi, n=rsi)          -> xmm0
    //   axpy_avx2fma(x=rdi, y=rsi, n=rdx, alpha=xmm0)
    //   mul_assign_avx2(y=rdi, x=rsi, n=rdx, alpha=xmm0)
    // The AVX-512F variants take the same arguments.
    global_asm!(
        r#"
.intel_syntax noprefix
.text

# ===========================================================================
# AVX2 + FMA kernels
# ===========================================================================

# ---------------------------------------------------------------------------
# f32 dot product: ymm0..ymm3 are four independent accumulators.  64 floats
# (8 vectors) per main-loop iteration, then 8-float vectors, then scalar tail.
# ---------------------------------------------------------------------------
.p2align 5
.globl mf_asm_dot_avx2fma
.hidden mf_asm_dot_avx2fma
.type mf_asm_dot_avx2fma, @function
mf_asm_dot_avx2fma:
    xor eax, eax
    vxorps ymm0, ymm0, ymm0
    vxorps ymm1, ymm1, ymm1
    vxorps ymm2, ymm2, ymm2
    vxorps ymm3, ymm3, ymm3
    mov rcx, rdx
    shr rcx, 6
    test rcx, rcx
    je .Ldot_avx2_vec
.p2align 4
.Ldot_avx2_loop64:
    vmovups ymm4, [rdi + rax*4]
    vmovups ymm5, [rsi + rax*4]
    vfmadd231ps ymm0, ymm4, ymm5
    vmovups ymm6, [rdi + rax*4 + 32]
    vmovups ymm7, [rsi + rax*4 + 32]
    vfmadd231ps ymm1, ymm6, ymm7
    vmovups ymm8, [rdi + rax*4 + 64]
    vmovups ymm9, [rsi + rax*4 + 64]
    vfmadd231ps ymm2, ymm8, ymm9
    vmovups ymm10, [rdi + rax*4 + 96]
    vmovups ymm11, [rsi + rax*4 + 96]
    vfmadd231ps ymm3, ymm10, ymm11
    vmovups ymm4, [rdi + rax*4 + 128]
    vmovups ymm5, [rsi + rax*4 + 128]
    vfmadd231ps ymm0, ymm4, ymm5
    vmovups ymm6, [rdi + rax*4 + 160]
    vmovups ymm7, [rsi + rax*4 + 160]
    vfmadd231ps ymm1, ymm6, ymm7
    vmovups ymm8, [rdi + rax*4 + 192]
    vmovups ymm9, [rsi + rax*4 + 192]
    vfmadd231ps ymm2, ymm8, ymm9
    vmovups ymm10, [rdi + rax*4 + 224]
    vmovups ymm11, [rsi + rax*4 + 224]
    vfmadd231ps ymm3, ymm10, ymm11
    add rax, 64
    dec rcx
    jne .Ldot_avx2_loop64
.Ldot_avx2_vec:
    lea rcx, [rax + 8]
    cmp rcx, rdx
    ja .Ldot_avx2_reduce
.p2align 4
.Ldot_avx2_vec_loop:
    vmovups ymm4, [rdi + rax*4]
    vmovups ymm5, [rsi + rax*4]
    vfmadd231ps ymm0, ymm4, ymm5
    add rax, 8
    lea rcx, [rax + 8]
    cmp rcx, rdx
    jbe .Ldot_avx2_vec_loop
.Ldot_avx2_reduce:
    vaddps ymm0, ymm0, ymm1
    vaddps ymm2, ymm2, ymm3
    vaddps ymm0, ymm0, ymm2
    vextractf128 xmm1, ymm0, 1
    vaddps xmm0, xmm0, xmm1
    vpermilps xmm1, xmm0, 0x4e
    vaddps xmm0, xmm0, xmm1
    vpermilps xmm1, xmm0, 0xb1
    vaddss xmm0, xmm0, xmm1
.Ldot_avx2_scalar:
    cmp rax, rdx
    jae .Ldot_avx2_done
.Ldot_avx2_scalar_loop:
    vmovss xmm1, [rdi + rax*4]
    vmovss xmm2, [rsi + rax*4]
    vfmadd231ss xmm0, xmm1, xmm2
    inc rax
    cmp rax, rdx
    jb .Ldot_avx2_scalar_loop
.Ldot_avx2_done:
    vzeroupper
    ret
.size mf_asm_dot_avx2fma, .-mf_asm_dot_avx2fma

# ---------------------------------------------------------------------------
# f32 sum of squares: same skeleton as dot with b == a.
# ---------------------------------------------------------------------------
.p2align 5
.globl mf_asm_sumsq_f32_avx2fma
.hidden mf_asm_sumsq_f32_avx2fma
.type mf_asm_sumsq_f32_avx2fma, @function
mf_asm_sumsq_f32_avx2fma:
    xor eax, eax
    vxorps ymm0, ymm0, ymm0
    vxorps ymm1, ymm1, ymm1
    vxorps ymm2, ymm2, ymm2
    vxorps ymm3, ymm3, ymm3
    mov rcx, rsi
    shr rcx, 6
    test rcx, rcx
    je .Lsq32_avx2_vec
.p2align 4
.Lsq32_avx2_loop64:
    vmovups ymm4, [rdi + rax*4]
    vfmadd231ps ymm0, ymm4, ymm4
    vmovups ymm6, [rdi + rax*4 + 32]
    vfmadd231ps ymm1, ymm6, ymm6
    vmovups ymm8, [rdi + rax*4 + 64]
    vfmadd231ps ymm2, ymm8, ymm8
    vmovups ymm10, [rdi + rax*4 + 96]
    vfmadd231ps ymm3, ymm10, ymm10
    vmovups ymm4, [rdi + rax*4 + 128]
    vfmadd231ps ymm0, ymm4, ymm4
    vmovups ymm6, [rdi + rax*4 + 160]
    vfmadd231ps ymm1, ymm6, ymm6
    vmovups ymm8, [rdi + rax*4 + 192]
    vfmadd231ps ymm2, ymm8, ymm8
    vmovups ymm10, [rdi + rax*4 + 224]
    vfmadd231ps ymm3, ymm10, ymm10
    add rax, 64
    dec rcx
    jne .Lsq32_avx2_loop64
.Lsq32_avx2_vec:
    lea rcx, [rax + 8]
    cmp rcx, rsi
    ja .Lsq32_avx2_reduce
.p2align 4
.Lsq32_avx2_vec_loop:
    vmovups ymm4, [rdi + rax*4]
    vfmadd231ps ymm0, ymm4, ymm4
    add rax, 8
    lea rcx, [rax + 8]
    cmp rcx, rsi
    jbe .Lsq32_avx2_vec_loop
.Lsq32_avx2_reduce:
    vaddps ymm0, ymm0, ymm1
    vaddps ymm2, ymm2, ymm3
    vaddps ymm0, ymm0, ymm2
    vextractf128 xmm1, ymm0, 1
    vaddps xmm0, xmm0, xmm1
    vpermilps xmm1, xmm0, 0x4e
    vaddps xmm0, xmm0, xmm1
    vpermilps xmm1, xmm0, 0xb1
    vaddss xmm0, xmm0, xmm1
.Lsq32_avx2_scalar:
    cmp rax, rsi
    jae .Lsq32_avx2_done
.Lsq32_avx2_scalar_loop:
    vmovss xmm1, [rdi + rax*4]
    vfmadd231ss xmm0, xmm1, xmm1
    inc rax
    cmp rax, rsi
    jb .Lsq32_avx2_scalar_loop
.Lsq32_avx2_done:
    vzeroupper
    ret
.size mf_asm_sumsq_f32_avx2fma, .-mf_asm_sumsq_f32_avx2fma

# ---------------------------------------------------------------------------
# f64 sum of squares with AVX2: 4 f32 lanes are widened to 4 f64 lanes with
# vcvtps2pd, then squared and accumulated with vfmadd231pd.  16 floats per
# main iteration into four f64 accumulators.
# ---------------------------------------------------------------------------
.p2align 5
.globl mf_asm_sumsq_f64_avx2fma
.hidden mf_asm_sumsq_f64_avx2fma
.type mf_asm_sumsq_f64_avx2fma, @function
mf_asm_sumsq_f64_avx2fma:
    xor eax, eax
    vxorpd ymm0, ymm0, ymm0
    vxorpd ymm1, ymm1, ymm1
    vxorpd ymm2, ymm2, ymm2
    vxorpd ymm3, ymm3, ymm3
    mov rcx, rsi
    shr rcx, 4
    test rcx, rcx
    je .Lsq64_avx2_vec
.p2align 4
.Lsq64_avx2_loop16:
    vcvtps2pd ymm4, xmmword ptr [rdi + rax*4]
    vfmadd231pd ymm0, ymm4, ymm4
    vcvtps2pd ymm5, xmmword ptr [rdi + rax*4 + 16]
    vfmadd231pd ymm1, ymm5, ymm5
    vcvtps2pd ymm6, xmmword ptr [rdi + rax*4 + 32]
    vfmadd231pd ymm2, ymm6, ymm6
    vcvtps2pd ymm7, xmmword ptr [rdi + rax*4 + 48]
    vfmadd231pd ymm3, ymm7, ymm7
    add rax, 16
    dec rcx
    jne .Lsq64_avx2_loop16
.Lsq64_avx2_vec:
    lea rcx, [rax + 4]
    cmp rcx, rsi
    ja .Lsq64_avx2_reduce
.p2align 4
.Lsq64_avx2_vec_loop:
    vcvtps2pd ymm4, xmmword ptr [rdi + rax*4]
    vfmadd231pd ymm0, ymm4, ymm4
    add rax, 4
    lea rcx, [rax + 4]
    cmp rcx, rsi
    jbe .Lsq64_avx2_vec_loop
.Lsq64_avx2_reduce:
    vaddpd ymm0, ymm0, ymm1
    vaddpd ymm2, ymm2, ymm3
    vaddpd ymm0, ymm0, ymm2
    vextractf128 xmm1, ymm0, 1
    vaddpd xmm0, xmm0, xmm1
    vpermilpd xmm1, xmm0, 1
    vaddsd xmm0, xmm0, xmm1
.Lsq64_avx2_scalar:
    cmp rax, rsi
    jae .Lsq64_avx2_done
.Lsq64_avx2_scalar_loop:
    vmovss xmm1, [rdi + rax*4]
    vcvtss2sd xmm1, xmm1, xmm1
    vfmadd231sd xmm0, xmm1, xmm1
    inc rax
    cmp rax, rsi
    jb .Lsq64_avx2_scalar_loop
.Lsq64_avx2_done:
    vzeroupper
    ret
.size mf_asm_sumsq_f64_avx2fma, .-mf_asm_sumsq_f64_avx2fma

# ---------------------------------------------------------------------------
# y += alpha * x (AVX2 + FMA), 32 floats per main iteration.
# ---------------------------------------------------------------------------
.p2align 5
.globl mf_asm_axpy_avx2fma
.hidden mf_asm_axpy_avx2fma
.type mf_asm_axpy_avx2fma, @function
mf_asm_axpy_avx2fma:
    vbroadcastss ymm8, xmm0
    xor eax, eax
    mov rcx, rdx
    shr rcx, 5
    test rcx, rcx
    je .Laxpy_avx2_vec
.p2align 4
.Laxpy_avx2_loop32:
    vmovups ymm4, [rdi + rax*4]
    vmovups ymm5, [rsi + rax*4]
    vfmadd231ps ymm5, ymm4, ymm8
    vmovups [rsi + rax*4], ymm5
    vmovups ymm6, [rdi + rax*4 + 32]
    vmovups ymm7, [rsi + rax*4 + 32]
    vfmadd231ps ymm7, ymm6, ymm8
    vmovups [rsi + rax*4 + 32], ymm7
    vmovups ymm9, [rdi + rax*4 + 64]
    vmovups ymm10, [rsi + rax*4 + 64]
    vfmadd231ps ymm10, ymm9, ymm8
    vmovups [rsi + rax*4 + 64], ymm10
    vmovups ymm11, [rdi + rax*4 + 96]
    vmovups ymm12, [rsi + rax*4 + 96]
    vfmadd231ps ymm12, ymm11, ymm8
    vmovups [rsi + rax*4 + 96], ymm12
    add rax, 32
    dec rcx
    jne .Laxpy_avx2_loop32
.Laxpy_avx2_vec:
    lea rcx, [rax + 8]
    cmp rcx, rdx
    ja .Laxpy_avx2_scalar
.p2align 4
.Laxpy_avx2_vec_loop:
    vmovups ymm4, [rdi + rax*4]
    vmovups ymm5, [rsi + rax*4]
    vfmadd231ps ymm5, ymm4, ymm8
    vmovups [rsi + rax*4], ymm5
    add rax, 8
    lea rcx, [rax + 8]
    cmp rcx, rdx
    jbe .Laxpy_avx2_vec_loop
.Laxpy_avx2_scalar:
    cmp rax, rdx
    jae .Laxpy_avx2_done
.Laxpy_avx2_scalar_loop:
    vmovss xmm1, [rdi + rax*4]
    vmovss xmm2, [rsi + rax*4]
    vfmadd231ss xmm2, xmm1, xmm8
    vmovss [rsi + rax*4], xmm2
    inc rax
    cmp rax, rdx
    jb .Laxpy_avx2_scalar_loop
.Laxpy_avx2_done:
    vzeroupper
    ret
.size mf_asm_axpy_avx2fma, .-mf_asm_axpy_avx2fma

# ---------------------------------------------------------------------------
# y = alpha * x (AVX2; multiply only, no FMA needed).
# ---------------------------------------------------------------------------
.p2align 5
.globl mf_asm_mul_assign_avx2
.hidden mf_asm_mul_assign_avx2
.type mf_asm_mul_assign_avx2, @function
mf_asm_mul_assign_avx2:
    vbroadcastss ymm8, xmm0
    xor eax, eax
    mov rcx, rdx
    shr rcx, 5
    test rcx, rcx
    je .Lmul_avx2_vec
.p2align 4
.Lmul_avx2_loop32:
    vmovups ymm4, [rsi + rax*4]
    vmulps ymm4, ymm4, ymm8
    vmovups [rdi + rax*4], ymm4
    vmovups ymm5, [rsi + rax*4 + 32]
    vmulps ymm5, ymm5, ymm8
    vmovups [rdi + rax*4 + 32], ymm5
    vmovups ymm6, [rsi + rax*4 + 64]
    vmulps ymm6, ymm6, ymm8
    vmovups [rdi + rax*4 + 64], ymm6
    vmovups ymm7, [rsi + rax*4 + 96]
    vmulps ymm7, ymm7, ymm8
    vmovups [rdi + rax*4 + 96], ymm7
    add rax, 32
    dec rcx
    jne .Lmul_avx2_loop32
.Lmul_avx2_vec:
    lea rcx, [rax + 8]
    cmp rcx, rdx
    ja .Lmul_avx2_scalar
.p2align 4
.Lmul_avx2_vec_loop:
    vmovups ymm4, [rsi + rax*4]
    vmulps ymm4, ymm4, ymm8
    vmovups [rdi + rax*4], ymm4
    add rax, 8
    lea rcx, [rax + 8]
    cmp rcx, rdx
    jbe .Lmul_avx2_vec_loop
.Lmul_avx2_scalar:
    cmp rax, rdx
    jae .Lmul_avx2_done
.Lmul_avx2_scalar_loop:
    vmovss xmm1, [rsi + rax*4]
    vmulss xmm1, xmm1, xmm8
    vmovss [rdi + rax*4], xmm1
    inc rax
    cmp rax, rdx
    jb .Lmul_avx2_scalar_loop
.Lmul_avx2_done:
    vzeroupper
    ret
.size mf_asm_mul_assign_avx2, .-mf_asm_mul_assign_avx2

# ===========================================================================
# AVX-512F kernels (opt-in: MFO_AVX512=1, feature-detected + self-checked)
# ===========================================================================

# ---------------------------------------------------------------------------
# f32 dot product, 512-bit: 64 floats per main iteration into four zmm
# accumulators, then 16-float vectors, then scalar tail.
# ---------------------------------------------------------------------------
.p2align 5
.globl mf_asm_dot_avx512f
.hidden mf_asm_dot_avx512f
.type mf_asm_dot_avx512f, @function
mf_asm_dot_avx512f:
    xor eax, eax
    vpxord zmm0, zmm0, zmm0
    vpxord zmm1, zmm1, zmm1
    vpxord zmm2, zmm2, zmm2
    vpxord zmm3, zmm3, zmm3
    mov rcx, rdx
    shr rcx, 6
    test rcx, rcx
    je .Ldot_512_vec
.p2align 4
.Ldot_512_loop64:
    vmovups zmm4, [rdi + rax*4]
    vmovups zmm5, [rsi + rax*4]
    vfmadd231ps zmm0, zmm4, zmm5
    vmovups zmm6, [rdi + rax*4 + 64]
    vmovups zmm7, [rsi + rax*4 + 64]
    vfmadd231ps zmm1, zmm6, zmm7
    vmovups zmm8, [rdi + rax*4 + 128]
    vmovups zmm9, [rsi + rax*4 + 128]
    vfmadd231ps zmm2, zmm8, zmm9
    vmovups zmm10, [rdi + rax*4 + 192]
    vmovups zmm11, [rsi + rax*4 + 192]
    vfmadd231ps zmm3, zmm10, zmm11
    add rax, 64
    dec rcx
    jne .Ldot_512_loop64
.Ldot_512_vec:
    lea rcx, [rax + 16]
    cmp rcx, rdx
    ja .Ldot_512_reduce
.p2align 4
.Ldot_512_vec_loop:
    vmovups zmm4, [rdi + rax*4]
    vmovups zmm5, [rsi + rax*4]
    vfmadd231ps zmm0, zmm4, zmm5
    add rax, 16
    lea rcx, [rax + 16]
    cmp rcx, rdx
    jbe .Ldot_512_vec_loop
.Ldot_512_reduce:
    vaddps zmm0, zmm0, zmm1
    vaddps zmm2, zmm2, zmm3
    vaddps zmm0, zmm0, zmm2
    vextractf64x4 ymm1, zmm0, 1
    vaddps ymm0, ymm0, ymm1
    vextractf128 xmm1, ymm0, 1
    vaddps xmm0, xmm0, xmm1
    vpermilps xmm1, xmm0, 0x4e
    vaddps xmm0, xmm0, xmm1
    vpermilps xmm1, xmm0, 0xb1
    vaddss xmm0, xmm0, xmm1
.Ldot_512_scalar:
    cmp rax, rdx
    jae .Ldot_512_done
.Ldot_512_scalar_loop:
    vmovss xmm1, [rdi + rax*4]
    vmovss xmm2, [rsi + rax*4]
    vfmadd231ss xmm0, xmm1, xmm2
    inc rax
    cmp rax, rdx
    jb .Ldot_512_scalar_loop
.Ldot_512_done:
    vzeroupper
    ret
.size mf_asm_dot_avx512f, .-mf_asm_dot_avx512f

# ---------------------------------------------------------------------------
# f32 sum of squares, 512-bit.
# ---------------------------------------------------------------------------
.p2align 5
.globl mf_asm_sumsq_f32_avx512f
.hidden mf_asm_sumsq_f32_avx512f
.type mf_asm_sumsq_f32_avx512f, @function
mf_asm_sumsq_f32_avx512f:
    xor eax, eax
    vpxord zmm0, zmm0, zmm0
    vpxord zmm1, zmm1, zmm1
    vpxord zmm2, zmm2, zmm2
    vpxord zmm3, zmm3, zmm3
    mov rcx, rsi
    shr rcx, 6
    test rcx, rcx
    je .Lsq32_512_vec
.p2align 4
.Lsq32_512_loop64:
    vmovups zmm4, [rdi + rax*4]
    vfmadd231ps zmm0, zmm4, zmm4
    vmovups zmm6, [rdi + rax*4 + 64]
    vfmadd231ps zmm1, zmm6, zmm6
    vmovups zmm8, [rdi + rax*4 + 128]
    vfmadd231ps zmm2, zmm8, zmm8
    vmovups zmm10, [rdi + rax*4 + 192]
    vfmadd231ps zmm3, zmm10, zmm10
    add rax, 64
    dec rcx
    jne .Lsq32_512_loop64
.Lsq32_512_vec:
    lea rcx, [rax + 16]
    cmp rcx, rsi
    ja .Lsq32_512_reduce
.p2align 4
.Lsq32_512_vec_loop:
    vmovups zmm4, [rdi + rax*4]
    vfmadd231ps zmm0, zmm4, zmm4
    add rax, 16
    lea rcx, [rax + 16]
    cmp rcx, rsi
    jbe .Lsq32_512_vec_loop
.Lsq32_512_reduce:
    vaddps zmm0, zmm0, zmm1
    vaddps zmm2, zmm2, zmm3
    vaddps zmm0, zmm0, zmm2
    vextractf64x4 ymm1, zmm0, 1
    vaddps ymm0, ymm0, ymm1
    vextractf128 xmm1, ymm0, 1
    vaddps xmm0, xmm0, xmm1
    vpermilps xmm1, xmm0, 0x4e
    vaddps xmm0, xmm0, xmm1
    vpermilps xmm1, xmm0, 0xb1
    vaddss xmm0, xmm0, xmm1
.Lsq32_512_scalar:
    cmp rax, rsi
    jae .Lsq32_512_done
.Lsq32_512_scalar_loop:
    vmovss xmm1, [rdi + rax*4]
    vfmadd231ss xmm0, xmm1, xmm1
    inc rax
    cmp rax, rsi
    jb .Lsq32_512_scalar_loop
.Lsq32_512_done:
    vzeroupper
    ret
.size mf_asm_sumsq_f32_avx512f, .-mf_asm_sumsq_f32_avx512f

# ---------------------------------------------------------------------------
# f64 sum of squares, 512-bit: 8 f32 -> 8 f64 per vcvtps2pd, 32 inputs per
# main iteration into four f64 zmm accumulators.
# ---------------------------------------------------------------------------
.p2align 5
.globl mf_asm_sumsq_f64_avx512f
.hidden mf_asm_sumsq_f64_avx512f
.type mf_asm_sumsq_f64_avx512f, @function
mf_asm_sumsq_f64_avx512f:
    xor eax, eax
    vpxord zmm0, zmm0, zmm0
    vpxord zmm1, zmm1, zmm1
    vpxord zmm2, zmm2, zmm2
    vpxord zmm3, zmm3, zmm3
    mov rcx, rsi
    shr rcx, 5
    test rcx, rcx
    je .Lsq64_512_vec8
.p2align 4
.Lsq64_512_loop32:
    vcvtps2pd zmm4, ymmword ptr [rdi + rax*4]
    vfmadd231pd zmm0, zmm4, zmm4
    vcvtps2pd zmm5, ymmword ptr [rdi + rax*4 + 32]
    vfmadd231pd zmm1, zmm5, zmm5
    vcvtps2pd zmm6, ymmword ptr [rdi + rax*4 + 64]
    vfmadd231pd zmm2, zmm6, zmm6
    vcvtps2pd zmm7, ymmword ptr [rdi + rax*4 + 96]
    vfmadd231pd zmm3, zmm7, zmm7
    add rax, 32
    dec rcx
    jne .Lsq64_512_loop32
.Lsq64_512_vec8:
    lea rcx, [rax + 8]
    cmp rcx, rsi
    ja .Lsq64_512_reduce
.p2align 4
.Lsq64_512_vec8_loop:
    vcvtps2pd zmm4, ymmword ptr [rdi + rax*4]
    vfmadd231pd zmm0, zmm4, zmm4
    add rax, 8
    lea rcx, [rax + 8]
    cmp rcx, rsi
    jbe .Lsq64_512_vec8_loop
.Lsq64_512_reduce:
    vaddpd zmm0, zmm0, zmm1
    vaddpd zmm2, zmm2, zmm3
    vaddpd zmm0, zmm0, zmm2
    vextractf64x4 ymm1, zmm0, 1
    vaddpd ymm0, ymm0, ymm1
    vextractf128 xmm1, ymm0, 1
    vaddpd xmm0, xmm0, xmm1
    vpermilpd xmm1, xmm0, 1
    vaddsd xmm0, xmm0, xmm1
.Lsq64_512_scalar:
    cmp rax, rsi
    jae .Lsq64_512_done
.Lsq64_512_scalar_loop:
    vmovss xmm1, [rdi + rax*4]
    vcvtss2sd xmm1, xmm1, xmm1
    vfmadd231sd xmm0, xmm1, xmm1
    inc rax
    cmp rax, rsi
    jb .Lsq64_512_scalar_loop
.Lsq64_512_done:
    vzeroupper
    ret
.size mf_asm_sumsq_f64_avx512f, .-mf_asm_sumsq_f64_avx512f

# ---------------------------------------------------------------------------
# y += alpha * x, 512-bit, 64 floats per main iteration.
# ---------------------------------------------------------------------------
.p2align 5
.globl mf_asm_axpy_avx512f
.hidden mf_asm_axpy_avx512f
.type mf_asm_axpy_avx512f, @function
mf_asm_axpy_avx512f:
    vbroadcastss zmm8, xmm0
    xor eax, eax
    mov rcx, rdx
    shr rcx, 6
    test rcx, rcx
    je .Laxpy_512_vec
.p2align 4
.Laxpy_512_loop64:
    vmovups zmm4, [rdi + rax*4]
    vmovups zmm5, [rsi + rax*4]
    vfmadd231ps zmm5, zmm4, zmm8
    vmovups [rsi + rax*4], zmm5
    vmovups zmm6, [rdi + rax*4 + 64]
    vmovups zmm7, [rsi + rax*4 + 64]
    vfmadd231ps zmm7, zmm6, zmm8
    vmovups [rsi + rax*4 + 64], zmm7
    vmovups zmm9, [rdi + rax*4 + 128]
    vmovups zmm10, [rsi + rax*4 + 128]
    vfmadd231ps zmm10, zmm9, zmm8
    vmovups [rsi + rax*4 + 128], zmm10
    vmovups zmm11, [rdi + rax*4 + 192]
    vmovups zmm12, [rsi + rax*4 + 192]
    vfmadd231ps zmm12, zmm11, zmm8
    vmovups [rsi + rax*4 + 192], zmm12
    add rax, 64
    dec rcx
    jne .Laxpy_512_loop64
.Laxpy_512_vec:
    lea rcx, [rax + 16]
    cmp rcx, rdx
    ja .Laxpy_512_scalar
.p2align 4
.Laxpy_512_vec_loop:
    vmovups zmm4, [rdi + rax*4]
    vmovups zmm5, [rsi + rax*4]
    vfmadd231ps zmm5, zmm4, zmm8
    vmovups [rsi + rax*4], zmm5
    add rax, 16
    lea rcx, [rax + 16]
    cmp rcx, rdx
    jbe .Laxpy_512_vec_loop
.Laxpy_512_scalar:
    cmp rax, rdx
    jae .Laxpy_512_done
.Laxpy_512_scalar_loop:
    vmovss xmm1, [rdi + rax*4]
    vmovss xmm2, [rsi + rax*4]
    vfmadd231ss xmm2, xmm1, xmm8
    vmovss [rsi + rax*4], xmm2
    inc rax
    cmp rax, rdx
    jb .Laxpy_512_scalar_loop
.Laxpy_512_done:
    vzeroupper
    ret
.size mf_asm_axpy_avx512f, .-mf_asm_axpy_avx512f

# ---------------------------------------------------------------------------
# y = alpha * x, 512-bit, 64 floats per main iteration.
# ---------------------------------------------------------------------------
.p2align 5
.globl mf_asm_mul_assign_avx512f
.hidden mf_asm_mul_assign_avx512f
.type mf_asm_mul_assign_avx512f, @function
mf_asm_mul_assign_avx512f:
    vbroadcastss zmm8, xmm0
    xor eax, eax
    mov rcx, rdx
    shr rcx, 6
    test rcx, rcx
    je .Lmul_512_vec
.p2align 4
.Lmul_512_loop64:
    vmovups zmm4, [rsi + rax*4]
    vmulps zmm4, zmm4, zmm8
    vmovups [rdi + rax*4], zmm4
    vmovups zmm5, [rsi + rax*4 + 64]
    vmulps zmm5, zmm5, zmm8
    vmovups [rdi + rax*4 + 64], zmm5
    vmovups zmm6, [rsi + rax*4 + 128]
    vmulps zmm6, zmm6, zmm8
    vmovups [rdi + rax*4 + 128], zmm6
    vmovups zmm7, [rsi + rax*4 + 192]
    vmulps zmm7, zmm7, zmm8
    vmovups [rdi + rax*4 + 192], zmm7
    add rax, 64
    dec rcx
    jne .Lmul_512_loop64
.Lmul_512_vec:
    lea rcx, [rax + 16]
    cmp rcx, rdx
    ja .Lmul_512_scalar
.p2align 4
.Lmul_512_vec_loop:
    vmovups zmm4, [rsi + rax*4]
    vmulps zmm4, zmm4, zmm8
    vmovups [rdi + rax*4], zmm4
    add rax, 16
    lea rcx, [rax + 16]
    cmp rcx, rdx
    jbe .Lmul_512_vec_loop
.Lmul_512_scalar:
    cmp rax, rdx
    jae .Lmul_512_done
.Lmul_512_scalar_loop:
    vmovss xmm1, [rsi + rax*4]
    vmulss xmm1, xmm1, xmm8
    vmovss [rdi + rax*4], xmm1
    inc rax
    cmp rax, rdx
    jb .Lmul_512_scalar_loop
.Lmul_512_done:
    vzeroupper
    ret
.size mf_asm_mul_assign_avx512f, .-mf_asm_mul_assign_avx512f

.att_syntax prefix
.section .note.GNU-stack,"",@progbits
"#
    );

    extern "C" {
        fn mf_asm_dot_avx2fma(a: *const f32, b: *const f32, n: usize) -> f32;
        fn mf_asm_sumsq_f32_avx2fma(v: *const f32, n: usize) -> f32;
        fn mf_asm_sumsq_f64_avx2fma(v: *const f32, n: usize) -> f64;
        fn mf_asm_axpy_avx2fma(x: *const f32, y: *mut f32, n: usize, alpha: f32);
        fn mf_asm_mul_assign_avx2(y: *mut f32, x: *const f32, n: usize, alpha: f32);

        fn mf_asm_dot_avx512f(a: *const f32, b: *const f32, n: usize) -> f32;
        fn mf_asm_sumsq_f32_avx512f(v: *const f32, n: usize) -> f32;
        fn mf_asm_sumsq_f64_avx512f(v: *const f32, n: usize) -> f64;
        fn mf_asm_axpy_avx512f(x: *const f32, y: *mut f32, n: usize, alpha: f32);
        fn mf_asm_mul_assign_avx512f(y: *mut f32, x: *const f32, n: usize, alpha: f32);
    }

    // The `#[target_feature]` annotations document the ISA requirement and
    // prevent the wrappers from being inlined into callers that have not
    // proven the feature is available.  Feature detection happens in
    // `select_backend` before any of these are called.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_avx2(a: &[f32], b: &[f32]) -> f32 {
        mf_asm_dot_avx2fma(a.as_ptr(), b.as_ptr(), a.len())
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn sumsq_f32_avx2(v: &[f32]) -> f32 {
        mf_asm_sumsq_f32_avx2fma(v.as_ptr(), v.len())
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn sumsq_f64_avx2(v: &[f32]) -> f64 {
        mf_asm_sumsq_f64_avx2fma(v.as_ptr(), v.len())
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn axpy_avx2(alpha: f32, x: &[f32], y: &mut [f32]) {
        mf_asm_axpy_avx2fma(x.as_ptr(), y.as_mut_ptr(), x.len(), alpha);
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn mul_assign_avx2(dst: &mut [f32], scale: f32, src: &[f32]) {
        mf_asm_mul_assign_avx2(dst.as_mut_ptr(), src.as_ptr(), src.len(), scale);
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    pub unsafe fn dot_avx512(a: &[f32], b: &[f32]) -> f32 {
        mf_asm_dot_avx512f(a.as_ptr(), b.as_ptr(), a.len())
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    pub unsafe fn sumsq_f32_avx512(v: &[f32]) -> f32 {
        mf_asm_sumsq_f32_avx512f(v.as_ptr(), v.len())
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    pub unsafe fn sumsq_f64_avx512(v: &[f32]) -> f64 {
        mf_asm_sumsq_f64_avx512f(v.as_ptr(), v.len())
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    pub unsafe fn axpy_avx512(alpha: f32, x: &[f32], y: &mut [f32]) {
        mf_asm_axpy_avx512f(x.as_ptr(), y.as_mut_ptr(), x.len(), alpha);
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    pub unsafe fn mul_assign_avx512(dst: &mut [f32], scale: f32, src: &[f32]) {
        mf_asm_mul_assign_avx512f(dst.as_mut_ptr(), src.as_ptr(), src.len(), scale);
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::hint::black_box;
    use std::time::Instant;

    /// Small deterministic xorshift RNG so the tests need no external crates.
    struct Rng(u64);

    impl Rng {
        fn new(seed: u64) -> Self {
            Rng(seed | 1)
        }
        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
        fn next_f32(&mut self) -> f32 {
            // 24 random bits -> [0, 1), mapped to [-1, 1).
            let u = (self.next_u64() >> 40) as f32 / 16_777_216.0;
            u * 2.0 - 1.0
        }
        fn vec(&mut self, n: usize) -> Vec<f32> {
            (0..n).map(|_| self.next_f32()).collect()
        }
    }

    /// Backends whose assembly is actually usable on this host, including all
    /// faster backends below the active one.
    fn asm_backends() -> Vec<Backend> {
        match active_backend() {
            Backend::Scalar => Vec::new(),
            Backend::Avx2Fma => vec![Backend::Avx2Fma],
            Backend::Avx512f => vec![Backend::Avx2Fma, Backend::Avx512f],
        }
    }

    fn ref_dot_f64(a: &[f32], b: &[f32]) -> f64 {
        a.iter()
            .zip(b)
            .map(|(&x, &y)| x as f64 * y as f64)
            .sum()
    }

    fn ref_sumsq_f64(a: &[f32]) -> f64 {
        a.iter().map(|&x| (x as f64) * (x as f64)).sum()
    }

    /// A spread of small and medium lengths hitting every tail/vector boundary.
    fn edge_lengths() -> Vec<usize> {
        let mut lengths: Vec<usize> = (0..=80).collect();
        lengths.extend([
            95, 96, 97, 127, 128, 129, 191, 192, 193, 255, 256, 257, 511, 512, 513, 1000,
            1023, 1024, 1025, 4096, 4097,
        ]);
        lengths
    }

    fn random_lengths(rng: &mut Rng, count: usize, max: usize) -> Vec<usize> {
        (0..count)
            .map(|_| 1 + (rng.next_u64() % max as u64) as usize)
            .collect()
    }

    // -- dispatch / assembly presence --------------------------------------

    #[test]
    fn host_uses_assembly_when_supported() {
        let backend = active_backend();
        println!("[asm_kernels] active backend: {}", backend.name());
        println!(
            "[asm_kernels] assembly compiled into this binary: {}",
            assembly_compiled()
        );

        #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
        {
            assert!(assembly_compiled());
            let avx2_fma = std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma");
            if avx2_fma {
                assert!(
                    matches!(backend, Backend::Avx2Fma | Backend::Avx512f),
                    "AVX2+FMA host must run the assembly kernels, got {}",
                    backend.name()
                );
                assert!(matches!(
                    asm_backends().first(),
                    Some(Backend::Avx2Fma) | Some(Backend::Avx512f)
                ));
            } else {
                assert_eq!(backend, Backend::Scalar);
            }
        }
        #[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
        {
            assert!(!assembly_compiled());
            assert_eq!(backend, Backend::Scalar);
        }
    }

    // -- dot ----------------------------------------------------------------

    fn check_dot(a: &[f32], b: &[f32], ctx: &str) {
        let n = a.len();
        let want = ref_dot_f64(a, b);
        // The f32 FMA kernels have error growing roughly like sqrt(n) * eps;
        // this bound is comfortably above observed error but tight enough to
        // catch missing lanes/loops/tails.
        let tol = (1e-4_f32 + 2e-7 * n as f32) * (1.0 + want.abs() as f32);

        let scalar = dot_with(Backend::Scalar, a, b);
        assert!(
            (scalar as f64 - want).abs() <= tol as f64,
            "{ctx}: scalar dot {scalar} vs f64 {want} (n={n}, tol={tol})"
        );
        let got = dot_f32(a, b);
        assert!(
            (got as f64 - want).abs() <= tol as f64,
            "{ctx}: public dot {got} vs f64 {want} (n={n}, tol={tol})"
        );
        for backend in asm_backends() {
            let v = dot_with(backend, a, b);
            assert!(
                (v as f64 - want).abs() <= tol as f64,
                "{ctx}: {} dot {v} vs f64 {want} (n={n}, tol={tol})",
                backend.name()
            );
        }
    }

    #[test]
    fn dot_matches_scalar_reference_random_lengths_and_tails() {
        let mut rng = Rng::new(0x9E37_79B9_7F4A_7C15);
        let mut lengths = edge_lengths();
        lengths.extend(random_lengths(&mut rng, 64, 20_000));
        for n in lengths {
            let a = rng.vec(n);
            let b = rng.vec(n);
            check_dot(&a, &b, &format!("dot n={n}"));
        }
    }

    #[test]
    fn dot_one_million_matches_reference() {
        let mut rng = Rng::new(0xD1B5_4A32_D192_ED03);
        for &n in &[1_000_000usize, 1_000_003, 1_048_576, 1_048_583] {
            let a = rng.vec(n);
            let b = rng.vec(n);
            check_dot(&a, &b, &format!("dot 1M n={n}"));
        }
    }

    /// At large n only the first full vector block and the tail are non-zero;
    /// a dropped tail, vector-loop, or main-loop block changes the exact
    /// expected result (all values are multiples of 0.25, so every partial sum
    /// is exact in f32).
    #[test]
    fn large_lengths_do_not_drop_head_mainloop_or_tail() {
        // Remainders mod 64: 3 (scalar tail only), 15 (vector tail + scalar),
        // 40 (main vector-loop block), 0 (no tail).
        for &n in &[1_000_003usize, 1_000_015, 1_000_040, 1_048_576, 100_003] {
            let mut a = vec![0.0f32; n];
            let mut b = vec![0.0f32; n];
            let mut want_dot = 0.0f64;
            let mut want_sq = 0.0f64;
            for i in 0..64 {
                a[i] = 0.5 + 0.25 * i as f32;
                b[i] = 1.0;
            }
            for j in 0..7 {
                a[n - 7 + j] = 10.0 + j as f32;
                b[n - 7 + j] = 1.0;
            }
            for i in 0..n {
                want_dot += a[i] as f64 * b[i] as f64;
                want_sq += a[i] as f64 * a[i] as f64;
            }
            // 100003 = 64*1562 + 35, still >= one full 64-float block.  The
            // 64-byte head, 8-float vector tail and scalar tail are all inside
            // the non-zero region above.  Assert exactness.
            assert_eq!(dot_f32(&a, &b) as f64, want_dot, "dot n={n} head/tail");
            assert_eq!(dot_with(Backend::Scalar, &a, &b) as f64, want_dot);
            for backend in asm_backends() {
                assert_eq!(
                    dot_with(backend, &a, &b) as f64,
                    want_dot,
                    "{} dot n={n} head/tail",
                    backend.name()
                );
            }
            assert_eq!(sumsq_f32(&a) as f64, want_sq, "sumsq_f32 n={n} head/tail");
            assert_eq!(
                sumsq_f64(&a),
                want_sq,
                "sumsq_f64 n={n} head/tail"
            );
            for backend in asm_backends() {
                assert_eq!(
                    sumsq_f32_with(backend, &a) as f64,
                    want_sq,
                    "{} sumsq_f32 n={n} head/tail",
                    backend.name()
                );
                assert_eq!(
                    sumsq_f64_with(backend, &a),
                    want_sq,
                    "{} sumsq_f64 n={n} head/tail",
                    backend.name()
                );
            }
        }
    }

    // -- sumsq --------------------------------------------------------------

    fn check_sumsq(a: &[f32], ctx: &str) {
        let n = a.len();
        let want = ref_sumsq_f64(a);

        let scalar32 = sumsq_f32_with(Backend::Scalar, a);
        let tol32 = (2e-5_f32 + 2e-7 * n as f32) * (1.0 + want as f32);
        assert!(
            (scalar32 as f64 - want).abs() <= tol32 as f64,
            "{ctx}: scalar sumsq_f32 {scalar32} vs f64 {want} (n={n})"
        );

        let got32 = sumsq_f32(a);
        assert!(
            (got32 as f64 - want).abs() <= tol32 as f64,
            "{ctx}: public sumsq_f32 {got32} vs f64 {want} (n={n}, tol={tol32})"
        );

        // f64 accumulation must be far more accurate than the f32 variant.
        let tol64 = 1e-8_f64 * (1.0 + want.abs());
        let scalar64 = sumsq_f64_with(Backend::Scalar, a);
        assert!(
            (scalar64 - want).abs() <= tol64,
            "{ctx}: scalar sumsq_f64 {scalar64} vs f64 {want} (n={n})"
        );
        let got64 = sumsq_f64(a);
        assert!(
            (got64 - want).abs() <= tol64,
            "{ctx}: public sumsq_f64 {got64} vs f64 {want} (n={n}, tol={tol64})"
        );

        for backend in asm_backends() {
            let v32 = sumsq_f32_with(backend, a);
            assert!(
                (v32 as f64 - want).abs() <= tol32 as f64,
                "{ctx}: {} sumsq_f32 {v32} vs f64 {want} (n={n})",
                backend.name()
            );
            let v64 = sumsq_f64_with(backend, a);
            assert!(
                (v64 - want).abs() <= tol64,
                "{ctx}: {} sumsq_f64 {v64} vs f64 {want} (n={n})",
                backend.name()
            );
        }
    }

    #[test]
    fn sumsq_matches_scalar_reference_random_lengths_and_tails() {
        let mut rng = Rng::new(0xA076_1D64_78BD_642F);
        let mut lengths = edge_lengths();
        lengths.extend(random_lengths(&mut rng, 64, 20_000));
        for n in lengths {
            let a = rng.vec(n);
            check_sumsq(&a, &format!("sumsq n={n}"));
        }
    }

    #[test]
    fn sumsq_one_million_matches_reference() {
        let mut rng = Rng::new(0xE703_7ED1_A0B4_28DB);
        for &n in &[1_000_000usize, 1_000_003, 1_048_576, 1_048_583] {
            let a = rng.vec(n);
            check_sumsq(&a, &format!("sumsq 1M n={n}"));
        }
    }

    // -- axpy / mul_assign --------------------------------------------------

    fn check_axpy(alpha: f32, x: &[f32], y: &[f32], ctx: &str) {
        let n = x.len();
        // Reference in f64, rounded once; FMA and separate mul+add differ by
        // at most a couple of f32 ulps.
        let want: Vec<f32> = (0..n)
            .map(|i| (y[i] as f64 + alpha as f64 * x[i] as f64) as f32)
            .collect();
        let close = |got: &[f32]| -> bool {
            got.iter().zip(&want).all(|(&g, &w)| {
                (g - w).abs() <= 1e-5 * (1.0 + w.abs())
            })
        };
        let mut buf = y.to_vec();
        axpy_with(Backend::Scalar, alpha, x, &mut buf);
        assert!(close(&buf), "{ctx}: scalar axpy");
        let mut buf = y.to_vec();
        axpy_f32(alpha, x, &mut buf);
        assert!(close(&buf), "{ctx}: public axpy");
        let mut buf = y.to_vec();
        scaled_add_f32(&mut buf, alpha, x);
        assert!(close(&buf), "{ctx}: public scaled_add alias");
        for backend in asm_backends() {
            let mut buf = y.to_vec();
            axpy_with(backend, alpha, x, &mut buf);
            assert!(close(&buf), "{ctx}: {} axpy", backend.name());
        }
    }

    fn check_mul_assign(scale: f32, src: &[f32], ctx: &str) {
        let n = src.len();
        let want: Vec<f32> = src.iter().map(|&x| scale * x).collect();
        let close = |got: &[f32]| -> bool {
            got.iter().zip(&want).all(|(&g, &w)| {
                (g - w).abs() <= 1e-6 * (1.0 + w.abs())
            })
        };
        let mut buf = vec![f32::NAN; n];
        mul_assign_with(Backend::Scalar, &mut buf, scale, src);
        assert!(close(&buf), "{ctx}: scalar mul_assign");
        let mut buf = vec![f32::NAN; n];
        mul_assign_f32(&mut buf, scale, src);
        assert!(close(&buf), "{ctx}: public mul_assign");
        for backend in asm_backends() {
            let mut buf = vec![f32::NAN; n];
            mul_assign_with(backend, &mut buf, scale, src);
            assert!(close(&buf), "{ctx}: {} mul_assign", backend.name());
        }
    }

    #[test]
    fn axpy_and_mul_assign_match_scalar_reference() {
        let mut rng = Rng::new(0x8EBC_6AF0_9C88_C6E3);
        let mut lengths = edge_lengths();
        lengths.extend(random_lengths(&mut rng, 48, 20_000));
        for n in lengths {
            let x = rng.vec(n);
            let y = rng.vec(n);
            check_axpy(0.75, &x, &y, &format!("axpy n={n}"));
            check_axpy(-1.25, &x, &y, &format!("axpy n={n}"));
            check_mul_assign(-0.5, &x, &format!("mul_assign n={n}"));
        }
    }

    #[test]
    fn elementwise_one_million_matches_reference() {
        let mut rng = Rng::new(0x5899_65CC_7537_2EBB);
        for &n in &[1_000_000usize, 1_000_003, 1_048_576, 1_048_583] {
            let x = rng.vec(n);
            let y = rng.vec(n);
            check_axpy(0.375, &x, &y, &format!("axpy 1M n={n}"));
            check_axpy(-2.0, &x, &y, &format!("axpy 1M n={n}"));
            check_mul_assign(1.5, &x, &format!("mul_assign 1M n={n}"));
        }
    }

    // -- scalar fallback explicitly ----------------------------------------

    #[test]
    fn scalar_fallback_is_selected_when_requested() {
        // Pure scalar path matches f64 references on a small mixed set; this
        // is the path taken on hosts without AVX2+FMA and on other targets.
        let mut rng = Rng::new(0xF00D_BEEF_CAFE_1234);
        for n in [0usize, 1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127] {
            let a = rng.vec(n);
            let b = rng.vec(n);
            let scalar = dot_with(Backend::Scalar, &a, &b);
            let want = ref_dot_f64(&a, &b);
            assert!(
                (scalar as f64 - want).abs() <= 1e-4 * (1.0 + want.abs()),
                "scalar dot n={n}"
            );
        }
    }

    // -- benchmark ----------------------------------------------------------

    fn bench<F: FnMut() -> f32>(
        label: &str,
        bytes_per_iter: usize,
        iters: usize,
        trials: usize,
        mut f: F,
    ) {
        // Warm up.
        for _ in 0..2 {
            black_box(f());
        }
        // Report the best trial: the machine may be shared with builds/tests,
        // and the minimum is the cleanest estimate of kernel throughput.
        let mut best_ns = f64::INFINITY;
        let mut best_gbs = 0.0f64;
        for _ in 0..trials {
            let start = Instant::now();
            for _ in 0..iters {
                black_box(f());
            }
            let elapsed = start.elapsed();
            let ns = elapsed.as_nanos() as f64 / iters as f64;
            if ns < best_ns {
                best_ns = ns;
                best_gbs = (bytes_per_iter as f64 * iters as f64) / elapsed.as_secs_f64() / 1e9;
            }
        }
        println!(
            "[bench] {label:<34} {best_ns:>12.1} ns/iter  {best_gbs:>7.2} GB/s  (best of {trials}x{iters} iters)"
        );
    }

    #[test]
    fn bench_asm_kernels() {
        let backend = active_backend();
        println!(
            "[bench] backend={} (best-of-trials; this host may be shared/noisy)",
            backend.name()
        );

        // 16K floats = 64 KiB per array (L2-resident, compute/L2-bound) and
        // 1M floats = 4 MiB per array (DRAM-bound on this low-end test host).
        let sizes: [(usize, &str, usize, usize); 2] = [
            (16 * 1024, "16K", 500, 3),
            (1 << 20, "1M", 10, 3),
        ];

        // AVX2 is the default asm backend on this host; benchmark the active
        // backend, then each configured asm backend and the scalar fallback.
        let mut backends: Vec<Backend> = Vec::new();
        if active_backend() == Backend::Avx512f {
            backends.push(Backend::Avx512f);
        }
        backends.push(Backend::Avx2Fma);
        backends.push(Backend::Scalar);

        let mut rng = Rng::new(0x0BAD_5EED_1234_5678);
        for &(n, size_label, iters, trials) in &sizes {
            let a = rng.vec(n);
            let b = rng.vec(n);
            let y = rng.vec(n);
            for &be in &backends {
                if be != Backend::Scalar && !asm_backends().contains(&be) {
                    continue;
                }
                let tag = format!("{}[{size_label}]", be.name());
                bench(&format!("dot_f32[{tag}]"), 2 * n * 4, iters, trials, || {
                    dot_with(be, black_box(&a), black_box(&b))
                });
                bench(&format!("sumsq_f32[{tag}]"), n * 4, iters, trials, || {
                    sumsq_f32_with(be, black_box(&a))
                });
                bench(&format!("sumsq_f64[{tag}]"), n * 4, iters, trials, || {
                    sumsq_f64_with(be, black_box(&a)) as f32
                });
                // Buffers are allocated outside the timed closure; axpy
                // accumulates into `yy` across iterations (values stay
                // finite), mul_assign overwrites `dst` every time.
                let mut yy = y.clone();
                bench(&format!("axpy_f32[{tag}]"), 3 * n * 4, iters, trials, || {
                    axpy_with(be, black_box(0.5), black_box(&a), &mut yy);
                    black_box(yy[0])
                });
                let mut dst = y.clone();
                bench(
                    &format!("mul_assign_f32[{tag}]"),
                    2 * n * 4,
                    iters,
                    trials,
                    || {
                        mul_assign_with(be, &mut dst, black_box(0.25), black_box(&a));
                        black_box(dst[0])
                    },
                );
                // Read the buffers back so the optimizer cannot elide stores.
                black_box(&yy);
                black_box(&dst);
            }
            black_box(&b);
            black_box(&y);
        }
    }
}
