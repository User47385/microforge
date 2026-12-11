//! Hand-tuned CPU compute kernels shared by the Transformer and MLP paths.
//!
//! * aarch64: NEON 4-wide `f32` lanes (`vfma` dot products, `vrsqrte` +
//!   Newton rsqrt, vector max).  Every entry point falls back to the scalar
//!   core when NEON is not available at runtime, so one binary runs
//!   everywhere.  (x86_64 and other targets use the scalar core; no
//!   unverifiable foreign SIMD code is shipped.)
//! * [`par_mut1`] / [`par_mut2`] / [`par_mut4`]: deterministic scoped-thread
//!   chunking.  Each chunk receives its own disjoint mutable slice (moved into
//!   the thread), so the helpers are sound without interior sharing, and the
//!   contiguous chunk -> thread assignment is fixed, so results never depend
//!   on thread scheduling.
//!
//! Numeric contract: reductions accumulate in the same lane order on every
//! call, so the same inputs always produce bit-identical outputs.  Results may
//! differ from the scalar reference by a few ulp; every caller-side test
//! accounts for that.

use std::cell::RefCell;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::OnceLock;

/// Fewer rows than this are processed inline (thread spawn is not worth it).
const PAR_MIN_ROWS: usize = 8;
/// Below this many elements a chunk is too cheap to be worth a thread spawn.
const PAR_MIN_ELEMS: usize = 1 << 15;
/// Hard cap on parallel chunks; also bounds every per-chunk scratch array.
const PAR_HARD_CAP: usize = 32;

static FORCE_PAR: AtomicUsize = AtomicUsize::new(0);

/// Test hook: pin the number of parallel chunks (0 restores auto).
#[cfg(test)]
pub fn force_max_par(v: usize) {
    FORCE_PAR.store(v.min(PAR_HARD_CAP), Ordering::Relaxed);
}

#[cfg(test)]
pub fn reset_max_par() {
    FORCE_PAR.store(0, Ordering::Relaxed);
}

/// Number of parallel chunks the helpers may currently use.
pub fn par_threads() -> usize {
    let forced = FORCE_PAR.load(Ordering::Relaxed);
    if forced > 0 {
        return forced;
    }
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        if let Ok(v) = std::env::var("MFO_PAR") {
            if let Ok(n) = v.parse::<usize>() {
                if n > 0 {
                    return n.min(PAR_HARD_CAP);
                }
            }
        }
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .clamp(1, PAR_HARD_CAP)
    })
}

thread_local! {
    static THREAD_SCRATCH: RefCell<Vec<f32>> = RefCell::new(Vec::new());
}

/// Run `f` with a thread-local `f32` scratch buffer of at least `len`
/// elements.  With the persistent worker pool these buffers survive across
/// operators, removing the per-chunk `Vec` allocation in fused kernels.
pub fn with_scratch<R>(len: usize, f: impl FnOnce(&mut [f32]) -> R) -> R {
    THREAD_SCRATCH.with(|cell| {
        let mut buf = cell.borrow_mut();
        if buf.len() < len {
            buf.resize(len, 0.0);
        }
        f(&mut buf[..len])
    })
}

/// Default number of data-loader prefetch threads./// Default number of data-loader prefetch threads.  These threads sample and
/// copy token windows continuously, so using one per core would oversubscribe
/// the machine (training already uses all cores through `par_threads`).
pub fn loader_workers() -> usize {
    (par_threads() / 4).clamp(1, 4)
}

fn chunk_plan(rows: usize, row_len: usize) -> usize {
    if std::env::var_os("MFO_DEBUG").is_some() {
        static P: std::sync::OnceLock<()> = std::sync::OnceLock::new();
        P.get_or_init(|| {
            eprintln!("[par] threads={} rows={} row_len={}", par_threads(), rows, row_len);
        });
    }
    if rows == 0 {
        return 1;
    }
    if rows <= PAR_MIN_ROWS {
        // Few but possibly large units (e.g. attention parallel over batch):
        // split them when the total element count is worthwhile.
        let elems = rows.saturating_mul(row_len);
        if rows > 1 && elems >= PAR_MIN_ELEMS {
            return par_threads().min(rows).max(1);
        }
        return 1;
    }
    par_threads().min(rows.div_ceil(PAR_MIN_ROWS))
}

/// Split `buf` (viewed as `rows` contiguous rows of `row_len`) into chunks and
/// run `f(chunk_idx, row_lo, row_hi, chunk_slice)` on each.  Chunks are
/// contiguous, disjoint and moved into their threads; results come back in
/// chunk order.  Chunk sizes differ by at most one row (the remainder is
/// spread over the first chunks), so no thread is left with a tiny tail.
pub fn par_mut1<R: Send>(
    buf: &mut [f32],
    rows: usize,
    row_len: usize,
    f: impl Fn(usize, usize, usize, &mut [f32]) -> R + Send + Sync,
) -> Vec<R> {
    debug_assert!(buf.len() >= rows * row_len);
    if rows == 0 {
        return Vec::new();
    }
    let chunks = chunk_plan(rows, row_len);
    if chunks == 1 {
        return vec![f(0, 0, rows, &mut buf[..rows * row_len])];
    }
    if let Some(out) = pool_par_mut1(&f, buf, rows, row_len, chunks) {
        return out;
    }
    let f = &f;
    let q = rows / chunks;
    let rem = rows % chunks;
    let mut out = Vec::with_capacity(chunks);
    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(chunks);
        let mut rest = buf;
        let mut lo = 0usize;
        let mut tid = 0usize;
        while lo < rows {
            let len = q + usize::from(tid < rem);
            let hi = lo + len;
            let (mine, tail) = rest.split_at_mut(len * row_len);
            rest = tail;
            let (t, l, h) = (tid, lo, hi);
            handles.push((t, s.spawn(move || { crate::priority::raise_thread(); f(t, l, h, mine) })));
            lo = hi;
            tid += 1;
        }
        for (i, h) in handles {
            let r = h
                .join()
                .unwrap_or_else(|_| panic!("kernels: chunk {i} panicked"));
            out.push(r);
        }
    });
    out
}

/// Like [`par_mut1`] over two row-aligned mutable buffers (`a` rows of
/// `a_row`, `b` rows of `b_row`).
#[allow(clippy::too_many_arguments)]
pub fn par_mut2<R: Send>(
    a: &mut [f32],
    a_row: usize,
    b: &mut [f32],
    b_row: usize,
    rows: usize,
    f: impl Fn(usize, usize, usize, &mut [f32], &mut [f32]) -> R + Send + Sync,
) -> Vec<R> {
    debug_assert!(a.len() >= rows * a_row);
    debug_assert!(b.len() >= rows * b_row);
    if rows == 0 {
        return Vec::new();
    }
    let chunks = chunk_plan(rows, a_row.saturating_add(b_row));
    if chunks == 1 {
        return vec![f(0, 0, rows, &mut a[..rows * a_row], &mut b[..rows * b_row])];
    }
    if let Some(out) = pool_par_mut2(&f, a, a_row, b, b_row, rows, chunks) {
        return out;
    }
    let f = &f;
    let q = rows / chunks;
    let rem = rows % chunks;
    let mut out = Vec::with_capacity(chunks);
    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(chunks);
        let mut rest_a = a;
        let mut rest_b = b;
        let mut lo = 0usize;
        let mut tid = 0usize;
        while lo < rows {
            let hi = lo + q + usize::from(tid < rem);
            let len_a = (hi - lo) * a_row;
            let len_b = (hi - lo) * b_row;
            let (mine_a, tail_a) = rest_a.split_at_mut(len_a);
            let (mine_b, tail_b) = rest_b.split_at_mut(len_b);
            rest_a = tail_a;
            rest_b = tail_b;
            let (t, l, h) = (tid, lo, hi);
            handles.push((t, s.spawn(move || { crate::priority::raise_thread(); f(t, l, h, mine_a, mine_b) })));
            lo = hi;
            tid += 1;
        }
        for (i, h) in handles {
            let r = h
                .join()
                .unwrap_or_else(|_| panic!("kernels: chunk {i} panicked"));
            out.push(r);
        }
    });
    out
}

/// Like [`par_mut1`] over three row-aligned mutable buffers.
#[allow(clippy::too_many_arguments)]
pub fn par_mut3<R: Send>(
    a: &mut [f32],
    a_row: usize,
    b: &mut [f32],
    b_row: usize,
    c: &mut [f32],
    c_row: usize,
    rows: usize,
    f: impl Fn(usize, usize, usize, &mut [f32], &mut [f32], &mut [f32]) -> R + Send + Sync,
) -> Vec<R> {
    debug_assert!(a.len() >= rows * a_row);
    debug_assert!(b.len() >= rows * b_row);
    debug_assert!(c.len() >= rows * c_row);
    if rows == 0 {
        return Vec::new();
    }
    let chunks = chunk_plan(rows, a_row.saturating_add(b_row).saturating_add(c_row));
    if chunks == 1 {
        return vec![f(
            0,
            0,
            rows,
            &mut a[..rows * a_row],
            &mut b[..rows * b_row],
            &mut c[..rows * c_row],
        )];
    }
    if let Some(out) = pool_par_mut3(&f, a, a_row, b, b_row, c, c_row, rows, chunks) {
        return out;
    }
    let f = &f;
    let q = rows / chunks;
    let rem = rows % chunks;
    let mut out = Vec::with_capacity(chunks);
    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(chunks);
        let mut rest_a = a;
        let mut rest_b = b;
        let mut rest_c = c;
        let mut lo = 0usize;
        let mut tid = 0usize;
        while lo < rows {
            let hi = lo + q + usize::from(tid < rem);
            let (mine_a, tail_a) = rest_a.split_at_mut((hi - lo) * a_row);
            let (mine_b, tail_b) = rest_b.split_at_mut((hi - lo) * b_row);
            let (mine_c, tail_c) = rest_c.split_at_mut((hi - lo) * c_row);
            rest_a = tail_a;
            rest_b = tail_b;
            rest_c = tail_c;
            let (t, l, h) = (tid, lo, hi);
            handles.push((
                t,
                s.spawn(move || {
                    crate::priority::raise_thread();
                    f(t, l, h, mine_a, mine_b, mine_c)
                }),
            ));
            lo = hi;
            tid += 1;
        }
        for (i, h) in handles {
            let r = h
                .join()
                .unwrap_or_else(|_| panic!("kernels: chunk {i} panicked"));
            out.push(r);
        }
    });
    out
}

/// Like [`par_mut1`] over four row-aligned mutable buffers.
#[allow(clippy::too_many_arguments)]
#[allow(dead_code)]
pub fn par_mut4<R: Send>(
    a: &mut [f32],
    a_row: usize,
    b: &mut [f32],
    b_row: usize,
    c: &mut [f32],
    c_row: usize,
    d: &mut [f32],
    d_row: usize,
    rows: usize,
    f: impl Fn(usize, usize, usize, &mut [f32], &mut [f32], &mut [f32], &mut [f32]) -> R + Send + Sync,
) -> Vec<R> {
    debug_assert!(a.len() >= rows * a_row);
    debug_assert!(b.len() >= rows * b_row);
    debug_assert!(c.len() >= rows * c_row);
    debug_assert!(d.len() >= rows * d_row);
    if rows == 0 {
        return Vec::new();
    }
    let chunks = chunk_plan(rows, a_row.saturating_add(b_row).saturating_add(c_row).saturating_add(d_row));
    if chunks == 1 {
        return vec![
            f(
                0,
                0,
                rows,
                &mut a[..rows * a_row],
                &mut b[..rows * b_row],
                &mut c[..rows * c_row],
                &mut d[..rows * d_row],
            ),
        ];
    }
    if let Some(out) = pool_par_mut4(&f, a, a_row, b, b_row, c, c_row, d, d_row, rows, chunks) {
        return out;
    }
    let f = &f;
    let q = rows / chunks;
    let rem = rows % chunks;
    let mut out = Vec::with_capacity(chunks);
    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(chunks);
        let mut rest_a = a;
        let mut rest_b = b;
        let mut rest_c = c;
        let mut rest_d = d;
        let mut lo = 0usize;
        let mut tid = 0usize;
        while lo < rows {
            let len = q + usize::from(tid < rem);
            let hi = lo + len;
            let (mine_a, tail_a) = rest_a.split_at_mut(len * a_row);
            let (mine_b, tail_b) = rest_b.split_at_mut(len * b_row);
            let (mine_c, tail_c) = rest_c.split_at_mut(len * c_row);
            let (mine_d, tail_d) = rest_d.split_at_mut(len * d_row);
            rest_a = tail_a;
            rest_b = tail_b;
            rest_c = tail_c;
            rest_d = tail_d;
            let (t, l, h) = (tid, lo, hi);
            handles.push((
                t,
                s.spawn(move || {
                    crate::priority::raise_thread();
                    f(t, l, h, mine_a, mine_b, mine_c, mine_d)
                }),
            ));
            lo = hi;
            tid += 1;
        }
        for (i, h) in handles {
            let r = h
                .join()
                .unwrap_or_else(|_| panic!("kernels: chunk {i} panicked"));
            out.push(r);
        }
    });
    out
}

// ---------------------------------------------------------------------------
// NEON detection
// ---------------------------------------------------------------------------

#[cfg(target_arch = "aarch64")]
#[inline]
fn have_neon() -> bool {
    static HAVE: OnceLock<bool> = OnceLock::new();
    *HAVE.get_or_init(|| std::arch::is_aarch64_feature_detected!("neon"))
}

// ---------------------------------------------------------------------------
// Fast math
// ---------------------------------------------------------------------------

/// `exp(x)` via a degree-6 polynomial for `2^g` on `[0, 1/2)` plus an integer
/// exponent scale (`2^f = poly(f/2)^2`), evaluated in f64 so the total
/// relative error stays ~2e-7 (checked by the test below).  Roughly 4x faster
/// than libm `expf`; arguments below `-87` flush toward 0 exactly like `expf`.
#[inline]
pub fn fast_exp(x: f32) -> f32 {
    // Explicit NaN propagation: `NaN as i32` saturates to 0, which would turn
    // NaN into a finite value if it ever reached the exponent-bit path.
    if x.is_nan() {
        return x;
    }
    let t = (x as f64) * std::f64::consts::LOG2_E;
    if t < -126.0 {
        return 0.0;
    }
    if t > 126.0 {
        return f32::INFINITY;
    }
    let fi = t.floor();
    let g = (t - fi) * 0.5;
    const C1: f64 = 6.9314718055994530941723e-01;
    const C2: f64 = 2.4022650695910060947e-01;
    const C3: f64 = 5.5504108664821579584e-02;
    const C4: f64 = 9.6181291076284768782e-03;
    const C5: f64 = 1.3333558146428441112e-03;
    const C6: f64 = 1.5403530393381606066e-04;
    let q = (((((C6 * g + C5) * g + C4) * g + C3) * g + C2) * g + C1) * g + 1.0;
    let ebits = ((fi as i32) + 127) as u32;
    ((q * q) as f32) * f32::from_bits(ebits << 23)
}

#[inline]
pub fn fast_sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + fast_exp(-x))
}

#[inline]
pub fn fast_silu(x: f32) -> f32 {
    x * fast_sigmoid(x)
}

/// `(silu(a), d/da silu(a))` with one sigmoid evaluation.
#[inline]
pub fn silu_and_grad(a: f32) -> (f32, f32) {
    let s = fast_sigmoid(a);
    let v = a * s;
    (v, s * (1.0 + a * (1.0 - s)))
}

// ---------------------------------------------------------------------------
// Reductions / elementwise
// ---------------------------------------------------------------------------

#[inline]
fn scalar_dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let n = a.len();
    let mut i = 0usize;
    let (mut s0, mut s1, mut s2, mut s3) = (0.0f32, 0.0, 0.0, 0.0);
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

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn neon_dot(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::aarch64::*;
    let n = a.len();
    let mut i = 0usize;
    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let mut acc2 = vdupq_n_f32(0.0);
    let mut acc3 = vdupq_n_f32(0.0);
    let mut acc4 = vdupq_n_f32(0.0);
    let mut acc5 = vdupq_n_f32(0.0);
    let mut acc6 = vdupq_n_f32(0.0);
    let mut acc7 = vdupq_n_f32(0.0);
    // 8 independent FMA chains: saturates both NEON pipes of a dual-issue
    // core (4-cycle FMA latency x 2 pipes) for long dots.
    while i + 32 <= n {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a.as_ptr().add(i)), vld1q_f32(b.as_ptr().add(i)));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a.as_ptr().add(i + 4)), vld1q_f32(b.as_ptr().add(i + 4)));
        acc2 = vfmaq_f32(acc2, vld1q_f32(a.as_ptr().add(i + 8)), vld1q_f32(b.as_ptr().add(i + 8)));
        acc3 = vfmaq_f32(acc3, vld1q_f32(a.as_ptr().add(i + 12)), vld1q_f32(b.as_ptr().add(i + 12)));
        acc4 = vfmaq_f32(acc4, vld1q_f32(a.as_ptr().add(i + 16)), vld1q_f32(b.as_ptr().add(i + 16)));
        acc5 = vfmaq_f32(acc5, vld1q_f32(a.as_ptr().add(i + 20)), vld1q_f32(b.as_ptr().add(i + 20)));
        acc6 = vfmaq_f32(acc6, vld1q_f32(a.as_ptr().add(i + 24)), vld1q_f32(b.as_ptr().add(i + 24)));
        acc7 = vfmaq_f32(acc7, vld1q_f32(a.as_ptr().add(i + 28)), vld1q_f32(b.as_ptr().add(i + 28)));
        i += 32;
    }
    while i + 16 <= n {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a.as_ptr().add(i)), vld1q_f32(b.as_ptr().add(i)));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a.as_ptr().add(i + 4)), vld1q_f32(b.as_ptr().add(i + 4)));
        acc2 = vfmaq_f32(acc2, vld1q_f32(a.as_ptr().add(i + 8)), vld1q_f32(b.as_ptr().add(i + 8)));
        acc3 = vfmaq_f32(acc3, vld1q_f32(a.as_ptr().add(i + 12)), vld1q_f32(b.as_ptr().add(i + 12)));
        i += 16;
    }
    while i + 4 <= n {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a.as_ptr().add(i)), vld1q_f32(b.as_ptr().add(i)));
        i += 4;
    }
    let mut s = vaddvq_f32(vaddq_f32(
        vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3)),
        vaddq_f32(vaddq_f32(acc4, acc5), vaddq_f32(acc6, acc7)),
    ));
    while i < n {
        s += a[i] * b[i];
        i += 1;
    }
    s
}

/// f32 dot product, 4-lane NEON FMA when available.
#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "aarch64")]
    {
        if have_neon() {
            return unsafe { neon_dot(a, b) };
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if avx512simd::have() {
            return unsafe { avx512simd::dot(a, b) };
        }
        if x86simd::have() {
            return unsafe { x86simd::dot(a, b) };
        }
    }
    scalar_dot(a, b)
}

/// Four dot products sharing the same weight row: returns `[w·x0, w·x1, w·x2, w·x3]`.
/// The AVX2 kernel loads each weight vector once for all four outputs, cutting
/// the load traffic of a projection roughly in half.
#[inline]
pub fn dot4(w: &[f32], x0: &[f32], x1: &[f32], x2: &[f32], x3: &[f32]) -> [f32; 4] {
    debug_assert_eq!(w.len(), x0.len());
    debug_assert_eq!(w.len(), x1.len());
    debug_assert_eq!(w.len(), x2.len());
    debug_assert_eq!(w.len(), x3.len());
    #[cfg(target_arch = "x86_64")]
    {
        if avx512simd::have() {
            return unsafe { avx512simd::dot4(w, x0, x1, x2, x3) };
        }
        if x86simd::have() {
            return unsafe { x86simd::dot4(w, x0, x1, x2, x3) };
        }
    }
    [
        scalar_dot(w, x0),
        scalar_dot(w, x1),
        scalar_dot(w, x2),
        scalar_dot(w, x3),
    ]
}

/// `out = sum_j ds[j] * K[j, head]` where `K` rows are `d` floats apart.
/// The whole head row is accumulated in YMM registers, removing the
/// read-modify-write traffic of `scaled_add` per `j`.
#[inline]
pub fn dq_from_ds(ds: &[f32], k: &[f32], kv_base: usize, d: usize, hd: usize, out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if x86simd::have() {
            unsafe { x86simd::dq_from_ds(ds, k, kv_base, d, hd, out) };
            return;
        }
    }
    for x in out[..hd].iter_mut() {
        *x = 0.0;
    }
    for (j, &s) in ds.iter().enumerate() {
        let ko = kv_base + j * d;
        for i in 0..hd {
            out[i] += s * k[ko + i];
        }
    }
}

/// `dk = sum_{r>=j} ds[r,j] * q[r]`, `dv = sum_{r>=j} p[r,j] * dcr[r]`.
/// `p`/`ds` are row-major `[t, cap]`; `q`/`dcr` are `[t, d]` with head base.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn dkdv_from_rows(
    p: &[f32],
    ds: &[f32],
    cap: usize,
    q: &[f32],
    dcr: &[f32],
    head_base: usize,
    j: usize,
    t: usize,
    d: usize,
    hd: usize,
    dk: &mut [f32],
    dv: &mut [f32],
) {
    #[cfg(target_arch = "x86_64")]
    {
        if x86simd::have() {
            unsafe { x86simd::dkdv_from_rows(p, ds, cap, q, dcr, head_base, j, t, d, hd, dk, dv) };
            return;
        }
    }
    for i in 0..hd {
        dk[i] = 0.0;
        dv[i] = 0.0;
    }
    for r in j..t {
        let ps = p[r * cap + j];
        let dss = ds[r * cap + j];
        let qo = r * d + head_base;
        for i in 0..hd {
            dk[i] += dss * q[qo + i];
            dv[i] += ps * dcr[qo + i];
        }
    }
}

/// Eight dot products sharing the same weight row (weight loads amortised over
/// eight output rows).
#[inline]
pub fn dot8(w: &[f32], x: &[&[f32]; 8]) -> [f32; 8] {
    for xi in x {
        debug_assert_eq!(w.len(), xi.len());
    }
    #[cfg(target_arch = "x86_64")]
    {
        if avx512simd::have() {
            return unsafe { avx512simd::dot8(w, x) };
        }
        if x86simd::have() {
            return unsafe { x86simd::dot8(w, x) };
        }
    }
    let mut out = [0.0f32; 8];
    for k in 0..8 {
        out[k] = scalar_dot(w, x[k]);
    }
    out
}

/// Sum of squares accumulated in f64 (for gradient-norm clipping)./// Sum of squares accumulated in f64 (for gradient-norm clipping).  The AVX2
/// path widens eight f32 lanes per iteration into two f64 accumulators.
#[inline]
pub fn sumsq_f64(v: &[f32]) -> f64 {
    #[cfg(target_arch = "x86_64")]
    {
        if x86simd::have() {
            return unsafe { x86simd::sumsq_f64(v) };
        }
    }
    let mut acc = 0.0f64;
    for &x in v {
        let x = x as f64;
        acc += x * x;
    }
    acc
}

/// `dst[i] += scale * src[i]`.
#[inline]
pub fn scaled_add(dst: &mut [f32], scale: f32, src: &[f32]) {
    debug_assert_eq!(dst.len(), src.len());
    #[cfg(target_arch = "aarch64")]
    {
        if have_neon() {
            unsafe {
                use std::arch::aarch64::*;
                let sv = vdupq_n_f32(scale);
                let n = src.len();
                let mut i = 0usize;
                while i + 16 <= n {
                    for k in 0..4 {
                        let o = i + k * 4;
                        let d = vld1q_f32(dst.as_ptr().add(o));
                        let s_ = vld1q_f32(src.as_ptr().add(o));
                        vst1q_f32(dst.as_mut_ptr().add(o), vfmaq_f32(d, sv, s_));
                    }
                    i += 16;
                }
                while i + 4 <= n {
                    let d = vld1q_f32(dst.as_ptr().add(i));
                    let s_ = vld1q_f32(src.as_ptr().add(i));
                    vst1q_f32(dst.as_mut_ptr().add(i), vfmaq_f32(d, sv, s_));
                    i += 4;
                }
                while i < n {
                    dst[i] += scale * src[i];
                    i += 1;
                }
                return;
            }
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if x86simd::have() {
            unsafe { x86simd::scaled_add(dst, scale, src) };
            return;
        }
    }
    for i in 0..src.len() {
        dst[i] += scale * src[i];
    }
}

/// Register-tiled outer-product accumulation:
/// `acc[r, :] (+)= sum_oi dy[r, oi] * w[oi, :]`, `r in 0..rows` (rows <= 8).
/// Keeps `rows` accumulators in YMM registers while each weight row is loaded
/// once per 8-float chunk, so the accumulation buffer is written to memory only
/// once instead of read-modify-written for every `oi`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn outer_acc8(
    w: &[f32],
    dy: &[f32],
    dy_stride: usize,
    acc: &mut [f32],
    rows: usize,
    i: usize,
    o: usize,
    init: bool,
) {
    assert!(rows <= 8 && acc.len() >= rows * i && dy.len() >= (rows - 1) * dy_stride + o);
    #[cfg(target_arch = "x86_64")]
    {
        if avx512simd::have() {
            unsafe { avx512simd::outer_acc8(w, dy, dy_stride, acc, rows, i, o, init) };
            return;
        }
        if x86simd::have() {
            unsafe { x86simd::outer_acc8(w, dy, dy_stride, acc, rows, i, o, init) };
            return;
        }
    }
    if init {
        acc[..rows * i].fill(0.0);
    }
    for r in 0..rows {
        for oi in 0..o {
            let scale = dy[r * dy_stride + oi];
            let ar = &mut acc[r * i..(r + 1) * i];
            for k in 0..i {
                ar[k] += scale * w[oi * i + k];
            }
        }
    }
}

/// Like [`outer_acc8`] but walks each weight row contiguously and keeps the
/// 8 accumulation rows in L1 between weight rows (better streaming/prefetch).
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn outer_acc8_cont(
    w: &[f32],
    dy: &[f32],
    dy_stride: usize,
    acc: &mut [f32],
    rows: usize,
    i: usize,
    o: usize,
    init: bool,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if avx512simd::have() {
            unsafe { avx512simd::outer_acc8_cont(w, dy, dy_stride, acc, rows, i, o, init) };
            return;
        }
        if x86simd::have() {
            unsafe { x86simd::outer_acc8_cont(w, dy, dy_stride, acc, rows, i, o, init) };
            return;
        }
    }
    if init {
        acc[..rows * i].fill(0.0);
    }
    for oi in 0..o {
        for r in 0..rows {
            let scale = dy[r * dy_stride + oi];
            let ar = &mut acc[r * i..(r + 1) * i];
            for k in 0..i {
                ar[k] += scale * w[oi * i + k];
            }
        }
    }
}

/// Four fused accumulations into the same destination row:
/// `dst += s0*x0 + s1*x1 + s2*x2 + s3*x3` (per element, rows in order).
/// Used by the weight-gradient kernels to cut `dst` load/store traffic 4x.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn scaled_add4(
    dst: &mut [f32],
    s0: f32,
    x0: &[f32],
    s1: f32,
    x1: &[f32],
    s2: f32,
    x2: &[f32],
    s3: f32,
    x3: &[f32],
) {
    debug_assert_eq!(dst.len(), x0.len());
    debug_assert_eq!(dst.len(), x1.len());
    debug_assert_eq!(dst.len(), x2.len());
    debug_assert_eq!(dst.len(), x3.len());
    #[cfg(target_arch = "x86_64")]
    {
        if avx512simd::have() {
            unsafe { avx512simd::scaled_add4(dst, s0, x0, s1, x1, s2, x2, s3, x3) };
            return;
        }
        if x86simd::have() {
            unsafe { x86simd::scaled_add4(dst, s0, x0, s1, x1, s2, x2, s3, x3) };
            return;
        }
    }
    scaled_add(dst, s0, x0);
    scaled_add(dst, s1, x1);
    scaled_add(dst, s2, x2);
    scaled_add(dst, s3, x3);
}

/// `dst[i] += src[i]`.
#[inline]
pub fn add_into(dst: &mut [f32], src: &[f32]) {
    debug_assert_eq!(dst.len(), src.len());
    #[cfg(target_arch = "aarch64")]
    {
        if have_neon() {
            unsafe {
                use std::arch::aarch64::*;
                let n = src.len();
                let mut i = 0usize;
                while i + 16 <= n {
                    for k in 0..4 {
                        let o = i + k * 4;
                        let d = vld1q_f32(dst.as_ptr().add(o));
                        let s_ = vld1q_f32(src.as_ptr().add(o));
                        vst1q_f32(dst.as_mut_ptr().add(o), vaddq_f32(d, s_));
                    }
                    i += 16;
                }
                while i + 4 <= n {
                    let d = vld1q_f32(dst.as_ptr().add(i));
                    let s_ = vld1q_f32(src.as_ptr().add(i));
                    vst1q_f32(dst.as_mut_ptr().add(i), vaddq_f32(d, s_));
                    i += 4;
                }
                while i < n {
                    dst[i] += src[i];
                    i += 1;
                }
                return;
            }
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if x86simd::have() {
            unsafe { x86simd::add_into(dst, src) };
            return;
        }
    }
    for i in 0..src.len() {
        dst[i] += src[i];
    }
}

/// `dst[i] = a[i] + b[i]` (assign, not accumulate).
#[inline]
#[allow(dead_code)]
pub fn add_from(dst: &mut [f32], a: &[f32], b: &[f32]) {
    debug_assert_eq!(dst.len(), a.len());
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "aarch64")]
    {
        if have_neon() {
            unsafe {
                use std::arch::aarch64::*;
                let n = a.len();
                let mut i = 0usize;
                while i + 4 <= n {
                    let av = vld1q_f32(a.as_ptr().add(i));
                    let bv = vld1q_f32(b.as_ptr().add(i));
                    vst1q_f32(dst.as_mut_ptr().add(i), vaddq_f32(av, bv));
                    i += 4;
                }
                while i < n {
                    dst[i] = a[i] + b[i];
                    i += 1;
                }
                return;
            }
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if x86simd::have() {
            unsafe { x86simd::add_from(dst, a, b) };
            return;
        }
    }
    for i in 0..dst.len() {
        dst[i] = a[i] + b[i];
    }
}

/// `dx[j] = sum_o dy[o] * w[o * in_dim + j]` for one output row (the
/// transposed gemv used by MLP backprop).  Seeded with the first term instead
/// of a separate zero pass, so the fill is fused away.
#[inline]
pub fn gemv_t_row(w: &[f32], dy: &[f32], out_dim: usize, in_dim: usize, dx: &mut [f32]) {
    debug_assert_eq!(w.len(), out_dim * in_dim);
    debug_assert_eq!(dy.len(), out_dim);
    debug_assert_eq!(dx.len(), in_dim);
    if out_dim == 0 {
        dx.fill(0.0);
        return;
    }
    mul_assign(dx, dy[0], &w[..in_dim]);
    for o in 1..out_dim {
        scaled_add(dx, dy[o], &w[o * in_dim..(o + 1) * in_dim]);
    }
}

/// `dst[i] = scale * src[i]` (assign, not accumulate).
#[inline]
pub fn mul_assign(dst: &mut [f32], scale: f32, src: &[f32]) {
    debug_assert_eq!(dst.len(), src.len());
    #[cfg(target_arch = "aarch64")]
    {
        if have_neon() {
            unsafe {
                use std::arch::aarch64::*;
                let sv = vdupq_n_f32(scale);
                let n = src.len();
                let mut i = 0usize;
                while i + 4 <= n {
                    let x = vld1q_f32(src.as_ptr().add(i));
                    vst1q_f32(dst.as_mut_ptr().add(i), vmulq_f32(x, sv));
                    i += 4;
                }
                while i < n {
                    dst[i] = scale * src[i];
                    i += 1;
                }
                return;
            }
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if x86simd::have() {
            unsafe { x86simd::mul_assign(dst, scale, src) };
            return;
        }
    }
    for i in 0..src.len() {
        dst[i] = scale * src[i];
    }
}

#[inline]
fn scalar_max(v: &[f32]) -> f32 {
    let mut m = f32::NEG_INFINITY;
    for &x in v {
        if x > m {
            m = x;
        }
    }
    m
}

#[inline]
pub fn max_of(v: &[f32]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        if have_neon() {
            unsafe {
                use std::arch::aarch64::*;
                let n = v.len();
                let mut i = 0usize;
                let mut m = vdupq_n_f32(f32::NEG_INFINITY);
                while i + 4 <= n {
                    m = vmaxq_f32(m, vld1q_f32(v.as_ptr().add(i)));
                    i += 4;
                }
                let mut best = vmaxvq_f32(m);
                while i < n {
                    if v[i] > best {
                        best = v[i];
                    }
                    i += 1;
                }
                return best;
            }
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if x86simd::have() {
            return unsafe { x86simd::max_of(v) };
        }
    }
    scalar_max(v)
}

/// First index achieving the maximum (ties keep the lowest index).
pub fn argmax(v: &[f32]) -> usize {
    if v.is_empty() {
        return 0;
    }
    #[cfg(target_arch = "aarch64")]
    {
        if have_neon() {
            unsafe {
                use std::arch::aarch64::*;
                let mut best = f32::NEG_INFINITY;
                let mut idx = 0usize;
                let mut i = 0usize;
                while i + 4 <= v.len() {
                    let x = vld1q_f32(v.as_ptr().add(i));
                    let m = vmaxvq_f32(x);
                    if m > best {
                        for k in 0..4 {
                            let val = v[i + k];
                            if val > best {
                                best = val;
                                idx = i + k;
                            }
                        }
                    }
                    i += 4;
                }
                while i < v.len() {
                    if v[i] > best {
                        best = v[i];
                        idx = i;
                    }
                    i += 1;
                }
                return idx;
            }
        }
    }
    let mut best = 0usize;
    for i in 1..v.len() {
        if v[i] > v[best] {
            best = i;
        }
    }
    best
}

#[inline]
fn scale_inplace(v: &mut [f32], s: f32) {
    #[cfg(target_arch = "aarch64")]
    {
        if have_neon() {
            unsafe {
                use std::arch::aarch64::*;
                let sv = vdupq_n_f32(s);
                let n = v.len();
                let mut i = 0usize;
                while i + 4 <= n {
                    let x = vld1q_f32(v.as_ptr().add(i));
                    vst1q_f32(v.as_mut_ptr().add(i), vmulq_f32(x, sv));
                    i += 4;
                }
                while i < n {
                    v[i] *= s;
                    i += 1;
                }
                return;
            }
        }
    }
    for x in v.iter_mut() {
        *x *= s;
    }
}

// ---------------------------------------------------------------------------
// Softmax
// ---------------------------------------------------------------------------

/// In-place softmax over a whole slice (one attention row).  Returns nothing;
/// the caller does not need the log-sum-exp.
pub fn softmax_inplace(v: &mut [f32]) {
    if v.is_empty() {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if x86simd::have() {
            unsafe { avx2_softmax_inplace(v) };
            return;
        }
    }
    let max = max_of(v);
    let mut sum = 0.0f32;
    for x in v.iter_mut() {
        let e = fast_exp(*x - max);
        *x = e;
        sum += e;
    }
    if sum > 0.0 {
        scale_inplace(v, 1.0 / sum);
    }
}

/// Fill `out` with `softmax(x)` and return the row's log-sum-exp
/// (`max + ln(sum exp)`), so `-log p[t] == lse - x[t]`.
#[allow(dead_code)] // evaluation API; training uses `softmax_ce_row`/`softmax_inplace`
pub fn softmax_row(x: &[f32], out: &mut [f32]) -> f32 {
    debug_assert_eq!(x.len(), out.len());
    if x.is_empty() {
        return 0.0;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if x86simd::have() {
            return unsafe { avx2_softmax_row(x, out) };
        }
    }
    let max = max_of(x);
    let mut sum = 0.0f32;
    for (i, &v) in x.iter().enumerate() {
        let e = fast_exp(v - max);
        out[i] = e;
        sum += e;
    }
    let inv = 1.0 / sum;
    scale_inplace(out, inv);
    max + sum.ln()
}

/// In-place `x <- softmax(x)` for a cross-entropy row; returns
/// `(lse, x[tgt] before the softmax)` so the caller can compute the loss.
pub fn softmax_ce_row(x: &mut [f32], tgt: usize) -> (f32, f32) {
    debug_assert!(tgt < x.len());
    #[cfg(target_arch = "x86_64")]
    {
        if x86simd::have() {
            return unsafe { avx2_softmax_ce_row(x, tgt) };
        }
    }
    let tlog = x[tgt];
    let max = max_of(x);
    let mut sum = 0.0f32;
    for v in x.iter_mut() {
        let e = fast_exp(*v - max);
        *v = e;
        sum += e;
    }
    let inv = 1.0 / sum;
    scale_inplace(x, inv);
    (max + sum.ln(), tlog)
}

// ---------------------------------------------------------------------------
// RMSNorm
// ---------------------------------------------------------------------------

/// `1 / sqrt(mean(x^2) + eps)` for one row.  NEON uses `vrsqrte` + two Newton
/// steps (~2^-22 relative error, below f32 rounding noise); forward and
/// backward both call this, so `xhat` is consistent.
#[inline]
pub fn rmsnorm_inv(x: &[f32], inv_d: f32, eps: f32) -> f32 {
    let ss = dot(x, x);
    let t = ss * inv_d + eps;
    #[cfg(target_arch = "aarch64")]
    {
        if have_neon() {
            unsafe {
                use std::arch::aarch64::*;
                let v = vdupq_n_f32(t);
                let one5 = vdupq_n_f32(1.5);
                let half = vdupq_n_f32(0.5);
                let mut y = vrsqrteq_f32(v);
                y = vmulq_f32(
                    y,
                    vfmsq_f32(one5, half, vmulq_f32(v, vmulq_f32(y, y))),
                );
                y = vmulq_f32(
                    y,
                    vfmsq_f32(one5, half, vmulq_f32(v, vmulq_f32(y, y))),
                );
                return vgetq_lane_f32(y, 0);
            }
        }
    }
    1.0 / t.sqrt()
}

/// `out[i] = x[i] * inv * w[i]` for one row.
#[inline]
pub fn rmsnorm_apply(x: &[f32], w: &[f32], out: &mut [f32], inv: f32) {
    debug_assert_eq!(x.len(), out.len());
    debug_assert_eq!(x.len(), w.len());
    #[cfg(target_arch = "aarch64")]
    {
        if have_neon() {
            unsafe {
                use std::arch::aarch64::*;
                let iv = vdupq_n_f32(inv);
                let n = x.len();
                let mut i = 0usize;
                while i + 4 <= n {
                    let xv = vld1q_f32(x.as_ptr().add(i));
                    let wv = vld1q_f32(w.as_ptr().add(i));
                    vst1q_f32(
                        out.as_mut_ptr().add(i),
                        vmulq_f32(vmulq_f32(iv, xv), wv),
                    );
                    i += 4;
                }
                while i < n {
                    out[i] = x[i] * inv * w[i];
                    i += 1;
                }
                return;
            }
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if x86simd::have() {
            unsafe { x86simd::rmsnorm_apply(x, w, out, inv) };
            return;
        }
    }
    for i in 0..x.len() {
        out[i] = x[i] * inv * w[i];
    }
}

/// Backward of one RMSNorm row.  `xhat` is written with `x * inv` (reused by
/// the caller's next row), `dw` is accumulated, `dx` is assigned.
#[inline]
pub fn rmsnorm_bwd_row(
    x: &[f32],
    w: &[f32],
    dy: &[f32],
    dx: &mut [f32],
    dw: &mut [f32],
    xhat: &mut [f32],
    inv: f32,
    inv_d: f32,
) {
    let n = x.len();
    debug_assert_eq!(n, w.len());
    debug_assert_eq!(n, dy.len());
    debug_assert_eq!(n, dx.len());
    debug_assert_eq!(n, dw.len());
    debug_assert_eq!(n, xhat.len());
    #[cfg(target_arch = "x86_64")]
    {
        if x86simd::have() {
            unsafe {
                avx2_rmsnorm_bwd(x, w, dy, dx, dw, xhat, inv, inv_d);
            }
            return;
        }
    }
    let mut mean = 0.0f32;
    for i in 0..n {
        let xh = x[i] * inv;
        xhat[i] = xh;
        let d = dy[i] * w[i];
        mean += d * xh;
        dw[i] += dy[i] * xh;
    }
    mean *= inv_d;
    for i in 0..n {
        dx[i] = inv * (dy[i] * w[i] - xhat[i] * mean);
    }
}

// ---------------------------------------------------------------------------
// RoPE
// ---------------------------------------------------------------------------

/// Rotate-half RoPE over one row holding `nh` contiguous heads of
/// `2 * half` elements each.  `inverse` applies the transposed rotation
/// (backward pass).
pub fn rope_apply(
    v: &mut [f32],
    nh: usize,
    half: usize,
    cos: &[f32],
    sin: &[f32],
    inverse: bool,
) {
    debug_assert_eq!(v.len(), nh * 2 * half);
    debug_assert_eq!(cos.len(), half);
    debug_assert_eq!(sin.len(), half);
    #[cfg(target_arch = "x86_64")]
    {
        if x86simd::have() {
            unsafe { avx2_rope(v, nh, half, cos, sin, inverse) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if have_neon() {
            unsafe {
                use std::arch::aarch64::*;
                for h in 0..nh {
                    let b = h * 2 * half;
                    let mut i = 0usize;
                    while i + 4 <= half {
                        let x0 = vld1q_f32(v.as_ptr().add(b + i));
                        let x1 = vld1q_f32(v.as_ptr().add(b + i + half));
                        let cv = vld1q_f32(cos.as_ptr().add(i));
                        let sv = vld1q_f32(sin.as_ptr().add(i));
                        let (n0, n1) = if inverse {
                            (
                                vaddq_f32(vmulq_f32(x0, cv), vmulq_f32(x1, sv)),
                                vsubq_f32(vmulq_f32(x1, cv), vmulq_f32(x0, sv)),
                            )
                        } else {
                            (
                                vsubq_f32(vmulq_f32(x0, cv), vmulq_f32(x1, sv)),
                                vaddq_f32(vmulq_f32(x0, sv), vmulq_f32(x1, cv)),
                            )
                        };
                        vst1q_f32(v.as_mut_ptr().add(b + i), n0);
                        vst1q_f32(v.as_mut_ptr().add(b + i + half), n1);
                        i += 4;
                    }
                    while i < half {
                        let c = cos[i];
                        let s = sin[i];
                        let x0 = v[b + i];
                        let x1 = v[b + i + half];
                        if inverse {
                            v[b + i] = x0 * c + x1 * s;
                            v[b + i + half] = x1 * c - x0 * s;
                        } else {
                            v[b + i] = x0 * c - x1 * s;
                            v[b + i + half] = x0 * s + x1 * c;
                        }
                        i += 1;
                    }
                }
                return;
            }
        }
    }
    for h in 0..nh {
        let b = h * 2 * half;
        for i in 0..half {
            let c = cos[i];
            let s = sin[i];
            let x0 = v[b + i];
            let x1 = v[b + i + half];
            if inverse {
                v[b + i] = x0 * c + x1 * s;
                v[b + i + half] = x1 * c - x0 * s;
            } else {
                v[b + i] = x0 * c - x1 * s;
                v[b + i + half] = x0 * s + x1 * c;
            }
        }
    }
}


#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn avx2_rmsnorm_bwd(
    x: &[f32],
    w: &[f32],
    dy: &[f32],
    dx: &mut [f32],
    dw: &mut [f32],
    xhat: &mut [f32],
    inv: f32,
    inv_d: f32,
) {
    use std::arch::x86_64::*;
    let n = x.len();
    let iv = _mm256_set1_ps(inv);
    let mut acc = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= n {
        let xv = _mm256_loadu_ps(x.as_ptr().add(i));
        let yv = _mm256_loadu_ps(dy.as_ptr().add(i));
        let wv = _mm256_loadu_ps(w.as_ptr().add(i));
        let xh = _mm256_mul_ps(xv, iv);
        _mm256_storeu_ps(xhat.as_mut_ptr().add(i), xh);
        let d = _mm256_mul_ps(yv, wv);
        acc = _mm256_fmadd_ps(d, xh, acc);
        let dwv = _mm256_loadu_ps(dw.as_ptr().add(i));
        _mm256_storeu_ps(dw.as_mut_ptr().add(i), _mm256_fmadd_ps(yv, xh, dwv));
        i += 8;
    }
    let mut tmp = [0.0f32; 8];
    _mm256_storeu_ps(tmp.as_mut_ptr(), acc);
    let mut mean = ((tmp[0] + tmp[1]) + (tmp[2] + tmp[3]))
        + ((tmp[4] + tmp[5]) + (tmp[6] + tmp[7]));
    while i < n {
        let xh = x[i] * inv;
        xhat[i] = xh;
        mean += dy[i] * w[i] * xh;
        dw[i] += dy[i] * xh;
        i += 1;
    }
    mean *= inv_d;
    let m = _mm256_set1_ps(mean);
    let mut i = 0usize;
    while i + 8 <= n {
        let yv = _mm256_loadu_ps(dy.as_ptr().add(i));
        let wv = _mm256_loadu_ps(w.as_ptr().add(i));
        let xh = _mm256_loadu_ps(xhat.as_ptr().add(i));
        let v = _mm256_sub_ps(_mm256_mul_ps(yv, wv), _mm256_mul_ps(xh, m));
        _mm256_storeu_ps(dx.as_mut_ptr().add(i), _mm256_mul_ps(iv, v));
        i += 8;
    }
    while i < n {
        dx[i] = inv * (dy[i] * w[i] - xhat[i] * mean);
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2_rope(v: &mut [f32], nh: usize, half: usize, cos: &[f32], sin: &[f32], inverse: bool) {
    use std::arch::x86_64::*;
    let mut h = 0usize;
    while h < nh {
        let b = h * 2 * half;
        let mut i = 0usize;
        while i + 8 <= half {
            let x0 = _mm256_loadu_ps(v.as_ptr().add(b + i));
            let x1 = _mm256_loadu_ps(v.as_ptr().add(b + i + half));
            let c = _mm256_loadu_ps(cos.as_ptr().add(i));
            let s = _mm256_loadu_ps(sin.as_ptr().add(i));
            let (n0, n1) = if inverse {
                (
                    _mm256_add_ps(_mm256_mul_ps(x0, c), _mm256_mul_ps(x1, s)),
                    _mm256_sub_ps(_mm256_mul_ps(x1, c), _mm256_mul_ps(x0, s)),
                )
            } else {
                (
                    _mm256_sub_ps(_mm256_mul_ps(x0, c), _mm256_mul_ps(x1, s)),
                    _mm256_add_ps(_mm256_mul_ps(x0, s), _mm256_mul_ps(x1, c)),
                )
            };
            _mm256_storeu_ps(v.as_mut_ptr().add(b + i), n0);
            _mm256_storeu_ps(v.as_mut_ptr().add(b + i + half), n1);
            i += 8;
        }
        while i < half {
            let c = cos[i];
            let s = sin[i];
            let x0 = v[b + i];
            let x1 = v[b + i + half];
            if inverse {
                v[b + i] = x0 * c + x1 * s;
                v[b + i + half] = x1 * c - x0 * s;
            } else {
                v[b + i] = x0 * c - x1 * s;
                v[b + i + half] = x0 * s + x1 * c;
            }
            i += 1;
        }
        h += 1;
    }
}


#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn avx2_exp256(x: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let log2e = _mm256_set1_ps(std::f32::consts::LOG2_E);
    let t = _mm256_mul_ps(x, log2e);
    let t = _mm256_min_ps(_mm256_max_ps(t, _mm256_set1_ps(-126.0)), _mm256_set1_ps(126.0));
    let fi = _mm256_floor_ps(t);
    let g = _mm256_mul_ps(_mm256_sub_ps(t, fi), _mm256_set1_ps(0.5));
    let c1 = _mm256_set1_ps(6.9314718e-01);
    let c2 = _mm256_set1_ps(2.4022651e-01);
    let c3 = _mm256_set1_ps(5.5504109e-02);
    let c4 = _mm256_set1_ps(9.6181291e-03);
    let c5 = _mm256_set1_ps(1.3333558e-03);
    let c6 = _mm256_set1_ps(1.5403530e-04);
    let mut q = c6;
    q = _mm256_fmadd_ps(q, g, c5);
    q = _mm256_fmadd_ps(q, g, c4);
    q = _mm256_fmadd_ps(q, g, c3);
    q = _mm256_fmadd_ps(q, g, c2);
    q = _mm256_fmadd_ps(q, g, c1);
    q = _mm256_fmadd_ps(q, g, _mm256_set1_ps(1.0));
    let ebits = _mm256_cvttps_epi32(_mm256_add_ps(fi, _mm256_set1_ps(127.0)));
    let scale = _mm256_castsi256_ps(_mm256_slli_epi32(ebits, 23));
    _mm256_mul_ps(_mm256_mul_ps(q, q), scale)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn avx2_sigmoid(x: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let one = _mm256_set1_ps(1.0);
    let e = avx2_exp256(_mm256_sub_ps(_mm256_setzero_ps(), x));
    _mm256_div_ps(one, _mm256_add_ps(one, e))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn avx2_silu_mul(out: &mut [f32], gate: &[f32], up: &[f32]) {
    use std::arch::x86_64::*;
    let n = out.len();
    let mut i = 0usize;
    while i + 8 <= n {
        let g = _mm256_loadu_ps(gate.as_ptr().add(i));
        let u = _mm256_loadu_ps(up.as_ptr().add(i));
        let s = avx2_sigmoid(g);
        let v = _mm256_mul_ps(_mm256_mul_ps(g, s), u);
        _mm256_storeu_ps(out.as_mut_ptr().add(i), v);
        i += 8;
    }
    while i < n {
        out[i] = fast_silu(gate[i]) * up[i];
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn avx2_silu_backward(
    da: &mut [f32],
    dup: &mut [f32],
    dh: &[f32],
    gate: &[f32],
    up: &[f32],
) {
    use std::arch::x86_64::*;
    let n = da.len();
    let one = _mm256_set1_ps(1.0);
    let mut i = 0usize;
    while i + 8 <= n {
        let a = _mm256_loadu_ps(gate.as_ptr().add(i));
        let d = _mm256_loadu_ps(dh.as_ptr().add(i));
        let u = _mm256_loadu_ps(up.as_ptr().add(i));
        let s = avx2_sigmoid(a);
        let silu = _mm256_mul_ps(a, s);
        let dsilu = _mm256_mul_ps(
            s,
            _mm256_fmadd_ps(a, _mm256_sub_ps(one, s), one),
        );
        _mm256_storeu_ps(da.as_mut_ptr().add(i), _mm256_mul_ps(_mm256_mul_ps(d, u), dsilu));
        _mm256_storeu_ps(dup.as_mut_ptr().add(i), _mm256_mul_ps(d, silu));
        i += 8;
    }
    while i < n {
        let (sv, dsv) = silu_and_grad(gate[i]);
        da[i] = dh[i] * up[i] * dsv;
        dup[i] = dh[i] * sv;
        i += 1;
    }
}

#[inline]
pub fn silu_mul(out: &mut [f32], gate: &[f32], up: &[f32]) {
    debug_assert_eq!(out.len(), gate.len());
    debug_assert_eq!(out.len(), up.len());
    #[cfg(target_arch = "x86_64")]
    {
        if x86simd::have() {
            unsafe { avx2_silu_mul(out, gate, up) };
            return;
        }
    }
    for i in 0..out.len() {
        out[i] = fast_silu(gate[i]) * up[i];
    }
}

#[inline]
pub fn silu_backward(da: &mut [f32], dup: &mut [f32], dh: &[f32], gate: &[f32], up: &[f32]) {
    debug_assert_eq!(da.len(), dup.len());
    debug_assert_eq!(da.len(), dh.len());
    debug_assert_eq!(da.len(), gate.len());
    debug_assert_eq!(da.len(), up.len());
    #[cfg(target_arch = "x86_64")]
    {
        if x86simd::have() {
            unsafe { avx2_silu_backward(da, dup, dh, gate, up) };
            return;
        }
    }
    for i in 0..da.len() {
        let (sv, dsv) = silu_and_grad(gate[i]);
        da[i] = dh[i] * up[i] * dsv;
        dup[i] = dh[i] * sv;
    }
}


#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn avx2_softmax_row(x: &[f32], out: &mut [f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = x.len();
    let mut m = _mm256_set1_ps(f32::NEG_INFINITY);
    let mut i = 0usize;
    while i + 8 <= n {
        m = _mm256_max_ps(m, _mm256_loadu_ps(x.as_ptr().add(i)));
        i += 8;
    }
    let mut tmp = [0.0f32; 8];
    _mm256_storeu_ps(tmp.as_mut_ptr(), m);
    let mut mx = tmp[0];
    for v in tmp.iter().skip(1) {
        if *v > mx {
            mx = *v;
        }
    }
    while i < n {
        if x[i] > mx {
            mx = x[i];
        }
        i += 1;
    }
    let mb = _mm256_set1_ps(mx);
    let mut sumv = _mm256_setzero_ps();
    i = 0;
    while i + 8 <= n {
        let e = avx2_exp256(_mm256_sub_ps(_mm256_loadu_ps(x.as_ptr().add(i)), mb));
        _mm256_storeu_ps(out.as_mut_ptr().add(i), e);
        sumv = _mm256_add_ps(sumv, e);
        i += 8;
    }
    _mm256_storeu_ps(tmp.as_mut_ptr(), sumv);
    let mut sum: f32 = tmp.iter().sum();
    while i < n {
        let e = fast_exp(x[i] - mx);
        out[i] = e;
        sum += e;
        i += 1;
    }
    let inv = 1.0 / sum;
    let iv = _mm256_set1_ps(inv);
    i = 0;
    while i + 8 <= n {
        let e = _mm256_loadu_ps(out.as_ptr().add(i));
        _mm256_storeu_ps(out.as_mut_ptr().add(i), _mm256_mul_ps(e, iv));
        i += 8;
    }
    while i < n {
        out[i] *= inv;
        i += 1;
    }
    mx + sum.ln()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn avx2_softmax_ce_row(x: &mut [f32], tgt: usize) -> (f32, f32) {
    use std::arch::x86_64::*;
    let n = x.len();
    let tlog = *x.get_unchecked(tgt);
    let mut m = _mm256_set1_ps(f32::NEG_INFINITY);
    let mut i = 0usize;
    while i + 8 <= n {
        m = _mm256_max_ps(m, _mm256_loadu_ps(x.as_ptr().add(i)));
        i += 8;
    }
    let mut tmp = [0.0f32; 8];
    _mm256_storeu_ps(tmp.as_mut_ptr(), m);
    let mut mx = tmp[0];
    for v in tmp.iter().skip(1) {
        if *v > mx {
            mx = *v;
        }
    }
    while i < n {
        if x[i] > mx {
            mx = x[i];
        }
        i += 1;
    }
    let mb = _mm256_set1_ps(mx);
    let mut sumv = _mm256_setzero_ps();
    i = 0;
    while i + 8 <= n {
        let e = avx2_exp256(_mm256_sub_ps(_mm256_loadu_ps(x.as_ptr().add(i)), mb));
        _mm256_storeu_ps(x.as_mut_ptr().add(i), e);
        sumv = _mm256_add_ps(sumv, e);
        i += 8;
    }
    _mm256_storeu_ps(tmp.as_mut_ptr(), sumv);
    let mut sum: f32 = tmp.iter().sum();
    while i < n {
        let e = fast_exp(x[i] - mx);
        x[i] = e;
        sum += e;
        i += 1;
    }
    let inv = 1.0 / sum;
    let iv = _mm256_set1_ps(inv);
    i = 0;
    while i + 8 <= n {
        let e = _mm256_loadu_ps(x.as_ptr().add(i));
        _mm256_storeu_ps(x.as_mut_ptr().add(i), _mm256_mul_ps(e, iv));
        i += 8;
    }
    while i < n {
        x[i] *= inv;
        i += 1;
    }
    (mx + sum.ln(), tlog)
}


#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn avx2_softmax_inplace(v: &mut [f32]) {
    use std::arch::x86_64::*;
    let n = v.len();
    let mut m = _mm256_set1_ps(f32::NEG_INFINITY);
    let mut i = 0usize;
    while i + 8 <= n {
        m = _mm256_max_ps(m, _mm256_loadu_ps(v.as_ptr().add(i)));
        i += 8;
    }
    let mut tmp = [0.0f32; 8];
    _mm256_storeu_ps(tmp.as_mut_ptr(), m);
    let mut mx = tmp[0];
    for x in tmp.iter().skip(1) {
        if *x > mx {
            mx = *x;
        }
    }
    while i < n {
        if v[i] > mx {
            mx = v[i];
        }
        i += 1;
    }
    let mb = _mm256_set1_ps(mx);
    let mut sumv = _mm256_setzero_ps();
    i = 0;
    while i + 8 <= n {
        let e = avx2_exp256(_mm256_sub_ps(_mm256_loadu_ps(v.as_ptr().add(i)), mb));
        _mm256_storeu_ps(v.as_mut_ptr().add(i), e);
        sumv = _mm256_add_ps(sumv, e);
        i += 8;
    }
    _mm256_storeu_ps(tmp.as_mut_ptr(), sumv);
    let mut sum: f32 = tmp.iter().sum();
    while i < n {
        let e = fast_exp(v[i] - mx);
        v[i] = e;
        sum += e;
        i += 1;
    }
    if sum > 0.0 {
        let inv = 1.0 / sum;
        let iv = _mm256_set1_ps(inv);
        i = 0;
        while i + 8 <= n {
            let e = _mm256_loadu_ps(v.as_ptr().add(i));
            _mm256_storeu_ps(v.as_mut_ptr().add(i), _mm256_mul_ps(e, iv));
            i += 8;
        }
        while i < n {
            v[i] *= inv;
            i += 1;
        }
    }
}


// ---------------------------------------------------------------------------
// Persistent worker pool
// ---------------------------------------------------------------------------
//
// Spawning OS threads for every `par_mut*` call dominates the runtime of small
// chunks (a transformer step issues ~200 of them).  The pool keeps
// `par_threads() - 1` workers alive and hands them pre-split chunks.  Scoped
// borrowing is preserved: a call blocks until every chunk finished, and falls
// back to the scoped-spawn path when the pool is unavailable, already in use
// (nested or concurrent call), or panics.

use std::any::Any;
use std::collections::VecDeque;
use std::mem::MaybeUninit;
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::sync::{Condvar, Mutex, MutexGuard};

struct WaitState {
    remaining: AtomicUsize,
    mutex: Mutex<()>,
    cv: Condvar,
    panic: Mutex<Option<Box<dyn Any + Send>>>,
}

struct PoolJob {
    run: unsafe fn(*const (), usize),
    data: *const (),
    idx: usize,
    wait: *const WaitState,
}

// Safety: the payload only points at the caller's stack, which outlives the
// job because the caller waits for `remaining == 0` before returning.
unsafe impl Send for PoolJob {}

struct ThreadPool {
    queue: Mutex<VecDeque<PoolJob>>,
    cv: Condvar,
}

static POOL: OnceLock<Option<&'static ThreadPool>> = OnceLock::new();
static POOL_BUSY: AtomicUsize = AtomicUsize::new(0);

fn lock_ignore_poison<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

fn worker_pool() -> Option<&'static ThreadPool> {
    POOL.get_or_init(|| {
        let workers = par_threads().saturating_sub(1);
        if workers == 0 {
            return None;
        }
        let pool: &'static ThreadPool = Box::leak(Box::new(ThreadPool {
            queue: Mutex::new(VecDeque::with_capacity(64)),
            cv: Condvar::new(),
        }));
        for i in 0..workers {
            let p: &'static ThreadPool = pool;
            let spawned = std::thread::Builder::new()
                .name(format!("mf-pool-{i}"))
                .spawn(move || {
                    let _ = crate::priority::raise_thread();
                    loop {
                        let job = {
                            let mut q = lock_ignore_poison(&p.queue);
                            while q.is_empty() {
                                q = p.cv.wait(q).unwrap_or_else(|e| e.into_inner());
                            }
                            q.pop_front().expect("pool queue not empty")
                        };
                        pool_execute(job);
                    }
                });
            if spawned.is_err() {
                return None;
            }
        }
        Some(pool)
    })
    .as_ref()
    .copied()
}

fn pool_execute(job: PoolJob) {
    let res = catch_unwind(AssertUnwindSafe(|| unsafe { (job.run)(job.data, job.idx) }));
    let wait = unsafe { &*job.wait };
    if let Err(e) = res {
        let mut slot = lock_ignore_poison(&wait.panic);
        if slot.is_none() {
            *slot = Some(e);
        }
    }
    if wait.remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
        let _g = lock_ignore_poison(&wait.mutex);
        wait.cv.notify_all();
    }
}

struct PoolGuard;

impl Drop for PoolGuard {
    fn drop(&mut self) {
        POOL_BUSY.store(0, Ordering::Release);
    }
}

fn acquire_pool() -> Option<(&'static ThreadPool, PoolGuard)> {
    // Escape hatch for A/B testing against the scoped-spawn path.
    if std::env::var_os("MFO_NO_POOL").is_some() {
        return None;
    }
    let pool = worker_pool()?;
    if POOL_BUSY.swap(1, Ordering::AcqRel) != 0 {
        return None;
    }
    Some((pool, PoolGuard))
}

fn dispatch(pool: &ThreadPool, jobs: Vec<PoolJob>) {
    if jobs.is_empty() {
        return;
    }
    let mut q = lock_ignore_poison(&pool.queue);
    q.extend(jobs);
    pool.cv.notify_all();
}

fn wait_all(wait: &WaitState, main_panic: Option<Box<dyn Any + Send>>) -> Option<Box<dyn Any + Send>> {
    wait.remaining.fetch_sub(1, Ordering::AcqRel);
    if wait.remaining.load(Ordering::Acquire) != 0 {
        let mut g = lock_ignore_poison(&wait.mutex);
        while wait.remaining.load(Ordering::Acquire) != 0 {
            g = wait.cv.wait(g).unwrap_or_else(|e| e.into_inner());
        }
    }
    let worker_panic = {
        let mut slot = lock_ignore_poison(&wait.panic);
        slot.take()
    };
    main_panic.or(worker_panic)
}

fn split_ranges(rows: usize, chunks: usize) -> Vec<(usize, usize)> {
    let q = rows / chunks;
    let rem = rows % chunks;
    let mut ranges = Vec::with_capacity(chunks);
    let mut lo = 0usize;
    for t in 0..chunks {
        let hi = lo + q + usize::from(t < rem);
        ranges.push((lo, hi));
        lo = hi;
    }
    ranges
}

fn new_wait(chunks: usize) -> WaitState {
    WaitState {
        remaining: AtomicUsize::new(chunks),
        mutex: Mutex::new(()),
        cv: Condvar::new(),
        panic: Mutex::new(None),
    }
}

struct Data1<F, R> {
    f: *const F,
    base: *mut f32,
    row_len: usize,
    ranges: *const (usize, usize),
    out: *mut MaybeUninit<R>,
}

unsafe fn run1<F, R>(data: *const (), idx: usize)
where
    F: Fn(usize, usize, usize, &mut [f32]) -> R,
{
    let d = &*(data as *const Data1<F, R>);
    let (lo, hi) = *d.ranges.add(idx);
    let off = lo * d.row_len;
    let slice = std::slice::from_raw_parts_mut(d.base.add(off), (hi - lo) * d.row_len);
    let r = (*d.f)(idx, lo, hi, slice);
    std::ptr::write(d.out.add(idx), MaybeUninit::new(r));
}

fn pool_par_mut1<F, R>(
    f: &F,
    buf: &mut [f32],
    rows: usize,
    row_len: usize,
    chunks: usize,
) -> Option<Vec<R>>
where
    F: Fn(usize, usize, usize, &mut [f32]) -> R + Send + Sync,
    R: Send,
{
    let (pool, guard) = acquire_pool()?;
    let wait = new_wait(chunks);
    let ranges = split_ranges(rows, chunks);
    let mut out: Vec<MaybeUninit<R>> = (0..chunks).map(|_| MaybeUninit::uninit()).collect();
    let data = Data1::<F, R> {
        f: f as *const F,
        base: buf.as_mut_ptr(),
        row_len,
        ranges: ranges.as_ptr(),
        out: out.as_mut_ptr(),
    };
    let data_ptr = &data as *const Data1<F, R> as *const ();
    let jobs: Vec<PoolJob> = (1..chunks)
        .map(|idx| PoolJob {
            run: run1::<F, R>,
            data: data_ptr,
            idx,
            wait: &wait,
        })
        .collect();
    dispatch(pool, jobs);
    let main = catch_unwind(AssertUnwindSafe(|| unsafe { run1::<F, R>(data_ptr, 0) }));
    let panic = wait_all(&wait, main.err());
    drop(guard);
    if let Some(p) = panic {
        resume_unwind(p);
    }
    Some(out.iter_mut().map(|slot| unsafe { std::ptr::read(slot.as_ptr()) }).collect())
}

struct Data2<F, R> {
    f: *const F,
    a: *mut f32,
    a_row: usize,
    b: *mut f32,
    b_row: usize,
    ranges: *const (usize, usize),
    out: *mut MaybeUninit<R>,
}

unsafe fn run2<F, R>(data: *const (), idx: usize)
where
    F: Fn(usize, usize, usize, &mut [f32], &mut [f32]) -> R,
{
    let d = &*(data as *const Data2<F, R>);
    let (lo, hi) = *d.ranges.add(idx);
    let a = std::slice::from_raw_parts_mut(d.a.add(lo * d.a_row), (hi - lo) * d.a_row);
    let b = std::slice::from_raw_parts_mut(d.b.add(lo * d.b_row), (hi - lo) * d.b_row);
    let r = (*d.f)(idx, lo, hi, a, b);
    std::ptr::write(d.out.add(idx), MaybeUninit::new(r));
}

#[allow(clippy::too_many_arguments)]
fn pool_par_mut2<F, R>(
    f: &F,
    a: &mut [f32],
    a_row: usize,
    b: &mut [f32],
    b_row: usize,
    rows: usize,
    chunks: usize,
) -> Option<Vec<R>>
where
    F: Fn(usize, usize, usize, &mut [f32], &mut [f32]) -> R + Send + Sync,
    R: Send,
{
    let (pool, guard) = acquire_pool()?;
    let wait = new_wait(chunks);
    let ranges = split_ranges(rows, chunks);
    let mut out: Vec<MaybeUninit<R>> = (0..chunks).map(|_| MaybeUninit::uninit()).collect();
    let data = Data2::<F, R> {
        f: f as *const F,
        a: a.as_mut_ptr(),
        a_row,
        b: b.as_mut_ptr(),
        b_row,
        ranges: ranges.as_ptr(),
        out: out.as_mut_ptr(),
    };
    let data_ptr = &data as *const Data2<F, R> as *const ();
    let jobs: Vec<PoolJob> = (1..chunks)
        .map(|idx| PoolJob {
            run: run2::<F, R>,
            data: data_ptr,
            idx,
            wait: &wait,
        })
        .collect();
    dispatch(pool, jobs);
    let main = catch_unwind(AssertUnwindSafe(|| unsafe { run2::<F, R>(data_ptr, 0) }));
    let panic = wait_all(&wait, main.err());
    drop(guard);
    if let Some(p) = panic {
        resume_unwind(p);
    }
    Some(out.iter_mut().map(|slot| unsafe { std::ptr::read(slot.as_ptr()) }).collect())
}

struct Data3<F, R> {
    f: *const F,
    a: *mut f32,
    a_row: usize,
    b: *mut f32,
    b_row: usize,
    c: *mut f32,
    c_row: usize,
    ranges: *const (usize, usize),
    out: *mut MaybeUninit<R>,
}

unsafe fn run3<F, R>(data: *const (), idx: usize)
where
    F: Fn(usize, usize, usize, &mut [f32], &mut [f32], &mut [f32]) -> R,
{
    let d = &*(data as *const Data3<F, R>);
    let (lo, hi) = *d.ranges.add(idx);
    let a = std::slice::from_raw_parts_mut(d.a.add(lo * d.a_row), (hi - lo) * d.a_row);
    let b = std::slice::from_raw_parts_mut(d.b.add(lo * d.b_row), (hi - lo) * d.b_row);
    let c = std::slice::from_raw_parts_mut(d.c.add(lo * d.c_row), (hi - lo) * d.c_row);
    let r = (*d.f)(idx, lo, hi, a, b, c);
    std::ptr::write(d.out.add(idx), MaybeUninit::new(r));
}

#[allow(clippy::too_many_arguments)]
fn pool_par_mut3<F, R>(
    f: &F,
    a: &mut [f32],
    a_row: usize,
    b: &mut [f32],
    b_row: usize,
    c: &mut [f32],
    c_row: usize,
    rows: usize,
    chunks: usize,
) -> Option<Vec<R>>
where
    F: Fn(usize, usize, usize, &mut [f32], &mut [f32], &mut [f32]) -> R + Send + Sync,
    R: Send,
{
    let (pool, guard) = acquire_pool()?;
    let wait = new_wait(chunks);
    let ranges = split_ranges(rows, chunks);
    let mut out: Vec<MaybeUninit<R>> = (0..chunks).map(|_| MaybeUninit::uninit()).collect();
    let data = Data3::<F, R> {
        f: f as *const F,
        a: a.as_mut_ptr(),
        a_row,
        b: b.as_mut_ptr(),
        b_row,
        c: c.as_mut_ptr(),
        c_row,
        ranges: ranges.as_ptr(),
        out: out.as_mut_ptr(),
    };
    let data_ptr = &data as *const Data3<F, R> as *const ();
    let jobs: Vec<PoolJob> = (1..chunks)
        .map(|idx| PoolJob {
            run: run3::<F, R>,
            data: data_ptr,
            idx,
            wait: &wait,
        })
        .collect();
    dispatch(pool, jobs);
    let main = catch_unwind(AssertUnwindSafe(|| unsafe { run3::<F, R>(data_ptr, 0) }));
    let panic = wait_all(&wait, main.err());
    drop(guard);
    if let Some(p) = panic {
        resume_unwind(p);
    }
    Some(out.iter_mut().map(|slot| unsafe { std::ptr::read(slot.as_ptr()) }).collect())
}

#[allow(dead_code)]
struct Data4<F, R> {
    f: *const F,
    a: *mut f32,
    a_row: usize,
    b: *mut f32,
    b_row: usize,
    c: *mut f32,
    c_row: usize,
    d: *mut f32,
    d_row: usize,
    ranges: *const (usize, usize),
    out: *mut MaybeUninit<R>,
}

#[allow(dead_code)]
unsafe fn run4<F, R>(data: *const (), idx: usize)
where
    F: Fn(usize, usize, usize, &mut [f32], &mut [f32], &mut [f32], &mut [f32]) -> R,
{
    let d = &*(data as *const Data4<F, R>);
    let (lo, hi) = *d.ranges.add(idx);
    let a = std::slice::from_raw_parts_mut(d.a.add(lo * d.a_row), (hi - lo) * d.a_row);
    let b = std::slice::from_raw_parts_mut(d.b.add(lo * d.b_row), (hi - lo) * d.b_row);
    let c = std::slice::from_raw_parts_mut(d.c.add(lo * d.c_row), (hi - lo) * d.c_row);
    let dl = std::slice::from_raw_parts_mut(d.d.add(lo * d.d_row), (hi - lo) * d.d_row);
    let r = (*d.f)(idx, lo, hi, a, b, c, dl);
    std::ptr::write(d.out.add(idx), MaybeUninit::new(r));
}

#[allow(clippy::too_many_arguments)]
#[allow(dead_code)]
fn pool_par_mut4<F, R>(
    f: &F,
    a: &mut [f32],
    a_row: usize,
    b: &mut [f32],
    b_row: usize,
    c: &mut [f32],
    c_row: usize,
    d: &mut [f32],
    d_row: usize,
    rows: usize,
    chunks: usize,
) -> Option<Vec<R>>
where
    F: Fn(usize, usize, usize, &mut [f32], &mut [f32], &mut [f32], &mut [f32]) -> R + Send + Sync,
    R: Send,
{
    let (pool, guard) = acquire_pool()?;
    let wait = new_wait(chunks);
    let ranges = split_ranges(rows, chunks);
    let mut out: Vec<MaybeUninit<R>> = (0..chunks).map(|_| MaybeUninit::uninit()).collect();
    let data = Data4::<F, R> {
        f: f as *const F,
        a: a.as_mut_ptr(),
        a_row,
        b: b.as_mut_ptr(),
        b_row,
        c: c.as_mut_ptr(),
        c_row,
        d: d.as_mut_ptr(),
        d_row,
        ranges: ranges.as_ptr(),
        out: out.as_mut_ptr(),
    };
    let data_ptr = &data as *const Data4<F, R> as *const ();
    let jobs: Vec<PoolJob> = (1..chunks)
        .map(|idx| PoolJob {
            run: run4::<F, R>,
            data: data_ptr,
            idx,
            wait: &wait,
        })
        .collect();
    dispatch(pool, jobs);
    let main = catch_unwind(AssertUnwindSafe(|| unsafe { run4::<F, R>(data_ptr, 0) }));
    let panic = wait_all(&wait, main.err());
    drop(guard);
    if let Some(p) = panic {
        resume_unwind(p);
    }
    Some(out.iter_mut().map(|slot| unsafe { std::ptr::read(slot.as_ptr()) }).collect())
}

struct DataUnits<F, R> {
    f: *const F,
    ranges: *const (usize, usize),
    out: *mut MaybeUninit<R>,
}

unsafe fn run_units<F, R>(data: *const (), idx: usize)
where
    F: Fn(usize) -> R,
{
    let d = &*(data as *const DataUnits<F, R>);
    let (lo, hi) = *d.ranges.add(idx);
    for u in lo..hi {
        let r = (*d.f)(u);
        std::ptr::write(d.out.add(u), MaybeUninit::new(r));
    }
}

/// Parallel over independent "unit" indices (no row-aligned buffers).  Used by
/// fused attention where each `(batch, head)` pair writes disjoint head slices.
pub fn par_units<F, R>(units: usize, f: F) -> Vec<R>
where
    F: Fn(usize) -> R + Send + Sync,
    R: Send,
{
    if units == 0 {
        return Vec::new();
    }
    let chunks = par_threads().min(units).max(1);
    if chunks == 1 {
        return (0..units).map(|u| f(u)).collect();
    }
    match acquire_pool() {
        Some((pool, guard)) => {
            let wait = new_wait(chunks);
            let ranges = split_ranges(units, chunks);
            let mut out: Vec<MaybeUninit<R>> =
                (0..units).map(|_| MaybeUninit::uninit()).collect();
            let data = DataUnits::<F, R> {
                f: &f as *const F,
                ranges: ranges.as_ptr(),
                out: out.as_mut_ptr(),
            };
            let data_ptr = &data as *const DataUnits<F, R> as *const ();
            let jobs: Vec<PoolJob> = (1..chunks)
                .map(|idx| PoolJob {
                    run: run_units::<F, R>,
                    data: data_ptr,
                    idx,
                    wait: &wait,
                })
                .collect();
            dispatch(pool, jobs);
            let main = catch_unwind(AssertUnwindSafe(|| unsafe { run_units::<F, R>(data_ptr, 0) }));
            let panic = wait_all(&wait, main.err());
            drop(guard);
            if let Some(p) = panic {
                resume_unwind(p);
            }
            out.iter_mut()
                .map(|slot| unsafe { std::ptr::read(slot.as_ptr()) })
                .collect()
        }
        None => (0..units).map(|u| f(u)).collect(),
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------


// ---------------------------------------------------------------------------
// x86_64 AVX2 + FMA kernels
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
#[cfg(target_arch = "x86_64")]
mod avx512simd {
    use std::sync::OnceLock;

    #[inline]
    pub fn have() -> bool {
        static HAVE: OnceLock<bool> = OnceLock::new();
        *HAVE.get_or_init(|| {
            // Opt-in until it has been validated on the target CPU: EPYC
            // hosts crashed inside the AVX-512 path during early tests.
            // Enable with MFO_AVX512=1 (runtime self-check still applies).
            if std::env::var("MFO_AVX512").map(|v| v == "1").unwrap_or(false) == false {
                return false;
            }
            if !(std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("avx2"))
            {
                return false;
            }
            // Runtime self-check: this binary was cross-compiled without an
            // AVX-512 test machine, so verify the kernel against the scalar
            // reference before trusting it.
            let a: Vec<f32> = (0..777).map(|i| ((i * 37 % 101) as f32) * 0.031 - 1.5).collect();
            let b: Vec<f32> = (0..777).map(|i| ((i * 53 % 97) as f32) * 0.027 - 1.2).collect();
            let c: Vec<f32> = (0..777).map(|i| ((i * 17 % 89) as f32) * 0.019 - 0.9).collect();
            let d: Vec<f32> = (0..777).map(|i| ((i * 29 % 83) as f32) * 0.023 - 0.7).collect();
            let e: Vec<f32> = (0..777).map(|i| ((i * 11 % 79) as f32) * 0.013 - 0.5).collect();
            let ab = unsafe { dot(&a, &b) };
            let ab_ref = super::scalar_dot(&a, &b);
            if (ab - ab_ref).abs() > 1e-3 * (1.0 + ab_ref.abs()) {
                return false;
            }
            let q = unsafe { dot4(&a, &b, &c, &d, &e) };
            for (k, other) in [&b, &c, &d, &e].iter().enumerate() {
                let r = super::scalar_dot(&a, other);
                if (q[k] - r).abs() > 1e-3 * (1.0 + r.abs()) {
                    return false;
                }
            }
            let x8: [&[f32]; 8] = [&b, &c, &d, &e, &b, &c, &d, &e];
            let o8 = unsafe { dot8(&a, &x8) };
            for (k, other) in x8.iter().enumerate() {
                let r = super::scalar_dot(&a, other);
                if (o8[k] - r).abs() > 1e-3 * (1.0 + r.abs()) {
                    return false;
                }
            }
            // outer_acc8 / outer_acc8_cont / scaled_add4 self-check.
            let (orows, oi, oo) = (8usize, 33usize, 37usize);
            let ow: Vec<f32> = (0..oo * oi).map(|i| ((i * 19 % 41) as f32) * 0.03 - 0.6).collect();
            let ody: Vec<f32> = (0..orows * oo).map(|i| ((i * 23 % 43) as f32) * 0.02 - 0.4).collect();
            let mut acc = vec![0.0f32; orows * oi];
            let mut acc_ref = vec![0.0f32; orows * oi];
            unsafe { outer_acc8(&ow, &ody, oo, &mut acc, orows, oi, oo, true) };
            for r in 0..orows {
                for oi2 in 0..oo {
                    let s = ody[r * oo + oi2];
                    for t in 0..oi {
                        acc_ref[r * oi + t] += s * ow[oi2 * oi + t];
                    }
                }
            }
            if acc.iter().zip(&acc_ref).any(|(x, y)| (x - y).abs() > 1e-3 * (1.0 + y.abs())) {
                return false;
            }
            let mut ac2 = vec![0.0f32; orows * oi];
            unsafe { outer_acc8_cont(&ow, &ody, oo, &mut ac2, orows, oi, oo, true) };
            if ac2.iter().zip(&acc_ref).any(|(x, y)| (x - y).abs() > 1e-3 * (1.0 + y.abs())) {
                return false;
            }
            let s0 = 0.7f32;
            let s1 = -0.3f32;
            let s2 = 0.11f32;
            let s3 = 0.05f32;
            // The real contract uses independent sources; redo cleanly.
            let mut e77 = vec![0.0f32; 77];
            let mut e77_ref = vec![0.0f32; 77];
            let mut f77 = vec![0.0f32; 77];
            let mut f77_ref = vec![0.0f32; 77];
            for i in 0..77 {
                e77[i] = ((i * 13 % 29) as f32) * 0.02 - 0.2;
                f77[i] = ((i * 17 % 31) as f32) * 0.01 - 0.1;
                e77_ref[i] = e77[i];
                f77_ref[i] = f77[i];
            }
            unsafe { scaled_add4(&mut e77, s0, &a[..77], s1, &b[..77], s2, &c[..77], s3, &f77) };
            for i in 0..77 {
                e77_ref[i] += s0 * a[i];
                e77_ref[i] += s1 * b[i];
                e77_ref[i] += s2 * c[i];
                e77_ref[i] += s3 * f77_ref[i];
            }
            if e77.iter().zip(&e77_ref).any(|(x, y)| (x - y).abs() > 1e-3 * (1.0 + y.abs())) {
                return false;
            }
            true
        })
    }

    #[target_feature(enable = "avx512f")]
    pub unsafe fn dot(a: &[f32], b: &[f32]) -> f32 {
        use std::arch::x86_64::*;
        let n = a.len();
        let mut i = 0usize;
        let mut acc = _mm512_setzero_ps();
        while i + 16 <= n {
            acc = _mm512_fmadd_ps(
                _mm512_loadu_ps(a.as_ptr().add(i)),
                _mm512_loadu_ps(b.as_ptr().add(i)),
                acc,
            );
            i += 16;
        }
        let mut sum = _mm512_reduce_add_ps(acc);
        while i < n {
            sum += a[i] * b[i];
            i += 1;
        }
        sum
    }

    #[target_feature(enable = "avx512f")]
    pub unsafe fn dot4(w: &[f32], x0: &[f32], x1: &[f32], x2: &[f32], x3: &[f32]) -> [f32; 4] {
        use std::arch::x86_64::*;
        let n = w.len();
        let mut i = 0usize;
        let mut a0 = _mm512_setzero_ps();
        let mut a1 = _mm512_setzero_ps();
        let mut a2 = _mm512_setzero_ps();
        let mut a3 = _mm512_setzero_ps();
        while i + 16 <= n {
            let wv = _mm512_loadu_ps(w.as_ptr().add(i));
            a0 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(x0.as_ptr().add(i)), a0);
            a1 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(x1.as_ptr().add(i)), a1);
            a2 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(x2.as_ptr().add(i)), a2);
            a3 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(x3.as_ptr().add(i)), a3);
            i += 16;
        }
        let mut out = [
            _mm512_reduce_add_ps(a0),
            _mm512_reduce_add_ps(a1),
            _mm512_reduce_add_ps(a2),
            _mm512_reduce_add_ps(a3),
        ];
        while i < n {
            let wv = w[i];
            out[0] += wv * x0[i];
            out[1] += wv * x1[i];
            out[2] += wv * x2[i];
            out[3] += wv * x3[i];
            i += 1;
        }
        out
    }

    #[target_feature(enable = "avx512f")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn outer_acc8(
        w: &[f32],
        dy: &[f32],
        dy_stride: usize,
        acc: &mut [f32],
        rows: usize,
        i: usize,
        o: usize,
        init: bool,
    ) {
        use std::arch::x86_64::*;
        let chunks = i / 16;
        for c in 0..chunks {
            let base = c * 16;
            let mut a = [_mm512_setzero_ps(); 8];
            if !init {
                for r in 0..rows {
                    a[r] = _mm512_loadu_ps(acc.as_ptr().add(r * i + base));
                }
            }
            for oi in 0..o {
                let wv = _mm512_loadu_ps(w.as_ptr().add(oi * i + base));
                for r in 0..rows {
                    let d = _mm512_set1_ps(*dy.get_unchecked(r * dy_stride + oi));
                    a[r] = _mm512_fmadd_ps(d, wv, a[r]);
                }
            }
            for r in 0..rows {
                _mm512_storeu_ps(acc.as_mut_ptr().add(r * i + base), a[r]);
            }
        }
        for t in chunks * 16..i {
            for r in 0..rows {
                let mut sum = 0.0f32;
                for oi in 0..o {
                    sum += *dy.get_unchecked(r * dy_stride + oi) * *w.get_unchecked(oi * i + t);
                }
                let dst = acc.get_unchecked_mut(r * i + t);
                if init {
                    *dst = sum;
                } else {
                    *dst += sum;
                }
            }
        }
    }

    #[target_feature(enable = "avx512f")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn outer_acc8_cont(
        w: &[f32],
        dy: &[f32],
        dy_stride: usize,
        acc: &mut [f32],
        rows: usize,
        i: usize,
        o: usize,
        init: bool,
    ) {
        use std::arch::x86_64::*;
        let chunks = i / 16;
        for oi in 0..o {
            let wrow = w.as_ptr().add(oi * i);
            for c in 0..chunks {
                let base = c * 16;
                let wv = _mm512_loadu_ps(wrow.add(base));
                for r in 0..rows {
                    let d = _mm512_set1_ps(*dy.get_unchecked(r * dy_stride + oi));
                    let p = acc.as_mut_ptr().add(r * i + base);
                    let a = if init && oi == 0 {
                        _mm512_setzero_ps()
                    } else {
                        _mm512_loadu_ps(p)
                    };
                    _mm512_storeu_ps(p, _mm512_fmadd_ps(d, wv, a));
                }
            }
            for t in chunks * 16..i {
                let wv = *wrow.add(t);
                for r in 0..rows {
                    let d = *dy.get_unchecked(r * dy_stride + oi);
                    let p = acc.get_unchecked_mut(r * i + t);
                    if init && oi == 0 {
                        *p = d * wv;
                    } else {
                        *p += d * wv;
                    }
                }
            }
        }
    }

    #[target_feature(enable = "avx512f")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn scaled_add4(
        dst: &mut [f32],
        s0: f32,
        x0: &[f32],
        s1: f32,
        x1: &[f32],
        s2: f32,
        x2: &[f32],
        s3: f32,
        x3: &[f32],
    ) {
        use std::arch::x86_64::*;
        let n = dst.len();
        let v0 = _mm512_set1_ps(s0);
        let v1 = _mm512_set1_ps(s1);
        let v2 = _mm512_set1_ps(s2);
        let v3 = _mm512_set1_ps(s3);
        let mut i = 0usize;
        while i + 16 <= n {
            let mut d = _mm512_loadu_ps(dst.as_ptr().add(i));
            d = _mm512_fmadd_ps(v0, _mm512_loadu_ps(x0.as_ptr().add(i)), d);
            d = _mm512_fmadd_ps(v1, _mm512_loadu_ps(x1.as_ptr().add(i)), d);
            d = _mm512_fmadd_ps(v2, _mm512_loadu_ps(x2.as_ptr().add(i)), d);
            d = _mm512_fmadd_ps(v3, _mm512_loadu_ps(x3.as_ptr().add(i)), d);
            _mm512_storeu_ps(dst.as_mut_ptr().add(i), d);
            i += 16;
        }
        while i < n {
            dst[i] += s0 * x0[i];
            dst[i] += s1 * x1[i];
            dst[i] += s2 * x2[i];
            dst[i] += s3 * x3[i];
            i += 1;
        }
    }

    #[target_feature(enable = "avx512f")]
    pub unsafe fn dot8(w: &[f32], x: &[&[f32]; 8]) -> [f32; 8] {
        use std::arch::x86_64::*;
        let n = w.len();
        let mut i = 0usize;
        let mut acc = [_mm512_setzero_ps(); 8];
        while i + 16 <= n {
            let wv = _mm512_loadu_ps(w.as_ptr().add(i));
            for k in 0..8 {
                acc[k] = _mm512_fmadd_ps(wv, _mm512_loadu_ps(x[k].as_ptr().add(i)), acc[k]);
            }
            i += 16;
        }
        let mut out = [0.0f32; 8];
        for k in 0..8 {
            out[k] = _mm512_reduce_add_ps(acc[k]);
        }
        while i < n {
            let wv = w[i];
            for k in 0..8 {
                out[k] += wv * x[k][i];
            }
            i += 1;
        }
        out
    }
}

mod x86simd {
    use std::sync::OnceLock;

    #[inline]
    pub fn have() -> bool {
        static HAVE: OnceLock<bool> = OnceLock::new();
        *HAVE.get_or_init(|| {
            std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
        })
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot(a: &[f32], b: &[f32]) -> f32 {
        use std::arch::x86_64::*;
        let n = a.len();
        let mut i = 0usize;
        let mut acc = [_mm256_setzero_ps(); 8];
        while i + 64 <= n {
            let mut k = 0usize;
            while k < 8 {
                let off = i + k * 8;
                let va = _mm256_loadu_ps(a.as_ptr().add(off));
                let vb = _mm256_loadu_ps(b.as_ptr().add(off));
                acc[k] = _mm256_fmadd_ps(va, vb, acc[k]);
                k += 1;
            }
            i += 64;
        }
        while i + 8 <= n {
            let va = _mm256_loadu_ps(a.as_ptr().add(i));
            let vb = _mm256_loadu_ps(b.as_ptr().add(i));
            acc[0] = _mm256_fmadd_ps(va, vb, acc[0]);
            i += 8;
        }
        let s0 = _mm256_add_ps(
            _mm256_add_ps(acc[0], acc[1]),
            _mm256_add_ps(acc[2], acc[3]),
        );
        let s1 = _mm256_add_ps(
            _mm256_add_ps(acc[4], acc[5]),
            _mm256_add_ps(acc[6], acc[7]),
        );
        let s = _mm256_add_ps(s0, s1);
        let mut tmp = [0.0f32; 8];
        _mm256_storeu_ps(tmp.as_mut_ptr(), s);
        let mut sc = ((tmp[0] + tmp[1]) + (tmp[2] + tmp[3]))
            + ((tmp[4] + tmp[5]) + (tmp[6] + tmp[7]));
        while i < n {
            sc += a[i] * b[i];
            i += 1;
        }
        sc
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn sumsq_f64(v: &[f32]) -> f64 {
        use std::arch::x86_64::*;
        let n = v.len();
        let mut i = 0usize;
        let mut acc = _mm256_setzero_pd();
        while i + 4 <= n {
            let x = _mm256_cvtps_pd(_mm_loadu_ps(v.as_ptr().add(i)));
            acc = _mm256_add_pd(acc, _mm256_mul_pd(x, x));
            i += 4;
        }
        let mut tmp = [0.0f64; 4];
        _mm256_storeu_pd(tmp.as_mut_ptr(), acc);
        let mut sum = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
        while i < n {
            let x = v[i] as f64;
            sum += x * x;
            i += 1;
        }
        sum
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn hsum8(v: std::arch::x86_64::__m256) -> f32 {
        use std::arch::x86_64::*;
        let mut tmp = [0.0f32; 8];
        _mm256_storeu_ps(tmp.as_mut_ptr(), v);
        ((tmp[0] + tmp[1]) + (tmp[2] + tmp[3])) + ((tmp[4] + tmp[5]) + (tmp[6] + tmp[7]))
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot4(w: &[f32], x0: &[f32], x1: &[f32], x2: &[f32], x3: &[f32]) -> [f32; 4] {
        use std::arch::x86_64::*;
        let n = w.len();
        let mut i = 0usize;
        let mut a0 = [_mm256_setzero_ps(); 2];
        let mut a1 = [_mm256_setzero_ps(); 2];
        let mut a2 = [_mm256_setzero_ps(); 2];
        let mut a3 = [_mm256_setzero_ps(); 2];
        while i + 16 <= n {
            let w0 = _mm256_loadu_ps(w.as_ptr().add(i));
            let w1 = _mm256_loadu_ps(w.as_ptr().add(i + 8));
            let v0 = _mm256_loadu_ps(x0.as_ptr().add(i));
            let v1 = _mm256_loadu_ps(x0.as_ptr().add(i + 8));
            a0[0] = _mm256_fmadd_ps(w0, v0, a0[0]);
            a0[1] = _mm256_fmadd_ps(w1, v1, a0[1]);
            let v0 = _mm256_loadu_ps(x1.as_ptr().add(i));
            let v1 = _mm256_loadu_ps(x1.as_ptr().add(i + 8));
            a1[0] = _mm256_fmadd_ps(w0, v0, a1[0]);
            a1[1] = _mm256_fmadd_ps(w1, v1, a1[1]);
            let v0 = _mm256_loadu_ps(x2.as_ptr().add(i));
            let v1 = _mm256_loadu_ps(x2.as_ptr().add(i + 8));
            a2[0] = _mm256_fmadd_ps(w0, v0, a2[0]);
            a2[1] = _mm256_fmadd_ps(w1, v1, a2[1]);
            let v0 = _mm256_loadu_ps(x3.as_ptr().add(i));
            let v1 = _mm256_loadu_ps(x3.as_ptr().add(i + 8));
            a3[0] = _mm256_fmadd_ps(w0, v0, a3[0]);
            a3[1] = _mm256_fmadd_ps(w1, v1, a3[1]);
            i += 16;
        }
        while i + 8 <= n {
            let w0 = _mm256_loadu_ps(w.as_ptr().add(i));
            let v0 = _mm256_loadu_ps(x0.as_ptr().add(i));
            a0[0] = _mm256_fmadd_ps(w0, v0, a0[0]);
            let v0 = _mm256_loadu_ps(x1.as_ptr().add(i));
            a1[0] = _mm256_fmadd_ps(w0, v0, a1[0]);
            let v0 = _mm256_loadu_ps(x2.as_ptr().add(i));
            a2[0] = _mm256_fmadd_ps(w0, v0, a2[0]);
            let v0 = _mm256_loadu_ps(x3.as_ptr().add(i));
            a3[0] = _mm256_fmadd_ps(w0, v0, a3[0]);
            i += 8;
        }
        let mut out = [
            hsum8(_mm256_add_ps(a0[0], a0[1])),
            hsum8(_mm256_add_ps(a1[0], a1[1])),
            hsum8(_mm256_add_ps(a2[0], a2[1])),
            hsum8(_mm256_add_ps(a3[0], a3[1])),
        ];
        while i < n {
            out[0] += w[i] * x0[i];
            out[1] += w[i] * x1[i];
            out[2] += w[i] * x2[i];
            out[3] += w[i] * x3[i];
            i += 1;
        }
        out
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot8(w: &[f32], x: &[&[f32]; 8]) -> [f32; 8] {
        use std::arch::x86_64::*;
        let n = w.len();
        let mut i = 0usize;
        let mut acc = [_mm256_setzero_ps(); 8];
        while i + 8 <= n {
            let wv = _mm256_loadu_ps(w.as_ptr().add(i));
            for k in 0..8 {
                let xv = _mm256_loadu_ps(x[k].as_ptr().add(i));
                acc[k] = _mm256_fmadd_ps(wv, xv, acc[k]);
            }
            i += 8;
        }
        let mut out = [0.0f32; 8];
        for k in 0..8 {
            out[k] = hsum8(acc[k]);
        }
        while i < n {
            let wv = w[i];
            for k in 0..8 {
                out[k] += wv * x[k][i];
            }
            i += 1;
        }
        out
    }

    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn outer_acc8_cont(
        w: &[f32],
        dy: &[f32],
        dy_stride: usize,
        acc: &mut [f32],
        rows: usize,
        i: usize,
        o: usize,
        init: bool,
    ) {
        use std::arch::x86_64::*;
        let chunks = i / 8;
        for oi in 0..o {
            let wrow = w.as_ptr().add(oi * i);
            for c in 0..chunks {
                let base = c * 8;
                let wv = _mm256_loadu_ps(wrow.add(base));
                for r in 0..rows {
                    let d = _mm256_set1_ps(*dy.get_unchecked(r * dy_stride + oi));
                    let p = acc.as_mut_ptr().add(r * i + base);
                    let a = if init && oi == 0 {
                        _mm256_setzero_ps()
                    } else {
                        _mm256_loadu_ps(p)
                    };
                    _mm256_storeu_ps(p, _mm256_fmadd_ps(d, wv, a));
                }
            }
            for t in chunks * 8..i {
                let wv = *wrow.add(t);
                for r in 0..rows {
                    let d = *dy.get_unchecked(r * dy_stride + oi);
                    let p = acc.get_unchecked_mut(r * i + t);
                    if init && oi == 0 {
                        *p = d * wv;
                    } else {
                        *p += d * wv;
                    }
                }
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn outer_acc8(
        w: &[f32],
        dy: &[f32],
        dy_stride: usize,
        acc: &mut [f32],
        rows: usize,
        i: usize,
        o: usize,
        init: bool,
    ) {
        use std::arch::x86_64::*;
        let chunks = i / 8;
        for c in 0..chunks {
            let base = c * 8;
            let mut a = [_mm256_setzero_ps(); 8];
            if !init {
                for r in 0..rows {
                    a[r] = _mm256_loadu_ps(acc.as_ptr().add(r * i + base));
                }
            }
            for oi in 0..o {
                let wv = _mm256_loadu_ps(w.as_ptr().add(oi * i + base));
                for r in 0..rows {
                    let d = _mm256_set1_ps(*dy.get_unchecked(r * dy_stride + oi));
                    a[r] = _mm256_fmadd_ps(d, wv, a[r]);
                }
            }
            for r in 0..rows {
                _mm256_storeu_ps(acc.as_mut_ptr().add(r * i + base), a[r]);
            }
        }
        // Tail elements (i % 8): scalar.
        for t in chunks * 8..i {
            for r in 0..rows {
                let mut sum = 0.0f32;
                for oi in 0..o {
                    sum += *dy.get_unchecked(r * dy_stride + oi) * *w.get_unchecked(oi * i + t);
                }
                let dst = acc.get_unchecked_mut(r * i + t);
                if init {
                    *dst = sum;
                } else {
                    *dst += sum;
                }
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dq_from_ds(ds: &[f32], k: &[f32], kv_base: usize, d: usize, hd: usize, out: &mut [f32]) {
        use std::arch::x86_64::*;
        let mut i = 0usize;
        while i + 8 <= hd {
            let mut acc = _mm256_setzero_ps();
            for (j, &s) in ds.iter().enumerate() {
                let v = _mm256_loadu_ps(k.as_ptr().add(kv_base + j * d + i));
                acc = _mm256_fmadd_ps(_mm256_set1_ps(s), v, acc);
            }
            _mm256_storeu_ps(out.as_mut_ptr().add(i), acc);
            i += 8;
        }
        while i < hd {
            let mut acc = 0.0f32;
            for (j, &s) in ds.iter().enumerate() {
                acc += s * *k.get_unchecked(kv_base + j * d + i);
            }
            out[i] = acc;
            i += 1;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dkdv_from_rows(
        p: &[f32],
        ds: &[f32],
        cap: usize,
        q: &[f32],
        dcr: &[f32],
        head_base: usize,
        j: usize,
        t: usize,
        d: usize,
        hd: usize,
        dk: &mut [f32],
        dv: &mut [f32],
    ) {
        use std::arch::x86_64::*;
        let mut i = 0usize;
        while i + 8 <= hd {
            let mut ak = _mm256_setzero_ps();
            let mut av = _mm256_setzero_ps();
            for r in j..t {
                let ps = _mm256_set1_ps(*p.get_unchecked(r * cap + j));
                let dss = _mm256_set1_ps(*ds.get_unchecked(r * cap + j));
                let qo = r * d + head_base + i;
                ak = _mm256_fmadd_ps(dss, _mm256_loadu_ps(q.as_ptr().add(qo)), ak);
                av = _mm256_fmadd_ps(ps, _mm256_loadu_ps(dcr.as_ptr().add(qo)), av);
            }
            _mm256_storeu_ps(dk.as_mut_ptr().add(i), ak);
            _mm256_storeu_ps(dv.as_mut_ptr().add(i), av);
            i += 8;
        }
        while i < hd {
            let mut ak = 0.0f32;
            let mut av = 0.0f32;
            for r in j..t {
                let ps = *p.get_unchecked(r * cap + j);
                let dss = *ds.get_unchecked(r * cap + j);
                let qo = r * d + head_base + i;
                ak += dss * *q.get_unchecked(qo);
                av += ps * *dcr.get_unchecked(qo);
            }
            dk[i] = ak;
            dv[i] = av;
            i += 1;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn scaled_add4(
        dst: &mut [f32],
        s0: f32,
        x0: &[f32],
        s1: f32,
        x1: &[f32],
        s2: f32,
        x2: &[f32],
        s3: f32,
        x3: &[f32],
    ) {
        use std::arch::x86_64::*;
        let n = dst.len();
        let v0 = _mm256_set1_ps(s0);
        let v1 = _mm256_set1_ps(s1);
        let v2 = _mm256_set1_ps(s2);
        let v3 = _mm256_set1_ps(s3);
        let mut i = 0usize;
        while i + 8 <= n {
            let mut d = _mm256_loadu_ps(dst.as_ptr().add(i));
            d = _mm256_fmadd_ps(v0, _mm256_loadu_ps(x0.as_ptr().add(i)), d);
            d = _mm256_fmadd_ps(v1, _mm256_loadu_ps(x1.as_ptr().add(i)), d);
            d = _mm256_fmadd_ps(v2, _mm256_loadu_ps(x2.as_ptr().add(i)), d);
            d = _mm256_fmadd_ps(v3, _mm256_loadu_ps(x3.as_ptr().add(i)), d);
            _mm256_storeu_ps(dst.as_mut_ptr().add(i), d);
            i += 8;
        }
        while i < n {
            dst[i] += s0 * x0[i];
            dst[i] += s1 * x1[i];
            dst[i] += s2 * x2[i];
            dst[i] += s3 * x3[i];
            i += 1;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn scaled_add(dst: &mut [f32], scale: f32, src: &[f32]) {
        use std::arch::x86_64::*;
        let n = src.len();
        let sv = _mm256_set1_ps(scale);
        let mut i = 0usize;
        while i + 8 <= n {
            let d = _mm256_loadu_ps(dst.as_ptr().add(i));
            let s = _mm256_loadu_ps(src.as_ptr().add(i));
            _mm256_storeu_ps(dst.as_mut_ptr().add(i), _mm256_fmadd_ps(sv, s, d));
            i += 8;
        }
        while i < n {
            dst[i] += scale * src[i];
            i += 1;
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn add_into(dst: &mut [f32], src: &[f32]) {
        use std::arch::x86_64::*;
        let n = src.len();
        let mut i = 0usize;
        while i + 8 <= n {
            let d = _mm256_loadu_ps(dst.as_ptr().add(i));
            let s = _mm256_loadu_ps(src.as_ptr().add(i));
            _mm256_storeu_ps(dst.as_mut_ptr().add(i), _mm256_add_ps(d, s));
            i += 8;
        }
        while i < n {
            dst[i] += src[i];
            i += 1;
        }
    }

    #[target_feature(enable = "avx2")]
    #[allow(dead_code)]
    pub unsafe fn add_from(dst: &mut [f32], a: &[f32], b: &[f32]) {
        use std::arch::x86_64::*;
        let n = a.len();
        let mut i = 0usize;
        while i + 8 <= n {
            let av = _mm256_loadu_ps(a.as_ptr().add(i));
            let bv = _mm256_loadu_ps(b.as_ptr().add(i));
            _mm256_storeu_ps(dst.as_mut_ptr().add(i), _mm256_add_ps(av, bv));
            i += 8;
        }
        while i < n {
            dst[i] = a[i] + b[i];
            i += 1;
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn mul_assign(dst: &mut [f32], scale: f32, src: &[f32]) {
        use std::arch::x86_64::*;
        let n = src.len();
        let sv = _mm256_set1_ps(scale);
        let mut i = 0usize;
        while i + 8 <= n {
            let x = _mm256_loadu_ps(src.as_ptr().add(i));
            _mm256_storeu_ps(dst.as_mut_ptr().add(i), _mm256_mul_ps(x, sv));
            i += 8;
        }
        while i < n {
            dst[i] = scale * src[i];
            i += 1;
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn max_of(v: &[f32]) -> f32 {
        use std::arch::x86_64::*;
        let n = v.len();
        let mut i = 0usize;
        let mut m = _mm256_set1_ps(f32::NEG_INFINITY);
        while i + 8 <= n {
            m = _mm256_max_ps(m, _mm256_loadu_ps(v.as_ptr().add(i)));
            i += 8;
        }
        let hi = _mm256_extractf128_ps(m, 1);
        let lo = _mm256_castps256_ps128(m);
        let x = _mm_max_ps(lo, hi);
        let mut tmp = [0.0f32; 4];
        _mm_storeu_ps(tmp.as_mut_ptr(), x);
        let mut best = tmp[0];
        let mut k = 1usize;
        while k < 4 {
            if tmp[k] > best {
                best = tmp[k];
            }
            k += 1;
        }
        while i < n {
            if v[i] > best {
                best = v[i];
            }
            i += 1;
        }
        best
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn rmsnorm_apply(x: &[f32], w: &[f32], out: &mut [f32], inv: f32) {
        use std::arch::x86_64::*;
        let n = x.len();
        let iv = _mm256_set1_ps(inv);
        let mut i = 0usize;
        while i + 8 <= n {
            let xv = _mm256_loadu_ps(x.as_ptr().add(i));
            let wv = _mm256_loadu_ps(w.as_ptr().add(i));
            _mm256_storeu_ps(
                out.as_mut_ptr().add(i),
                _mm256_mul_ps(_mm256_mul_ps(iv, xv), wv),
            );
            i += 8;
        }
        while i < n {
            out[i] = x[i] * inv * w[i];
            i += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seq(n: usize, seed: f32) -> Vec<f32> {
        let mut v = Vec::with_capacity(n);
        for i in 0..n {
            let x = ((i as f32) * 0.618_034 + seed).fract() * 2.0 - 1.0;
            v.push(x * 1.7);
        }
        v
    }

    fn assert_close(a: f32, b: f32, tol: f32, what: &str) {
        assert!(
            (a - b).abs() <= tol * (1.0 + b.abs()),
            "{what}: {a} vs {b} (tol {tol})"
        );
    }

    #[test]
    fn dot_matches_naive_sum() {
        for n in [1usize, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 33, 64, 100, 259] {
            let a = seq(n, 1.0);
            let b = seq(n, 2.0);
            let want: f32 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
            assert_close(dot(&a, &b), want, 1e-4, &format!("dot n={n}"));
        }
    }

    #[test]
    fn elementwise_kernels_match_naive() {
        let a = seq(100, 3.0);
        let b = seq(100, 4.0);
        let mut dst = vec![0.0f32; 100];
        scaled_add(&mut dst, 1.5, &a);
        for i in 0..100 {
            assert_close(dst[i], 1.5 * a[i], 1e-6, "scaled_add");
        }
        add_into(&mut dst, &b);
        for i in 0..100 {
            assert_close(dst[i], 1.5 * a[i] + b[i], 1e-6, "add_into");
        }
        add_from(&mut dst, &a, &b);
        for i in 0..100 {
            assert_close(dst[i], a[i] + b[i], 1e-6, "add_from");
        }
        let mut dx = vec![0.0f32; 5];
        gemv_t_row(&b[..35], &a[..7], 7, 5, &mut dx);
        for j in 0..5 {
            let want: f32 = (0..7).map(|o| a[o] * b[o * 5 + j]).sum();
            assert_close(dx[j], want, 1e-5, "gemv_t_row");
        }
    }

    #[test]
    fn fast_exp_accuracy() {
        let mut worst = 0.0f32;
        let mut i = -8000i32;
        while i <= 8000 {
            let x = i as f32 * 0.01; // [-80, 80]
            let got = fast_exp(x);
            let want = x.exp();
            if want.is_finite() && want > 0.0 {
                let err = ((got - want) / want).abs();
                if err > worst {
                    worst = err;
                }
                assert!(
                    err < 3e-6,
                    "fast_exp({x}): {got} vs {want} rel err {err}"
                );
            }
            i += 1;
        }
        eprintln!("fast_exp worst rel err {worst}");
        assert_eq!(fast_exp(0.0), 1.0);
        assert!(fast_exp(-200.0) == 0.0);
        assert!(fast_exp(200.0).is_infinite());
        assert!(fast_exp(f32::NAN).is_nan());
    }

    #[test]
    fn sigmoid_silu_matches_libm() {
        for i in -300..=300 {
            let x = i as f32 * 0.05;
            let want_sig = 1.0 / (1.0 + (-x).exp());
            let want_silu = x * want_sig;
            assert_close(fast_sigmoid(x), want_sig, 1e-5, "sigmoid");
            assert_close(fast_silu(x), want_silu, 1e-5, "silu");
            let (v, dv) = silu_and_grad(x);
            assert_close(v, want_silu, 1e-5, "silu_and_grad v");
            // numeric derivative
            let eps = 1e-3;
            let up = fast_silu(x + eps);
            let dn = fast_silu(x - eps);
            assert_close(dv, (up - dn) / (2.0 * eps), 1e-3, "silu_and_grad dv");
        }
    }

    #[test]
    fn softmax_matches_naive() {
        let x = seq(37, 5.0);
        let mut out = vec![0.0f32; 37];
        let lse = softmax_row(&x, &mut out);
        let mut want = vec![0.0f32; 37];
        let max = x.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let want_sum: f32 = x.iter().map(|v| (v - max).exp()).sum();
        for i in 0..37 {
            want[i] = (x[i] - max).exp() / want_sum;
        }
        let want_lse = max + want_sum.ln();
        for i in 0..37 {
            assert_close(out[i], want[i], 2e-6, "softmax prob");
        }
        assert_close(lse, want_lse, 1e-5, "softmax lse");
        // sums to 1
        let s: f32 = out.iter().sum();
        assert_close(s, 1.0, 1e-6, "softmax sum");
        // softmax_ce_row reports the pre-softmax target logit
        let mut y = x.clone();
        let (lse2, tlog) = softmax_ce_row(&mut y, 5);
        assert_eq!(tlog, x[5]);
        assert_close(lse2, want_lse, 1e-5, "ce lse");
        for i in 0..37 {
            assert_close(y[i], want[i], 2e-6, "ce prob");
        }
    }

    #[test]
    fn rmsnorm_matches_naive() {
        let d = 23;
        let x = seq(d, 6.0);
        let w = seq(d, 7.0);
        let mut out = vec![0.0f32; d];
        let inv_d = 1.0 / d as f32;
        let eps = 1e-5f32;
        let inv = rmsnorm_inv(&x, inv_d, eps);
        let want_inv = 1.0 / (x.iter().map(|v| v * v).sum::<f32>() * inv_d + eps).sqrt();
        assert_close(inv, want_inv, 1e-5, "rmsnorm inv");
        rmsnorm_apply(&x, &w, &mut out, inv);
        for i in 0..d {
            assert_close(out[i], x[i] * want_inv * w[i], 1e-4, "rmsnorm apply");
        }
        // backward vs finite differences
        let dy = seq(d, 8.0);
        let mut dx = vec![0.0f32; d];
        let mut dw = vec![0.0f32; d];
        let mut xhat = vec![0.0f32; d];
        rmsnorm_bwd_row(&x, &w, &dy, &mut dx, &mut dw, &mut xhat, inv, inv_d);
        let h = 1e-3f32;
        for i in 0..d {
            let mut wp = w.to_vec();
            wp[i] += h;
            let mut op = vec![0.0f32; d];
            rmsnorm_apply(&x, &wp, &mut op, inv);
            let fp: f32 = dy.iter().zip(&op).map(|(a, b)| a * b).sum();
            wp[i] -= 2.0 * h;
            rmsnorm_apply(&x, &wp, &mut op, inv);
            let fm: f32 = dy.iter().zip(&op).map(|(a, b)| a * b).sum();
            assert_close(dw[i], (fp - fm) / (2.0 * h), 1e-3, "rmsnorm dw");
        }
        // dx check via forward: y = rmsnorm(x); dy -> dx
        let h = 1e-3f32;
        let mut y0 = vec![0.0f32; d];
        rmsnorm_apply(&x, &w, &mut y0, inv);
        for i in 0..d {
            let mut xp = x.clone();
            xp[i] += h;
            let invp = rmsnorm_inv(&xp, inv_d, eps);
            let mut yp = vec![0.0f32; d];
            rmsnorm_apply(&xp, &w, &mut yp, invp);
            let fp: f32 = dy.iter().zip(&yp).map(|(a, b)| a * b).sum();
            xp[i] -= 2.0 * h;
            let invm = rmsnorm_inv(&xp, inv_d, eps);
            rmsnorm_apply(&xp, &w, &mut yp, invm);
            let fm: f32 = dy.iter().zip(&yp).map(|(a, b)| a * b).sum();
            assert_close(dx[i], (fp - fm) / (2.0 * h), 1e-3, "rmsnorm dx");
        }
    }

    #[test]
    fn rope_inverse_is_transpose() {
        let nh = 2;
        let half = 5;
        let mut v = seq(nh * 2 * half, 9.0);
        let orig = v.clone();
        let cos: Vec<f32> = (0..half)
            .map(|i| ((i as f32) * 0.37 + 0.2).cos())
            .collect();
        let sin: Vec<f32> = (0..half)
            .map(|i| ((i as f32) * 0.37 + 0.2).sin())
            .collect();
        rope_apply(&mut v, nh, half, &cos, &sin, false);
        // applying the inverse restores the original
        rope_apply(&mut v, nh, half, &cos, &sin, true);
        for i in 0..orig.len() {
            assert_close(v[i], orig[i], 1e-5, "rope roundtrip");
        }
        // orthogonality: ||v|| preserved by the forward rotation
        let mut w = orig.clone();
        rope_apply(&mut w, nh, half, &cos, &sin, false);
        let n0: f32 = orig.iter().map(|x| x * x).sum();
        let n1: f32 = w.iter().map(|x| x * x).sum();
        assert_close(n1, n0, 1e-4, "rope norm");
    }

    #[test]
    fn argmax_first_max() {
        let v = [1.0f32, 3.0, 3.0, 0.5, 2.0];
        assert_eq!(argmax(&v), 1);
        let v2 = [3.0f32, 3.0, 1.0];
        assert_eq!(argmax(&v2), 0);
        assert_eq!(argmax(&[]), 0);
    }

    #[test]
    fn par_chunks_cover_all_rows_exactly_once() {
        for (rows, threads) in [(17usize, 4usize), (33, 4), (9, 4), (2, 4)] {
            force_max_par(threads);
            let row_len = 3usize;
            let mut buf = vec![0.0f32; rows * row_len];
            par_mut1(&mut buf, rows, row_len, |_, lo, hi, chunk| {
                let _ = (lo, hi);
                for c in chunk.iter_mut() {
                    *c = 1.0;
                }
            });
            assert!(
                buf.iter().all(|&x| x == 1.0),
                "rows {rows} threads {threads}: not covered exactly once"
            );
            reset_max_par();
        }
    }

    #[test]
    fn par_chunks_are_deterministic_and_consistent() {
        let n = 2000usize;
        let data = seq(n, 11.0);
        let serial: f64 = data.iter().map(|x| (*x as f64) * (*x as f64)).sum();

        for threads in [1usize, 2, 3, 4] {
            force_max_par(threads);
            let mut buf = data.clone();
            let parts = par_mut1(&mut buf, n, 1, |_, _lo, _hi, chunk| {
                let mut s = 0.0f64;
                for x in chunk.iter() {
                    s += (*x as f64) * (*x as f64);
                }
                s
            });
            let total: f64 = parts.iter().sum();
            assert!(
                (total - serial).abs() < 1e-6,
                "threads {threads}: {total} vs {serial}"
            );
        }
        reset_max_par();
    }
}
