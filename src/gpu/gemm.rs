//! Runtime-compiled OpenCL kernels for the Transformer hot path.
//!
//! The kernels are plain OpenCL C built by the driver at runtime, so no CUDA /
//! MUSA toolchain is needed and the same code works on Intel / AMD / NVIDIA
//! OpenCL devices.  GEMM is provided in f32 and in f16 storage with f32
//! accumulation (AMP groundwork); fused SiLU and softmax are provided as well.
//!
//! Everything here is gated: `linear_*` only uses the GPU when
//! `MFO_GPU_TRANSFORMER` is set *and* a startup self-check against the CPU
//! reference passes.  On any error the caller falls back to the CPU kernels.

use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::{c_char, c_void};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use super::dl::LibHandle;
use super::opencl::{
    candidate_names, ka_buf, pick_device, Ffi, CL_PROGRAM_BUILD_LOG, CL_SUCCESS,
};

type ClInt = i32;
type ClUint = u32;
type ClUlong = u64;

const CL_MEM_READ_WRITE: ClUlong = 1;
const CL_TRUE: ClUint = 1;

const SRC: &str = r#"
#define TS 16
#define BM 64
#define BN 64
#define TM 4
#define TN 4

__kernel __attribute__((reqd_work_group_size(TS,TS,1)))
void gemm_nt(int M, int N, int K, __global const float* A, __global const float* B,
             __global float* C, int add)
{
    int tx = get_local_id(0), ty = get_local_id(1);
    int row0 = get_group_id(1) * BM, col0 = get_group_id(0) * BN;
    __local float As[BM][TS];
    __local float Bs[BN][TS];
    float acc[TM][TN];
    for (int i = 0; i < TM; i++)
        for (int j = 0; j < TN; j++) acc[i][j] = 0.0f;
    int tid = ty * TS + tx;
    for (int k0 = 0; k0 < K; k0 += TS) {
        for (int l = 0; l < (BM * TS) / (TS * TS); l++) {
            int idx = l * TS * TS + tid;
            int r = idx / TS, t = idx % TS;
            int gk = k0 + t, gr = row0 + r, gc = col0 + r;
            As[r][t] = (gr < M && gk < K) ? A[gr * K + gk] : 0.0f;
            Bs[r][t] = (gc < N && gk < K) ? B[gc * K + gk] : 0.0f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int t = 0; t < TS; t++) {
            for (int i = 0; i < TM; i++) {
                float av = As[ty + i * TS][t];
                for (int j = 0; j < TN; j++) acc[i][j] += av * Bs[tx + j * TS][t];
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    for (int i = 0; i < TM; i++) {
        int gr = row0 + ty + i * TS;
        for (int j = 0; j < TN; j++) {
            int gc = col0 + tx + j * TS;
            if (gr < M && gc < N) {
                if (add) C[gr * N + gc] += acc[i][j];
                else C[gr * N + gc] = acc[i][j];
            }
        }
    }
}

__kernel __attribute__((reqd_work_group_size(TS,TS,1)))
void gemm_nn(int M, int N, int K, __global const float* A, __global const float* B,
             __global float* C, int add)
{
    int tx = get_local_id(0), ty = get_local_id(1);
    int row0 = get_group_id(1) * BM, col0 = get_group_id(0) * BN;
    __local float As[BM][TS];
    __local float Bs[TS][BN];
    float acc[TM][TN];
    for (int i = 0; i < TM; i++)
        for (int j = 0; j < TN; j++) acc[i][j] = 0.0f;
    int tid = ty * TS + tx;
    for (int k0 = 0; k0 < K; k0 += TS) {
        for (int l = 0; l < (BM * TS) / (TS * TS); l++) {
            int idx = l * TS * TS + tid;
            int r = idx / TS, t = idx % TS;
            int gk = k0 + t, gr = row0 + r;
            As[r][t] = (gr < M && gk < K) ? A[gr * K + gk] : 0.0f;
        }
        for (int l = 0; l < (TS * BN) / (TS * TS); l++) {
            int idx = l * TS * TS + tid;
            int t = idx / BN, c = idx % BN;
            int gk = k0 + t, gc = col0 + c;
            Bs[t][c] = (gk < K && gc < N) ? B[gk * N + gc] : 0.0f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int t = 0; t < TS; t++) {
            for (int i = 0; i < TM; i++) {
                float av = As[ty + i * TS][t];
                for (int j = 0; j < TN; j++) acc[i][j] += av * Bs[t][tx + j * TS];
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    for (int i = 0; i < TM; i++) {
        int gr = row0 + ty + i * TS;
        for (int j = 0; j < TN; j++) {
            int gc = col0 + tx + j * TS;
            if (gr < M && gc < N) {
                if (add) C[gr * N + gc] += acc[i][j];
                else C[gr * N + gc] = acc[i][j];
            }
        }
    }
}

__kernel __attribute__((reqd_work_group_size(TS,TS,1)))
void gemm_tn(int M, int N, int K, __global const float* A, __global const float* B,
             __global float* C, int add)
{
    int tx = get_local_id(0), ty = get_local_id(1);
    int row0 = get_group_id(1) * BM, col0 = get_group_id(0) * BN;
    __local float As[BM][TS];
    __local float Bs[TS][BN];
    float acc[TM][TN];
    for (int i = 0; i < TM; i++)
        for (int j = 0; j < TN; j++) acc[i][j] = 0.0f;
    int tid = ty * TS + tx;
    for (int k0 = 0; k0 < K; k0 += TS) {
        for (int l = 0; l < (BM * TS) / (TS * TS); l++) {
            int idx = l * TS * TS + tid;
            int r = idx / TS, t = idx % TS;
            int gk = k0 + t, gr = row0 + r;
            As[r][t] = (gr < M && gk < K) ? A[gk * M + gr] : 0.0f;
        }
        for (int l = 0; l < (TS * BN) / (TS * TS); l++) {
            int idx = l * TS * TS + tid;
            int t = idx / BN, c = idx % BN;
            int gk = k0 + t, gc = col0 + c;
            Bs[t][c] = (gk < K && gc < N) ? B[gk * N + gc] : 0.0f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int t = 0; t < TS; t++) {
            for (int i = 0; i < TM; i++) {
                float av = As[ty + i * TS][t];
                for (int j = 0; j < TN; j++) acc[i][j] += av * Bs[t][tx + j * TS];
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    for (int i = 0; i < TM; i++) {
        int gr = row0 + ty + i * TS;
        for (int j = 0; j < TN; j++) {
            int gc = col0 + tx + j * TS;
            if (gr < M && gc < N) {
                if (add) C[gr * N + gc] += acc[i][j];
                else C[gr * N + gc] = acc[i][j];
            }
        }
    }
}

inline float sigmoid_f(float x) { return 1.0f / (1.0f + exp(-x)); }

__kernel void silu_mul_f32(int n, __global const float* g, __global const float* u,
                           __global float* o)
{
    int i = (int)get_global_id(0);
    if (i < n) o[i] = g[i] * sigmoid_f(g[i]) * u[i];
}

__kernel void silu_bwd_f32(int n, __global const float* g, __global const float* u,
                           __global const float* d, __global float* dg,
                           __global float* du)
{
    int i = (int)get_global_id(0);
    if (i < n) {
        float a = g[i];
        float s = sigmoid_f(a);
        float sv = a * s;
        float dsv = s * (1.0f + a * (1.0f - s));
        dg[i] = d[i] * u[i] * dsv;
        du[i] = d[i] * sv;
    }
}

__kernel void softmax_row_f32(int cols, __global float* x)
{
    int r = (int)get_global_id(0);
    __global float* row = x + (long)r * cols;
    float m = -1e30f;
    for (int i = 0; i < cols; i++) m = fmax(m, row[i]);
    float s = 0.0f;
    for (int i = 0; i < cols; i++) {
        float e = exp(row[i] - m);
        row[i] = e;
        s += e;
    }
    float inv = 1.0f / s;
    for (int i = 0; i < cols; i++) row[i] *= inv;
}

#define MAXCAP 2048
inline void atomic_add_f2(__global float* p, float v)
{
    __global uint* u = (__global uint*)p;
    uint old = *u;
    uint neu;
    do {
        neu = as_uint(as_float(old) + v);
    } while (atomic_cmpxchg(u, old, neu) != old);
}

__kernel void attention_fwd(int t, int cap, int d, int nh, int hd, float scale,
    __global const float* q, __global const float* k, __global const float* v,
    __global float* out)
{
    __local float p[MAXCAP];
    int gid = (int)get_global_id(0);
    int h = gid % nh;
    int row = (gid / nh) % t;
    int bi = gid / (nh * t);
    int qo = bi * t * d + row * d + h * hd;
    float m = -1e30f;
    for (int j = 0; j <= row; j++) {
        int ko = (bi * cap + j) * d + h * hd;
        float s = 0.0f;
        for (int i = 0; i < hd; i++) s += q[qo + i] * k[ko + i];
        s *= scale;
        p[j] = s;
        m = fmax(m, s);
    }
    float sum = 0.0f;
    for (int j = 0; j <= row; j++) {
        float e = exp(p[j] - m);
        p[j] = e;
        sum += e;
    }
    float inv = 1.0f / sum;
    for (int i = 0; i < hd; i++) {
        float acc = 0.0f;
        for (int j = 0; j <= row; j++) {
            int vo = (bi * cap + j) * d + h * hd;
            acc += p[j] * v[vo + i];
        }
        out[qo + i] = acc * inv;
    }
}

__kernel void attention_bwd(int t, int cap, int d, int nh, int hd, float scale,
    __global const float* q, __global const float* dctx,
    __global const float* k, __global const float* v,
    __global float* dq, __global float* dk, __global float* dv)
{
    __local float p[MAXCAP];
    __local float dp[MAXCAP];
    int gid = (int)get_global_id(0);
    int h = gid % nh;
    int row = (gid / nh) % t;
    int bi = gid / (nh * t);
    int qo = bi * t * d + row * d + h * hd;
    float m = -1e30f;
    for (int j = 0; j <= row; j++) {
        int ko = (bi * cap + j) * d + h * hd;
        float s = 0.0f;
        for (int i = 0; i < hd; i++) s += q[qo + i] * k[ko + i];
        s *= scale;
        p[j] = s;
        m = fmax(m, s);
    }
    float sum = 0.0f;
    for (int j = 0; j <= row; j++) {
        float e = exp(p[j] - m);
        p[j] = e;
        sum += e;
    }
    float inv = 1.0f / sum;
    for (int j = 0; j <= row; j++) p[j] *= inv;
    float mean = 0.0f;
    for (int j = 0; j <= row; j++) {
        int vo = (bi * cap + j) * d + h * hd;
        float s = 0.0f;
        for (int i = 0; i < hd; i++) s += dctx[qo + i] * v[vo + i];
        dp[j] = s;
        mean += p[j] * s;
    }
    for (int i = 0; i < hd; i++) {
        float acc = 0.0f;
        for (int j = 0; j <= row; j++) {
            int ko = (bi * cap + j) * d + h * hd;
            acc += p[j] * (dp[j] - mean) * scale * k[ko + i];
        }
        dq[qo + i] = acc;
    }
    for (int j = 0; j <= row; j++) {
        int ko = (bi * cap + j) * d + h * hd;
        float ds = p[j] * (dp[j] - mean) * scale;
        for (int i = 0; i < hd; i++) {
            atomic_add_f2(dk + ko + i, ds * q[qo + i]);
            atomic_add_f2(dv + ko + i, p[j] * dctx[qo + i]);
        }
    }
}

"#;

const SRC_F16: &str = r#"
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
__kernel void gemm_nt_f16(int M, int N, int K, __global const half* A,
                          __global const half* B, __global float* C)
{
    int row = (int)get_global_id(1);
    int col = (int)get_global_id(0);
    if (row >= M || col >= N) return;
    float acc = 0.0f;
    for (int k = 0; k < K; k++) acc += (float)A[row * K + k] * (float)B[col * K + k];
    C[row * N + col] = acc;
}
"#;

struct ClCtx {
    // Keep the loader mapped for the whole lifetime: dropping the `LibHandle`
    // dlclose()s libOpenCL while our cached function pointers/program objects
    // are still in use (this caused a segfault in clCreateKernel).
    _lib: LibHandle,
    ffi: Ffi,
    ctx: *mut c_void,
    queue: *mut c_void,
    prog: *mut c_void,
    f16: bool,
    name: String,
    vendor: String,
    /// Old GCN (gfx6/7/8-era) AMD parts: the Rusticl/AMD driver is not stable
    /// enough for long training runs, so the transformer GPU path is disabled
    /// by default on them (`MFO_GPU_FORCE=1` overrides).
    legacy_amd: bool,
    kernels: RefCell<HashMap<String, *mut c_void>>,
    free: RefCell<Vec<(*mut c_void, usize)>>,
    /// Persistent device copies of parameter matrices, invalidated by an
    /// optimizer-step generation counter (`PARAM_GEN`).  Saves one host->device
    /// upload per weight per step on AMD/NVIDIA cloud cards.
    wcache: RefCell<HashMap<(usize, usize), (u64, *mut c_void)>>,
    wcache_bytes: std::cell::Cell<usize>,
}

fn is_legacy_amd(vendor: &str, name: &str) -> bool {
    if !vendor.to_lowercase().contains("amd") {
        return false;
    }
    let n = name.to_lowercase();
    [
        "stoney", "iceland", "carrizo", "tonga", "hawaii", "fiji", "bonaire",
        "kabini", "kaveri", "mullins", "r2 graphics", "r3 graphics", "r4 graphics",
        "r5 graphics", "r7 m", "r9 m", "r9 2", "r9 3", "r9 4", "r9 fury",
    ]
    .iter()
    .any(|k| n.contains(k))
}

unsafe impl Send for ClCtx {}
unsafe impl Sync for ClCtx {}

impl ClCtx {
    fn open(ordinal: usize) -> Result<ClCtx, String> {
        let mut last = String::from("未找到 OpenCL 设备");
        for cand in candidate_names() {
            let lib = match LibHandle::open(&cand) {
                Some(l) => l,
                None => continue,
            };
            let ffi = match Ffi::load(&lib) {
                Ok(f) => f,
                Err(e) => {
                    last = format!("{e}");
                    continue;
                }
            };
            let (platform, device, name, vendor) = match pick_device(&ffi, ordinal) {
                Ok(p) => p,
                Err(_) => continue,
            };
            let mut err: ClInt = 0;
            let devs = [device];
            let ctx = unsafe {
                (ffi.create_context)(
                    std::ptr::null(),
                    1,
                    devs.as_ptr(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    &mut err,
                )
            };
            if ctx.is_null() || err != CL_SUCCESS {
                last = format!("OpenCL 创建上下文失败 {err}");
                continue;
            }
            let queue = unsafe { (ffi.create_queue)(ctx, device, 0, &mut err) };
            if queue.is_null() || err != CL_SUCCESS {
                last = format!("OpenCL 创建队列失败 {err}");
                continue;
            }
            let _ = platform;
            let (prog, f16) = match build_program(&ffi, ctx, device, &format!("{SRC}{SRC_F16}")) {
                Ok(p) => (p, true),
                Err(_) => match build_program(&ffi, ctx, device, SRC) {
                    Ok(p) => (p, false),
                    Err(e) => {
                        last = e;
                        continue;
                    }
                },
            };
            return Ok(ClCtx {
                _lib: lib,
                ffi,
                ctx,
                queue,
                prog,
                f16,
                name: name.clone(),
                vendor: vendor.clone(),
                legacy_amd: is_legacy_amd(&vendor, &name),
                kernels: RefCell::new(HashMap::new()),
                free: RefCell::new(Vec::new()),
                wcache: RefCell::new(HashMap::new()),
                wcache_bytes: std::cell::Cell::new(0),
            });
        }
        Err(last)
    }

    unsafe fn kernel(&self, name: &str) -> Result<*mut c_void, String> {
        if let Some(&k) = self.kernels.borrow().get(name) {
            return Ok(k);
        }
        let c = std::ffi::CString::new(name).map_err(|e| e.to_string())?;
        let mut err: ClInt = 0;
        let k = (self.ffi.create_kernel)(self.prog, c.as_ptr(), &mut err);
        if k.is_null() || err != CL_SUCCESS {
            return Err(format!("OpenCL 创建 kernel {name} 失败 {err}"));
        }
        self.kernels.borrow_mut().insert(name.to_string(), k);
        Ok(k)
    }

    unsafe fn cached_weight(&self, w: &[f32]) -> Result<*mut c_void, String> {
        let key = (w.as_ptr() as usize, w.len());
        let gen = PARAM_GEN.load(Ordering::Relaxed);
        if let Some(&(g, b)) = self.wcache.borrow().get(&key) {
            if g == gen {
                return Ok(b);
            }
        }
        let bytes = Self::bytes_f32(w.len());
        if self.wcache_bytes.get() + bytes > 512 * 1024 * 1024 {
            let mut m = self.wcache.borrow_mut();
            for (k, (_, ob)) in m.drain() {
                let _ = (self.ffi.release)(ob);
                let _ = k;
            }
            self.wcache_bytes.set(0);
        }
        let mut err: ClInt = 0;
        let b = (self.ffi.create_buffer)(
            self.ctx,
            CL_MEM_READ_WRITE,
            bytes.max(4),
            std::ptr::null_mut(),
            &mut err,
        );
        if b.is_null() || err != CL_SUCCESS {
            return Err(format!("OpenCL 权重缓冲分配失败 {err}"));
        }
        let e = (self.ffi.enqueue_write)(
            self.queue,
            b,
            CL_TRUE,
            0,
            bytes,
            w.as_ptr() as *const c_void,
            0,
            std::ptr::null(),
            std::ptr::null_mut(),
        );
        if e != CL_SUCCESS {
            let _ = (self.ffi.release)(b);
            return Err(format!("OpenCL 权重上传失败 {e}"));
        }
        if let Some((_, old)) = self.wcache.borrow_mut().insert(key, (gen, b)) {
            let _ = (self.ffi.release)(old);
        } else {
            self.wcache_bytes.set(self.wcache_bytes.get() + bytes);
        }
        Ok(b)
    }

    unsafe fn buffer(&self, bytes: usize) -> Result<*mut c_void, String> {
        let bytes = bytes.max(4);
        let reuse = {
            let free = self.free.borrow();
            free.iter().position(|(_, sz)| *sz == bytes)
        };
        if let Some(pos) = reuse {
            let (b, _) = self.free.borrow_mut().swap_remove(pos);
            return Ok(b);
        }
        let mut err: ClInt = 0;
        let b = (self.ffi.create_buffer)(
            self.ctx,
            CL_MEM_READ_WRITE,
            bytes.max(4),
            std::ptr::null_mut(),
            &mut err,
        );
        if b.is_null() || err != CL_SUCCESS {
            return Err(format!("OpenCL 分配缓冲失败 {err}"));
        }
        Ok(b)
    }

    unsafe fn write(&self, b: *mut c_void, data: &[u8]) -> Result<(), String> {
        let e = (self.ffi.enqueue_write)(
            self.queue,
            b,
            CL_TRUE,
            0,
            data.len(),
            data.as_ptr() as *const c_void,
            0,
            std::ptr::null(),
            std::ptr::null_mut(),
        );
        if e != CL_SUCCESS {
            return Err(format!("OpenCL 写缓冲失败 {e}"));
        }
        Ok(())
    }

    unsafe fn read(&self, b: *mut c_void, out: &mut [u8]) -> Result<(), String> {
        let e = (self.ffi.enqueue_read)(
            self.queue,
            b,
            CL_TRUE,
            0,
            out.len(),
            out.as_mut_ptr() as *mut c_void,
            0,
            std::ptr::null(),
            std::ptr::null_mut(),
        );
        if e != CL_SUCCESS {
            return Err(format!("OpenCL 读缓冲失败 {e}"));
        }
        Ok(())
    }

    unsafe fn release(&self, b: *mut c_void, bytes: usize) {
        let bytes = bytes.max(4);
        let mut free = self.free.borrow_mut();
        if free.len() < 256 {
            free.push((b, bytes));
        } else {
            let _ = (self.ffi.release)(b);
        }
    }

    unsafe fn finish(&self) -> Result<(), String> {
        let e = (self.ffi.finish)(self.queue);
        if e != CL_SUCCESS {
            return Err(format!("OpenCL finish 失败 {e}"));
        }
        Ok(())
    }

    /// Queue several `gemm_nt` kernels (same `x`, different weights/outputs)
    /// with a single finish+readback: `y_i = W_i · x`.
    unsafe fn multi_gemm_nt(
        &self,
        ws: &[&[f32]],
        x: &[f32],
        ys: &mut [&mut [f32]],
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<(), String> {
        let kk = self.kernel("gemm_nt")?;
        let xb = self.buffer(Self::bytes_f32(x.len()))?;
        self.write(xb, as_bytes_f32(x))?;
        let mut outs: Vec<(*mut c_void, usize)> = Vec::new();
        for (w, y) in ws.iter().zip(ys.iter_mut()) {
            let wb = self.cached_weight(w)?;
            let yb = self.buffer(Self::bytes_f32(y.len()))?;
            let mut idx: ClUint = 0;
            set_i32(&self.ffi, kk, &mut idx, m as i32)?;
            set_i32(&self.ffi, kk, &mut idx, n as i32)?;
            set_i32(&self.ffi, kk, &mut idx, k as i32)?;
            ka_buf(&self.ffi, kk, &mut idx, xb).map_err(|e| e.to_string())?;
            ka_buf(&self.ffi, kk, &mut idx, wb).map_err(|e| e.to_string())?;
            ka_buf(&self.ffi, kk, &mut idx, yb).map_err(|e| e.to_string())?;
            set_i32(&self.ffi, kk, &mut idx, 0)?;
            let g = [n.div_ceil(64) * 16, m.div_ceil(64) * 16, 1];
            let l = [16, 16, 1];
            if let Err(e) = self.launch(kk, &g, &l) {
                self.release(yb, Self::bytes_f32(y.len()));
                self.release(xb, Self::bytes_f32(x.len()));
                return Err(e);
            }
            outs.push((yb, Self::bytes_f32(y.len())));
        }
        let r = self.finish();
        if let Err(e) = r {
            for (yb, b) in outs {
                self.release(yb, b);
            }
            self.release(xb, Self::bytes_f32(x.len()));
            return Err(e);
        }
        for ((yb, _), y) in outs.iter().zip(ys.iter_mut()) {
            self.read(*yb, as_bytes_f32_mut(*y))?;
        }
        for (yb, b) in outs {
            self.release(yb, b);
        }
        self.release(xb, Self::bytes_f32(x.len()));
        Ok(())
    }

    /// Queue several `gemm_tn` weight-gradient kernels (same `x`, different
    /// `dy`/`gw`) with one finish+readback.
    #[allow(clippy::too_many_arguments)]
    unsafe fn multi_gemm_tn(
        &self,
        dys: &[&[f32]],
        gws: &mut [&mut [f32]],
        x: &[f32],
        m: usize,
        n: usize,
        k: usize,
        add: bool,
    ) -> Result<(), String> {
        let kk = self.kernel("gemm_tn")?;
        let xb = self.buffer(Self::bytes_f32(x.len()))?;
        self.write(xb, as_bytes_f32(x))?;
        let mut outs: Vec<(*mut c_void, usize, *mut c_void, usize)> = Vec::new();
        for (dy, gw) in dys.iter().zip(gws.iter_mut()) {
            let db = self.buffer(Self::bytes_f32(dy.len()))?;
            let cb = self.buffer(Self::bytes_f32(gw.len()))?;
            self.write(db, as_bytes_f32(dy))?;
            if add {
                self.write(cb, as_bytes_f32(gw))?;
            }
            let mut idx: ClUint = 0;
            set_i32(&self.ffi, kk, &mut idx, m as i32)?;
            set_i32(&self.ffi, kk, &mut idx, n as i32)?;
            set_i32(&self.ffi, kk, &mut idx, k as i32)?;
            ka_buf(&self.ffi, kk, &mut idx, db).map_err(|e| e.to_string())?;
            ka_buf(&self.ffi, kk, &mut idx, xb).map_err(|e| e.to_string())?;
            ka_buf(&self.ffi, kk, &mut idx, cb).map_err(|e| e.to_string())?;
            set_i32(&self.ffi, kk, &mut idx, i32::from(add))?;
            let g = [n.div_ceil(64) * 16, m.div_ceil(64) * 16, 1];
            let l = [16, 16, 1];
            if let Err(e) = self.launch(kk, &g, &l) {
                self.release(db, Self::bytes_f32(dy.len()));
                self.release(cb, Self::bytes_f32(gw.len()));
                self.release(xb, Self::bytes_f32(x.len()));
                return Err(e);
            }
            outs.push((db, Self::bytes_f32(dy.len()), cb, Self::bytes_f32(gw.len())));
        }
        let r = self.finish();
        if let Err(e) = r {
            for (db, db_b, cb, cb_b) in outs {
                self.release(db, db_b);
                self.release(cb, cb_b);
            }
            self.release(xb, Self::bytes_f32(x.len()));
            return Err(e);
        }
        for ((_, _, cb, _), gw) in outs.iter().zip(gws.iter_mut()) {
            self.read(*cb, as_bytes_f32_mut(*gw))?;
        }
        for (db, db_b, cb, cb_b) in outs {
            self.release(db, db_b);
            self.release(cb, cb_b);
        }
        self.release(xb, Self::bytes_f32(x.len()));
        Ok(())
    }

    unsafe fn launch(&self, k: *mut c_void, global: &[usize], local: &[usize]) -> Result<(), String> {
        let dims = global.len();
        let e = (self.ffi.enqueue_range)(
            self.queue,
            k,
            dims as ClUint,
            std::ptr::null(),
            global.as_ptr(),
            if local.is_empty() {
                std::ptr::null()
            } else {
                local.as_ptr()
            },
            0,
            std::ptr::null(),
            std::ptr::null_mut(),
        );
        if e != CL_SUCCESS {
            return Err(format!("OpenCL 启动 kernel 失败 {e}"));
        }
        let e = (self.ffi.finish)(self.queue);
        if e != CL_SUCCESS {
            return Err(format!("OpenCL finish 失败 {e}"));
        }
        Ok(())
    }

    fn bytes_f32(n: usize) -> usize {
        n * std::mem::size_of::<f32>()
    }

    unsafe fn gemm_nt(
        &self,
        m: usize,
        n: usize,
        k: usize,
        a: &[f32],
        b: &[f32],
        c: &mut [f32],
        add: bool,
    ) -> Result<(), String> {
        let kk = self.kernel("gemm_nt")?;
        let ab = self.buffer(Self::bytes_f32(a.len()))?;
        let bb = self.cached_weight(b)?;
        let cb = self.buffer(Self::bytes_f32(c.len()))?;
        let r = self.run_gemm_f32(kk, m, n, k, a, b, c, add, ab, bb, cb);
        self.release(ab, Self::bytes_f32(a.len()));
        self.release(cb, Self::bytes_f32(c.len()));
        r
    }

    unsafe fn gemm_nn(
        &self,
        m: usize,
        n: usize,
        k: usize,
        a: &[f32],
        b: &[f32],
        c: &mut [f32],
        add: bool,
    ) -> Result<(), String> {
        let kk = self.kernel("gemm_nn")?;
        let ab = self.buffer(Self::bytes_f32(a.len()))?;
        let bb = self.cached_weight(b)?;
        let cb = self.buffer(Self::bytes_f32(c.len()))?;
        let r = self.run_gemm_f32(kk, m, n, k, a, b, c, add, ab, bb, cb);
        self.release(ab, Self::bytes_f32(a.len()));
        self.release(cb, Self::bytes_f32(c.len()));
        r
    }

    unsafe fn gemm_tn(
        &self,
        m: usize,
        n: usize,
        k: usize,
        a: &[f32],
        b: &[f32],
        c: &mut [f32],
        add: bool,
    ) -> Result<(), String> {
        let kk = self.kernel("gemm_tn")?;
        let ab = self.buffer(Self::bytes_f32(a.len()))?;
        let bb = self.buffer(Self::bytes_f32(b.len()))?;
        let cb = self.buffer(Self::bytes_f32(c.len()))?;
        let r = self.run_gemm_f32(kk, m, n, k, a, b, c, add, ab, bb, cb);
        self.release(ab, Self::bytes_f32(a.len()));
        self.release(bb, Self::bytes_f32(b.len()));
        self.release(cb, Self::bytes_f32(c.len()));
        r
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn run_gemm_f32(
        &self,
        kernel: *mut c_void,
        m: usize,
        n: usize,
        k: usize,
        a: &[f32],
        b: &[f32],
        c: &mut [f32],
        add: bool,
        ab: *mut c_void,
        bb: *mut c_void,
        cb: *mut c_void,
    ) -> Result<(), String> {
        self.write(ab, as_bytes_f32(a))?;
        self.write(bb, as_bytes_f32(b))?;
        if add {
            self.write(cb, as_bytes_f32(c))?;
        }
        let mut idx: ClUint = 0;
        set_i32(&self.ffi, kernel, &mut idx, m as i32)?;
        set_i32(&self.ffi, kernel, &mut idx, n as i32)?;
        set_i32(&self.ffi, kernel, &mut idx, k as i32)?;
        ka_buf(&self.ffi, kernel, &mut idx, ab).map_err(|e| e.to_string())?;
        ka_buf(&self.ffi, kernel, &mut idx, bb).map_err(|e| e.to_string())?;
        ka_buf(&self.ffi, kernel, &mut idx, cb).map_err(|e| e.to_string())?;
        set_i32(&self.ffi, kernel, &mut idx, i32::from(add))?;
        let g = [n.div_ceil(64) * 16, m.div_ceil(64) * 16, 1];
        let l = [16, 16, 1];
        self.launch(kernel, &g, &l)?;
        let mut tmp = vec![0.0f32; c.len()];
        self.read(cb, as_bytes_f32_mut(&mut tmp))?;
        if !all_finite(&tmp) {
            return Err("gemm_tn 输出非有限".to_string());
        }
        c.copy_from_slice(&tmp);
        Ok(())
    }

    unsafe fn gemm_nt_f16(
        &self,
        m: usize,
        n: usize,
        k: usize,
        a: &[f32],
        b: &[f32],
        c: &mut [f32],
    ) -> Result<(), String> {
        let ah = to_half(a);
        let bh = to_half(b);
        let kk = self.kernel("gemm_nt_f16")?;
        let ab = self.buffer(ah.len() * 2)?;
        let bb = self.buffer(bh.len() * 2)?;
        let cb = self.buffer(Self::bytes_f32(c.len()))?;
        self.write(ab, as_bytes_u16(&ah))?;
        self.write(bb, as_bytes_u16(&bh))?;
        let mut idx: ClUint = 0;
        set_i32(&self.ffi, kk, &mut idx, m as i32)?;
        set_i32(&self.ffi, kk, &mut idx, n as i32)?;
        set_i32(&self.ffi, kk, &mut idx, k as i32)?;
        ka_buf(&self.ffi, kk, &mut idx, ab).map_err(|e| e.to_string())?;
        ka_buf(&self.ffi, kk, &mut idx, bb).map_err(|e| e.to_string())?;
        ka_buf(&self.ffi, kk, &mut idx, cb).map_err(|e| e.to_string())?;
        let g = [n.div_ceil(16) * 16, m.div_ceil(16) * 16, 1];
        let l = [16, 16, 1];
        self.launch(kk, &g, &l)?;
        self.read(cb, as_bytes_f32_mut(c))?;
        self.release(ab, ah.len() * 2);
        self.release(bb, bh.len() * 2);
        self.release(cb, Self::bytes_f32(c.len()));
        Ok(())
    }


    #[allow(clippy::too_many_arguments)]
    unsafe fn attention_fwd_impl(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        out: &mut [f32],
        b: usize,
        t: usize,
        cap: usize,
        d: usize,
        nh: usize,
        hd: usize,
        scale: f32,
    ) -> Result<(), String> {
        let kk = self.kernel("attention_fwd")?;
        let qb = self.buffer(Self::bytes_f32(q.len()))?;
        let kb = self.buffer(Self::bytes_f32(k.len()))?;
        let vb = self.buffer(Self::bytes_f32(v.len()))?;
        let ob = self.buffer(Self::bytes_f32(out.len()))?;
        self.write(qb, as_bytes_f32(q))?;
        self.write(kb, as_bytes_f32(k))?;
        self.write(vb, as_bytes_f32(v))?;
        let mut idx: ClUint = 0;
        set_i32(&self.ffi, kk, &mut idx, t as i32)?;
        set_i32(&self.ffi, kk, &mut idx, cap as i32)?;
        set_i32(&self.ffi, kk, &mut idx, d as i32)?;
        set_i32(&self.ffi, kk, &mut idx, nh as i32)?;
        set_i32(&self.ffi, kk, &mut idx, hd as i32)?;
        set_f32(&self.ffi, kk, &mut idx, scale)?;
        ka_buf(&self.ffi, kk, &mut idx, qb).map_err(|e| e.to_string())?;
        ka_buf(&self.ffi, kk, &mut idx, kb).map_err(|e| e.to_string())?;
        ka_buf(&self.ffi, kk, &mut idx, vb).map_err(|e| e.to_string())?;
        ka_buf(&self.ffi, kk, &mut idx, ob).map_err(|e| e.to_string())?;
        self.launch(kk, &[b * t * nh], &[1])?;
        self.read(ob, as_bytes_f32_mut(out))?;
        self.release(qb, Self::bytes_f32(q.len()));
        self.release(kb, Self::bytes_f32(k.len()));
        self.release(vb, Self::bytes_f32(v.len()));
        self.release(ob, Self::bytes_f32(out.len()));
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn attention_bwd_impl(
        &self,
        q: &[f32],
        dctx: &[f32],
        k: &[f32],
        v: &[f32],
        dq: &mut [f32],
        dk: &mut [f32],
        dv: &mut [f32],
        b: usize,
        t: usize,
        cap: usize,
        d: usize,
        nh: usize,
        hd: usize,
        scale: f32,
    ) -> Result<(), String> {
        let kk = self.kernel("attention_bwd")?;
        let qb = self.buffer(Self::bytes_f32(q.len()))?;
        let dc = self.buffer(Self::bytes_f32(dctx.len()))?;
        let kb = self.buffer(Self::bytes_f32(k.len()))?;
        let vb = self.buffer(Self::bytes_f32(v.len()))?;
        let dqb = self.buffer(Self::bytes_f32(dq.len()))?;
        let dkb = self.buffer(Self::bytes_f32(dk.len()))?;
        let dvb = self.buffer(Self::bytes_f32(dv.len()))?;
        self.write(qb, as_bytes_f32(q))?;
        self.write(dc, as_bytes_f32(dctx))?;
        self.write(kb, as_bytes_f32(k))?;
        self.write(vb, as_bytes_f32(v))?;
        self.write(dkb, as_bytes_f32(&vec![0.0f32; dk.len()]))?;
        self.write(dvb, as_bytes_f32(&vec![0.0f32; dv.len()]))?;
        let mut idx: ClUint = 0;
        set_i32(&self.ffi, kk, &mut idx, t as i32)?;
        set_i32(&self.ffi, kk, &mut idx, cap as i32)?;
        set_i32(&self.ffi, kk, &mut idx, d as i32)?;
        set_i32(&self.ffi, kk, &mut idx, nh as i32)?;
        set_i32(&self.ffi, kk, &mut idx, hd as i32)?;
        set_f32(&self.ffi, kk, &mut idx, scale)?;
        for b in [qb, dc, kb, vb, dqb, dkb, dvb] {
            ka_buf(&self.ffi, kk, &mut idx, b).map_err(|e| e.to_string())?;
        }
        self.launch(kk, &[b * t * nh], &[1])?;
        let mut tdq = vec![0.0f32; dq.len()];
        let mut tdk = vec![0.0f32; dk.len()];
        let mut tdv = vec![0.0f32; dv.len()];
        self.read(dqb, as_bytes_f32_mut(&mut tdq))?;
        self.read(dkb, as_bytes_f32_mut(&mut tdk))?;
        self.read(dvb, as_bytes_f32_mut(&mut tdv))?;
        if !all_finite(&tdq) || !sampled_finite(&tdk) || !sampled_finite(&tdv) {
            return Err("attention_bwd 梯度非有限".to_string());
        }
        dq.copy_from_slice(&tdq);
        dk.copy_from_slice(&tdk);
        dv.copy_from_slice(&tdv);
        self.release(qb, Self::bytes_f32(q.len()));
        self.release(dc, Self::bytes_f32(dctx.len()));
        self.release(kb, Self::bytes_f32(k.len()));
        self.release(vb, Self::bytes_f32(v.len()));
        self.release(dqb, Self::bytes_f32(dq.len()));
        self.release(dkb, Self::bytes_f32(dk.len()));
        self.release(dvb, Self::bytes_f32(dv.len()));
        Ok(())
    }

    unsafe fn silu_mul(&self, gate: &[f32], up: &[f32], out: &mut [f32]) -> Result<(), String> {
        let n = gate.len();
        let gb = self.buffer(Self::bytes_f32(n))?;
        let ub = self.buffer(Self::bytes_f32(n))?;
        let ob = self.buffer(Self::bytes_f32(n))?;
        self.write(gb, as_bytes_f32(gate))?;
        self.write(ub, as_bytes_f32(up))?;
        let kk = self.kernel("silu_mul_f32")?;
        let mut idx: ClUint = 0;
        set_i32(&self.ffi, kk, &mut idx, n as i32)?;
        ka_buf(&self.ffi, kk, &mut idx, gb).map_err(|e| e.to_string())?;
        ka_buf(&self.ffi, kk, &mut idx, ub).map_err(|e| e.to_string())?;
        ka_buf(&self.ffi, kk, &mut idx, ob).map_err(|e| e.to_string())?;
        self.launch(kk, &[n], &[])?;
        self.read(ob, as_bytes_f32_mut(out))?;
        self.release(gb, Self::bytes_f32(n));
        self.release(ub, Self::bytes_f32(n));
        self.release(ob, Self::bytes_f32(n));
        Ok(())
    }

    unsafe fn softmax_rows(&self, rows: usize, cols: usize, x: &mut [f32]) -> Result<(), String> {
        let xb = self.buffer(Self::bytes_f32(x.len()))?;
        self.write(xb, as_bytes_f32(x))?;
        let kk = self.kernel("softmax_row_f32")?;
        let mut idx: ClUint = 0;
        set_i32(&self.ffi, kk, &mut idx, cols as i32)?;
        ka_buf(&self.ffi, kk, &mut idx, xb).map_err(|e| e.to_string())?;
        self.launch(kk, &[rows], &[])?;
        self.read(xb, as_bytes_f32_mut(x))?;
        self.release(xb, Self::bytes_f32(rows * cols));
        Ok(())
    }
}

fn set_i32(ffi: &Ffi, k: *mut c_void, idx: &mut ClUint, v: i32) -> Result<(), String> {
    let e = unsafe {
        (ffi.set_arg)(
            k,
            *idx,
            std::mem::size_of::<i32>(),
            &v as *const i32 as *const c_void,
        )
    };
    *idx += 1;
    if e != CL_SUCCESS {
        return Err(format!("OpenCL set_arg 失败 {e}"));
    }
    Ok(())
}

fn set_f32(ffi: &Ffi, k: *mut c_void, idx: &mut ClUint, v: f32) -> Result<(), String> {
    let e = unsafe {
        (ffi.set_arg)(
            k,
            *idx,
            std::mem::size_of::<f32>(),
            &v as *const f32 as *const c_void,
        )
    };
    *idx += 1;
    if e != CL_SUCCESS {
        return Err(format!("OpenCL set_arg 失败 {e}"));
    }
    Ok(())
}

fn as_bytes_f32(v: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }
}

fn as_bytes_f32_mut(v: &mut [f32]) -> &mut [u8] {
    unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, v.len() * 4) }
}

fn as_bytes_u16(v: &[u16]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 2) }
}

fn build_program(
    ffi: &Ffi,
    ctx: *mut c_void,
    device: *mut c_void,
    src: &str,
) -> Result<*mut c_void, String> {
    let c = std::ffi::CString::new(src).map_err(|e| e.to_string())?;
    let strings = [c.as_ptr() as *const c_char];
    let mut err: ClInt = 0;
    let prog = unsafe {
        (ffi.create_program)(
            ctx,
            1,
            strings.as_ptr(),
            std::ptr::null(),
            &mut err,
        )
    };
    if prog.is_null() || err != CL_SUCCESS {
        return Err(format!("OpenCL 创建程序失败 {err}"));
    }
    let devs = [device];
    let e = unsafe {
        (ffi.build_program)(
            prog,
            1,
            devs.as_ptr(),
            std::ptr::null(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )
    };
    if e != CL_SUCCESS {
        let mut len = 0usize;
        unsafe {
            (ffi.build_info)(
                prog,
                device,
                CL_PROGRAM_BUILD_LOG,
                0,
                std::ptr::null_mut(),
                &mut len,
            );
        }
        let mut log = vec![0u8; len.max(2)];
        unsafe {
            (ffi.build_info)(
                prog,
                device,
                CL_PROGRAM_BUILD_LOG,
                log.len(),
                log.as_mut_ptr() as *mut c_void,
                &mut len,
            );
        }
        let text = String::from_utf8_lossy(&log[..len.min(log.len())]).to_string();
        return Err(format!("OpenCL 编译失败 {e}: {text}"));
    }
    Ok(prog)
}

fn to_half(v: &[f32]) -> Vec<u16> {
    v.iter().map(|&f| f32_to_half(f)).collect()
}

fn f32_to_half(f: f32) -> u16 {
    let bits = f.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let mut exp = ((bits >> 23) & 0xFF) as i32;
    let mut mant = bits & 0x7F_FFFF;
    if exp == 0xFF {
        return sign | 0x7C00 | if mant != 0 { 0x200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 0x1F {
        return sign | 0x7C00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        mant |= 0x80_0000;
        let shift = 14 - e;
        let mut m = mant >> shift;
        let rem = mant & ((1 << shift) - 1);
        if rem > (1 << (shift - 1)) {
            m += 1;
        }
        return sign | m as u16;
    }
    exp = e;
    let mut m = mant >> 13;
    let rem = mant & 0x1FFF;
    if rem > 0x1000 || (rem == 0x1000 && (m & 1) == 1) {
        m += 1;
        if m == 0x400 {
            m = 0;
            exp += 1;
            if exp >= 0x1F {
                return sign | 0x7C00;
            }
        }
    }
    sign | ((exp as u16) << 10) | m as u16
}

fn f16_available(ctx: &ClCtx) -> bool {
    ctx.f16
}

static GLOBAL: OnceLock<Mutex<Option<ClCtx>>> = OnceLock::new();
static ENABLED: OnceLock<bool> = OnceLock::new();

fn global() -> &'static Mutex<Option<ClCtx>> {
    GLOBAL.get_or_init(|| Mutex::new(None))
}

fn env_on() -> bool {
    std::env::var("MFO_GPU_TRANSFORMER")
        .map(|v| v != "0")
        .unwrap_or(false)
}

fn with_ctx<R>(f: impl FnOnce(&ClCtx) -> R) -> Option<R> {
    let mut guard = global().lock().ok()?;
    if guard.is_none() {
        match ClCtx::open(gpu_ordinal()) {
            Ok(c) => *guard = Some(c),
            Err(e) => {
                eprintln!("GPU Transformer 初始化失败，回退 CPU: {e}");
                return None;
            }
        }
    }
    guard.as_ref().map(f)
}

/// Whether the GPU Transformer path is enabled and passed its startup check.
/// Selected OpenCL device ordinal (`MFO_GPU_DEVICE`, default 0).
pub(crate) fn gpu_ordinal() -> usize {
    std::env::var("MFO_GPU_DEVICE")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0)
}

pub(crate) fn enabled() -> bool {
    if crate::gpu::backend::enabled() {
        return true;
    }
    if !crate::gpu::backend::opencl_active() {
        return false;
    }
    *ENABLED.get_or_init(|| {
        if !env_on() {
            return false;
        }
        match with_ctx(|ctx| run_checks(ctx)) {
            Some(Ok(_)) => {
                let legacy_info =
                    with_ctx(|ctx| Some((ctx.legacy_amd, ctx.name.clone()))).flatten();
                if let Some((legacy, name)) = legacy_info {
                    if legacy
                        && std::env::var("MFO_GPU_FORCE").map(|v| v == "0").unwrap_or(true)
                    {
                        eprintln!(
                            "检测到老 GCN 显卡（{name}）：驱动长跑易崩，自动使用 CPU；\
                             需强制 GPU 请设置 MFO_GPU_FORCE=1"
                        );
                        return false;
                    }
                }
                true
            }
            Some(Err(e)) => {
                eprintln!("GPU Transformer 自检失败，回退 CPU: {e}");
                false
            }
            None => false,
        }
    })
}

fn min_work(n: usize, o: usize, i: usize) -> bool {
    n.saturating_mul(o).saturating_mul(i) >= (1 << 20)
}

/// Batched forward projections sharing the same `x` (QKV / W1+W3): one
/// upload+finish+readback for all matrices instead of one per matrix.
pub(crate) fn linear_fwd_multi(
    ws: &[&[f32]],
    x: &[f32],
    ys: &mut [&mut [f32]],
    n: usize,
    o: usize,
    i: usize,
) -> bool {
    if std::env::var_os("MFO_GPU_TRACE").is_some() { eprintln!("[gpu] linear_fwd_multi start"); }
    if crate::gpu::backend::linear_fwd_multi(ws, x, ys, n, o, i) {
        return true;
    }
    // OpenCL 后端默认停用；仅 MFO_GPU_BACKEND=opencl 时保留调试路径。
    if !crate::gpu::backend::opencl_active() {
        return false;
    }
    if !enabled() || broken() || ws.is_empty() || ws.len() != ys.len() || !min_work(n, o, i) {
        return false;
    }
    gpu_op_begin("linear_fwd_multi");
    let ok = with_ctx(|ctx| unsafe { ctx.multi_gemm_nt(ws, x, ys, n, o, i) })
        .is_some_and(|r| r.is_ok());
    gpu_op_end();
    if !ok {
        mark_broken("linear_fwd_multi");
        return false;
    }
    if !ys.iter().all(|y| all_finite(y)) {
        mark_broken("linear_fwd_multi 输出非有限");
        return false;
    }
    true
}

/// Batched weight gradients sharing the same `x` (dWq/dWk/dWv, dW1/dW3).
pub(crate) fn linear_bwd_w_multi(
    gws: &mut [&mut [f32]],
    dys: &[&[f32]],
    x: &[f32],
    n: usize,
    o: usize,
    i: usize,
) -> bool {
    if std::env::var_os("MFO_GPU_TRACE").is_some() { eprintln!("[gpu] linear_bwd_w_multi start"); }
    if crate::gpu::backend::linear_bwd_w_multi(gws, dys, x, n, o, i) {
        return true;
    }
    // OpenCL 后端默认停用；仅 MFO_GPU_BACKEND=opencl 时保留调试路径。
    if !crate::gpu::backend::opencl_active() {
        return false;
    }
    if !bwd_gpu_enabled() || !enabled() || broken() || gws.is_empty() || gws.len() != dys.len() || !min_work(n, o, i) {
        return false;
    }
    let add = !crate::transformer::fresh_grads();
    gpu_op_begin("linear_bwd_w_multi");
    let ok = with_ctx(|ctx| unsafe { ctx.multi_gemm_tn(dys, gws, x, o, i, n, add) })
        .is_some_and(|r| r.is_ok());
    gpu_op_end();
    if !ok {
        mark_broken("linear_bwd_w_multi");
        return false;
    }
    true
}

pub(crate) fn linear_fwd(
    w: &[f32],
    x: &[f32],
    y: &mut [f32],
    n: usize,
    o: usize,
    i: usize,
) -> bool {
    if std::env::var_os("MFO_GPU_TRACE").is_some() { eprintln!("[gpu] linear_fwd start"); }
    if crate::gpu::backend::linear_fwd(w, x, y, n, o, i) {
        return true;
    }
    // OpenCL 后端默认停用；仅 MFO_GPU_BACKEND=opencl 时保留调试路径。
    if !crate::gpu::backend::opencl_active() {
        return false;
    }
    if !enabled() || broken() || !min_work(n, o, i) {
        return false;
    }
    gpu_op_begin("linear_fwd");
    let ok = with_ctx(|ctx| unsafe { ctx.gemm_nt(n, o, i, x, w, y, false) })
        .is_some_and(|r| r.is_ok());
    gpu_op_end();
    if !ok {
        mark_broken("linear_fwd");
        return false;
    }
    if !all_finite(y) {
        mark_broken("linear_fwd 输出非有限");
        return false;
    }
    true
}

pub(crate) fn linear_bwd_x(
    w: &[f32],
    dy: &[f32],
    dx: &mut [f32],
    n: usize,
    o: usize,
    i: usize,
) -> bool {
    if std::env::var_os("MFO_GPU_TRACE").is_some() { eprintln!("[gpu] linear_bwd_x start"); }
    if crate::gpu::backend::linear_bwd_x(w, dy, dx, n, o, i) {
        return true;
    }
    // OpenCL 后端默认停用；仅 MFO_GPU_BACKEND=opencl 时保留调试路径。
    if !crate::gpu::backend::opencl_active() {
        return false;
    }
    if !bwd_gpu_enabled() || !enabled() || broken() || !min_work(n, o, i) {
        return false;
    }
    gpu_op_begin("linear_bwd_x");
    let ok = with_ctx(|ctx| unsafe { ctx.gemm_nn(n, i, o, dy, w, dx, false) })
        .is_some_and(|r| r.is_ok());
    gpu_op_end();
    if !ok {
        mark_broken("linear_bwd_x");
        return false;
    }
    if !all_finite(dx) {
        mark_broken("linear_bwd_x 输出非有限");
        return false;
    }
    true
}

pub(crate) fn linear_bwd_w(
    gw: &mut [f32],
    dy: &[f32],
    x: &[f32],
    n: usize,
    o: usize,
    i: usize,
) -> bool {
    if std::env::var_os("MFO_GPU_TRACE").is_some() { eprintln!("[gpu] linear_bwd_w start"); }
    if crate::gpu::backend::linear_bwd_w(gw, dy, x, n, o, i) {
        return true;
    }
    // OpenCL 后端默认停用；仅 MFO_GPU_BACKEND=opencl 时保留调试路径。
    if !crate::gpu::backend::opencl_active() {
        return false;
    }
    if !bwd_gpu_enabled() || !enabled() || broken() || !min_work(n, o, i) {
        return false;
    }
    gpu_op_begin("linear_bwd_w");
    let ok = with_ctx(|ctx| unsafe { ctx.gemm_tn(o, i, n, dy, x, gw, !crate::transformer::fresh_grads()) })
        .is_some_and(|r| r.is_ok());
    gpu_op_end();
    if !ok {
        mark_broken("linear_bwd_w");
        return false;
    }
    true
}


const MAXCAP: usize = 2048;

static GPU_BROKEN: AtomicBool = AtomicBool::new(false);
static PARAM_GEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Set when the measured GPU is slower than the CPU for this machine: backward
/// GEMMs stay on the CPU (forward hybrid still lets the GPU contribute).
static AUTO_BWD_CPU: AtomicBool = AtomicBool::new(false);

pub(crate) fn set_auto_bwd_cpu(v: bool) {
    AUTO_BWD_CPU.store(v, Ordering::Relaxed);
}

static GPU_OP_ACTIVE: AtomicBool = AtomicBool::new(false);
static GPU_OP_START_MS: AtomicU64 = AtomicU64::new(0);
static GPU_OP_NAME: Mutex<String> = Mutex::new(String::new());

fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Mark the start of one GPU operation.  If it does not return within
/// `MFO_GPU_TIMEOUT` seconds (default 60), the watchdog kills the process with
/// exit code 124 instead of hanging forever.
fn gpu_op_begin(name: &str) {
    if let Ok(mut g) = GPU_OP_NAME.lock() {
        g.clear();
        g.push_str(name);
    }
    GPU_OP_START_MS.store(now_ms(), Ordering::Relaxed);
    GPU_OP_ACTIVE.store(true, Ordering::Relaxed);
}

fn gpu_op_end() {
    GPU_OP_ACTIVE.store(false, Ordering::Relaxed);
}

fn start_gpu_watchdog() {
    static ONCE: OnceLock<()> = OnceLock::new();
    ONCE.get_or_init(|| {
        let _ = std::thread::Builder::new()
            .name("mf-gpu-watchdog".into())
            .spawn(|| loop {
                std::thread::sleep(std::time::Duration::from_secs(1));
                if !GPU_OP_ACTIVE.load(Ordering::Relaxed) {
                    continue;
                }
                let timeout = std::env::var("MFO_GPU_TIMEOUT")
                    .ok()
                    .and_then(|v| v.parse::<u64>().ok())
                    .unwrap_or(60);
                let start = GPU_OP_START_MS.load(Ordering::Relaxed);
                if start > 0 && now_ms().saturating_sub(start) > timeout * 1000 {
                    let name = GPU_OP_NAME
                        .lock()
                        .map(|g| g.clone())
                        .unwrap_or_default();
                    eprintln!(
                        "\n[GPU 卡死] 算子 `{name}` 超过 {timeout}s 未返回，已强制退出。\n                         建议：MFO_GPU_MULTI=0 / MFO_GPU_ATTN=0 / 减小 batch 或 seq；\n                         已保存的 checkpoint 可 --resume 续训。"
                    );
                    std::process::exit(124);
                }
            });
    });
}

/// Shared watchdog hooks for the HIP backend.
pub(crate) fn watchdog_start() {
    start_gpu_watchdog();
}
pub(crate) fn watchdog_begin(name: &str) {
    gpu_op_begin(name);
}
pub(crate) fn watchdog_end() {
    gpu_op_end();
}

fn bwd_gpu_enabled() -> bool {
    if std::env::var("MFO_GPU_BWD").map(|v| v == "0").unwrap_or(false) {
        return false;
    }
    let strict = std::env::var_os("MFO_GPU_ONLY").is_some()
        || std::env::var("MFO_GPU_FORCE").map(|v| v != "0").unwrap_or(false);
    !(AUTO_BWD_CPU.load(Ordering::Relaxed) && !strict)
}

/// Called after every optimizer step: invalidates cached device weights.
pub(crate) fn bump_param_generation() {
    PARAM_GEN.fetch_add(1, Ordering::Relaxed);
}

pub(crate) fn param_generation() -> u64 {
    PARAM_GEN.load(Ordering::Relaxed)
}

fn broken() -> bool {
    GPU_BROKEN.load(Ordering::Relaxed)
}

fn mark_broken(what: &str) {
    if !GPU_BROKEN.swap(true, Ordering::Relaxed) {
        eprintln!("GPU 加速因错误停用，后续全部回退 CPU: {what}");
    }
}

fn all_finite(v: &[f32]) -> bool {
    v.iter().all(|x| x.is_finite())
}

fn sampled_finite(v: &[f32]) -> bool {
    v.iter().step_by(37).all(|x| x.is_finite()) && v.iter().take(64).all(|x| x.is_finite())
}

/// Fused causal attention forward (`pos_start == 0` training layout).
#[allow(clippy::too_many_arguments)]
pub(crate) fn attention_fwd(
    q: &[f32],
    out: &mut [f32],
    k: &[f32],
    v: &[f32],
    b: usize,
    t: usize,
    cap: usize,
    d: usize,
    nh: usize,
    hd: usize,
    scale: f32,
) -> bool {
    if !crate::gpu::backend::opencl_active() { return false; }
    if std::env::var_os("MFO_GPU_TRACE").is_some() { eprintln!("[gpu] attention_fwd start"); }
    if std::env::var("MFO_GPU_ATTN").map(|v| v != "0").unwrap_or(true)
        && crate::gpu::hip::attention_fwd(q, out, k, v, b, t, cap, d, nh, hd, scale)
    {
        return true;
    }
    // Fused attention kernels are opt-in: the atomics-based backward hangs
    // some older AMD drivers (GPU reset), so GEMM-only offload is the default.
    if std::env::var_os("MFO_GPU_ATTN").is_none() {
        return false;
    }
    if !enabled() || broken() || cap > MAXCAP || b == 0 || t == 0 {
        return false;
    }
    gpu_op_begin("attention_fwd");
    let ok = with_ctx(|ctx| unsafe {
        ctx.attention_fwd_impl(q, k, v, out, b, t, cap, d, nh, hd, scale)
    })
    .is_some_and(|r| r.is_ok());
    gpu_op_end();
    if !ok {
        mark_broken("attention_fwd");
        return false;
    }
    if !all_finite(out) {
        mark_broken("attention_fwd 输出非有限");
        return false;
    }
    true
}

/// Fused causal attention backward (recomputes softmax, atomic dK/dV).
#[allow(clippy::too_many_arguments)]
pub(crate) fn attention_bwd(
    q: &[f32],
    dctx: &[f32],
    k: &[f32],
    v: &[f32],
    dq: &mut [f32],
    dk: &mut [f32],
    dv: &mut [f32],
    b: usize,
    t: usize,
    cap: usize,
    d: usize,
    nh: usize,
    hd: usize,
    scale: f32,
) -> bool {
    if !crate::gpu::backend::opencl_active() { return false; }
    if std::env::var_os("MFO_GPU_TRACE").is_some() { eprintln!("[gpu] attention_bwd start"); }
    if std::env::var("MFO_GPU_ATTN").map(|v| v != "0").unwrap_or(true)
        && crate::gpu::hip::attention_bwd(
            q, dctx, k, v, dq, dk, dv, b, t, cap, d, nh, hd, scale,
        )
    {
        return true;
    }
    if std::env::var_os("MFO_GPU_ATTN").is_none() {
        return false;
    }
    if !enabled() || broken() || cap > MAXCAP || b == 0 || t == 0 {
        return false;
    }
    gpu_op_begin("attention_bwd");
    let ok = with_ctx(|ctx| unsafe {
        ctx.attention_bwd_impl(q, dctx, k, v, dq, dk, dv, b, t, cap, d, nh, hd, scale)
    })
    .is_some_and(|r| r.is_ok());
    gpu_op_end();
    if !ok {
        mark_broken("attention_bwd");
        return false;
    }
    true
}

#[allow(clippy::too_many_arguments)]
fn attn_ref_fwd(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    b: usize,
    t: usize,
    cap: usize,
    d: usize,
    nh: usize,
    hd: usize,
    scale: f32,
) -> Vec<f32> {
    let mut out = vec![0.0f32; b * t * d];
    for bi in 0..b {
        for row in 0..t {
            for h in 0..nh {
                let qo = bi * t * d + row * d + h * hd;
                let mut p = vec![0.0f32; row + 1];
                let mut m = f32::NEG_INFINITY;
                for (j, pj) in p.iter_mut().enumerate() {
                    let ko = (bi * cap + j) * d + h * hd;
                    let mut s = 0.0f32;
                    for i in 0..hd {
                        s += q[qo + i] * k[ko + i];
                    }
                    *pj = s * scale;
                    m = m.max(*pj);
                }
                let mut sum = 0.0f32;
                for pj in p.iter_mut() {
                    *pj = (*pj - m).exp();
                    sum += *pj;
                }
                let inv = 1.0 / sum;
                for i in 0..hd {
                    let mut acc = 0.0f32;
                    for (j, pj) in p.iter().enumerate() {
                        let vo = (bi * cap + j) * d + h * hd;
                        acc += *pj * v[vo + i];
                    }
                    out[qo + i] = acc * inv;
                }
            }
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn attn_ref_bwd(
    q: &[f32],
    dctx: &[f32],
    k: &[f32],
    v: &[f32],
    b: usize,
    t: usize,
    cap: usize,
    d: usize,
    nh: usize,
    hd: usize,
    scale: f32,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut dq = vec![0.0f32; b * t * d];
    let mut dk = vec![0.0f32; b * cap * d];
    let mut dv = vec![0.0f32; b * cap * d];
    for bi in 0..b {
        for row in 0..t {
            for h in 0..nh {
                let qo = bi * t * d + row * d + h * hd;
                let mut p = vec![0.0f32; row + 1];
                let mut m = f32::NEG_INFINITY;
                for (j, pj) in p.iter_mut().enumerate() {
                    let ko = (bi * cap + j) * d + h * hd;
                    let mut sc = 0.0f32;
                    for i in 0..hd {
                        sc += q[qo + i] * k[ko + i];
                    }
                    *pj = sc * scale;
                    m = m.max(*pj);
                }
                let mut sum = 0.0f32;
                for pj in p.iter_mut() {
                    *pj = (*pj - m).exp();
                    sum += *pj;
                }
                let inv = 1.0 / sum;
                for pj in p.iter_mut() {
                    *pj *= inv;
                }
                let mut dp = vec![0.0f32; row + 1];
                let mut mean = 0.0f32;
                for (j, dj) in dp.iter_mut().enumerate() {
                    let vo = (bi * cap + j) * d + h * hd;
                    let mut sc = 0.0f32;
                    for i in 0..hd {
                        sc += dctx[qo + i] * v[vo + i];
                    }
                    *dj = sc;
                    mean += p[j] * sc;
                }
                let p_orig = p.clone();
                for j in 0..=row {
                    p[j] = p[j] * (dp[j] - mean) * scale;
                }
                for i in 0..hd {
                    let mut acc = 0.0f32;
                    for (j, pj) in p.iter().enumerate() {
                        let ko = (bi * cap + j) * d + h * hd;
                        acc += *pj * k[ko + i];
                    }
                    dq[qo + i] = acc;
                }
                for j in 0..=row {
                    let ko = (bi * cap + j) * d + h * hd;
                    for i in 0..hd {
                        dk[ko + i] += p[j] * q[qo + i];
                        dv[ko + i] += p_orig[j] * dctx[qo + i];
                    }
                }
            }
        }
    }
    (dq, dk, dv)
}

fn run_checks(ctx: &ClCtx) -> Result<String, String> {
    start_gpu_watchdog();
    let mut out = String::new();
    out.push_str(&format!("设备: {} {}\n", ctx.vendor, ctx.name));
    eprintln!("[gpu-check] 设备: {} {}", ctx.vendor, ctx.name);

    let (m, n, k) = (37usize, 53usize, 29usize);
    let a: Vec<f32> = (0..m * k).map(|i| ((i * 7 + 3) % 17) as f32 * 0.1 - 0.8).collect();
    let b: Vec<f32> = (0..n * k).map(|i| ((i * 5 + 1) % 13) as f32 * 0.1 - 0.6).collect();
    let mut c = vec![0.0f32; m * n];
    unsafe { ctx.gemm_nt(m, n, k, &a, &b, &mut c, false)? };
    let mut refc = vec![0.0f32; m * n];
    for row in 0..m {
        for col in 0..n {
            let mut s = 0.0f32;
            for t in 0..k {
                s += a[row * k + t] * b[col * k + t];
            }
            refc[row * n + col] = s;
        }
    }
    let e_nt = max_diff(&c, &refc);
    eprintln!("[gpu-check] gemm_nt 完成");
    out.push_str(&format!("gemm_nt f32 最大误差 {:.3e}\n", e_nt));
    if e_nt > 3e-3 {
        return Err(format!("gemm_nt 自检失败，误差 {e_nt}"));
    }

    let mut c2 = vec![0.0f32; m * n];
    unsafe { ctx.gemm_nn(m, n, k, &a, &b, &mut c2, false)? };
    let mut ref2 = vec![0.0f32; m * n];
    for row in 0..m {
        for col in 0..n {
            let mut s = 0.0f32;
            for t in 0..k {
                s += a[row * k + t] * b[t * n + col];
            }
            ref2[row * n + col] = s;
        }
    }
    let e_nn = max_diff(&c2, &ref2);
    eprintln!("[gpu-check] gemm_nn 完成");
    out.push_str(&format!("gemm_nn f32 最大误差 {:.3e}\n", e_nn));
    if e_nn > 3e-3 {
        return Err(format!("gemm_nn 自检失败，误差 {e_nn}"));
    }

    let mut c3 = vec![0.0f32; m * n];
    unsafe { ctx.gemm_tn(m, n, k, &a, &b, &mut c3, false)? };
    let mut ref3 = vec![0.0f32; m * n];
    for row in 0..m {
        for col in 0..n {
            let mut s = 0.0f32;
            for t in 0..k {
                s += a[t * m + row] * b[t * n + col];
            }
            ref3[row * n + col] = s;
        }
    }
    let e_tn = max_diff(&c3, &ref3);
    eprintln!("[gpu-check] gemm_tn 完成");
    out.push_str(&format!("gemm_tn f32 最大误差 {:.3e}\n", e_tn));
    if e_tn > 3e-3 {
        return Err(format!("gemm_tn 自检失败，误差 {e_tn}"));
    }

    if f16_available(ctx) {
        let mut c4 = vec![0.0f32; m * n];
        unsafe { ctx.gemm_nt_f16(m, n, k, &a, &b, &mut c4)? };
        let e_f16 = max_diff(&c4, &refc);
        out.push_str(&format!("gemm_nt f16 最大误差 {:.3e}\n", e_f16));
        if e_f16 > 5e-2 {
            return Err(format!("gemm_nt f16 自检失败，误差 {e_f16}"));
        }
    } else {
        out.push_str("gemm_nt f16: 设备不支持 cl_khr_fp16（AMP 降级为 f32）\n");
    }

    let gate: Vec<f32> = (0..257).map(|i| (i as f32 * 0.03) - 3.0).collect();
    let up: Vec<f32> = (0..257).map(|i| ((i * 3) % 11) as f32 * 0.2 - 1.0).collect();
    let mut sm = vec![0.0f32; 257];
    unsafe { ctx.silu_mul(&gate, &up, &mut sm)? };
    let mut refsm = vec![0.0f32; 257];
    for i in 0..257 {
        let s = 1.0 / (1.0 + (-gate[i]).exp());
        refsm[i] = gate[i] * s * up[i];
    }
    let e_silu = max_diff(&sm, &refsm);
    out.push_str(&format!("silu_mul 最大误差 {:.3e}\n", e_silu));
    if e_silu > 3e-3 {
        return Err(format!("silu_mul 自检失败，误差 {e_silu}"));
    }

    let rows = 8usize;
    let cols = 97usize;
    let orig: Vec<f32> = (0..rows * cols).map(|i| ((i * 13) % 31) as f32 * 0.1 - 1.5).collect();
    let mut smx = orig.clone();
    unsafe { ctx.softmax_rows(rows, cols, &mut smx)? };
    let mut refx = orig.clone();
    for r in 0..rows {
        let row = &mut refx[r * cols..(r + 1) * cols];
        let m = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut s = 0.0f32;
        for v in row.iter_mut() {
            *v = (*v - m).exp();
            s += *v;
        }
        for v in row.iter_mut() {
            *v /= s;
        }
    }
    let e_sm = max_diff(&smx, &refx);
    out.push_str(&format!("softmax_rows 最大误差 {:.3e}\n", e_sm));
    if e_sm > 3e-3 {
        return Err(format!("softmax_rows 自检失败，误差 {e_sm}"));
    }

    // Fused attention (forward + backward) against the CPU reference.
    // Training-shaped GEMM checks: catch shape/driver hangs before a real run.
    if std::env::var_os("MFO_GPU_SKIP_BIG_CHECK").is_none() {
        let (b_n, b_o, b_i) = (512usize, 320usize, 128usize);
        let bw: Vec<f32> = (0..b_o * b_i).map(|k| ((k * 7 + 1) % 23) as f32 * 0.01).collect();
        let bx: Vec<f32> = (0..b_n * b_i).map(|k| ((k * 5 + 2) % 19) as f32 * 0.01).collect();
        let mut by = vec![0.0f32; b_n * b_o];
        gpu_op_begin("selfcheck gemm_nt training-shape");
        unsafe { ctx.gemm_nt(b_n, b_o, b_i, &bx, &bw, &mut by, false)? };
        gpu_op_end();
        eprintln!("[gpu-check] 训练形状 gemm_nt 完成");
        let bdy: Vec<f32> = (0..b_n * b_o).map(|k| ((k * 3 + 1) % 17) as f32 * 0.01).collect();
        let mut bgw = vec![0.0f32; b_o * b_i];
        gpu_op_begin("selfcheck gemm_tn training-shape");
        unsafe { ctx.gemm_tn(b_o, b_i, b_n, &bdy, &bx, &mut bgw, false)? };
        gpu_op_end();
        eprintln!("[gpu-check] 训练形状 gemm_tn 完成");
        let mut bmw1 = vec![0.0f32; b_n * b_o];
        let mut bmw2 = vec![0.0f32; b_n * b_o];
        gpu_op_begin("selfcheck multi_gemm_nt training-shape");
        unsafe {
            ctx.multi_gemm_nt(
                &[&bw, &bw],
                &bx,
                &mut [&mut bmw1, &mut bmw2],
                b_n,
                b_o,
                b_i,
            )?
        };
        gpu_op_end();
        eprintln!("[gpu-check] 训练形状 multi_gemm_nt 完成");
    }

    // Attention kernels are only tested when the user actually asks for GPU
    // attention: `attention_bwd` hangs some drivers (observed on gfx1100 via
    // Rusticl), and a startup hang would block GEMM-only training.
    let check_attn = std::env::var("MFO_GPU_ATTN").map(|v| v == "1").unwrap_or(false)
        || std::env::var("MFO_GPU_CHECK_ATTN").map(|v| v == "1").unwrap_or(false);
    if check_attn {
        eprintln!("[gpu-check] attention 自检开始（MFO_GPU_ATTN=1）");
        let (ab, at, acap, ad, anh, ahd) = (2usize, 5usize, 8usize, 8usize, 2usize, 4usize);
        let total = ab * at * ad;
        let q: Vec<f32> = (0..total).map(|i| ((i * 11 + 3) % 19) as f32 * 0.07 - 0.5).collect();
        let kk: Vec<f32> = (0..ab * acap * ad)
            .map(|i| ((i * 7 + 5) % 23) as f32 * 0.05 - 0.4)
            .collect();
        let vv: Vec<f32> = (0..ab * acap * ad)
            .map(|i| ((i * 13 + 1) % 29) as f32 * 0.04 - 0.3)
            .collect();
        let scale = 1.0f32 / (ahd as f32).sqrt();
        let ref_ctx = attn_ref_fwd(&q, &kk, &vv, ab, at, acap, ad, anh, ahd, scale);
        let mut gpu_ctx = vec![0.0f32; total];
        gpu_op_begin("selfcheck attention_fwd");
        unsafe {
            ctx.attention_fwd_impl(
                &q, &kk, &vv, &mut gpu_ctx, ab, at, acap, ad, anh, ahd, scale,
            )?
        };
        gpu_op_end();
        let e_attn = max_diff(&gpu_ctx, &ref_ctx);
        out.push_str(&format!("attention_fwd 最大误差 {:.3e}\n", e_attn));
        if e_attn > 1e-2 {
            return Err(format!("attention_fwd 自检失败，误差 {e_attn}"));
        }

        let dctx: Vec<f32> = (0..total).map(|i| ((i * 5 + 2) % 17) as f32 * 0.03 - 0.2).collect();
        let (rdq, rdk, rdv) = attn_ref_bwd(&q, &dctx, &kk, &vv, ab, at, acap, ad, anh, ahd, scale);
        let mut gdq = vec![0.0f32; total];
        let mut gdk = vec![0.0f32; ab * acap * ad];
        let mut gdv = vec![0.0f32; ab * acap * ad];
        gpu_op_begin("selfcheck attention_bwd");
        unsafe {
            ctx.attention_bwd_impl(
                &q, &dctx, &kk, &vv, &mut gdq, &mut gdk, &mut gdv, ab, at, acap, ad, anh, ahd, scale,
            )?
        };
        gpu_op_end();
        let e_dq = max_diff(&gdq, &rdq);
        let e_dk = max_diff(&gdk, &rdk);
        let e_dv = max_diff(&gdv, &rdv);
        out.push_str(&format!(
            "attention_bwd 最大误差 dq {:.3e} dk {:.3e} dv {:.3e}\n",
            e_dq, e_dk, e_dv
        ));
        if e_dq > 2e-2 || e_dk > 2e-2 || e_dv > 2e-2 {
            return Err(format!(
                "attention_bwd 自检失败，误差 dq {e_dq} dk {e_dk} dv {e_dv}"
            ));
        }

    }
    eprintln!("[gpu-check] multi_gemm 一致性测试开始");
    // Batched multi-GEMM must match the single-GEMM path bit-for-bit.
    let b2: Vec<f32> = (0..n * k).map(|i| ((i * 11 + 5) % 19) as f32 * 0.07 - 0.4).collect();
    let b3: Vec<f32> = (0..n * k).map(|i| ((i * 13 + 7) % 23) as f32 * 0.05 - 0.3).collect();
    let mut s1 = vec![0.0f32; m * n];
    let mut s2 = vec![0.0f32; m * n];
    let mut s3 = vec![0.0f32; m * n];
    unsafe {
        ctx.gemm_nt(m, n, k, &a, &b, &mut s1, false)?;
        ctx.gemm_nt(m, n, k, &a, &b2, &mut s2, false)?;
        ctx.gemm_nt(m, n, k, &a, &b3, &mut s3, false)?;
    }
    let mut u1 = vec![0.0f32; m * n];
    let mut u2 = vec![0.0f32; m * n];
    let mut u3 = vec![0.0f32; m * n];
    unsafe {
        ctx.multi_gemm_nt(
            &[&b, &b2, &b3],
            &a,
            &mut [&mut u1, &mut u2, &mut u3],
            m,
            n,
            k,
        )?;
    }
    let e_multi_nt = max_diff(&s1, &u1).max(max_diff(&s2, &u2)).max(max_diff(&s3, &u3));
    eprintln!("[gpu-check] multi_nt 完成");
    out.push_str(&format!("multi_gemm_nt 与单发差异 {:.3e}\n", e_multi_nt));
    if e_multi_nt > 0.0 {
        return Err(format!("multi_gemm_nt 与单发不一致: {e_multi_nt}"));
    }

    let (mo, mi, mn) = (31usize, 23usize, 17usize);
    let dy: Vec<f32> = (0..mn * mo).map(|i| ((i * 3 + 1) % 13) as f32 * 0.1 - 0.5).collect();
    let dy2: Vec<f32> = (0..mn * mo).map(|i| ((i * 7 + 2) % 11) as f32 * 0.1 - 0.4).collect();
    let xx: Vec<f32> = (0..mn * mi).map(|i| ((i * 5 + 3) % 17) as f32 * 0.1 - 0.6).collect();
    let mut w1 = vec![0.0f32; mo * mi];
    let mut w2 = vec![0.0f32; mo * mi];
    unsafe {
        ctx.gemm_tn(mo, mi, mn, &dy, &xx, &mut w1, false)?;
        ctx.gemm_tn(mo, mi, mn, &dy2, &xx, &mut w2, false)?;
    }
    let mut v1 = vec![0.0f32; mo * mi];
    let mut v2 = vec![0.0f32; mo * mi];
    unsafe {
        ctx.multi_gemm_tn(
            &[&dy, &dy2],
            &mut [&mut v1, &mut v2],
            &xx,
            mo,
            mi,
            mn,
            false,
        )?;
    }
    let e_multi_tn = max_diff(&w1, &v1).max(max_diff(&w2, &v2));
    eprintln!("[gpu-check] multi_tn 完成");
    out.push_str(&format!("multi_gemm_tn 与单发差异 {:.3e}\n", e_multi_tn));
    if e_multi_tn > 0.0 {
        return Err(format!("multi_gemm_tn 与单发不一致: {e_multi_tn}"));
    }

    Ok(out)
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    let mut m = 0.0f32;
    for (x, y) in a.iter().zip(b) {
        m = m.max((x - y).abs());
    }
    m
}

/// Public self-check used by `mforge gpu-check`.
pub fn run_selfcheck() -> Result<String, String> {
    let ctx = ClCtx::open(gpu_ordinal())?;
    let report = run_checks(&ctx)?;
    Ok(format!("{report}结果: GEMM/SiLU/softmax kernel 编译并执行成功"))
}
