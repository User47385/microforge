//! AMD HIP backend: runtime-compiled GEMM kernels via hipRTC, hand-written FFI.
//!
//! No third-party crates and no `hipcc` at build time: `libamdhip64.so` and
//! `libhiprtc.so` are loaded with `dlopen`, the kernel source is compiled for
//! the detected `gfx` architecture on first use, and dispatched through the HIP
//! module API.  OpenCL remains available as a fallback.

#![allow(non_snake_case)]

use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::{c_char, c_void, CStr, CString};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};

use super::dl::LibHandle;
use crate::error::{Error, Result};

type HipError = i32;
type RtcResult = i32;
const HIP_OK: HipError = 0;
const RTC_OK: RtcResult = 0;
const MEMCPY_H2D: i32 = 1;
const MEMCPY_D2H: i32 = 2;
type Module = *mut c_void;
type Function = *mut c_void;
type RtcProgram = *mut c_void;

type FnInit = unsafe extern "C" fn(u32) -> HipError;
type FnCount = unsafe extern "C" fn(*mut i32) -> HipError;
type FnSet = unsafe extern "C" fn(i32) -> HipError;
type FnMalloc = unsafe extern "C" fn(*mut *mut c_void, usize) -> HipError;
type FnFree = unsafe extern "C" fn(*mut c_void) -> HipError;
type FnMemcpy = unsafe extern "C" fn(*mut c_void, *const c_void, usize, i32) -> HipError;
type FnSync = unsafe extern "C" fn() -> HipError;
type FnProps = unsafe extern "C" fn(*mut c_void, i32) -> HipError;
type FnErrName = unsafe extern "C" fn(HipError) -> *const c_char;
type FnModLoad = unsafe extern "C" fn(*mut Module, *const c_void) -> HipError;
type FnModFunc = unsafe extern "C" fn(*mut Function, Module, *const c_char) -> HipError;
type FnLaunch = unsafe extern "C" fn(
    Function,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    *mut c_void,
    *mut *mut c_void,
    *mut *mut c_void,
) -> HipError;
type FnCreate = unsafe extern "C" fn(
    *mut RtcProgram,
    *const c_char,
    *const c_char,
    i32,
    *const *const c_char,
    *const *const c_char,
) -> RtcResult;
type FnCompile = unsafe extern "C" fn(RtcProgram, i32, *const *const c_char) -> RtcResult;
type FnSize = unsafe extern "C" fn(RtcProgram, *mut usize) -> RtcResult;
type FnText = unsafe extern "C" fn(RtcProgram, *mut c_char) -> RtcResult;
type FnDestroy = unsafe extern "C" fn(*mut RtcProgram) -> RtcResult;

struct Runtime {
    init: FnInit,
    count: FnCount,
    set_device: FnSet,
    malloc: FnMalloc,
    free: FnFree,
    memcpy: FnMemcpy,
    sync: FnSync,
    props: FnProps,
    err_name: FnErrName,
    mod_load: FnModLoad,
    mod_func: FnModFunc,
    launch: FnLaunch,
    mem_info: Option<unsafe extern "C" fn(*mut usize, *mut usize) -> HipError>,
}

struct Rtc {
    create: FnCreate,
    compile: FnCompile,
    log_size: FnSize,
    log: FnText,
    code_size: FnSize,
    code: FnText,
    destroy: FnDestroy,
}

pub(crate) type FnBlasCreate = unsafe extern "C" fn(*mut *mut c_void) -> i32;
type FnBlasSgemm = unsafe extern "C" fn(
    *mut c_void,
    i32,
    i32,
    i32,
    i32,
    i32,
    *const f32,
    *const c_void,
    i32,
    *const c_void,
    i32,
    *const f32,
    *mut c_void,
    i32,
) -> i32;

// hipBLAS 7.x (`HIPBLAS_V2`): HIP_R_16BF=14, HIP_R_32F=0, compute=HIPBLAS_COMPUTE_32F(2),
// algo=HIPBLAS_GEMM_DEFAULT(160).  Ops are HIPBLAS_OP_N=111 / HIPBLAS_OP_T=112.
type FnBlasGemmEx = unsafe extern "C" fn(
    *mut c_void, i32, i32, i32, i32, i32,
    *const c_void, *const c_void, i32, i32,
    *const c_void, i32, i32,
    *const c_void, *mut c_void, i32, i32, i32, i32,
) -> i32;

type FnBlasBatchedEx = unsafe extern "C" fn(
    *mut c_void, i32, i32, i32, i32, i32,
    *const c_void, *const c_void, i32, i32, i64,
    *const c_void, i32, i32, i64,
    *const c_void, *mut c_void, i32, i32, i64, i32, i32, i32,
) -> i32;

type FnBlasBatched = unsafe extern "C" fn(
    *mut c_void, i32, i32, i32, i32, i32,
    *const f32, *const c_void, i32, i64,
    *const c_void, i32, i64,
    *const f32, *mut c_void, i32, i64, i32,
) -> i32;

struct Blas {
    _lib: LibHandle,
    handle: *mut c_void,
    sgemm: FnBlasSgemm,
    gemm_ex: Option<FnBlasGemmEx>,
    batched: Option<FnBlasBatched>,
    batched_ex: Option<FnBlasBatchedEx>,
}
unsafe impl Send for Blas {}
unsafe impl Sync for Blas {}

fn blas_candidates() -> Vec<String> {
    let mut v = Vec::new();
    if let Ok(p) = std::env::var("MFO_HIPBLAS_LIB") {
        v.push(p);
    }
    for root in ["/opt/rocm", "/opt/rocm-7.2.4"] {
        v.push(format!("{root}/lib/libhipblas.so"));
        v.push(format!("{root}/lib/libhipblas.so.3"));
    }
    for n in ["libhipblas.so", "libhipblas.so.3"] {
        v.push(n.into());
    }
    v
}

fn load_blas() -> Option<Blas> {
    for cand in blas_candidates() {
        let lib = match LibHandle::open(&cand) {
            Some(l) => l,
            None => continue,
        };
        let create: FnBlasCreate = unsafe {
            std::mem::transmute(match lib.symbol("hipblasCreate") {
                Some(p) => p,
                None => continue,
            })
        };
        let sgemm: FnBlasSgemm = unsafe {
            std::mem::transmute(match lib.symbol("hipblasSgemm") {
                Some(p) => p,
                None => continue,
            })
        };
        let gemm_ex: Option<FnBlasGemmEx> = unsafe {
            lib.symbol("hipblasGemmEx")
                .map(|p| std::mem::transmute::<*mut c_void, FnBlasGemmEx>(p))
        };
        let batched: Option<FnBlasBatched> = unsafe {
            lib.symbol("hipblasSgemmStridedBatched")
                .map(|p| std::mem::transmute::<*mut c_void, FnBlasBatched>(p))
        };
        let batched_ex: Option<FnBlasBatchedEx> = unsafe {
            lib.symbol("hipblasGemmStridedBatchedEx")
                .map(|p| std::mem::transmute::<*mut c_void, FnBlasBatchedEx>(p))
        };
        let set_stream: Option<unsafe extern "C" fn(*mut c_void, *mut c_void) -> i32> = unsafe {
            lib.symbol("hipblasSetStream")
                .map(|p| std::mem::transmute::<*mut c_void, unsafe extern "C" fn(*mut c_void, *mut c_void) -> i32>(p))
        };
        let mut handle: *mut c_void = std::ptr::null_mut();
        unsafe {
            if create(&mut handle) != 0 || handle.is_null() {
                continue;
            }
            if let Some(set) = set_stream {
                let _ = set(handle, std::ptr::null_mut());
            }
        }
        eprintln!(
            "HIP 大 GEMM: hipBLAS 已启用 (gemm_ex={}, batched={}, batched_ex={})",
            gemm_ex.is_some(), batched.is_some(), batched_ex.is_some()
        );
        return Some(Blas { _lib: lib, handle, sgemm, gemm_ex, batched, batched_ex });
    }
    None
}

pub(crate) const SRC: &str = r#"#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#define TS 16
#define BM 64
#define BN 64
extern "C" __global__ void __launch_bounds__(256)
gemm_nt(int M,int N,int K,const float* __restrict__ A,const float* __restrict__ B,float* __restrict__ C,int add){
  __shared__ float As[BM][TS]; __shared__ float Bs[BN][TS];
  int tx=threadIdx.x, ty=threadIdx.y, tid=ty*TS+tx;
  int row0=blockIdx.y*BM, col0=blockIdx.x*BN;
  float acc[4][4]={{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
  for(int k0=0;k0<K;k0+=TS){
    for(int l=0;l<4;l++){int idx=l*256+tid;int r=idx/TS,t=idx%TS;int gk=k0+t,gr=row0+r,gc=col0+r;
      As[r][t]=(gr<M&&gk<K)?A[gr*K+gk]:0.f; Bs[r][t]=(gc<N&&gk<K)?B[gc*K+gk]:0.f;}
    __syncthreads();
    for(int t=0;t<TS;t++)for(int i=0;i<4;i++){float av=As[ty+i*TS][t];
      for(int j=0;j<4;j++)acc[i][j]+=av*Bs[tx+j*TS][t];}
    __syncthreads();
  }
  for(int i=0;i<4;i++){int gr=row0+ty+i*TS;for(int j=0;j<4;j++){int gc=col0+tx+j*TS;
    if(gr<M&&gc<N){if(add)C[gr*N+gc]+=acc[i][j];else C[gr*N+gc]=acc[i][j];}}}
}
extern "C" __global__ void __launch_bounds__(256)
gemm_nn(int M,int N,int K,const float* __restrict__ A,const float* __restrict__ B,float* __restrict__ C,int add){
  __shared__ float As[BM][TS]; __shared__ float Bs[TS][BN];
  int tx=threadIdx.x, ty=threadIdx.y, tid=ty*TS+tx;
  int row0=blockIdx.y*BM, col0=blockIdx.x*BN;
  float acc[4][4]={{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
  for(int k0=0;k0<K;k0+=TS){
    for(int l=0;l<4;l++){int idx=l*256+tid;int r=idx/TS,t=idx%TS;int gk=k0+t,gr=row0+r;
      As[r][t]=(gr<M&&gk<K)?A[gr*K+gk]:0.f;}
    for(int l=0;l<4;l++){int idx=l*256+tid;int t=idx/BN,c=idx%BN;int gk=k0+t,gc=col0+c;
      Bs[t][c]=(gk<K&&gc<N)?B[gk*N+gc]:0.f;}
    __syncthreads();
    for(int t=0;t<TS;t++)for(int i=0;i<4;i++){float av=As[ty+i*TS][t];
      for(int j=0;j<4;j++)acc[i][j]+=av*Bs[t][tx+j*TS];}
    __syncthreads();
  }
  for(int i=0;i<4;i++){int gr=row0+ty+i*TS;for(int j=0;j<4;j++){int gc=col0+tx+j*TS;
    if(gr<M&&gc<N){if(add)C[gr*N+gc]+=acc[i][j];else C[gr*N+gc]=acc[i][j];}}}
}
extern "C" __global__ void __launch_bounds__(256)
gemm_tn(int M,int N,int K,const float* __restrict__ A,const float* __restrict__ B,float* __restrict__ C,int add){
  __shared__ float As[BM][TS]; __shared__ float Bs[TS][BN];
  int tx=threadIdx.x, ty=threadIdx.y, tid=ty*TS+tx;
  int row0=blockIdx.y*BM, col0=blockIdx.x*BN;
  float acc[4][4]={{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
  for(int k0=0;k0<K;k0+=TS){
    for(int l=0;l<4;l++){int idx=l*256+tid;int r=idx/TS,t=idx%TS;int gk=k0+t,gr=row0+r;
      As[r][t]=(gr<M&&gk<K)?A[gk*M+gr]:0.f;}
    for(int l=0;l<4;l++){int idx=l*256+tid;int t=idx/BN,c=idx%BN;int gk=k0+t,gc=col0+c;
      Bs[t][c]=(gk<K&&gc<N)?B[gk*N+gc]:0.f;}
    __syncthreads();
    for(int t=0;t<TS;t++)for(int i=0;i<4;i++){float av=As[ty+i*TS][t];
      for(int j=0;j<4;j++)acc[i][j]+=av*Bs[t][tx+j*TS];}
    __syncthreads();
  }
  for(int i=0;i<4;i++){int gr=row0+ty+i*TS;for(int j=0;j<4;j++){int gc=col0+tx+j*TS;
    if(gr<M&&gc<N){if(add)C[gr*N+gc]+=acc[i][j];else C[gr*N+gc]=acc[i][j];}}}
}
extern "C" __global__ void k_zero(float* p, long n) {
    long n4 = n >> 2;
    float4* p4 = (float4*)p;
    long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
    long stride = (long)gridDim.x * blockDim.x;
    float4 z = make_float4(0.f, 0.f, 0.f, 0.f);
    for (; i < n4; i += stride) p4[i] = z;
    long tail = n4 << 2;
    long j = tail + blockIdx.x * blockDim.x + threadIdx.x;
    if (j < n) p[j] = 0.f;
}
extern "C" __global__ void k_sumsq(const float* p, long n, float* out) {
    long n4 = n >> 2;
    const float4* p4 = (const float4*)p;
    long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
    long stride = (long)gridDim.x * blockDim.x;
    float s = 0.f;
    for (; i < n4; i += stride) {
        float4 x = p4[i];
        s += x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w;
    }
    long tail = n4 << 2;
    long j = tail + blockIdx.x * blockDim.x + threadIdx.x;
    if (j < n) s += p[j] * p[j];
    __shared__ float sh[256];
    int t = threadIdx.x;
    sh[t] = s;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (t < off) sh[t] += sh[t + off];
        __syncthreads();
    }
    if (t == 0) atomicAdd(out, sh[0]);
}
extern "C" __global__ void k_adamw(float* p, float* g, float* m, float* v, long n,
                                   float lr, float wd, float b1, float b2,
                                   float eps, float bc1, float bc2,
                                   float clip, float scale) {
    long n4 = n >> 2;
    float4* p4 = (float4*)p;
    float4* g4 = (float4*)g;
    float4* m4 = (float4*)m;
    float4* v4 = (float4*)v;
    long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
    long stride = (long)gridDim.x * blockDim.x;
    for (; i < n4; i += stride) {
        float4 pv = p4[i], gv = g4[i], mv = m4[i], vv = v4[i];
        for (int c = 0; c < 4; c++) {
            float gi = reinterpret_cast<float*>(&gv)[c] * scale * clip;
            float mi = b1 * reinterpret_cast<float*>(&mv)[c] + (1.f - b1) * gi;
            float vi = b2 * reinterpret_cast<float*>(&vv)[c] + (1.f - b2) * gi * gi;
            reinterpret_cast<float*>(&mv)[c] = mi;
            reinterpret_cast<float*>(&vv)[c] = vi;
            float mh = mi / bc1;
            float vh = vi / bc2;
            float pi = reinterpret_cast<float*>(&pv)[c];
            reinterpret_cast<float*>(&pv)[c] = pi - lr * (mh / (sqrtf(vh) + eps) + wd * pi);
        }
        p4[i] = pv; g4[i] = gv; m4[i] = mv; v4[i] = vv;
    }
    long tail = n4 << 2;
    for (long j = tail + blockIdx.x * blockDim.x + threadIdx.x; j < n; j += stride) {
        float gi = g[j] * scale * clip;
        float mi = b1 * m[j] + (1.f - b1) * gi;
        float vi = b2 * v[j] + (1.f - b2) * gi * gi;
        m[j] = mi; v[j] = vi;
        float mh = mi / bc1;
        float vh = vi / bc2;
        p[j] -= lr * (mh / (sqrtf(vh) + eps) + wd * p[j]);
    }
}

__device__ __forceinline__ float bsum(float* red, float v) {
    int t = threadIdx.x;
    red[t] = v; __syncthreads();
    for (int st = blockDim.x / 2; st > 0; st >>= 1) {
        if (t < st) red[t] += red[t + st];
        __syncthreads();
    }
    float r = red[0]; __syncthreads(); return r;
}
__device__ __forceinline__ float bmax(float* red, float v) {
    int t = threadIdx.x;
    red[t] = v; __syncthreads();
    for (int st = blockDim.x / 2; st > 0; st >>= 1) {
        if (t < st) red[t] = fmaxf(red[t], red[t + st]);
        __syncthreads();
    }
    float r = red[0]; __syncthreads(); return r;
}

__device__ inline float hdot(const float* a, const float* b, int n) {
    float s = 0.f;
    int i = 0;
    if ((n & 3) == 0 && ((((unsigned long)a) | ((unsigned long)b)) & 15ul) == 0) {
        for (; i + 4 <= n; i += 4) {
            float4 x = *reinterpret_cast<const float4*>(a + i);
            float4 y = *reinterpret_cast<const float4*>(b + i);
            s += x.x * y.x + x.y * y.y + x.z * y.z + x.w * y.w;
        }
    }
    for (; i < n; i++) s += a[i] * b[i];
    return s;
}

extern "C" __global__ void attn_fwd(
    const float* q, const float* k, const float* v, float* out,
    int B, int T, int CAP, int D, int NH, int HD, float scale, int pad)
{
    (void)pad;
    int idx = blockIdx.x, tid = threadIdx.x;
    int row = idx % T, bh = idx / T, bi = bh / NH, h = bh % NH;
    __shared__ float p[2048];
    __shared__ float red[256];
    long qb = (((long)bi * T + row) * D) + h * HD;
    float lmax = -1e30f;
    for (int j = tid; j <= row; j += blockDim.x) {
        long kb = (((long)bi * CAP + j) * D) + h * HD;
        float s = hdot(q + qb, k + kb, HD) * scale;
        p[j] = s; lmax = fmaxf(lmax, s);
    }
    float mx = bmax(red, lmax);
    float ls = 0.f;
    for (int j = tid; j <= row; j += blockDim.x) { float e = __expf(p[j] - mx); p[j] = e; ls += e; }
    float inv = 1.f / bsum(red, ls);
    for (int j = tid; j <= row; j += blockDim.x) p[j] *= inv;
    __syncthreads();
    for (int kk = tid; kk < HD; kk += blockDim.x) {
        float acc = 0.f;
        for (int j = 0; j <= row; j++) {
            long vb = (((long)bi * CAP + j) * D) + h * HD;
            acc += p[j] * v[vb + kk];
        }
        out[qb + kk] = acc;
    }
}

extern "C" __global__ void attn_bwd_a(
    const float* q, const float* dctx, const float* k, const float* v,
    float* dq, float* rowmax, float* rowsum, float* rowspdp,
    int B, int T, int CAP, int D, int NH, int HD, float scale, int pad)
{
    (void)pad;
    int idx = blockIdx.x, tid = threadIdx.x;
    int row = idx % T, bh = idx / T, bi = bh / NH, h = bh % NH;
    __shared__ float p[2048];
    __shared__ float dpb[2048];
    __shared__ float red[256];
    long qb = (((long)bi * T + row) * D) + h * HD;
    long ridx = (long)bh * T + row;
    float lmax = -1e30f;
    for (int j = tid; j <= row; j += blockDim.x) {
        long kb = (((long)bi * CAP + j) * D) + h * HD;
        float s = hdot(q + qb, k + kb, HD) * scale;
        p[j] = s; lmax = fmaxf(lmax, s);
    }
    float mx = bmax(red, lmax);
    float ls = 0.f;
    for (int j = tid; j <= row; j += blockDim.x) { float e = __expf(p[j] - mx); p[j] = e; ls += e; }
    float sum = bsum(red, ls);
    float inv = 1.f / sum;
    for (int j = tid; j <= row; j += blockDim.x) p[j] *= inv;
    rowmax[ridx] = mx; rowsum[ridx] = sum;
    __syncthreads();
    float sp = 0.f;
    for (int j = tid; j <= row; j += blockDim.x) {
        long vb = (((long)bi * CAP + j) * D) + h * HD;
        float dp = hdot(dctx + qb, v + vb, HD);
        dpb[j] = dp; sp += p[j] * dp;
    }
    float spdp = bsum(red, sp);
    rowspdp[ridx] = spdp;
    __syncthreads();
    for (int kk = tid; kk < HD; kk += blockDim.x) {
        float acc = 0.f;
        for (int j = 0; j <= row; j++) {
            long kb = (((long)bi * CAP + j) * D) + h * HD;
            float ds = p[j] * (dpb[j] - spdp) * scale;
            acc += ds * k[kb + kk];
        }
        dq[qb + kk] = acc;
    }
}
extern "C" __global__ void attn_bwd_b(
    const float* q, const float* dctx, const float* k, const float* v,
    float* dk, float* dv, const float* rowmax, const float* rowsum,
    const float* rowspdp, int B, int T, int CAP, int D, int NH, int HD,
    float scale, int pad)
{
    (void)pad;
    int idx = blockIdx.x, tid = threadIdx.x;
    int col = idx % T, bh = idx / T, bi = bh / NH, h = bh % NH;
    __shared__ float red[256];
    long kb = (((long)bi * CAP + col) * D) + h * HD;
    for (int row = col; row < T; row++) {
        long qb = (((long)bi * T + row) * D) + h * HD;
        float part = 0.f;
        for (int kk = tid; kk < HD; kk += blockDim.x) part += q[qb + kk] * k[kb + kk];
        float score = bsum(red, part) * scale;
        float dpart = 0.f;
        for (int kk = tid; kk < HD; kk += blockDim.x) dpart += dctx[qb + kk] * v[kb + kk];
        float dpsum = bsum(red, dpart);
        long ridx = (long)bh * T + row;
        float p = __expf(score - rowmax[ridx]) / rowsum[ridx];
        float ds = p * (dpsum - rowspdp[ridx]) * scale;
        for (int kk = tid; kk < HD; kk += blockDim.x) {
            dk[kb + kk] += ds * q[qb + kk];
            dv[kb + kk] += p * dctx[qb + kk];
        }
        __syncthreads();
    }
}
extern "C" __global__ void attn_bwd_a_m(
    const float* q, const float* dctx, const float* k, const float* v,
    float* dq, void* probs, void* dsmat,
    int B, int T, int CAP, int D, int NH, int HD, float scale, int half, int pad)
{
    (void)pad;
    int idx = blockIdx.x, tid = threadIdx.x;
    int row = idx % T, bh = idx / T, bi = bh / NH, h = bh % NH;
    __shared__ float p[2048];
    __shared__ float dpb[2048];
    __shared__ float dsb[2048];
    __shared__ float red[256];
    long qb = (((long)bi * T + row) * D) + h * HD;
    long ridx = (long)bh * T + row;
    float lmax = -1e30f;
    for (int j = tid; j <= row; j += blockDim.x) {
        long kb = (((long)bi * CAP + j) * D) + h * HD;
        float s = hdot(q + qb, k + kb, HD) * scale;
        p[j] = s; lmax = fmaxf(lmax, s);
    }
    float mx = bmax(red, lmax);
    float ls = 0.f;
    for (int j = tid; j <= row; j += blockDim.x) { float e = __expf(p[j] - mx); p[j] = e; ls += e; }
    float sum = bsum(red, ls);
    float inv = 1.f / sum;
    for (int j = tid; j <= row; j += blockDim.x) p[j] *= inv;
    __syncthreads();
    float sp = 0.f;
    for (int j = tid; j <= row; j += blockDim.x) {
        long vb = (((long)bi * CAP + j) * D) + h * HD;
        float dp = hdot(dctx + qb, v + vb, HD);
        dpb[j] = dp; sp += p[j] * dp;
    }
    float spdp = bsum(red, sp);
    __syncthreads();
    for (int j = tid; j <= row; j += blockDim.x) {
        float ds = p[j] * (dpb[j] - spdp) * scale;
        dsb[j] = ds;
        long o = (ridx * T) + j;
        if (half) {
            ((__half*)probs)[o] = __float2half_rn(p[j]);
            ((__half*)dsmat)[o] = __float2half_rn(ds);
        } else {
            ((float*)probs)[o] = p[j];
            ((float*)dsmat)[o] = ds;
        }
    }
    __syncthreads();
    for (int kk = tid; kk < HD; kk += blockDim.x) {
        float acc = 0.f;
        for (int j = 0; j <= row; j++) {
            long kb = (((long)bi * CAP + j) * D) + h * HD;
            acc += dsb[j] * k[kb + kk];
        }
        dq[qb + kk] = acc;
    }
}

extern "C" __global__ void attn_bwd_b_m(
    const float* q, const float* dctx, const float* k, const float* v,
    float* dk, float* dv, const void* probs, const void* dsmat,
    int B, int T, int CAP, int D, int NH, int HD,
    float scale, int half, int pad)
{
    (void)pad;
    int idx = blockIdx.x, tid = threadIdx.x;
    int col = idx % T, bh = idx / T, bi = bh / NH, h = bh % NH;
    long kb = (((long)bi * CAP + col) * D) + h * HD;
    for (int row = col; row < T; row++) {
        long qb = (((long)bi * T + row) * D) + h * HD;
        long o = (((long)bh * T + row) * T) + col;
        float p, ds;
        if (half) {
            p = __half2float(((const __half*)probs)[o]);
            ds = __half2float(((const __half*)dsmat)[o]);
        } else {
            p = ((const float*)probs)[o];
            ds = ((const float*)dsmat)[o];
        }
        for (int kk = tid; kk < HD; kk += blockDim.x) {
            dk[kb + kk] += ds * q[qb + kk];
            dv[kb + kk] += p * dctx[qb + kk];
        }
    }
}

extern "C" __global__ void ce_bwd(
    float* logits, const int* targets, float* losses,
    int N, int V, float inv_t, int pad)
{
    (void)pad;
    int row = blockIdx.x;
    if (row >= N) return;
    int tid = threadIdx.x;
    float* r = logits + (long)row * V;
    __shared__ float red[256];
    float lm = -1e30f;
    for (int j = tid; j < V; j += blockDim.x) lm = fmaxf(lm, r[j]);
    float mx = bmax(red, lm);
    int tgt = targets[row];
    float tlog = r[tgt];
    float ls = 0.f;
    for (int j = tid; j < V; j += blockDim.x) {
        float e = __expf(r[j] - mx);
        r[j] = e;
        ls += e;
    }
    float sum = bsum(red, ls);
    losses[row] = mx + __logf(sum) - tlog;
    for (int j = tid; j < V; j += blockDim.x) {
        float p = r[j] / sum;
        float onehot = (j == tgt) ? 1.f : 0.f;
        r[j] = (p - onehot) * inv_t;
    }
}

extern "C" __global__ void rmsnorm_bwd_dx_add_k(const float* x, const float* dy, const float* w,
                                                float* dx, const float* res, float* invbuf,
                                                int n, int d, float eps) {
    int row = blockIdx.x;
    if (row >= n) return;
    int tid = threadIdx.x;
    const float* xr = x + (long)row * d;
    const float* dyr = dy + (long)row * d;
    float* dxr = dx + (long)row * d;
    const float* rr = res + (long)row * d;
    __shared__ float red[256];
    float s = 0.f;
    for (int i = tid; i < d; i += blockDim.x) s += xr[i] * xr[i];
    s = bsum(red, s);
    float inv = rsqrtf(s / (float)d + eps);
    invbuf[row] = inv;
    float mean = 0.f;
    for (int i = tid; i < d; i += blockDim.x) mean += dyr[i] * w[i] * (xr[i] * inv);
    mean = bsum(red, mean) / (float)d;
    for (int i = tid; i < d; i += blockDim.x) {
        float xh = xr[i] * inv;
        dxr[i] = rr[i] + inv * (dyr[i] * w[i] - xh * mean);
    }
}
extern "C" __global__ void rmsnorm_bwd_dgamma_k(const float* x, const float* dy, const float* invbuf,
                                                float* dg, int n, int d) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= d) return;
    float s = 0.f;
    for (int r = 0; r < n; r++) s += dy[(long)r * d + col] * x[(long)r * d + col] * invbuf[r];
    dg[col] = s;
}
extern "C" __global__ void rmsnorm_fwd_k(
    const float* x, const float* gamma, float* out,
    int rows, int d, float eps, int pad)
{
    (void)pad;
    int row = blockIdx.x;
    if (row >= rows) return;
    int tid = threadIdx.x;
    const float* xr = x + (long)row * d;
    float* orow = out + (long)row * d;
    __shared__ float red[256];
    float ss = 0.f;
    for (int i = tid; i < d; i += blockDim.x) ss += xr[i] * xr[i];
    float inv = rsqrtf(bsum(red, ss) / (float)d + eps);
    for (int i = tid; i < d; i += blockDim.x) orow[i] = xr[i] * inv * gamma[i];
}

extern "C" __global__ void silu_mul_k(const float* gate, const float* up, float* h, long n) {
    long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
    long stride = (long)gridDim.x * blockDim.x;
    for (; i < n; i += stride) {
        float g = gate[i];
        h[i] = (g / (1.f + __expf(-g))) * up[i];
    }
}

extern "C" __global__ void silu_bwd_k(
    const float* gate, const float* up, const float* dh,
    float* da, float* dup, long n)
{
    long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
    long stride = (long)gridDim.x * blockDim.x;
    for (; i < n; i += stride) {
        float g = gate[i];
        float sig = 1.f / (1.f + __expf(-g));
        float silu = g * sig;
        da[i] = dh[i] * up[i] * sig * (1.f + g * (1.f - sig));
        dup[i] = dh[i] * silu;
    }
}

extern "C" __global__ void rope_k(
    float* q, float* k, const float* cosv, const float* sinv,
    int rows, int T, int NH, int HALF, int D, int backward, int pad)
{
    (void)pad;
    long total = (long)rows * NH * HALF;
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long stride = (long)gridDim.x * blockDim.x;
    for (; idx < total; idx += stride) {
        long row = idx / (NH * HALF);
        long rem = idx % (NH * HALF);
        int h = (int)(rem / HALF);
        int i = (int)(rem % HALF);
        int r = (int)(row % T);
        float c = cosv[(long)r * HALF + i];
        float s = sinv[(long)r * HALF + i];
        if (backward) s = -s;
        int hd = 2 * HALF;
        long base = row * D + (long)h * hd + (long)i;
        long base2 = base + HALF;
        float q0 = q[base], q1 = q[base2];
        q[base] = q0 * c - q1 * s;
        q[base2] = q0 * s + q1 * c;
        float k0 = k[base], k1 = k[base2];
        k[base] = k0 * c - k1 * s;
        k[base2] = k0 * s + k1 * c;
    }
}

__device__ inline unsigned short f2bf16(float x) {
    unsigned u = __float_as_uint(x);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (unsigned short)(u >> 16);
}
__device__ inline float bf16_to_f32(unsigned short b) {
    return __uint_as_float((unsigned)b << 16);
}
extern "C" __global__ void k_f32_to_bf16(const float* src, unsigned short* dst, long n) {
    long n4 = n >> 2;
    const float4* s4 = (const float4*)src;
    long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
    long stride = (long)gridDim.x * blockDim.x;
    for (; i < n4; i += stride) {
        float4 v = s4[i];
        unsigned short* o = dst + (i << 2);
        o[0] = f2bf16(v.x); o[1] = f2bf16(v.y);
        o[2] = f2bf16(v.z); o[3] = f2bf16(v.w);
    }
    long tail = n4 << 2;
    for (long j = tail + blockIdx.x * (long)blockDim.x + threadIdx.x; j < n; j += stride) {
        dst[j] = f2bf16(src[j]);
    }
}
extern "C" __global__ void k_bf16_to_f32_add(const unsigned short* src, float* dst, long n, int add) {
    long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
    long stride = (long)gridDim.x * blockDim.x;
    for (; i < n; i += stride) {
        float v = bf16_to_f32(src[i]);
        dst[i] = add ? dst[i] + v : v;
    }
}
extern "C" __global__ void k_bf16_transpose(const unsigned short* src, unsigned short* dst, int rows, int cols) {
    __shared__ unsigned short tile[32][33];
    int tr = blockIdx.y;
    int tcol = blockIdx.x;
    int r0 = tr * 32;
    int c0 = tcol * 32;
    int tx = threadIdx.x & 31;
    int ty = threadIdx.x >> 5;
    for (int j = ty; j < 32; j += 8) {
        int r = r0 + j;
        int c = c0 + tx;
        tile[j][tx] = (r < rows && c < cols) ? src[(long)r * cols + c] : 0;
    }
    __syncthreads();
    for (int j = ty; j < 32; j += 8) {
        int r = r0 + tx;
        int c = c0 + j;
        if (r < rows && c < cols) dst[(long)c * rows + r] = tile[tx][j];
    }
}
extern "C" __global__ void k_f32_to_bf16_transpose(const float* src, unsigned short* dst, int rows, int cols) {
    __shared__ float tile[32][33];
    int tr = blockIdx.y;
    int tcol = blockIdx.x;
    int r0 = tr * 32;
    int c0 = tcol * 32;
    int tx = threadIdx.x & 31;
    int ty = threadIdx.x >> 5;
    for (int j = ty; j < 32; j += 8) {
        int r = r0 + j;
        int c = c0 + tx;
        tile[j][tx] = (r < rows && c < cols) ? src[(long)r * cols + c] : 0.f;
    }
    __syncthreads();
    for (int j = ty; j < 32; j += 8) {
        int r = r0 + tx;
        int c = c0 + j;
        if (r < rows && c < cols) dst[(long)c * rows + r] = f2bf16(tile[tx][j]);
    }
}
extern "C" __global__ void k_adamw_bf16(float* p, float* g, unsigned short* m,
                                        unsigned short* v, unsigned short* wb, long n,
                                        float lr, float wd, float b1, float b2,
                                        float eps, float bc1, float bc2,
                                        float clip, float scale) {
    long n4 = n >> 2;
    float4* p4 = (float4*)p;
    float4* g4 = (float4*)g;
    unsigned short* m2 = m;
    unsigned short* v2 = v;
    long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
    long stride = (long)gridDim.x * blockDim.x;
    for (; i < n4; i += stride) {
        float4 pv = p4[i], gv = g4[i];
        unsigned long long mq = *(unsigned long long*)(m2 + (i << 2));
        unsigned long long vq = *(unsigned long long*)(v2 + (i << 2));
        unsigned long long wq = 0ull; // wb is write-only here; skip the load
        unsigned short* ms = reinterpret_cast<unsigned short*>(&mq);
        unsigned short* vs = reinterpret_cast<unsigned short*>(&vq);
        unsigned short* ws = reinterpret_cast<unsigned short*>(&wq);
        float* gf = reinterpret_cast<float*>(&gv);
        float* pf = reinterpret_cast<float*>(&pv);
        for (int c = 0; c < 4; c++) {
            float gi = gf[c] * scale * clip;
            float mi = b1 * bf16_to_f32(ms[c]) + (1.f - b1) * gi;
            float vi = b2 * bf16_to_f32(vs[c]) + (1.f - b2) * gi * gi;
            ms[c] = f2bf16(mi);
            vs[c] = f2bf16(vi);
            float mh = mi / bc1;
            float vh = vi / bc2;
            float pi = pf[c];
            float np = pi - lr * (mh * rsqrtf(vh + eps * eps) + wd * pi);
            pf[c] = np;
            ws[c] = f2bf16(np);
        }
        *(unsigned long long*)(m2 + (i << 2)) = mq;
        *(unsigned long long*)(v2 + (i << 2)) = vq;
        if (wb) *(unsigned long long*)(wb + (i << 2)) = wq;
        p4[i] = pv;
    }
    long tail = n4 << 2;
    for (long j = tail + blockIdx.x * (long)blockDim.x + threadIdx.x; j < n; j += stride) {
        float gi = g[j] * scale * clip;
        float mi = b1 * bf16_to_f32(m2[j]) + (1.f - b1) * gi;
        float vi = b2 * bf16_to_f32(v2[j]) + (1.f - b2) * gi * gi;
        m2[j] = f2bf16(mi);
        v2[j] = f2bf16(vi);
        float mh = mi / bc1;
        float vh = vi / bc2;
        float np = p[j] - lr * (mh * rsqrtf(vh + eps * eps) + wd * p[j]);
        p[j] = np;
        if (wb) wb[j] = f2bf16(np);
    }
}
extern "C" __global__ void pack_heads_bf16_k(const float* src, unsigned short* dst, int B, int T, int NH, int HD) {
    long row = blockIdx.x;
    if (row >= (long)B * T) return;
    int b = (int)(row / T);
    int t = (int)(row - (long)b * T);
    int D = NH * HD;
    const float* s = src + row * D;
    if ((D & 3) == 0 && (HD & 3) == 0) {
        for (int i = threadIdx.x * 4; i < D; i += blockDim.x * 4) {
            float4 v = *(const float4*)(s + i);
            int h = i / HD;
            int hd = i - h * HD;
            unsigned long long q = (unsigned long long)f2bf16(v.x)
                | ((unsigned long long)f2bf16(v.y) << 16)
                | ((unsigned long long)f2bf16(v.z) << 32)
                | ((unsigned long long)f2bf16(v.w) << 48);
            *(unsigned long long*)(dst + ((long)(b * NH + h) * T + t) * HD + hd) = q;
        }
    } else {
        for (int i = threadIdx.x; i < D; i += blockDim.x) {
            int h = i / HD;
            int hd = i - h * HD;
            dst[((long)(b * NH + h) * T + t) * HD + hd] = f2bf16(s[i]);
        }
    }
}
extern "C" __global__ void unpack_heads_k(const float* src, float* dst, int B, int T, int NH, int HD) {
    long row = blockIdx.x;
    if (row >= (long)B * T) return;
    int b = (int)(row / T);
    int t = (int)(row - (long)b * T);
    int D = NH * HD;
    float* d = dst + row * D;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        int h = i / HD;
        int hd = i - h * HD;
        d[i] = src[((long)(b * NH + h) * T + t) * HD + hd];
    }
}
extern "C" __global__ void unpack_heads_bf16_k(const unsigned short* src, float* dst, int B, int T, int NH, int HD) {
    long row = blockIdx.x;
    if (row >= (long)B * T) return;
    int b = (int)(row / T);
    int t = (int)(row - (long)b * T);
    int D = NH * HD;
    float* d = dst + row * D;
    if ((D & 3) == 0 && (HD & 3) == 0) {
        for (int i = threadIdx.x * 4; i < D; i += blockDim.x * 4) {
            int h = i / HD;
            int hd = i - h * HD;
            unsigned long long q = *(const unsigned long long*)(src + ((long)(b * NH + h) * T + t) * HD + hd);
            float4 v;
            v.x = bf16_to_f32((unsigned short)(q & 0xffffu));
            v.y = bf16_to_f32((unsigned short)((q >> 16) & 0xffffu));
            v.z = bf16_to_f32((unsigned short)((q >> 32) & 0xffffu));
            v.w = bf16_to_f32((unsigned short)((q >> 48) & 0xffffu));
            *(float4*)(d + i) = v;
        }
    } else {
        for (int i = threadIdx.x; i < D; i += blockDim.x) {
            int h = i / HD;
            int hd = i - h * HD;
            d[i] = bf16_to_f32(src[((long)(b * NH + h) * T + t) * HD + hd]);
        }
    }
}
extern "C" __global__ void attn_softmax_bf16_scores_k(const unsigned short* s, unsigned short* p, int T, float scale, int pad, int rows) {
    (void)pad;
    int lane = threadIdx.x & 31;
    int sub = threadIdx.x >> 5;
    int row = blockIdx.x * 8 + sub;
    bool active = row < rows;
    int r = row % T;
    int bh = row / T;
    long base = ((long)bh * T + r) * T;
    __shared__ float red[8][32];
    float mx = -1e30f;
    if (active) {
        for (int j = lane; j <= r; j += 32) mx = fmaxf(mx, bf16_to_f32(s[base + j]) * scale);
    }
    red[sub][lane] = mx;
    __syncthreads();
    for (int off = 16; off > 0; off >>= 1) {
        if (lane < off) red[sub][lane] = fmaxf(red[sub][lane], red[sub][lane + off]);
        __syncthreads();
    }
    float maxv = red[sub][0];
    __syncthreads();
    float sum = 0.f;
    if (active) {
        for (int j = lane; j <= r; j += 32) {
            float e = __expf(bf16_to_f32(s[base + j]) * scale - maxv);
            p[base + j] = f2bf16(e);
            sum += e;
        }
    }
    red[sub][lane] = sum;
    __syncthreads();
    for (int off = 16; off > 0; off >>= 1) {
        if (lane < off) red[sub][lane] += red[sub][lane + off];
        __syncthreads();
    }
    float inv = 1.f / red[sub][0];
    if (active) {
        for (int j = lane; j < T; j += 32) {
            p[base + j] = (j <= r) ? f2bf16(bf16_to_f32(p[base + j]) * inv) : 0;
        }
    }
}
extern "C" __global__ void attn_ds_bf16_scores_k(const unsigned short* p, const unsigned short* dp, unsigned short* ds, int T,
                                                 float scale, int pad, int rows) {
    (void)pad;
    int lane = threadIdx.x & 31;
    int sub = threadIdx.x >> 5;
    int row = blockIdx.x * 8 + sub;
    bool active = row < rows;
    int r = row % T;
    int bh = row / T;
    long base = ((long)bh * T + r) * T;
    __shared__ float red[8][32];
    float spdp = 0.f;
    if (active) {
        for (int j = lane; j <= r; j += 32) spdp += bf16_to_f32(p[base + j]) * bf16_to_f32(dp[base + j]);
    }
    red[sub][lane] = spdp;
    __syncthreads();
    for (int off = 16; off > 0; off >>= 1) {
        if (lane < off) red[sub][lane] += red[sub][lane + off];
        __syncthreads();
    }
    float sum = red[sub][0];
    if (active) {
        for (int j = lane; j < T; j += 32) {
            ds[base + j] = (j <= r) ? f2bf16(bf16_to_f32(p[base + j]) * (bf16_to_f32(dp[base + j]) - sum) * scale) : 0;
        }
    }
}
extern "C" __global__ void attn_softmax_k(const float* s, float* p, int T, float scale, int pad) {
    (void)pad;
    int idx = blockIdx.x;
    int tid = threadIdx.x;
    int row = idx % T;
    int bh = idx / T;
    long base = ((long)bh * T + row) * T;
    const float* sr = s + base;
    float* pr = p + base;
    __shared__ float red[256];
    float mx = -1e30f;
    for (int j = tid; j <= row; j += blockDim.x) mx = fmaxf(mx, sr[j] * scale);
    mx = bmax(red, mx);
    float sum = 0.f;
    for (int j = tid; j <= row; j += blockDim.x) {
        float e = __expf(sr[j] * scale - mx);
        pr[j] = e;
        sum += e;
    }
    float inv = 1.f / bsum(red, sum);
    for (int j = tid; j < T; j += blockDim.x) {
        pr[j] = (j <= row) ? pr[j] * inv : 0.f;
    }
}
extern "C" __global__ void attn_ds_k(const float* p, const float* dp, float* ds, int T,
                                     float scale, int pad) {
    (void)pad;
    int idx = blockIdx.x;
    int tid = threadIdx.x;
    int row = idx % T;
    int bh = idx / T;
    long base = ((long)bh * T + row) * T;
    __shared__ float red[256];
    float spdp = 0.f;
    for (int j = tid; j <= row; j += blockDim.x) spdp += p[base + j] * dp[base + j];
    spdp = bsum(red, spdp);
    for (int j = tid; j < T; j += blockDim.x) {
        ds[base + j] = (j <= row) ? p[base + j] * (dp[base + j] - spdp) * scale : 0.f;
    }
}
extern "C" __global__ void attn_softmax_bf16_k(const float* s, unsigned short* p, int T, float scale, int pad) {
    (void)pad;
    int idx = blockIdx.x;
    int tid = threadIdx.x;
    int row = idx % T;
    int bh = idx / T;
    long base = ((long)bh * T + row) * T;
    const float* sr = s + base;
    unsigned short* pr = p + base;
    __shared__ float red[256];
    float mx = -1e30f;
    for (int j = tid; j <= row; j += blockDim.x) mx = fmaxf(mx, sr[j] * scale);
    mx = bmax(red, mx);
    float sum = 0.f;
    for (int j = tid; j <= row; j += blockDim.x) {
        float e = __expf(sr[j] * scale - mx);
        pr[j] = f2bf16(e);
        sum += e;
    }
    float inv = 1.f / bsum(red, sum);
    for (int j = tid; j < T; j += blockDim.x) {
        pr[j] = (j <= row) ? f2bf16(__uint_as_float((unsigned)pr[j] << 16) * inv) : 0;
    }
}
extern "C" __global__ void attn_ds_bf16_k(const unsigned short* p, const float* dp, unsigned short* ds, int T,
                                          float scale, int pad) {
    (void)pad;
    int idx = blockIdx.x;
    int tid = threadIdx.x;
    int row = idx % T;
    int bh = idx / T;
    long base = ((long)bh * T + row) * T;
    __shared__ float red[256];
    float spdp = 0.f;
    for (int j = tid; j <= row; j += blockDim.x) spdp += bf16_to_f32(p[base + j]) * dp[base + j];
    spdp = bsum(red, spdp);
    for (int j = tid; j < T; j += blockDim.x) {
        ds[base + j] = (j <= row) ? f2bf16(bf16_to_f32(p[base + j]) * (dp[base + j] - spdp) * scale) : 0;
    }
}
extern "C" __global__ void k_copy(float* dst, const float* src, long n) {
    long n4 = n >> 2;
    float4* d4 = (float4*)dst;
    const float4* s4 = (const float4*)src;
    long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
    long stride = (long)gridDim.x * blockDim.x;
    for (; i < n4; i += stride) d4[i] = s4[i];
    long tail = n4 << 2;
    long j = tail + blockIdx.x * blockDim.x + threadIdx.x;
    if (j < n) dst[j] = src[j];
}

"#;

struct Ctx {
    _lib: LibHandle,
    _rtc_lib: LibHandle,
    rt: Runtime,
    module: Module,
    kernels: RefCell<HashMap<&'static str, Function>>,
    wcache: RefCell<HashMap<(usize, usize), (u64, *mut c_void)>>,
    wbytes: std::cell::Cell<usize>,
    wc_limit: usize,
    free: RefCell<Vec<(*mut c_void, usize)>>,
    bf16_cache: RefCell<Vec<(usize, usize, *mut c_void)>>,
    name: String,
    arch: String,
    blas: Option<Blas>,
}

unsafe impl Send for Ctx {}
unsafe impl Sync for Ctx {}

fn gpu_ordinal() -> usize {
    std::env::var("MFO_GPU_DEVICE")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0)
}

fn err(rt: &Runtime, e: HipError) -> String {
    unsafe {
        let p = (rt.err_name)(e);
        if p.is_null() {
            format!("HIP error {e}")
        } else {
            CStr::from_ptr(p).to_string_lossy().into_owned()
        }
    }
}

pub(crate) fn libs_present() -> bool {
    lib_candidates().iter().any(|p| std::path::Path::new(p).exists() || super::dl::LibHandle::open(p).is_some())
}

fn lib_candidates() -> Vec<String> {
    let mut v = Vec::new();
    if let Ok(p) = std::env::var("MFO_HIP_LIB") {
        v.push(p);
    }
    if let Ok(dir) = std::env::var("MFO_HIP_LIB_DIR") {
        v.push(format!("{dir}/libamdhip64.so.7"));
        v.push(format!("{dir}/libamdhip64.so"));
    }
    if let Ok(dir) = std::env::var("MFO_LIB_DIR") {
        v.push(format!("{dir}/rocm/libamdhip64.so.7"));
        v.push(format!("{dir}/rocm/libamdhip64.so"));
    }
    for root in ["/opt/rocm", "/opt/rocm-7.2.4"] {
        v.push(format!("{root}/lib/libamdhip64.so.7"));
        v.push(format!("{root}/lib/libamdhip64.so"));
    }
    for name in [
        "libamdhip64.so.7",
        "libamdhip64.so",
        "libamdhip64.so.5",
        "/lib/x86_64-linux-gnu/libamdhip64.so.5",
    ] {
        v.push(name.into());
    }
    v
}

fn rtc_candidates() -> Vec<String> {
    let mut v = Vec::new();
    if let Ok(p) = std::env::var("MFO_HIPRTC_LIB") {
        v.push(p);
    }
    if let Ok(dir) = std::env::var("MFO_HIP_LIB_DIR") {
        v.push(format!("{dir}/libhiprtc.so.7"));
        v.push(format!("{dir}/libhiprtc.so"));
    }
    if let Ok(dir) = std::env::var("MFO_LIB_DIR") {
        v.push(format!("{dir}/rocm/libhiprtc.so.7"));
        v.push(format!("{dir}/rocm/libhiprtc.so"));
    }
    for root in ["/opt/rocm", "/opt/rocm-7.2.4"] {
        v.push(format!("{root}/lib/libhiprtc.so.7"));
        v.push(format!("{root}/lib/libhiprtc.so"));
    }
    for name in ["libhiprtc.so.7", "libhiprtc.so"] {
        v.push(name.into());
    }
    v
}

fn rocm_include() -> Option<String> {
    let mut roots: Vec<String> = Vec::new();
    if let Ok(p) = std::env::var("MFO_HIP_INCLUDE") {
        roots.push(p);
    }
    if let Ok(p) = std::env::var("ROCM_PATH") {
        roots.push(format!("{p}/include"));
    }
    roots.push("/opt/rocm/include".into());
    roots.push("/opt/rocm-7.2.4/include".into());
    roots
        .into_iter()
        .find(|p| std::path::Path::new(p).join("hip/hip_runtime.h").exists())
}

impl Ctx {
    fn open() -> std::result::Result<Self, String> {
        let mut last = String::from("未找到 libamdhip64（可设 MFO_HIP_LIB）");
        let rtc_path = rtc_candidates()
            .into_iter()
            .find(|p| LibHandle::open(p).is_some())
            .ok_or_else(|| "未找到 libhiprtc（可设 MFO_HIPRTC_LIB）".to_string())?;
        let rtc_lib = LibHandle::open(&rtc_path).ok_or("libhiprtc 加载失败")?;
        let inc = rocm_include().ok_or("找不到 hip/hip_runtime.h（设 MFO_HIP_INCLUDE）")?;
        for cand in lib_candidates() {
            let lib = match LibHandle::open(&cand) {
                Some(l) => l,
                None => continue,
            };
            macro_rules! sym {
                ($lib:expr, $name:literal, $ty:ty) => {{
                    match $lib.symbol($name) {
                        Some(p) => std::mem::transmute::<*mut c_void, $ty>(p),
                        None => {
                            last = format!("缺少符号 {}", $name);
                            continue;
                        }
                    }
                }};
            }
            let rt = unsafe {
                Runtime {
                    init: sym!(lib, "hipInit", FnInit),
                    count: sym!(lib, "hipGetDeviceCount", FnCount),
                    set_device: sym!(lib, "hipSetDevice", FnSet),
                    malloc: sym!(lib, "hipMalloc", FnMalloc),
                    free: sym!(lib, "hipFree", FnFree),
                    memcpy: sym!(lib, "hipMemcpy", FnMemcpy),
                    sync: sym!(lib, "hipDeviceSynchronize", FnSync),
                    props: sym!(lib, "hipGetDeviceProperties", FnProps),
                    err_name: sym!(lib, "hipGetErrorName", FnErrName),
                    mod_load: sym!(lib, "hipModuleLoadData", FnModLoad),
                    mod_func: sym!(lib, "hipModuleGetFunction", FnModFunc),
                    launch: sym!(lib, "hipModuleLaunchKernel", FnLaunch),
                    mem_info: lib.symbol("hipMemGetInfo").map(|p| std::mem::transmute::<*mut c_void, unsafe extern "C" fn(*mut usize, *mut usize) -> HipError>(p)),
                }
            };
            let mem_info = rt.mem_info;
            let rtc = unsafe {
                Rtc {
                    create: sym!(rtc_lib, "hiprtcCreateProgram", FnCreate),
                    compile: sym!(rtc_lib, "hiprtcCompileProgram", FnCompile),
                    log_size: sym!(rtc_lib, "hiprtcGetProgramLogSize", FnSize),
                    log: sym!(rtc_lib, "hiprtcGetProgramLog", FnText),
                    code_size: sym!(rtc_lib, "hiprtcGetCodeSize", FnSize),
                    code: sym!(rtc_lib, "hiprtcGetCode", FnText),
                    destroy: sym!(rtc_lib, "hiprtcDestroyProgram", FnDestroy),
                }
            };
            unsafe {
                if (rt.init)(0) != HIP_OK {
                    last = "hipInit 失败".into();
                    continue;
                }
                let mut count: i32 = 0;
                if (rt.count)(&mut count) != HIP_OK || count <= 0 {
                    last = "没有 HIP 设备".into();
                    continue;
                }
                let ord = gpu_ordinal();
                if ord >= count as usize {
                    last = format!("HIP 设备序号 {ord} 越界（共 {count}）");
                    continue;
                }
                let e = (rt.set_device)(ord as i32);
                if e != HIP_OK {
                    last = format!("hipSetDevice 失败: {}", err(&rt, e));
                    continue;
                }
                let mut prop = vec![0u8; 8192];
                let (name, arch) = if (rt.props)(prop.as_mut_ptr() as *mut c_void, ord as i32) == HIP_OK {
                    let end = prop[..256].iter().position(|&b| b == 0).unwrap_or(256);
                    let name = String::from_utf8_lossy(&prop[..end]).into_owned();
                    let arch = match prop.windows(3).position(|w| w == b"gfx") {
                        Some(pos) => {
                            let mut end = pos + 3;
                            while end < prop.len()
                                && (prop[end].is_ascii_alphanumeric() || prop[end] == b'_')
                            {
                                end += 1;
                            }
                            String::from_utf8_lossy(&prop[pos..end]).into_owned()
                        }
                        None => String::new(),
                    };
                    (name, arch)
                } else {
                    (String::from("HIP device"), String::new())
                };
                let arch = if arch.is_empty() {
                    match std::env::var("MFO_HIP_ARCH") {
                        Ok(a) => a,
                        Err(_) => {
                            last = "无法检测 gfx 架构（设 MFO_HIP_ARCH=gfx1100）".into();
                            continue;
                        }
                    }
                } else {
                    arch
                };
                let code = match compile(&rtc, &inc, &arch) {
                    Ok(c) => c,
                    Err(e) => {
                        last = e;
                        continue;
                    }
                };
                let mut module: Module = std::ptr::null_mut();
                let e = (rt.mod_load)(&mut module, code.as_ptr() as *const c_void);
                if e != HIP_OK || module.is_null() {
                    last = format!("hipModuleLoadData 失败: {}", err(&rt, e));
                    continue;
                }
                crate::gpu::gemm::watchdog_start();
                return Ok(Ctx {
                    _lib: lib,
                    _rtc_lib: rtc_lib,
                    rt,
                    module,
                    kernels: RefCell::new(HashMap::new()),
                    wcache: RefCell::new(HashMap::new()),
                    wbytes: std::cell::Cell::new(0),
                    wc_limit: {
                        let env_mb = std::env::var("MFO_HIP_WCACHE_MB")
                            .ok()
                            .and_then(|v| v.parse::<usize>().ok());
                        match env_mb {
                            Some(mb) => mb.saturating_mul(1024 * 1024),
                            None => {
                                let mut free = 0usize;
                                let mut total = 0usize;
                                let ok = match mem_info {
                                    Some(f) => f(&mut free, &mut total) == HIP_OK && total > 0,
                                    None => false,
                                };
                                if ok {
                                    (free as f64 * 0.8) as usize
                                } else {
                                    512 * 1024 * 1024
                                }
                            }
                        }
                    },
                    free: RefCell::new(Vec::new()),
                    bf16_cache: RefCell::new(Vec::new()),
                    name,
                    arch,
                    blas: load_blas(),
                });
            }
        }
        Err(last)
    }

    fn kernel(&self, name: &'static str) -> Result<Function> {
        if let Some(&f) = self.kernels.borrow().get(name) {
            return Ok(f);
        }
        let c = CString::new(name).map_err(|e| Error::msg(e.to_string()))?;
        let mut f: Function = std::ptr::null_mut();
        unsafe {
            let e = (self.rt.mod_func)(&mut f, self.module, c.as_ptr());
            if e != HIP_OK || f.is_null() {
                return Err(Error::msg(format!(
                    "hipModuleGetFunction {name} 失败: {}",
                    err(&self.rt, e)
                )));
            }
        }
        self.kernels.borrow_mut().insert(name, f);
        Ok(f)
    }

    unsafe fn cached_weight(&self, w: &[f32]) -> Result<*mut c_void> {
        let key = (w.as_ptr() as usize, w.len());
        let gen = crate::gpu::gemm::param_generation();
        if let Some(&(g, b)) = self.wcache.borrow().get(&key) {
            if g == gen {
                return Ok(b);
            }
        }
        let bytes = w.len() * 4;
        if self.wbytes.get() + bytes > self.wc_limit {
            let mut m = self.wcache.borrow_mut();
            for (_, (_, b)) in m.drain() {
                let _ = (self.rt.free)(b);
            }
            self.wbytes.set(0);
        }
        let mut b: *mut c_void = std::ptr::null_mut();
        if (self.rt.malloc)(&mut b, bytes.max(4)) != HIP_OK {
            return Err(Error::msg("hipMalloc 权重失败"));
        }
        let e = (self.rt.memcpy)(b, w.as_ptr() as *const c_void, bytes, MEMCPY_H2D);
        if e != HIP_OK {
            let _ = (self.rt.free)(b);
            return Err(Error::msg("hipMemcpy 权重失败"));
        }
        if let Some((_, old)) = self.wcache.borrow_mut().insert(key, (gen, b)) {
            let _ = (self.rt.free)(old);
        } else {
            self.wbytes.set(self.wbytes.get() + bytes);
        }
        Ok(b)
    }

    unsafe fn buffer(&self, bytes: usize) -> Result<*mut c_void> {
        let bytes = bytes.max(4);
        let pos = {
            let f = self.free.borrow();
            f.iter().position(|(_, sz)| *sz == bytes)
        };
        if let Some(pos) = pos {
            return Ok(self.free.borrow_mut().swap_remove(pos).0);
        }
        let mut p: *mut c_void = std::ptr::null_mut();
        if (self.rt.malloc)(&mut p, bytes) != HIP_OK {
            return Err(Error::msg("hipMalloc 失败"));
        }
        Ok(p)
    }

    unsafe fn release(&self, p: *mut c_void, bytes: usize) {
        let bytes = bytes.max(4);
        let mut f = self.free.borrow_mut();
        if f.len() < 256 {
            f.push((p, bytes));
        } else {
            let _ = (self.rt.free)(p);
        }
    }

    unsafe fn blas_gemm(&self, kind: &'static str, m: usize, n: usize, k: usize,
                        pa: *mut c_void, pb: *mut c_void, pc: *mut c_void, add: bool) -> Option<bool> {
        let blas = self.blas.as_ref()?;
        let (op_a, op_b, lda, ldb, ap, bp) = match kind {
            // ROCm 7.x: HIPBLAS_OP_N = 111, HIPBLAS_OP_T = 112.
            // C_row[m,n] = A_row[m,k] * B_row[n,k]^T  -> op(A)=T, op(B)=N
            "gemm_nt" => (112i32, 111i32, k, k, pb, pa),
            // C_row[m,n] = A_row[m,k] * B_row[k,n]   -> op(A)=N, op(B)=N
            "gemm_nn" => (111i32, 111i32, n, k, pb, pa),
            // C_row[m,n] = A_row[k,m]^T * B_row[k,n] -> op(A)=N, op(B)=T
            "gemm_tn" => (111i32, 112i32, n, m, pb, pa),
            _ => return Some(false),
        };
        let alpha = 1.0f32;
        let beta = if add { 1.0f32 } else { 0.0f32 };
        let t0 = std::time::Instant::now();
        let st = (blas.sgemm)(
            blas.handle,
            op_a,
            op_b,
            n as i32,
            m as i32,
            k as i32,
            &alpha,
            ap as *const c_void,
            lda as i32,
            bp as *const c_void,
            ldb as i32,
            &beta,
            pc as *mut c_void,
            n as i32,
        );
        if std::env::var_os("MFO_GPU_TRACE").is_some() {
            eprintln!(
                "[hip] blas {kind} m={m} n={n} k={k} add={add} status={st} {:?}",
                t0.elapsed()
            );
        }
        if st != 0 {
            eprintln!("[hip] hipBLAS {kind} m={m} n={n} k={k} 失败 status={st}，退回手写 kernel");
        }
        Some(st == 0)
    }

    /// BF16 tensor-core GEMM: A/B are BF16, C is f32 (optional accumulate).
    unsafe fn blas_gemm_bf16(
        &self, kind: &'static str, m: usize, n: usize, k: usize,
        pa: *mut c_void, pb: *mut c_void, pc: *mut c_void, add: bool,
    ) -> Option<bool> {
        let blas = self.blas.as_ref()?;
        let ex = blas.gemm_ex?;
        let (op_a, op_b, lda, ldb, ap, bp) = match kind {
            "gemm_nt" => (112i32, 111i32, k, k, pb, pa),
            "gemm_nn" => (111i32, 111i32, n, k, pb, pa),
            "gemm_tn" => (111i32, 112i32, n, m, pb, pa),
            _ => return Some(false),
        };
        let alpha = 1.0f32;
        let beta = if add { 1.0f32 } else { 0.0f32 };
        let t0 = std::time::Instant::now();
        let st = ex(
            blas.handle, op_a, op_b, n as i32, m as i32, k as i32,
            &alpha as *const f32 as *const c_void,
            ap as *const c_void, 14, lda as i32,
            bp as *const c_void, 14, ldb as i32,
            &beta as *const f32 as *const c_void,
            pc, 0, n as i32, 2, 160,
        );
        if std::env::var_os("MFO_GPU_TRACE").is_some() {
            eprintln!("[hip] gemm_ex(BF16) {kind} m={m} n={n} k={k} add={add} status={st} {:?}", t0.elapsed());
        }
        if st != 0 {
            eprintln!("[hip] hipBLAS gemm_ex(BF16) {kind} m={m} n={n} k={k} 失败 status={st}，回退 FP32");
            return Some(false);
        }
        Some(true)
    }

    /// BF16 GEMM with BF16 output.  On gfx1100 hipBLAS's BF16->F32 path is
    /// ~6x slower than BF16->BF16 (10.6T vs 67T), so callers convert to F32.
    unsafe fn blas_gemm_bf16_c16(
        &self, kind: &'static str, m: usize, n: usize, k: usize,
        pa: *mut c_void, pb: *mut c_void, pc: *mut c_void,
    ) -> Option<bool> {
        let blas = self.blas.as_ref()?;
        let ex = blas.gemm_ex?;
        let (op_a, op_b, lda, ldb, ap, bp) = match kind {
            "gemm_nt" => (112i32, 111i32, k, k, pb, pa),
            "gemm_nn" => (111i32, 111i32, n, k, pb, pa),
            "gemm_tn" => (111i32, 112i32, n, m, pb, pa),
            _ => return Some(false),
        };
        let alpha = 1.0f32;
        let beta = 0.0f32;
        let t0 = std::time::Instant::now();
        let st = ex(
            blas.handle, op_a, op_b, n as i32, m as i32, k as i32,
            &alpha as *const f32 as *const c_void,
            ap as *const c_void, 14, lda as i32,
            bp as *const c_void, 14, ldb as i32,
            &beta as *const f32 as *const c_void,
            pc, 14, n as i32, 2, 160,
        );
        if std::env::var_os("MFO_GPU_TRACE").is_some() {
            eprintln!("[hip] gemm_ex(BF16->BF16) {kind} m={m} n={n} k={k} status={st} {:?}", t0.elapsed());
        }
        if st != 0 {
            eprintln!("[hip] hipBLAS gemm_ex(BF16->BF16) {kind} m={m} n={n} k={k} 失败 status={st}");
            return Some(false);
        }
        Some(true)
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn batched_gemm_bf16_c16(
        &self, op_a: i32, op_b: i32, m: usize, n: usize, k: usize,
        a: *mut c_void, lda: usize, stride_a: usize,
        b: *mut c_void, ldb: usize, stride_b: usize,
        c: *mut c_void, ldc: usize, stride_c: usize, batch: usize,
    ) -> Result<()> {
        let blas = self.blas.as_ref().ok_or_else(|| Error::msg("HIP hipBLAS 未初始化"))?;
        let f = blas.batched_ex.ok_or_else(|| Error::msg("HIP hipBLAS 无 batched Ex"))?;
        let alpha = 1.0f32;
        let beta = 0.0f32;
        let st = f(
            blas.handle, op_a, op_b, m as i32, n as i32, k as i32,
            &alpha as *const f32 as *const c_void,
            a as *const c_void, 14, lda as i32, stride_a as i64,
            b as *const c_void, 14, ldb as i32, stride_b as i64,
            &beta as *const f32 as *const c_void,
            c as *mut c_void, 14, ldc as i32, stride_c as i64,
            batch as i32, 2, 160,
        );
        if st != 0 {
            return Err(Error::msg(format!(
                "hipBLAS batched BF16->BF16 失败 status={st} op=({op_a},{op_b}) m={m} n={n} k={k} lda={lda} ldb={ldb} ldc={ldc} batch={batch}"
            )));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn batched_gemm(
        &self, op_a: i32, op_b: i32, m: usize, n: usize, k: usize,
        a: *mut c_void, lda: usize, stride_a: usize,
        b: *mut c_void, ldb: usize, stride_b: usize,
        c: *mut c_void, ldc: usize, stride_c: usize, batch: usize,
    ) -> Result<()> {
        let blas = self.blas.as_ref().ok_or_else(|| Error::msg("HIP hipBLAS 未初始化"))?;
        let f = blas.batched.ok_or_else(|| Error::msg("HIP hipBLAS 无 batched SGEMM"))?;
        let alpha = 1.0f32;
        let beta = 0.0f32;
        let st = f(
            blas.handle, op_a, op_b, m as i32, n as i32, k as i32,
            &alpha, a as *const c_void, lda as i32, stride_a as i64,
            b as *const c_void, ldb as i32, stride_b as i64,
            &beta, c as *mut c_void, ldc as i32, stride_c as i64, batch as i32,
        );
        if st != 0 {
            return Err(Error::msg(format!(
                "hipBLAS batched SGEMM 失败 status={st} op=({op_a},{op_b}) m={m} n={n} k={k} lda={lda} ldb={ldb} ldc={ldc} stride=({stride_a},{stride_b},{stride_c}) batch={batch}"
            )));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn batched_gemm_bf16(
        &self, op_a: i32, op_b: i32, m: usize, n: usize, k: usize,
        a: *mut c_void, lda: usize, stride_a: usize,
        b: *mut c_void, ldb: usize, stride_b: usize,
        c: *mut c_void, ldc: usize, stride_c: usize, batch: usize,
    ) -> Result<()> {
        let blas = self.blas.as_ref().ok_or_else(|| Error::msg("HIP hipBLAS 未初始化"))?;
        let f = blas.batched_ex.ok_or_else(|| Error::msg("HIP hipBLAS 无 batched Ex"))?;
        let alpha = 1.0f32;
        let beta = 0.0f32;
        let st = f(
            blas.handle, op_a, op_b, m as i32, n as i32, k as i32,
            &alpha as *const f32 as *const c_void,
            a as *const c_void, 14, lda as i32, stride_a as i64,
            b as *const c_void, 14, ldb as i32, stride_b as i64,
            &beta as *const f32 as *const c_void,
            c as *mut c_void, 0, ldc as i32, stride_c as i64,
            batch as i32, 2, 160,
        );
        if st != 0 {
            return Err(Error::msg(format!(
                "hipBLAS batched BF16 失败 status={st} op=({op_a},{op_b}) m={m} n={n} k={k} lda={lda} ldb={ldb} ldc={ldc} batch={batch}"
            )));
        }
        Ok(())
    }

    unsafe fn enqueue(&self, kind: &'static str, m: usize, n: usize, k: usize,
                      pa: *mut c_void, pb: *mut c_void, pc: *mut c_void, add: bool) -> Result<()> {
        if m * n * k >= 1_000_000 {
            if let Some(true) = self.blas_gemm(kind, m, n, k, pa, pb, pc, add) {
                return Ok(());
            }
        }
        let f = self.kernel(kind)?;
        let mut p_m = m as i32;
        let mut p_n = n as i32;
        let mut p_k = k as i32;
        let mut p_add = i32::from(add);
        let mut aa = pa;
        let mut bb = pb;
        let mut cc = pc;
        let mut args: Vec<*mut c_void> = vec![
            &mut p_m as *mut i32 as *mut c_void,
            &mut p_n as *mut i32 as *mut c_void,
            &mut p_k as *mut i32 as *mut c_void,
            &mut aa as *mut *mut c_void as *mut c_void,
            &mut bb as *mut *mut c_void as *mut c_void,
            &mut cc as *mut *mut c_void as *mut c_void,
            &mut p_add as *mut i32 as *mut c_void,
        ];
        let gx = (n.div_ceil(64) * 16) as u32;
        let gy = (m.div_ceil(64) * 16) as u32;
        let e = (self.rt.launch)(
            f, gx, gy, 1, 16, 16, 1, 0,
            std::ptr::null_mut(), args.as_mut_ptr(), std::ptr::null_mut(),
        );
        if e != HIP_OK {
            return Err(Error::msg(format!("hipModuleLaunchKernel 失败: {}", err(&self.rt, e))));
        }
        Ok(())
    }

    fn sync(&self) -> Result<()> {
        let e = unsafe { (self.rt.sync)() };
        if e != HIP_OK {
            return Err(Error::msg(format!("hipDeviceSynchronize 失败: {}", err(&self.rt, e))));
        }
        Ok(())
    }

    /// Batched forward: same x, several weights -> one upload + one sync.
    unsafe fn multi_nt(&self, ws: &[&[f32]], x: &[f32], ys: &mut [&mut [f32]],
                       m: usize, n: usize, k: usize) -> Result<()> {
        crate::gpu::gemm::watchdog_begin("hip_multi_nt");
        let r = (|| {
            let xa = self.buffer(x.len() * 4)?;
            if (self.rt.memcpy)(xa, x.as_ptr() as *const c_void, x.len() * 4, MEMCPY_H2D) != HIP_OK {
                self.release(xa, x.len() * 4);
                return Err(Error::msg("hipMemcpy multi x 失败"));
            }
            let mut outs: Vec<(*mut c_void, usize)> = Vec::new();
            for (w, y) in ws.iter().zip(ys.iter_mut()) {
                let wb = match self.cached_weight(w) {
                    Ok(p) => p,
                    Err(e) => {
                        self.release(xa, x.len() * 4);
                        for (p, b) in outs { self.release(p, b); }
                        return Err(e);
                    }
                };
                let yb = self.buffer(y.len() * 4)?;
                if let Err(e) = self.enqueue("gemm_nt", m, n, k, xa, wb, yb, false) {
                    self.release(yb, y.len() * 4);
                    self.release(xa, x.len() * 4);
                    for (p, b) in outs { self.release(p, b); }
                    return Err(e);
                }
                outs.push((yb, y.len() * 4));
            }
            self.sync()?;
            for ((yb, _), y) in outs.iter().zip(ys.iter_mut()) {
                let e = (self.rt.memcpy)(y.as_mut_ptr() as *mut c_void, *yb, y.len() * 4, MEMCPY_D2H);
                if e != HIP_OK { return Err(Error::msg("hipMemcpy multi D2H 失败")); }
            }
            for (p, b) in outs { self.release(p, b); }
            self.release(xa, x.len() * 4);
            Ok(())
        })();
        crate::gpu::gemm::watchdog_end();
        r
    }

    /// Batched weight grads: same x, several (dy, gw) -> one upload + one sync.
    unsafe fn multi_tn(&self, gws: &mut [&mut [f32]], dys: &[&[f32]], x: &[f32],
                       m: usize, n: usize, k: usize, add: bool) -> Result<()> {
        crate::gpu::gemm::watchdog_begin("hip_multi_tn");
        let r = (|| {
            let xb = self.buffer(x.len() * 4)?;
            if (self.rt.memcpy)(xb, x.as_ptr() as *const c_void, x.len() * 4, MEMCPY_H2D) != HIP_OK {
                self.release(xb, x.len() * 4);
                return Err(Error::msg("hipMemcpy multi x 失败"));
            }
            let mut outs: Vec<(*mut c_void, usize, *mut c_void, usize)> = Vec::new();
            for (dy, gw) in dys.iter().zip(gws.iter_mut()) {
                let da = self.buffer(dy.len() * 4)?;
                let cb = self.buffer(gw.len() * 4)?;
                if (self.rt.memcpy)(da, dy.as_ptr() as *const c_void, dy.len() * 4, MEMCPY_H2D) != HIP_OK {
                    self.release(da, dy.len() * 4); self.release(cb, gw.len() * 4);
                    self.release(xb, x.len() * 4);
                    for (da, db, cb, cbb) in outs { self.release(da, db); self.release(cb, cbb); }
                    return Err(Error::msg("hipMemcpy multi dy 失败"));
                }
                if add && (self.rt.memcpy)(cb, gw.as_ptr() as *const c_void, gw.len() * 4, MEMCPY_H2D) != HIP_OK {
                    self.release(da, dy.len() * 4); self.release(cb, gw.len() * 4);
                    self.release(xb, x.len() * 4);
                    for (da, db, cb, cbb) in outs { self.release(da, db); self.release(cb, cbb); }
                    return Err(Error::msg("hipMemcpy multi gw 失败"));
                }
                if let Err(e) = self.enqueue("gemm_tn", m, n, k, da, xb, cb, add) {
                    self.release(da, dy.len() * 4); self.release(cb, gw.len() * 4);
                    self.release(xb, x.len() * 4);
                    for (da, db, cb, cbb) in outs { self.release(da, db); self.release(cb, cbb); }
                    return Err(e);
                }
                outs.push((da, dy.len() * 4, cb, gw.len() * 4));
            }
            self.sync()?;
            for ((_, _, cb, _), gw) in outs.iter().zip(gws.iter_mut()) {
                let e = (self.rt.memcpy)(gw.as_mut_ptr() as *mut c_void, *cb, gw.len() * 4, MEMCPY_D2H);
                if e != HIP_OK { return Err(Error::msg("hipMemcpy multi gw D2H 失败")); }
            }
            for (da, db, cb, cbb) in outs {
                self.release(da, db); self.release(cb, cbb);
            }
            self.release(xb, x.len() * 4);
            Ok(())
        })();
        crate::gpu::gemm::watchdog_end();
        r
    }

    fn gemm(
        &self,
        kind: &'static str,
        m: usize,
        n: usize,
        k: usize,
        a: &[f32],
        b: &[f32],
        c: &mut [f32],
        add: bool,
        weight_b: bool,
    ) -> Result<()> {
        crate::gpu::gemm::watchdog_begin("hip_gemm");
        let r = self.gemm_inner(kind, m, n, k, a, b, c, add, weight_b);
        crate::gpu::gemm::watchdog_end();
        r
    }

    fn gemm_inner(
        &self,
        kind: &'static str,
        m: usize,
        n: usize,
        k: usize,
        a: &[f32],
        b: &[f32],
        c: &mut [f32],
        add: bool,
        weight_b: bool,
    ) -> Result<()> {
        let f = self.kernel(kind)?;
        unsafe {
            let mut pa: *mut c_void = std::ptr::null_mut();
            let mut pb: *mut c_void = std::ptr::null_mut();
            let mut pc: *mut c_void = std::ptr::null_mut();
            let bytes_a = a.len() * 4;
            let bytes_b = b.len() * 4;
            let bytes_c = c.len() * 4;
            if (self.rt.malloc)(&mut pa, bytes_a.max(4)) != HIP_OK {
                return Err(Error::msg("hipMalloc A 失败"));
            }
            let cached_b = if weight_b {
                match self.cached_weight(b) {
                    Ok(p) => {
                        pb = p;
                        true
                    }
                    Err(e) => {
                        let _ = (self.rt.free)(pa);
                        return Err(e);
                    }
                }
            } else {
                false
            };
            if !cached_b && (self.rt.malloc)(&mut pb, bytes_b.max(4)) != HIP_OK {
                let _ = (self.rt.free)(pa);
                return Err(Error::msg("hipMalloc B 失败"));
            }
            if (self.rt.malloc)(&mut pc, bytes_c.max(4)) != HIP_OK {
                let _ = (self.rt.free)(pa);
                if !cached_b {
                    let _ = (self.rt.free)(pb);
                }
                return Err(Error::msg("hipMalloc C 失败"));
            }
            let (pa_base, pb_base, pc_base) = (pa, pb, pc);
            let cleanup = move |rt: &Runtime| {
                let _ = (rt.free)(pa_base);
                if !cached_b {
                    let _ = (rt.free)(pb_base);
                }
                let _ = (rt.free)(pc_base);
            };
            if (self.rt.memcpy)(pa, a.as_ptr() as *const c_void, bytes_a, MEMCPY_H2D) != HIP_OK
                || (!cached_b
                    && (self.rt.memcpy)(pb, b.as_ptr() as *const c_void, bytes_b, MEMCPY_H2D)
                        != HIP_OK)
                || (add
                    && (self.rt.memcpy)(pc, c.as_ptr() as *const c_void, bytes_c, MEMCPY_H2D)
                        != HIP_OK)
            {
                let _ = (self.rt.free)(pa);
                if !cached_b {
                    let _ = (self.rt.free)(pb);
                }
                let _ = (self.rt.free)(pc);
                return Err(Error::msg("hipMemcpy H2D 失败"));
            }
            let mut p_m = m as i32;
            let mut p_n = n as i32;
            let mut p_k = k as i32;
            let mut p_add = i32::from(add);
            let mut args: Vec<*mut c_void> = vec![
                &mut p_m as *mut i32 as *mut c_void,
                &mut p_n as *mut i32 as *mut c_void,
                &mut p_k as *mut i32 as *mut c_void,
                &mut pa as *mut *mut c_void as *mut c_void,
                &mut pb as *mut *mut c_void as *mut c_void,
                &mut pc as *mut *mut c_void as *mut c_void,
                &mut p_add as *mut i32 as *mut c_void,
            ];
            let gx = (n.div_ceil(64) * 16) as u32;
            let gy = (m.div_ceil(64) * 16) as u32;
            let e = (self.rt.launch)(
                f,
                gx,
                gy,
                1,
                16,
                16,
                1,
                0,
                std::ptr::null_mut(),
                args.as_mut_ptr(),
                std::ptr::null_mut(),
            );
            if e != HIP_OK {
                cleanup(&self.rt);
                return Err(Error::msg(format!("hipModuleLaunchKernel 失败: {}", err(&self.rt, e))));
            }
            let e = (self.rt.sync)();
            if e != HIP_OK {
                cleanup(&self.rt);
                return Err(Error::msg(format!("hipDeviceSynchronize 失败: {}", err(&self.rt, e))));
            }
            let e = (self.rt.memcpy)(c.as_mut_ptr() as *mut c_void, pc, bytes_c, MEMCPY_D2H);
            cleanup(&self.rt);
            if e != HIP_OK {
                return Err(Error::msg("hipMemcpy D2H 失败"));
            }
        }
        if !c.iter().all(|v| v.is_finite()) {
            return Err(Error::msg("HIP GEMM 输出非有限"));
        }
        Ok(())
    }
}

fn compile(rtc: &Rtc, inc: &str, arch: &str) -> std::result::Result<Vec<u8>, String> {
    unsafe {
        let src = CString::new(SRC).map_err(|e| e.to_string())?;
        let name = CString::new("microforge_hip.cpp").unwrap();
        let mut prog: RtcProgram = std::ptr::null_mut();
        if (rtc.create)(
            &mut prog,
            src.as_ptr(),
            name.as_ptr(),
            0,
            std::ptr::null(),
            std::ptr::null(),
        ) != RTC_OK
        {
            return Err("hiprtcCreateProgram 失败".into());
        }
        let opts = [
            "--std=c++17".to_string(),
            format!("-I{inc}"),
            "-D__HIP_PLATFORM_AMD__".to_string(),
            format!("--offload-arch={arch}"),
        ];
        let opt_c: Vec<CString> = opts.iter().map(|o| CString::new(o.as_str()).unwrap()).collect();
        let opt_p: Vec<*const c_char> = opt_c.iter().map(|o| o.as_ptr()).collect();
        let rc = (rtc.compile)(prog, opt_p.len() as i32, opt_p.as_ptr());
        if rc != RTC_OK {
            let mut sz = 0usize;
            let _ = (rtc.log_size)(prog, &mut sz);
            let mut log = vec![0u8; sz.max(1)];
            let _ = (rtc.log)(prog, log.as_mut_ptr() as *mut c_char);
            let _ = (rtc.destroy)(&mut prog);
            return Err(format!(
                "hiprtc 编译失败 (arch={arch}): {}",
                String::from_utf8_lossy(&log).trim()
            ));
        }
        let mut sz = 0usize;
        if (rtc.code_size)(prog, &mut sz) != RTC_OK || sz == 0 {
            let _ = (rtc.destroy)(&mut prog);
            return Err("hiprtcGetCodeSize 失败".into());
        }
        let mut code = vec![0u8; sz];
        if (rtc.code)(prog, code.as_mut_ptr() as *mut c_char) != RTC_OK {
            let _ = (rtc.destroy)(&mut prog);
            return Err("hiprtcGetCode 失败".into());
        }
        let _ = (rtc.destroy)(&mut prog);
        Ok(code)
    }
}

static GLOBAL: OnceLock<Mutex<Option<Ctx>>> = OnceLock::new();
static ENABLED: OnceLock<bool> = OnceLock::new();
static PROBE: OnceLock<std::result::Result<String, String>> = OnceLock::new();

fn global() -> &'static Mutex<Option<Ctx>> {
    GLOBAL.get_or_init(|| Mutex::new(None))
}

fn requested() -> bool {
    match std::env::var("MFO_GPU_BACKEND") {
        Ok(v) => v.eq_ignore_ascii_case("hip") || v.eq_ignore_ascii_case("rocm"),
        Err(_) => false,
    }
}

pub(crate) fn enabled() -> bool {
    *ENABLED.get_or_init(|| {
        if !requested() {
            return false;
        }
        match Ctx::open() {
            Ok(c) => {
                eprintln!("HIP 后端: {} ({})", c.name, c.arch);
                *global().lock().unwrap() = Some(c);
                true
            }
            Err(e) => {
                eprintln!("HIP 后端不可用: {e}");
                false
            }
        }
    })
}

fn with_ctx<R>(f: impl FnOnce(&Ctx) -> Result<R>) -> Option<Result<R>> {
    let mut g = global().lock().ok()?;
    let c = g.as_mut()?;
    Some(f(c))
}

fn cpu_gemm_nt(m: usize, n: usize, k: usize, a: &[f32], b: &[f32], c: &mut [f32]) {
    for row in 0..m {
        for col in 0..n {
            let mut s = 0.0f32;
            for t in 0..k {
                s += a[row * k + t] * b[col * k + t];
            }
            c[row * n + col] = s;
        }
    }
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

/// Standalone self-check used by `mforge hip-check`.
pub(crate) fn gpu_check() -> std::result::Result<String, String> {
    let ctx = Ctx::open()?;
    gpu_check_ctx(&ctx)
}

fn resident_selftest(ctx: &Ctx) -> std::result::Result<String, String> {
    unsafe {
        let n = 257usize;
        let base: Vec<f32> = (0..n).map(|i| (i as f32 * 0.01) - 1.0).collect();
        let grad: Vec<f32> = (0..n).map(|i| ((i * 7 + 3) % 11) as f32 * 0.01).collect();
        let mut w: *mut c_void = std::ptr::null_mut();
        let mut g: *mut c_void = std::ptr::null_mut();
        let mut m: *mut c_void = std::ptr::null_mut();
        let mut v: *mut c_void = std::ptr::null_mut();
        let bytes = n * 4;
        for p in [&mut w, &mut g, &mut m, &mut v] {
            if (ctx.rt.malloc)(p, bytes) != HIP_OK {
                return Err("常驻自检: hipMalloc 失败".into());
            }
        }
        if (ctx.rt.memcpy)(w, base.as_ptr() as *const c_void, bytes, MEMCPY_H2D) != HIP_OK
            || (ctx.rt.memcpy)(g, grad.as_ptr() as *const c_void, bytes, MEMCPY_H2D) != HIP_OK
        {
            return Err("常驻自检: 上传失败".into());
        }
        ctx.dev_zero(m, n).map_err(|e| e.to_string())?;
        ctx.dev_zero(v, n).map_err(|e| e.to_string())?;
        let lr = 0.003f32;
        let wd = 0.1f32;
        let (b1, b2, eps) = (0.9f32, 0.999f32, 1e-8f32);
        let t = 1u64;
        let bc1 = 1.0 - b1.powi(t as i32);
        let bc2 = 1.0 - b2.powi(t as i32);
        let rt = RTensor { w, g, m, v, wb: std::ptr::null_mut(), len: n, off: 0 };
        ctx.dev_adamw(&rt, lr, wd, b1, b2, eps, bc1, bc2, 1.0, 1.0)
            .map_err(|e| e.to_string())?;
        ctx.sync().map_err(|e| e.to_string())?;
        let mut got = vec![0.0f32; n];
        if (ctx.rt.memcpy)(got.as_mut_ptr() as *mut c_void, w, bytes, MEMCPY_D2H) != HIP_OK {
            return Err("常驻自检: 下载失败".into());
        }
        let mut maxe = 0.0f32;
        for i in 0..n {
            let gi = grad[i];
            let mi = (1.0 - b1) * gi;
            let vi = (1.0 - b2) * gi * gi;
            let mh = mi / bc1;
            let vh = vi / bc2;
            let expect = base[i] - lr * (mh / (vh.sqrt() + eps) + wd * base[i]);
            maxe = maxe.max((got[i] - expect).abs());
        }
        for p in [w, g, m, v] {
            let _ = (ctx.rt.free)(p);
        }
        if maxe > 2e-5 {
            return Err(format!("常驻 AdamW 误差过大: {maxe:.3e}"));
        }
        Ok(format!("常驻 kernel 自检: AdamW 误差 {maxe:.3e}\n"))
    }
}

/// Diagnostic only: verify hipBLAS BF16 `gemm_ex` on this GPU.  Failure is
/// reported, not fatal, so `MFO_HIP_BF16=0` remains usable on unsupported GPUs.
unsafe fn bf16_selftest(ctx: &Ctx) -> String {
    let (m, n, k) = (128usize, 96usize, 64usize);
    let a: Vec<f32> = (0..m * k).map(|i| ((i * 7 + 3) % 17) as f32 * 0.1 - 0.8).collect();
    let b: Vec<f32> = (0..n * k).map(|i| ((i * 5 + 1) % 13) as f32 * 0.1 - 0.6).collect();
    let ab: Vec<u16> = a.iter().map(|&x| f32_to_bf16(x)).collect();
    let bb: Vec<u16> = b.iter().map(|&x| f32_to_bf16(x)).collect();
    let ab_bytes = ab.len() * 2;
    let bb_bytes = bb.len() * 2;
    let c_bytes = m * n * 4;
    let pa = match ctx.buffer(ab_bytes) { Ok(p) => p, Err(e) => return format!("BF16 gemm_ex: 分配失败 {e}\n") };
    let pb = match ctx.buffer(bb_bytes) { Ok(p) => p, Err(_) => { ctx.release(pa, ab_bytes); return "BF16 gemm_ex: 分配失败\n".into(); } };
    let pc = match ctx.buffer(c_bytes) { Ok(p) => p, Err(_) => { ctx.release(pa, ab_bytes); ctx.release(pb, bb_bytes); return "BF16 gemm_ex: 分配失败\n".into(); } };
    let ok_up = (ctx.rt.memcpy)(pa, ab.as_ptr() as *const c_void, ab_bytes, MEMCPY_H2D) == HIP_OK
        && (ctx.rt.memcpy)(pb, bb.as_ptr() as *const c_void, bb_bytes, MEMCPY_H2D) == HIP_OK;
    if !ok_up {
        ctx.release(pa, ab_bytes); ctx.release(pb, bb_bytes); ctx.release(pc, c_bytes);
        return "BF16 gemm_ex: 上传失败\n".into();
    }
    let mut out = String::new();
    match ctx.blas_gemm_bf16("gemm_nt", m, n, k, pa, pb, pc, false) {
        Some(true) => {
            let _ = ctx.sync();
            let mut got = vec![0.0f32; m * n];
            if (ctx.rt.memcpy)(got.as_mut_ptr() as *mut c_void, pc, c_bytes, MEMCPY_D2H) == HIP_OK {
                let mut r = vec![0.0f32; m * n];
                for row in 0..m {
                    for col in 0..n {
                        let mut sum = 0.0f32;
                        for t in 0..k {
                            sum += bf16_to_f32(ab[row * k + t]) * bf16_to_f32(bb[col * k + t]);
                        }
                        r[row * n + col] = sum;
                    }
                }
                let e = max_diff(&got, &r);
                out.push_str(&format!("BF16 gemm_ex (gemm_nt) 误差 {e:.3e}\n"));
            } else {
                out.push_str("BF16 gemm_ex: 下载失败\n");
            }
        }
        Some(false) => out.push_str("BF16 gemm_ex: GPU 不支持/调用失败\n"),
        None => out.push_str("BF16 gemm_ex: 无 gemm_ex 符号\n"),
    }
    ctx.release(pa, ab_bytes);
    ctx.release(pb, bb_bytes);
    ctx.release(pc, c_bytes);
    out
}

fn gpu_check_ctx(ctx: &Ctx) -> std::result::Result<String, String> {
    let mut out = String::new();
    out.push_str(&format!("HIP 设备: {} ({})\n", ctx.name, ctx.arch));
    let shapes = [
        (37usize, 53usize, 29usize),
        (512, 320, 128),
        (512, 128, 320),
        (64, 320, 512),
    ];
    for &(m, n, k) in &shapes {
        let a: Vec<f32> = (0..m * k).map(|i| ((i * 7 + 3) % 17) as f32 * 0.1 - 0.8).collect();
        let b: Vec<f32> = (0..n * k).map(|i| ((i * 5 + 1) % 13) as f32 * 0.1 - 0.6).collect();
        let mut c = vec![0.0f32; m * n];
        ctx.gemm("gemm_nt", m, n, k, &a, &b, &mut c, false, false)
            .map_err(|e| format!("gemm_nt {m}x{n}x{k} 失败: {e}"))?;
        let mut r = vec![0.0f32; m * n];
        cpu_gemm_nt(m, n, k, &a, &b, &mut r);
        let e = max_diff(&c, &r);
        out.push_str(&format!("gemm_nt {m}x{n}x{k} 误差 {e:.3e}\n"));
        if e > 2e-2 * (1.0 + r.iter().fold(0.0f32, |m, v| m.max(v.abs()))) {
            return Err(format!("gemm_nt {m}x{n}x{k} 误差过大: {e}"));
        }
    }
    // nn / tn layouts with training-like shapes.
    let (m, n, k) = (512usize, 128usize, 320usize);
    let a: Vec<f32> = (0..m * k).map(|i| ((i * 3 + 1) % 19) as f32 * 0.05 - 0.4).collect();
    let b: Vec<f32> = (0..k * n).map(|i| ((i * 11 + 5) % 17) as f32 * 0.05 - 0.3).collect();
    let mut c = vec![0.0f32; m * n];
    ctx.gemm("gemm_nn", m, n, k, &a, &b, &mut c, false, false)
        .map_err(|e| format!("gemm_nn 失败: {e}"))?;
    let mut r = vec![0.0f32; m * n];
    for row in 0..m {
        for col in 0..n {
            let mut s = 0.0f32;
            for t in 0..k {
                s += a[row * k + t] * b[t * n + col];
            }
            r[row * n + col] = s;
        }
    }
    let e = max_diff(&c, &r);
    out.push_str(&format!("gemm_nn 误差 {e:.3e}\n"));
    if e > 2e-2 * (1.0 + r.iter().fold(0.0f32, |m, v| m.max(v.abs()))) {
        return Err(format!("gemm_nn 误差过大: {e}"));
    }
    let (m, n, k) = (320usize, 128usize, 512usize);
    let a: Vec<f32> = (0..k * m).map(|i| ((i * 13 + 7) % 23) as f32 * 0.05 - 0.5).collect();
    let b: Vec<f32> = (0..k * n).map(|i| ((i * 17 + 9) % 29) as f32 * 0.05 - 0.4).collect();
    let mut c = vec![0.0f32; m * n];
    ctx.gemm("gemm_tn", m, n, k, &a, &b, &mut c, false, false)
        .map_err(|e| format!("gemm_tn 失败: {e}"))?;
    let mut r = vec![0.0f32; m * n];
    for row in 0..m {
        for col in 0..n {
            let mut s = 0.0f32;
            for t in 0..k {
                s += a[t * m + row] * b[t * n + col];
            }
            r[row * n + col] = s;
        }
    }
    let e = max_diff(&c, &r);
    out.push_str(&format!("gemm_tn 误差 {e:.3e}\n"));
    if e > 2e-2 * (1.0 + r.iter().fold(0.0f32, |m, v| m.max(v.abs()))) {
        return Err(format!("gemm_tn 误差过大: {e}"));
    }
    let resident_msg = resident_selftest(ctx)?;
    out.push_str(&resident_msg);
    out.push_str(&unsafe { bf16_selftest(ctx) });
    let attn_msg = attention_selftest(ctx)?;
    out.push_str(&attn_msg);
    let ce_msg = ce_selftest(ctx)?;
    out.push_str(&ce_msg);
    // Weight-cache path (used by forward/backward-x in training).
    let (wm, wn, wk) = (512usize, 320usize, 128usize);
    let wa: Vec<f32> = (0..wm * wk).map(|i| ((i * 3 + 1) % 11) as f32 * 0.02 - 0.1).collect();
    let ww: Vec<f32> = (0..wn * wk).map(|i| ((i * 7 + 5) % 13) as f32 * 0.02 - 0.1).collect();
    let mut wy = vec![0.0f32; wm * wn];
    ctx.gemm("gemm_nt", wm, wn, wk, &wa, &ww, &mut wy, false, true)
        .map_err(|e| format!("weight-cache gemm_nt 失败: {e}"))?;
    crate::gpu::gemm::bump_param_generation();
    ctx.gemm("gemm_nt", wm, wn, wk, &wa, &ww, &mut wy, false, true)
        .map_err(|e| format!("weight-cache gemm_nt(step2) 失败: {e}"))?;
    out.push_str("weight-cache gemm 完成\n");

    // Batched multi-GEMM paths (used when MFO_GPU_MULTI=1).
    let (mm, mn, mk) = (128usize, 96usize, 64usize);
    let mx: Vec<f32> = (0..mm * mk).map(|i| ((i * 3 + 2) % 13) as f32 * 0.05 - 0.3).collect();
    let mw1: Vec<f32> = (0..mn * mk).map(|i| ((i * 5 + 1) % 17) as f32 * 0.05 - 0.2).collect();
    let mw2: Vec<f32> = (0..mn * mk).map(|i| ((i * 7 + 4) % 19) as f32 * 0.05 - 0.25).collect();
    let mut my1 = vec![0.0f32; mm * mn];
    let mut my2 = vec![0.0f32; mm * mn];
    unsafe {
        ctx.multi_nt(&[&mw1, &mw2], &mx, &mut [&mut my1, &mut my2], mm, mn, mk)
            .map_err(|e| format!("multi_nt 失败: {e}"))?;
    }
    let mut mr1 = vec![0.0f32; mm * mn];
    let mut mr2 = vec![0.0f32; mm * mn];
    cpu_gemm_nt(mm, mn, mk, &mx, &mw1, &mut mr1);
    cpu_gemm_nt(mm, mn, mk, &mx, &mw2, &mut mr2);
    let e1 = max_diff(&my1, &mr1).max(max_diff(&my2, &mr2));
    out.push_str(&format!("multi_nt 误差 {e1:.3e}\n"));
    if e1 > 2e-2 * (1.0 + mr1.iter().fold(0.0f32, |m, v| m.max(v.abs()))) {
        return Err(format!("multi_nt 误差过大: {e1}"));
    }
    let (tm, tn, tk) = (96usize, 64usize, 128usize);
    let tdy1: Vec<f32> = (0..tk * tm).map(|i| ((i * 3 + 1) % 11) as f32 * 0.05).collect();
    let tdy2: Vec<f32> = (0..tk * tm).map(|i| ((i * 7 + 2) % 13) as f32 * 0.05).collect();
    let tx: Vec<f32> = (0..tk * tn).map(|i| ((i * 5 + 3) % 17) as f32 * 0.05).collect();
    let mut tg1 = vec![0.0f32; tm * tn];
    let mut tg2 = vec![0.0f32; tm * tn];
    unsafe {
        ctx.multi_tn(&mut [&mut tg1, &mut tg2], &[&tdy1, &tdy2], &tx, tm, tn, tk, false)
            .map_err(|e| format!("multi_tn 失败: {e}"))?;
    }
    let mut tr1 = vec![0.0f32; tm * tn];
    let mut tr2 = vec![0.0f32; tm * tn];
    for row in 0..tm {
        for col in 0..tn {
            let mut s1 = 0.0f32;
            let mut s2 = 0.0f32;
            for t in 0..tk {
                s1 += tdy1[t * tm + row] * tx[t * tn + col];
                s2 += tdy2[t * tm + row] * tx[t * tn + col];
            }
            tr1[row * tn + col] = s1;
            tr2[row * tn + col] = s2;
        }
    }
    let e2 = max_diff(&tg1, &tr1).max(max_diff(&tg2, &tr2));
    out.push_str(&format!("multi_tn 误差 {e2:.3e}\n"));
    if e2 > 2e-2 * (1.0 + tr1.iter().fold(0.0f32, |m, v| m.max(v.abs()))) {
        return Err(format!("multi_tn 误差过大: {e2}"));
    }
    Ok(format!("{out}HIP GEMM kernel 编译并执行成功"))
}

/// Cached probe used by the transformer GPU path.
pub(crate) fn probe_ok() -> bool {
    match PROBE.get_or_init(|| {
        let mut g = match global().lock() {
            Ok(g) => g,
            Err(_) => return Err("HIP 全局锁失败".to_string()),
        };
        match g.as_mut() {
            Some(c) => gpu_check_ctx(c),
            None => Err("HIP context 未初始化".to_string()),
        }
    }) {
        Ok(_) => true,
        Err(e) => {
            eprintln!("HIP 自检失败: {e}");
            false
        }
    }
}

/// Backward GEMM backend policy:
/// * `MFO_HIP_BWD=gpu`  -> always HIP
/// * `MFO_HIP_BWD=cpu`  -> always CPU
/// * `MFO_HIP_BWD=auto` (default) -> HIP only when the GEMM is large enough to
///   amortise the host<->device copies (small dW/dX are faster on CPU).
#[allow(dead_code)]
pub(crate) fn bwd_allowed_pub(n: usize, o: usize, i: usize) -> bool {
    hip_bwd_allowed(n, o, i)
}

fn hip_bwd_allowed(n: usize, o: usize, i: usize) -> bool {
    let allow = match std::env::var("MFO_HIP_BWD").as_deref() {
        Ok("gpu") => true,
        Ok("cpu") => false,
        _ => (n as u128) * (o as u128) * (i as u128) >= 2_000_000_000,
    };
    if std::env::var_os("MFO_GPU_TRACE").is_some() {
        eprintln!(
            "[hip] bwd {} (n={n} o={o} i={i}, n*o*i={})",
            if allow { "HIP" } else { "CPU" },
            (n as u128) * (o as u128) * (i as u128)
        );
    }
    allow
}

pub(crate) fn linear_fwd_multi(
    ws: &[&[f32]], x: &[f32], ys: &mut [&mut [f32]], n: usize, o: usize, i: usize,
) -> bool {
    if resident_requested() {
        for (w, y) in ws.iter().zip(ys.iter_mut()) {
            if !linear_fwd(w, x, y, n, o, i) { return false; }
        }
        return true;
    }
    if std::env::var_os("MFO_GPU_TRACE").is_some() { eprintln!("[hip] linear_fwd_multi {n}x{o}x{i}"); }
    if !enabled() || !probe_ok() || ws.is_empty() || ws.len() != ys.len() { return false; }
    with_ctx(|c| unsafe { c.multi_nt(ws, x, ys, n, o, i) }).is_some_and(|r| r.is_ok())
}

pub(crate) fn linear_bwd_w_multi(
    gws: &mut [&mut [f32]], dys: &[&[f32]], x: &[f32], n: usize, o: usize, i: usize,
) -> bool {
    if resident_requested() {
        for (gw, dy) in gws.iter_mut().zip(dys.iter()) {
            if !linear_bwd_w(gw, dy, x, n, o, i) { return false; }
        }
        return true;
    }
    if std::env::var_os("MFO_GPU_TRACE").is_some() { eprintln!("[hip] linear_bwd_w_multi {n}x{o}x{i}"); }
    if std::env::var("MFO_HIP_BWD_W").map(|v| v == "0").unwrap_or(false) { return false; }
    if !hip_bwd_allowed(n, o, i) { return false; }
    if !enabled() || !probe_ok() || gws.is_empty() || gws.len() != dys.len() { return false; }
    let add = !crate::transformer::fresh_grads();
    with_ctx(|c| unsafe { c.multi_tn(gws, dys, x, o, i, n, add) }).is_some_and(|r| r.is_ok())
}

pub(crate) fn linear_fwd(w: &[f32], x: &[f32], y: &mut [f32], n: usize, o: usize, i: usize) -> bool {
    if std::env::var("MFO_HIP_FWD").map(|v| v == "0").unwrap_or(false) { return false; }
    if resident_requested() {
        if let Some(bdev) = resident_weight_ptr(w) {
            if !enabled() || !probe_ok() { return false; }
            let r = with_ctx(|c| unsafe { c.gemm_a_dev_b("gemm_nt", n, o, i, x, bdev, y, false) });
            return r.and_then(|x| x.ok()).is_some();
        }
    }
    if std::env::var_os("MFO_GPU_TRACE").is_some() { eprintln!("[hip] linear_fwd {n}x{o}x{i}"); }
    if !enabled() || !probe_ok() {
        return false;
    }
    with_ctx(|c| c.gemm("gemm_nt", n, o, i, x, w, y, false, true)).is_some_and(|r| r.is_ok())
}

pub(crate) fn linear_bwd_x(w: &[f32], dy: &[f32], dx: &mut [f32], n: usize, o: usize, i: usize) -> bool {
    if resident_requested() {
        if let Some(bdev) = resident_weight_ptr(w) {
            if !enabled() || !probe_ok() {
                eprintln!("显存常驻模式：HIP 不可用，拒绝 CPU 回退以免读到过期 host 权重");
                std::process::exit(2);
            }
            let r = with_ctx(|c| unsafe { c.gemm_a_dev_b("gemm_nn", n, i, o, dy, bdev, dx, false) });
            if r.and_then(|x| x.ok()).is_some() {
                return true;
            }
            eprintln!("显存常驻模式：bwd_x HIP 失败，退出避免错误训练");
            std::process::exit(2);
        }
    }
    if std::env::var("MFO_HIP_BWD_X").map(|v| v == "0").unwrap_or(false) { return false; }
    if !hip_bwd_allowed(n, o, i) { return false; }
    if std::env::var_os("MFO_GPU_TRACE").is_some() { eprintln!("[hip] linear_bwd_x {n}x{o}x{i}"); }
    if !enabled() || !probe_ok() {
        return false;
    }
    with_ctx(|c| c.gemm("gemm_nn", n, i, o, dy, w, dx, false, true)).is_some_and(|r| r.is_ok())
}

pub(crate) fn linear_bwd_w(gw: &mut [f32], dy: &[f32], x: &[f32], n: usize, o: usize, i: usize) -> bool {
    if resident_requested() {
        if let Some(cdev) = resident_grad_ptr(gw) {
            if !enabled() || !probe_ok() {
                eprintln!("显存常驻模式：HIP 不可用，拒绝 CPU 回退");
                std::process::exit(2);
            }
            let r = with_ctx(|c| unsafe { c.gemm_dev_c("gemm_tn", o, i, n, dy, x, cdev, true) });
            if r.and_then(|x| x.ok()).is_some() {
                return true;
            }
            eprintln!("显存常驻模式：bwd_w HIP 失败，退出避免错误训练");
            std::process::exit(2);
        }
    }
    if std::env::var("MFO_HIP_BWD_W").map(|v| v == "0").unwrap_or(false) { return false; }
    if !hip_bwd_allowed(n, o, i) { return false; }
    if std::env::var_os("MFO_GPU_TRACE").is_some() { eprintln!("[hip] linear_bwd_w {n}x{o}x{i}"); }
    if !enabled() || !probe_ok() {
        return false;
    }
    let add = !crate::transformer::fresh_grads();
    with_ctx(|c| c.gemm("gemm_tn", o, i, n, dy, x, gw, add, false)).is_some_and(|r| r.is_ok())
}

// ---------------------------------------------------------------------------
// Device-resident training: parameters, gradients and AdamW state live in VRAM.
// ---------------------------------------------------------------------------

struct RTensor {
    w: *mut c_void,
    g: *mut c_void,
    m: *mut c_void,
    v: *mut c_void,
    wb: *mut c_void,
    len: usize,
    off: usize,
}

struct Resident {
    tensors: Vec<RTensor>,
    by_param: HashMap<(usize, usize), usize>,
    by_grad: HashMap<(usize, usize), usize>,
    by_wdev: HashMap<usize, usize>,
    scalar: *mut c_void,
    m_bf16: bool,
}

unsafe impl Send for Resident {}
unsafe impl Sync for Resident {}

static RESIDENT: OnceLock<Mutex<Option<Resident>>> = OnceLock::new();

fn res_global() -> &'static Mutex<Option<Resident>> {
    RESIDENT.get_or_init(|| Mutex::new(None))
}

pub(crate) fn resident_requested() -> bool {
    std::env::var("MFO_GPU_RESIDENT")
        .map(|v| v != "0")
        .unwrap_or(false)
}

impl Ctx {
    unsafe fn launch_raw(
        &self,
        name: &'static str,
        args: &mut [*mut c_void],
        grid: u32,
        block: u32,
    ) -> Result<()> {
        let f = self.kernel(name)?;
        let e = (self.rt.launch)(
            f,
            grid.max(1),
            1,
            1,
            block,
            1,
            1,
            0,
            std::ptr::null_mut(),
            args.as_mut_ptr(),
            std::ptr::null_mut(),
        );
        if e != HIP_OK {
            return Err(Error::msg(format!(
                "hip launch {name} 失败: {}",
                err(&self.rt, e)
            )));
        }
        Ok(())
    }

    unsafe fn dev_zero(&self, p: *mut c_void, len: usize) -> Result<()> {
        self.dev_zero_async(p, len)?;
        self.sync()
    }


    #[allow(clippy::too_many_arguments)]
    unsafe fn dev_adamw(
        &self,
        t: &RTensor,
        lr: f32,
        wd: f32,
        b1: f32,
        b2: f32,
        eps: f32,
        bc1: f32,
        bc2: f32,
        clip: f32,
        scale: f32,
    ) -> Result<()> {
        let grid = ((((t.len as u64 + 3) / 4) + 255) / 256).min(4096) as u32;
        let mut p = t.w;
        let mut g = t.g;
        let mut m = t.m;
        let mut v = t.v;
        let mut n = t.len as i64;
        let mut lr = lr;
        let mut wd = wd;
        let mut b1 = b1;
        let mut b2 = b2;
        let mut eps = eps;
        let mut bc1 = bc1;
        let mut bc2 = bc2;
        let mut clip = clip;
        let mut scale = scale;
        let mut args: [*mut c_void; 14] = [
            &mut p as *mut *mut c_void as *mut c_void,
            &mut g as *mut *mut c_void as *mut c_void,
            &mut m as *mut *mut c_void as *mut c_void,
            &mut v as *mut *mut c_void as *mut c_void,
            &mut n as *mut i64 as *mut c_void,
            &mut lr as *mut f32 as *mut c_void,
            &mut wd as *mut f32 as *mut c_void,
            &mut b1 as *mut f32 as *mut c_void,
            &mut b2 as *mut f32 as *mut c_void,
            &mut eps as *mut f32 as *mut c_void,
            &mut bc1 as *mut f32 as *mut c_void,
            &mut bc2 as *mut f32 as *mut c_void,
            &mut clip as *mut f32 as *mut c_void,
            &mut scale as *mut f32 as *mut c_void,
        ];
        self.launch_raw("k_adamw", &mut args, grid, 256)
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn dev_adamw_bf16(
        &self, t: &RTensor, lr: f32, wd: f32, b1: f32, b2: f32, eps: f32,
        bc1: f32, bc2: f32, clip: f32, scale: f32,
    ) -> Result<()> {
        let grid = ((((t.len as u64 + 3) / 4) + 255) / 256).min(4096) as u32;
        let mut p = t.w; let mut g = t.g; let mut m = t.m; let mut v = t.v; let mut wb = t.wb;
        let mut n = t.len as i64;
        let mut lr = lr; let mut wd = wd; let mut b1 = b1; let mut b2 = b2;
        let mut eps = eps; let mut bc1 = bc1; let mut bc2 = bc2;
        let mut clip = clip; let mut scale = scale;
        let mut args: [*mut c_void; 15] = [
            &mut p as *mut *mut c_void as *mut c_void,
            &mut g as *mut *mut c_void as *mut c_void,
            &mut m as *mut *mut c_void as *mut c_void,
            &mut v as *mut *mut c_void as *mut c_void,
            &mut wb as *mut *mut c_void as *mut c_void,
            &mut n as *mut i64 as *mut c_void,
            &mut lr as *mut f32 as *mut c_void,
            &mut wd as *mut f32 as *mut c_void,
            &mut b1 as *mut f32 as *mut c_void,
            &mut b2 as *mut f32 as *mut c_void,
            &mut eps as *mut f32 as *mut c_void,
            &mut bc1 as *mut f32 as *mut c_void,
            &mut bc2 as *mut f32 as *mut c_void,
            &mut clip as *mut f32 as *mut c_void,
            &mut scale as *mut f32 as *mut c_void,
        ];
        self.launch_raw("k_adamw_bf16", &mut args, grid, 256)
    }

    unsafe fn gemm_a_dev_b(
        &self,
        kind: &'static str,
        m: usize,
        n: usize,
        k: usize,
        a: &[f32],
        b_dev: *mut c_void,
        c: &mut [f32],
        add: bool,
    ) -> Result<()> {
        let abytes = a.len() * 4;
        let cbytes = c.len() * 4;
        let ap = self.buffer(abytes)?;
        let cp = self.buffer(cbytes)?;
        let cleanup = |c: &Ctx| {
            let _ = unsafe { c.release(ap, abytes) };
            let _ = unsafe { c.release(cp, cbytes) };
        };
        let e = (self.rt.memcpy)(ap, a.as_ptr() as *const c_void, abytes, MEMCPY_H2D);
        if e != HIP_OK {
            cleanup(self);
            return Err(Error::msg("上传激活失败"));
        }
        if add && (self.rt.memcpy)(cp, c.as_ptr() as *const c_void, cbytes, MEMCPY_H2D) != HIP_OK {
            cleanup(self);
            return Err(Error::msg("上传 C 失败"));
        }
        if let Err(e) = self.enqueue(kind, m, n, k, ap, b_dev, cp, add) {
            cleanup(self);
            return Err(e);
        }
        if let Err(e) = self.sync() {
            cleanup(self);
            return Err(e);
        }
        let e = (self.rt.memcpy)(c.as_mut_ptr() as *mut c_void, cp, cbytes, MEMCPY_D2H);
        cleanup(self);
        if e != HIP_OK {
            return Err(Error::msg("下载激活失败"));
        }
        Ok(())
    }

    unsafe fn gemm_dev_c(
        &self,
        kind: &'static str,
        m: usize,
        n: usize,
        k: usize,
        a: &[f32],
        b: &[f32],
        c_dev: *mut c_void,
        add: bool,
    ) -> Result<()> {
        let abytes = a.len() * 4;
        let bbytes = b.len() * 4;
        let ap = self.buffer(abytes)?;
        let bp = self.buffer(bbytes)?;
        let cleanup = |c: &Ctx| {
            let _ = unsafe { c.release(ap, abytes) };
            let _ = unsafe { c.release(bp, bbytes) };
        };
        if (self.rt.memcpy)(ap, a.as_ptr() as *const c_void, abytes, MEMCPY_H2D) != HIP_OK
            || (self.rt.memcpy)(bp, b.as_ptr() as *const c_void, bbytes, MEMCPY_H2D) != HIP_OK
        {
            cleanup(self);
            return Err(Error::msg("上传反向激活失败"));
        }
        if let Err(e) = self.enqueue(kind, m, n, k, ap, bp, c_dev, add) {
            cleanup(self);
            return Err(e);
        }
        let r = self.sync();
        cleanup(self);
        r
    }
}

pub(crate) fn resident_init(
    params: &mut [f32],
    grads: &mut [f32],
    m_host: &mut [f32],
    v_host: &mut [f32],
    ranges: &[(usize, usize)],
) -> bool {
    if crate::gpu::backend::vendor() == crate::gpu::backend::Vendor::Cuda {
        return crate::gpu::cuda_resident::resident_init(params, grads, m_host, v_host, ranges);
    }
    if crate::gpu::backend::vendor() == crate::gpu::backend::Vendor::Musa {
        return crate::gpu::musa_resident::resident_init(params, grads, m_host, v_host, ranges);
    }
    if !resident_requested() {
        return false;
    }
    // Ensure the automatic backend selector has run (it sets MFO_GPU_BACKEND
    // and initializes the HIP context) before we test the HIP gate.
    if !crate::gpu::backend::enabled() {
        eprintln!("MFO_GPU_RESIDENT=1 但自动后端不可用，回退普通路径");
        return false;
    }
    if !enabled() {
        eprintln!(
            "MFO_GPU_RESIDENT=1 但 HIP 后端不可用（当前后端不是 HIP），回退普通路径"
        );
        return false;
    }
    let m_bf16 = params.len() >= 100_000_000
        && std::env::var_os("MFO_ADAM_FP32").is_none();
    let use_bf16 = m_bf16 && bf16_enabled();
    BF16_ACTIVE.store(use_bf16, Ordering::Relaxed);
    let built = with_ctx(|c| -> Result<Resident> {
        let mut tensors = Vec::with_capacity(ranges.len());
        let mut by_param = HashMap::new();
        let mut by_grad = HashMap::new();
        let mut by_wdev = HashMap::new();
        unsafe {
            for (idx, &(off, len)) in ranges.iter().enumerate() {
                if len == 0
                    || off + len > params.len()
                    || off + len > grads.len()
                    || off + len > m_host.len()
                    || off + len > v_host.len()
                {
                    return Err(Error::msg("resident 参数范围越界"));
                }
                let mut w: *mut c_void = std::ptr::null_mut();
                let mut g: *mut c_void = std::ptr::null_mut();
                let mut m: *mut c_void = std::ptr::null_mut();
                let mut v: *mut c_void = std::ptr::null_mut();
                let mut wb: *mut c_void = std::ptr::null_mut();
                let bytes = len * 4;
                let mv_bytes = len * if m_bf16 { 2 } else { 4 };
                if (c.rt.malloc)(&mut w, bytes) != HIP_OK
                    || (c.rt.malloc)(&mut g, bytes) != HIP_OK
                    || (c.rt.malloc)(&mut m, mv_bytes) != HIP_OK
                    || (c.rt.malloc)(&mut v, mv_bytes) != HIP_OK
                {
                    return Err(Error::msg("显存不足以常驻参数/梯度/AdamW"));
                }
                if use_bf16 {
                    if (c.rt.malloc)(&mut wb, len * 2) != HIP_OK {
                        return Err(Error::msg("显存不足以常驻 BF16 权重"));
                    }
                    let mut wbh = vec![0u16; len];
                    for i in 0..len {
                        wbh[i] = f32_to_bf16(params[off + i]);
                    }
                    if (c.rt.memcpy)(wb, wbh.as_ptr() as *const c_void, len * 2, MEMCPY_H2D) != HIP_OK {
                        return Err(Error::msg("上传 BF16 权重失败"));
                    }
                }
                if (c.rt.memcpy)(
                    w,
                    params[off..off + len].as_ptr() as *const c_void,
                    bytes,
                    MEMCPY_H2D,
                ) != HIP_OK
                {
                    return Err(Error::msg("上传常驻权重失败"));
                }
                c.dev_zero(g, len)?;
                if m_bf16 {
                    let mut mb = vec![0u16; len];
                    let mut vb = vec![0u16; len];
                    for i in 0..len {
                        mb[i] = f32_to_bf16(m_host[off + i]);
                        vb[i] = f32_to_bf16(v_host[off + i]);
                    }
                    if (c.rt.memcpy)(m, mb.as_ptr() as *const c_void, mv_bytes, MEMCPY_H2D) != HIP_OK
                        || (c.rt.memcpy)(v, vb.as_ptr() as *const c_void, mv_bytes, MEMCPY_H2D) != HIP_OK
                    {
                        return Err(Error::msg("上传 Adam bf16 状态失败"));
                    }
                } else if (c.rt.memcpy)(
                    m,
                    m_host[off..off + len].as_ptr() as *const c_void,
                    bytes,
                    MEMCPY_H2D,
                ) != HIP_OK
                    || (c.rt.memcpy)(
                        v,
                        v_host[off..off + len].as_ptr() as *const c_void,
                        bytes,
                        MEMCPY_H2D,
                    ) != HIP_OK
                {
                    return Err(Error::msg("上传 Adam 状态失败"));
                }
                let t = RTensor { w, g, m, v, wb, len, off };
                by_param.insert((params[off..off + len].as_ptr() as usize, len), idx);
                by_grad.insert((grads[off..off + len].as_ptr() as usize, len), idx);
                by_wdev.insert(w as usize, idx);
                tensors.push(t);
            }
            let mut scalar: *mut c_void = std::ptr::null_mut();
            if (c.rt.malloc)(&mut scalar, 4) != HIP_OK {
                return Err(Error::msg("分配 norm 标量失败"));
            }
            Ok(Resident { tensors, by_param, by_grad, by_wdev, scalar, m_bf16 })
        }
    });
    match built {
        Some(Ok(r)) => {
            let n = r.tensors.len();
            let bytes: usize = r.tensors.iter().map(|t| t.len * if r.m_bf16 { 12 } else { 16 }).sum();
            *res_global().lock().unwrap() = Some(r);
            eprintln!(
                "显存常驻: {n} 个张量，params+grads+Adam 共 {:.2} GB",
                bytes as f64 / 1e9
            );
            true
        }
        Some(Err(e)) => {
            eprintln!("显存常驻初始化失败: {e}，回退普通路径");
            false
        }
        None => false,
    }
}

fn f32_to_bf16(x: f32) -> u16 {
    let mut u = x.to_bits();
    if (u & 0x7fff_ffff) > 0x7f80_0000 {
        u |= 0x0040_0000;
    } else {
        u = u.wrapping_add(0x0000_7fff + ((u >> 16) & 1));
    }
    (u >> 16) as u16
}

fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

static BF16_ACTIVE: AtomicBool = AtomicBool::new(false);

fn bf16_enabled() -> bool {
    // gfx1100 measured: hipBLAS BF16->F32 is ~6x slower than BF16->BF16
    // (10.6T vs 67T), so the HIP BF16 path computes into BF16 output and
    // converts to F32.  With that adaptation BF16 beats FP32 (1.7B batch8:
    // 2435 vs 1591 tok/s).  Use MFO_HIP_BF16=0 to force the FP32 fallback.
    std::env::var("MFO_HIP_BF16").map(|v| v != "0").unwrap_or(true)
}

fn bf16_active() -> bool {
    BF16_ACTIVE.load(Ordering::Relaxed)
}

pub(crate) fn resident_bf16_weight(wdev: *mut c_void) -> Option<*mut c_void> {
    let guard = res_global().lock().ok()?;
    let res = guard.as_ref()?;
    let idx = *res.by_wdev.get(&(wdev as usize))?;
    let wb = res.tensors.get(idx)?.wb;
    if wb.is_null() { None } else { Some(wb) }
}

pub(crate) fn resident_ready() -> bool {
    if crate::gpu::backend::vendor() == crate::gpu::backend::Vendor::Cuda {
        return crate::gpu::cuda_resident::resident_ready();
    }
    if crate::gpu::backend::vendor() == crate::gpu::backend::Vendor::Musa {
        return crate::gpu::musa_resident::resident_ready();
    }
    res_global().lock().map(|g| g.is_some()).unwrap_or(false)
}

pub(crate) fn resident_zero_grads() {
    if crate::gpu::backend::vendor() == crate::gpu::backend::Vendor::Cuda {
        crate::gpu::cuda_resident::resident_zero_grads();
        return;
    }
    if crate::gpu::backend::vendor() == crate::gpu::backend::Vendor::Musa {
        crate::gpu::musa_resident::resident_zero_grads();
        return;
    }
    if let Some(res) = res_global().lock().unwrap().as_ref() {
        let _ = with_ctx(|c| -> Result<()> {
            unsafe {
                for t in &res.tensors {
                    c.dev_zero_async(t.g, t.len)?;
                }
                c.sync()
            }
        });
    }
}

pub(crate) fn resident_grad_norm() -> f32 {
    if crate::gpu::backend::vendor() == crate::gpu::backend::Vendor::Cuda {
        return crate::gpu::cuda_resident::resident_grad_norm();
    }
    if crate::gpu::backend::vendor() == crate::gpu::backend::Vendor::Musa {
        return crate::gpu::musa_resident::resident_grad_norm();
    }
    let guard = match res_global().lock() {
        Ok(g) => g,
        Err(_) => return f32::NAN,
    };
    let res = match guard.as_ref() {
        Some(r) => r,
        None => return 0.0,
    };
    let out = with_ctx(|c| -> Result<f32> {
        unsafe {
            (c.rt.memcpy)(res.scalar, [0.0f32; 1].as_ptr() as *const c_void, 4, MEMCPY_H2D);
            for t in &res.tensors {
                c.dev_sumsq_async(t.g, t.len, res.scalar)?;
            }
            c.sync()?;
            let mut total = 0.0f32;
            (c.rt.memcpy)(
                &mut total as *mut f32 as *mut c_void,
                res.scalar,
                4,
                MEMCPY_D2H,
            );
            Ok(total.sqrt())
        }
    });
    out.and_then(|r| r.ok()).unwrap_or(f32::NAN)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn resident_step(
    lr: f32,
    wd: f32,
    b1: f32,
    b2: f32,
    eps: f32,
    t: u64,
    clip: f32,
    inv: f32,
) -> bool {
    if crate::gpu::backend::vendor() == crate::gpu::backend::Vendor::Cuda {
        return crate::gpu::cuda_resident::resident_step(lr, wd, b1, b2, eps, t, clip, inv);
    }
    if crate::gpu::backend::vendor() == crate::gpu::backend::Vendor::Musa {
        return crate::gpu::musa_resident::resident_step(lr, wd, b1, b2, eps, t, clip, inv);
    }
    let guard = match res_global().lock() {
        Ok(g) => g,
        Err(_) => return false,
    };
    let res = match guard.as_ref() {
        Some(r) => r,
        None => return false,
    };
    let bc1 = 1.0 - b1.powi(t as i32);
    let bc2 = 1.0 - b2.powi(t as i32);
    let r = with_ctx(|c| -> Result<()> {
        unsafe {
            for tens in &res.tensors {
                if res.m_bf16 {
                    c.dev_adamw_bf16(tens, lr, wd, b1, b2, eps, bc1, bc2, clip, inv)?;
                } else {
                    c.dev_adamw(tens, lr, wd, b1, b2, eps, bc1, bc2, clip, inv)?;
                }
            }
            c.sync()
        }
    });
    r.and_then(|x| x.ok()).is_some()
}

pub(crate) fn resident_sync_state(
    params: &mut [f32],
    m_host: &mut [f32],
    v_host: &mut [f32],
) {
    if crate::gpu::backend::vendor() == crate::gpu::backend::Vendor::Cuda {
        crate::gpu::cuda_resident::resident_sync_state(params, m_host, v_host);
        return;
    }
    if crate::gpu::backend::vendor() == crate::gpu::backend::Vendor::Musa {
        crate::gpu::musa_resident::resident_sync_state(params, m_host, v_host);
        return;
    }
    let guard = match res_global().lock() {
        Ok(g) => g,
        Err(_) => return,
    };
    let res = match guard.as_ref() {
        Some(r) => r,
        None => return,
    };
    let keys: Vec<(usize, usize)> = res.by_param.keys().copied().collect();
    let _ = with_ctx(|c| -> Result<()> {
        unsafe {
            for key in &keys {
                let idx = res.by_param[key];
                let t = &res.tensors[idx];
                let off = t.off;
                let len = t.len;
                if (c.rt.memcpy)(params[off..off + len].as_mut_ptr() as *mut c_void, t.w, len * 4, MEMCPY_D2H) != HIP_OK {
                    return Err(Error::msg("下载常驻权重失败"));
                }
                if res.m_bf16 {
                    let mut mb = vec![0u16; len];
                    let mut vb = vec![0u16; len];
                    if (c.rt.memcpy)(mb.as_mut_ptr() as *mut c_void, t.m, len * 2, MEMCPY_D2H) != HIP_OK
                        || (c.rt.memcpy)(vb.as_mut_ptr() as *mut c_void, t.v, len * 2, MEMCPY_D2H) != HIP_OK
                    {
                        return Err(Error::msg("下载常驻 bf16 状态失败"));
                    }
                    for i in 0..len {
                        m_host[off + i] = bf16_to_f32(mb[i]);
                        v_host[off + i] = bf16_to_f32(vb[i]);
                    }
                } else if (c.rt.memcpy)(m_host[off..off + len].as_mut_ptr() as *mut c_void, t.m, len * 4, MEMCPY_D2H) != HIP_OK
                    || (c.rt.memcpy)(v_host[off..off + len].as_mut_ptr() as *mut c_void, t.v, len * 4, MEMCPY_D2H) != HIP_OK
                {
                    return Err(Error::msg("下载常驻状态失败"));
                }
            }
            Ok(())
        }
    });
}

pub(crate) fn resident_sync_params(params: &mut [f32]) {
    if crate::gpu::backend::vendor() == crate::gpu::backend::Vendor::Cuda {
        crate::gpu::cuda_resident::resident_sync_params(params);
        return;
    }
    if crate::gpu::backend::vendor() == crate::gpu::backend::Vendor::Musa {
        crate::gpu::musa_resident::resident_sync_params(params);
        return;
    }
    let guard = match res_global().lock() {
        Ok(g) => g,
        Err(_) => return,
    };
    let res = match guard.as_ref() {
        Some(r) => r,
        None => return,
    };
    let keys: Vec<(usize, usize)> = res.by_param.keys().copied().collect();
    let _ = with_ctx(|c| -> Result<()> {
        unsafe {
            for key in &keys {
                let idx = res.by_param[key];
                let t = &res.tensors[idx];
                let e = (c.rt.memcpy)(
                    params[t.off..t.off + t.len].as_mut_ptr() as *mut c_void,
                    t.w,
                    t.len * 4,
                    MEMCPY_D2H,
                );
                if e != HIP_OK {
                    return Err(Error::msg("下载常驻权重失败"));
                }
            }
            Ok(())
        }
    });
}

fn resident_weight_ptr(w: &[f32]) -> Option<*mut c_void> {
    let guard = res_global().lock().ok()?;
    let res = guard.as_ref()?;
    let idx = *res.by_param.get(&(w.as_ptr() as usize, w.len()))?;
    Some(res.tensors[idx].w)
}

fn resident_grad_ptr(g: &[f32]) -> Option<*mut c_void> {
    let guard = res_global().lock().ok()?;
    let res = guard.as_ref()?;
    let idx = *res.by_grad.get(&(g.as_ptr() as usize, g.len()))?;
    Some(res.tensors[idx].g)
}

// ---------------------------------------------------------------------------
// Causal multi-head attention on HIP (forward + backward).
// ---------------------------------------------------------------------------

impl Ctx {
    #[allow(clippy::too_many_arguments)]
    unsafe fn attention_fwd_host(
        &self,
        q: &[f32], k: &[f32], v: &[f32], out: &mut [f32],
        b: usize, t: usize, cap: usize, d: usize, nh: usize, hd: usize, scale: f32,
    ) -> Result<()> {
        if cap > 2048 || t == 0 || t > cap || d != nh * hd {
            return Err(Error::msg("attention 形状非法"));
        }
        let (qb, kb, ob) = (q.len() * 4, k.len() * 4, out.len() * 4);
        let qp0 = self.buffer(qb)?;
        let kp0 = self.buffer(kb)?;
        let vp0 = self.buffer(kb)?;
        let op0 = self.buffer(ob)?;
        let cleanup = move |c: &Ctx| {
            let _ = unsafe { c.release(qp0, qb) };
            let _ = unsafe { c.release(kp0, kb) };
            let _ = unsafe { c.release(vp0, kb) };
            let _ = unsafe { c.release(op0, ob) };
        };
        let (mut qp, mut kp, mut vp, mut op) = (qp0, kp0, vp0, op0);
        let err = (self.rt.memcpy)(qp, q.as_ptr() as *const c_void, qb, MEMCPY_H2D) != HIP_OK
            || (self.rt.memcpy)(kp, k.as_ptr() as *const c_void, kb, MEMCPY_H2D) != HIP_OK
            || (self.rt.memcpy)(vp, v.as_ptr() as *const c_void, kb, MEMCPY_H2D) != HIP_OK;
        if err {
            cleanup(self);
            return Err(Error::msg("attention H2D 失败"));
        }
        let (mut bi, mut ti, mut ci, mut di, mut ni, mut hi) =
            (b as i32, t as i32, cap as i32, d as i32, nh as i32, hd as i32);
        let mut sc = scale;
        let mut pad = 0i32;
        let mut args: [*mut c_void; 12] = [
            &mut qp as *mut *mut c_void as *mut c_void,
            &mut kp as *mut *mut c_void as *mut c_void,
            &mut vp as *mut *mut c_void as *mut c_void,
            &mut op as *mut *mut c_void as *mut c_void,
            &mut bi as *mut i32 as *mut c_void,
            &mut ti as *mut i32 as *mut c_void,
            &mut ci as *mut i32 as *mut c_void,
            &mut di as *mut i32 as *mut c_void,
            &mut ni as *mut i32 as *mut c_void,
            &mut hi as *mut i32 as *mut c_void,
            &mut sc as *mut f32 as *mut c_void,
            &mut pad as *mut i32 as *mut c_void,
        ];
        let grid = (b * t * nh) as u32;
        if let Err(e) = self.launch_raw("attn_fwd", &mut args, grid, 256) {
            cleanup(self);
            return Err(e);
        }
        if let Err(e) = self.sync() {
            cleanup(self);
            return Err(e);
        }
        let e = (self.rt.memcpy)(out.as_mut_ptr() as *mut c_void, op, ob, MEMCPY_D2H);
        cleanup(self);
        if e != HIP_OK {
            return Err(Error::msg("attention D2H 失败"));
        }
        Ok(())
    }
}
pub(crate) fn attention_fwd(
    q: &[f32], out: &mut [f32], k: &[f32], v: &[f32],
    b: usize, t: usize, cap: usize, d: usize, nh: usize, hd: usize, scale: f32,
) -> bool {
    if crate::gpu::backend::vendor() == crate::gpu::backend::Vendor::Cuda {
        return crate::gpu::cuda_resident::attention_fwd(q, out, k, v, b, t, cap, d, nh, hd, scale);
    }
    if crate::gpu::backend::vendor() == crate::gpu::backend::Vendor::Musa {
        return crate::gpu::musa_resident::attention_fwd(q, out, k, v, b, t, cap, d, nh, hd, scale);
    }
    if !enabled() || !probe_ok() {
        return false;
    }
    with_ctx(|c| unsafe { c.attention_fwd_host(q, k, v, out, b, t, cap, d, nh, hd, scale) })
        .and_then(|r| r.ok())
        .is_some()
}

impl Ctx {
    #[allow(clippy::too_many_arguments)]
    unsafe fn attention_bwd_host(
        &self,
        q: &[f32], dctx: &[f32], k: &[f32], v: &[f32],
        dq: &mut [f32], dk: &mut [f32], dv: &mut [f32],
        b: usize, t: usize, cap: usize, d: usize, nh: usize, hd: usize, scale: f32,
    ) -> Result<()> {
        if cap > 2048 || t == 0 || t > cap || d != nh * hd {
            return Err(Error::msg("attention bwd 形状非法"));
        }
        let qb = q.len() * 4;
        let kvb = k.len() * 4;
        let db = dctx.len() * 4;
        let qp0 = self.buffer(qb)?;
        let kp0 = self.buffer(kvb)?;
        let vp0 = self.buffer(kvb)?;
        let dp0 = self.buffer(db)?;
        let dq0 = self.buffer(db)?;
        let dk0 = self.buffer(kvb)?;
        let dv0 = self.buffer(kvb)?;
        let stat_n = b * nh * t;
        let sb = stat_n * 4;
        let sm0 = self.buffer(sb)?;
        let ss0 = self.buffer(sb)?;
        let sp0 = self.buffer(sb)?;
        let cleanup = move |c: &Ctx| {
            for (p, n) in [
                (qp0, qb), (kp0, kvb), (vp0, kvb), (dp0, db),
                (dq0, db), (dk0, kvb), (dv0, kvb),
                (sm0, sb), (ss0, sb), (sp0, sb),
            ] {
                let _ = unsafe { c.release(p, n) };
            }
        };
        let (mut qp, mut kp, mut vp, mut dp) = (qp0, kp0, vp0, dp0);
        let (mut dqp, mut dkp, mut dvp) = (dq0, dk0, dv0);
        let (mut sm, mut ss, mut sp) = (sm0, ss0, sp0);
        let mut err = false;
        for (dst, src, len) in [
            (qp, q.as_ptr(), qb),
            (kp, k.as_ptr(), kvb),
            (vp, v.as_ptr(), kvb),
            (dp, dctx.as_ptr(), db),
        ] {
            if (self.rt.memcpy)(dst, src as *const c_void, len, MEMCPY_H2D) != HIP_OK {
                err = true;
            }
        }
        if err {
            cleanup(self);
            return Err(Error::msg("attention bwd H2D 失败"));
        }
        if let Err(e) = self.dev_zero(dkp, b * cap * d) {
            cleanup(self);
            return Err(e);
        }
        if let Err(e) = self.dev_zero(dvp, b * cap * d) {
            cleanup(self);
            return Err(e);
        }
        let (mut bi, mut ti, mut ci, mut di, mut ni, mut hi) =
            (b as i32, t as i32, cap as i32, d as i32, nh as i32, hd as i32);
        let mut sc = scale;
        let mut pad = 0i32;
        let mut args_a: [*mut c_void; 16] = [
            &mut qp as *mut *mut c_void as *mut c_void,
            &mut dp as *mut *mut c_void as *mut c_void,
            &mut kp as *mut *mut c_void as *mut c_void,
            &mut vp as *mut *mut c_void as *mut c_void,
            &mut dqp as *mut *mut c_void as *mut c_void,
            &mut sm as *mut *mut c_void as *mut c_void,
            &mut ss as *mut *mut c_void as *mut c_void,
            &mut sp as *mut *mut c_void as *mut c_void,
            &mut bi as *mut i32 as *mut c_void,
            &mut ti as *mut i32 as *mut c_void,
            &mut ci as *mut i32 as *mut c_void,
            &mut di as *mut i32 as *mut c_void,
            &mut ni as *mut i32 as *mut c_void,
            &mut hi as *mut i32 as *mut c_void,
            &mut sc as *mut f32 as *mut c_void,
            &mut pad as *mut i32 as *mut c_void,
        ];
        let grid = (b * t * nh) as u32;
        if let Err(e) = self.launch_raw("attn_bwd_a", &mut args_a, grid, 256) {
            cleanup(self);
            return Err(e);
        }
        let mut args_b: [*mut c_void; 17] = [
            &mut qp as *mut *mut c_void as *mut c_void,
            &mut dp as *mut *mut c_void as *mut c_void,
            &mut kp as *mut *mut c_void as *mut c_void,
            &mut vp as *mut *mut c_void as *mut c_void,
            &mut dkp as *mut *mut c_void as *mut c_void,
            &mut dvp as *mut *mut c_void as *mut c_void,
            &mut sm as *mut *mut c_void as *mut c_void,
            &mut ss as *mut *mut c_void as *mut c_void,
            &mut sp as *mut *mut c_void as *mut c_void,
            &mut bi as *mut i32 as *mut c_void,
            &mut ti as *mut i32 as *mut c_void,
            &mut ci as *mut i32 as *mut c_void,
            &mut di as *mut i32 as *mut c_void,
            &mut ni as *mut i32 as *mut c_void,
            &mut hi as *mut i32 as *mut c_void,
            &mut sc as *mut f32 as *mut c_void,
            &mut pad as *mut i32 as *mut c_void,
        ];
        if let Err(e) = self.launch_raw("attn_bwd_b", &mut args_b, grid, 256) {
            cleanup(self);
            return Err(e);
        }
        if let Err(e) = self.sync() {
            cleanup(self);
            return Err(e);
        }
        let mut ok = true;
        if (self.rt.memcpy)(dq.as_mut_ptr() as *mut c_void, dqp, db, MEMCPY_D2H) != HIP_OK
            || (self.rt.memcpy)(dk.as_mut_ptr() as *mut c_void, dkp, kvb, MEMCPY_D2H) != HIP_OK
            || (self.rt.memcpy)(dv.as_mut_ptr() as *mut c_void, dvp, kvb, MEMCPY_D2H) != HIP_OK
        {
            ok = false;
        }
        cleanup(self);
        if !ok {
            return Err(Error::msg("attention bwd D2H 失败"));
        }
        let _ = (nh, hd);
        Ok(())
    }
}

pub(crate) fn attention_bwd(
    q: &[f32], dctx: &[f32], k: &[f32], v: &[f32],
    dq: &mut [f32], dk: &mut [f32], dv: &mut [f32],
    b: usize, t: usize, cap: usize, d: usize, nh: usize, hd: usize, scale: f32,
) -> bool {
    if crate::gpu::backend::vendor() == crate::gpu::backend::Vendor::Cuda {
        return crate::gpu::cuda_resident::attention_bwd(q, dctx, k, v, dq, dk, dv, b, t, cap, d, nh, hd, scale);
    }
    if crate::gpu::backend::vendor() == crate::gpu::backend::Vendor::Musa {
        return crate::gpu::musa_resident::attention_bwd(q, dctx, k, v, dq, dk, dv, b, t, cap, d, nh, hd, scale);
    }
    if !enabled() || !probe_ok() {
        return false;
    }
    with_ctx(|c| unsafe {
        c.attention_bwd_host(q, dctx, k, v, dq, dk, dv, b, t, cap, d, nh, hd, scale)
    })
    .and_then(|r| r.ok())
    .is_some()
}

fn attention_selftest(ctx: &Ctx) -> std::result::Result<String, String> {
    let (b, t, cap, d, nh, hd) = (1usize, 8usize, 8usize, 8usize, 2usize, 4usize);
    let scale = 0.5f32;
    let mut q = vec![0.0f32; b * t * d];
    let mut k = vec![0.0f32; b * cap * d];
    let mut v = vec![0.0f32; b * cap * d];
    for i in 0..q.len() { q[i] = ((i * 7 + 3) % 13) as f32 * 0.05 - 0.2; }
    for i in 0..k.len() { k[i] = ((i * 5 + 1) % 11) as f32 * 0.05 - 0.2; }
    for i in 0..v.len() { v[i] = ((i * 3 + 2) % 17) as f32 * 0.05 - 0.2; }
    let mut out = vec![0.0f32; b * t * d];
    unsafe {
        ctx.attention_fwd_host(&q, &k, &v, &mut out, b, t, cap, d, nh, hd, scale)
            .map_err(|e| e.to_string())?;
    }
    let mut ref_out = vec![0.0f32; b * t * d];
    let mut ref_probs = vec![0.0f32; b * nh * t * cap];
    for bi in 0..b {
        for row in 0..t {
            for h in 0..nh {
                let qo = (bi * t + row) * d + h * hd;
                let base = ((bi * nh + h) * t + row) * cap;
                let mut m = f32::NEG_INFINITY;
                for j in 0..=row {
                    let ko = (bi * cap + j) * d + h * hd;
                    let mut s = 0.0f32;
                    for x in 0..hd { s += q[qo + x] * k[ko + x]; }
                    let s = s * scale;
                    ref_probs[base + j] = s;
                    m = m.max(s);
                }
                let mut sum = 0.0f32;
                for j in 0..=row {
                    let e = (ref_probs[base + j] - m).exp();
                    ref_probs[base + j] = e;
                    sum += e;
                }
                let inv = 1.0 / sum;
                for j in 0..=row { ref_probs[base + j] *= inv; }
                for x in 0..hd {
                    let mut acc = 0.0f32;
                    for j in 0..=row {
                        let vo = (bi * cap + j) * d + h * hd;
                        acc += ref_probs[base + j] * v[vo + x];
                    }
                    ref_out[qo + x] = acc;
                }
            }
        }
    }
    let mut maxe = 0.0f32;
    for i in 0..out.len() { maxe = maxe.max((out[i] - ref_out[i]).abs()); }

    let dctx: Vec<f32> = (0..b * t * d).map(|i| ((i * 11 + 5) % 19) as f32 * 0.02 - 0.2).collect();
    let mut dq = vec![0.0f32; b * t * d];
    let mut dk = vec![0.0f32; b * cap * d];
    let mut dv = vec![0.0f32; b * cap * d];
    unsafe {
        ctx.attention_bwd_host(&q, &dctx, &k, &v, &mut dq, &mut dk, &mut dv, b, t, cap, d, nh, hd, scale)
            .map_err(|e| e.to_string())?;
    }
    let mut rq = vec![0.0f32; b * t * d];
    let mut rk = vec![0.0f32; b * cap * d];
    let mut rv = vec![0.0f32; b * cap * d];
    for bi in 0..b {
        for h in 0..nh {
            for row in 0..t {
                let base = ((bi * nh + h) * t + row) * cap;
                let qo = (bi * t + row) * d + h * hd;
                let mut dp = vec![0.0f32; row + 1];
                let mut spdp = 0.0f32;
                for j in 0..=row {
                    let vo = (bi * cap + j) * d + h * hd;
                    let mut x = 0.0f32;
                    for z in 0..hd { x += dctx[qo + z] * v[vo + z]; }
                    dp[j] = x;
                    spdp += ref_probs[base + j] * x;
                }
                for x in 0..hd {
                    let mut acc = 0.0f32;
                    for j in 0..=row {
                        let ko = (bi * cap + j) * d + h * hd;
                        let ds = ref_probs[base + j] * (dp[j] - spdp) * scale;
                        acc += ds * k[ko + x];
                    }
                    rq[qo + x] = acc;
                }
                for j in 0..=row {
                    let ko = (bi * cap + j) * d + h * hd;
                    let ds = ref_probs[base + j] * (dp[j] - spdp) * scale;
                    for x in 0..hd {
                        rk[ko + x] += ds * q[qo + x];
                        rv[ko + x] += ref_probs[base + j] * dctx[qo + x];
                    }
                }
            }
        }
    }
    let e = maxe
        .max(dq.iter().zip(&rq).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max))
        .max(dk.iter().zip(&rk).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max))
        .max(dv.iter().zip(&rv).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max));
    if e > 5e-4 {
        return Err(format!("HIP attention 误差过大: {e:.3e}"));
    }
    Ok(format!("HIP attention 自检: fwd/bwd 误差 {e:.3e}\n"))
}

// ---------------------------------------------------------------------------
// Device-side logits + softmax cross-entropy (no host logits / dlogits roundtrip).
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct DSlot(*mut c_void, usize, usize, usize);
unsafe impl Send for DSlot {}
unsafe impl Sync for DSlot {}

static DLOGITS: OnceLock<Mutex<Option<DSlot>>> = OnceLock::new();

fn dlogits_slot() -> &'static Mutex<Option<DSlot>> {
    DLOGITS.get_or_init(|| Mutex::new(None))
}

impl Ctx {
    unsafe fn gemm_into_dev(
        &self,
        kind: &'static str,
        m: usize,
        n: usize,
        k: usize,
        a: &[f32],
        b_dev: *mut c_void,
        c_dev: *mut c_void,
        add: bool,
    ) -> Result<()> {
        let ab = a.len() * 4;
        let ap = self.buffer(ab)?;
        let ae = (self.rt.memcpy)(ap, a.as_ptr() as *const c_void, ab, MEMCPY_H2D);
        let r = if ae != HIP_OK {
            Err(Error::msg("上传 A 失败"))
        } else {
            self.enqueue(kind, m, n, k, ap, b_dev, c_dev, add)
                .and_then(|_| self.sync())
        };
        self.release(ap, ab);
        r
    }

    unsafe fn gemm_dev_a_host_b(
        &self,
        kind: &'static str,
        m: usize,
        n: usize,
        k: usize,
        a_dev: *mut c_void,
        b: &[f32],
        c_dev: *mut c_void,
        add: bool,
    ) -> Result<()> {
        let bb = b.len() * 4;
        let bp = self.buffer(bb)?;
        let be = (self.rt.memcpy)(bp, b.as_ptr() as *const c_void, bb, MEMCPY_H2D);
        let r = if be != HIP_OK {
            Err(Error::msg("上传 B 失败"))
        } else {
            self.enqueue(kind, m, n, k, a_dev, bp, c_dev, add)
                .and_then(|_| self.sync())
        };
        self.release(bp, bb);
        r
    }

    unsafe fn gemm_dev_ab_host_c(
        &self,
        kind: &'static str,
        m: usize,
        n: usize,
        k: usize,
        a_dev: *mut c_void,
        b_dev: *mut c_void,
        c: &mut [f32],
    ) -> Result<()> {
        let cb = c.len() * 4;
        let cp = self.buffer(cb)?;
        let r = self
            .enqueue(kind, m, n, k, a_dev, b_dev, cp, false)
            .and_then(|_| self.sync());
        if r.is_ok() {
            let e = (self.rt.memcpy)(c.as_mut_ptr() as *mut c_void, cp, cb, MEMCPY_D2H);
            self.release(cp, cb);
            if e != HIP_OK {
                return Err(Error::msg("下载 C 失败"));
            }
            Ok(())
        } else {
            self.release(cp, cb);
            r
        }
    }
}

/// Device logits + CE backward.  Returns per-row losses and keeps dlogits in
/// device memory for the following weight/x gradients.
#[allow(clippy::too_many_arguments)]
pub(crate) fn logits_ce_device(
    xh: &[f32],
    w: &[f32],
    targets: &[u32],
    n: usize,
    vocab: usize,
    d: usize,
    inv_t: f32,
) -> Option<Vec<f64>> {
    if crate::gpu::backend::vendor() == crate::gpu::backend::Vendor::Cuda {
        return crate::gpu::cuda_resident::logits_ce_device(xh, w, targets, n, vocab, d, inv_t);
    }
    if crate::gpu::backend::vendor() == crate::gpu::backend::Vendor::Musa {
        return crate::gpu::musa_resident::logits_ce_device(xh, w, targets, n, vocab, d, inv_t);
    }
    if !resident_requested() || !enabled() || !probe_ok() || n == 0 || vocab == 0 {
        return None;
    }
    let wdev = resident_weight_ptr(w)?;
    let out = with_ctx(|c| -> Result<Vec<f64>> {
        unsafe {
            let lb = n
                .checked_mul(vocab)
                .and_then(|x| x.checked_mul(4))
                .ok_or_else(|| Error::msg("logits 大小溢出"))?;
            let lbuf = c.buffer(lb)?;
            if let Err(e) = c.gemm_into_dev("gemm_nt", n, vocab, d, xh, wdev, lbuf, false) {
                c.release(lbuf, lb);
                return Err(e);
            }
            let tg: Vec<i32> = targets.iter().map(|&x| x as i32).collect();
            let tb = n * 4;
            let tbuf = c.buffer(tb)?;
            if (c.rt.memcpy)(tbuf, tg.as_ptr() as *const c_void, tb, MEMCPY_H2D) != HIP_OK {
                c.release(tbuf, tb);
                c.release(lbuf, lb);
                return Err(Error::msg("上传 targets 失败"));
            }
            let losses = c.buffer(tb)?;
            let mut nn = n as i32;
            let mut vv = vocab as i32;
            let mut it = inv_t;
            let mut pad = 0i32;
            let mut lbp = lbuf;
            let mut tbp = tbuf;
            let mut lsp = losses;
            let mut args: [*mut c_void; 7] = [
                &mut lbp as *mut *mut c_void as *mut c_void,
                &mut tbp as *mut *mut c_void as *mut c_void,
                &mut lsp as *mut *mut c_void as *mut c_void,
                &mut nn as *mut i32 as *mut c_void,
                &mut vv as *mut i32 as *mut c_void,
                &mut it as *mut f32 as *mut c_void,
                &mut pad as *mut i32 as *mut c_void,
            ];
            let grid = n as u32;
            if let Err(e) = c.launch_raw("ce_bwd", &mut args, grid, 256) {
                c.release(tbuf, tb);
                c.release(losses, tb);
                c.release(lbuf, lb);
                return Err(e);
            }
            if let Err(e) = c.sync() {
                c.release(tbuf, tb);
                c.release(losses, tb);
                c.release(lbuf, lb);
                return Err(e);
            }
            let mut parts = vec![0.0f32; n];
            if (c.rt.memcpy)(
                parts.as_mut_ptr() as *mut c_void,
                losses,
                tb,
                MEMCPY_D2H,
            ) != HIP_OK
            {
                c.release(tbuf, tb);
                c.release(losses, tb);
                c.release(lbuf, lb);
                return Err(Error::msg("下载 loss 失败"));
            }
            c.release(tbuf, tb);
            c.release(losses, tb);
            let mut slot = dlogits_slot().lock().unwrap();
            if let Some(DSlot(old, old_b, _, _)) = slot.take() {
                c.release(old, old_b);
            }
            *slot = Some(DSlot(lbuf, lb, n, vocab));
            Ok(parts.into_iter().map(|x| x as f64).collect())
        }
    });
    out.and_then(|r| r.ok())
}

/// dW = dlogits^T · xh, accumulated directly into the resident gradient.
pub(crate) fn bwd_w_from_dlogits(gw: &mut [f32], xh: &[f32], n: usize, vocab: usize, d: usize) -> bool {
    if crate::gpu::backend::vendor() == crate::gpu::backend::Vendor::Cuda {
        return crate::gpu::cuda_resident::bwd_w_from_dlogits(gw, xh, n, vocab, d);
    }
    if crate::gpu::backend::vendor() == crate::gpu::backend::Vendor::Musa {
        return crate::gpu::musa_resident::bwd_w_from_dlogits(gw, xh, n, vocab, d);
    }
    if !resident_requested() || !enabled() {
        return false;
    }
    let gdev = match resident_grad_ptr(gw) {
        Some(p) => p,
        None => return false,
    };
    let slot = match dlogits_slot().lock().ok().and_then(|g| *g) {
        Some(s) => s,
        None => return false,
    };
    let DSlot(dl, _, _, _) = slot;
    let add = !crate::transformer::fresh_grads();
    with_ctx(|c| unsafe {
        c.gemm_dev_a_host_b("gemm_tn", vocab, d, n, dl, xh, gdev, add)
    })
    .and_then(|r| r.ok())
    .is_some()
}

/// tmp = dlogits · Wout (gradient wrt final-norm output), downloaded to host.
pub(crate) fn bwd_x_from_dlogits(w: &[f32], tmp: &mut [f32], n: usize, vocab: usize, d: usize) -> bool {
    if crate::gpu::backend::vendor() == crate::gpu::backend::Vendor::Cuda {
        return crate::gpu::cuda_resident::bwd_x_from_dlogits(w, tmp, n, vocab, d);
    }
    if crate::gpu::backend::vendor() == crate::gpu::backend::Vendor::Musa {
        return crate::gpu::musa_resident::bwd_x_from_dlogits(w, tmp, n, vocab, d);
    }
    if !resident_requested() || !enabled() {
        return false;
    }
    let wdev = match resident_weight_ptr(w) {
        Some(p) => p,
        None => return false,
    };
    let slot = match dlogits_slot().lock().ok().and_then(|g| *g) {
        Some(s) => s,
        None => return false,
    };
    let DSlot(dl, _, sn, sv) = slot;
    if sn != n || sv != vocab { return false; }
    let ok = with_ctx(|c| unsafe {
        c.gemm_dev_ab_host_c("gemm_nn", n, d, vocab, dl, wdev, tmp)
    })
    .and_then(|r| r.ok())
    .is_some();
    if ok {
        if let Some(DSlot(p, b, _, _)) = dlogits_slot().lock().unwrap().take() {
            let _ = with_ctx(|c| unsafe { c.release(p, b); Ok::<(), Error>(()) });
        }
    }
    ok
}

fn ce_selftest(ctx: &Ctx) -> std::result::Result<String, String> {
    unsafe {
        let (n, vocab, d) = (3usize, 13usize, 4usize);
        let xh: Vec<f32> = (0..n * d).map(|i| ((i * 7 + 1) % 11) as f32 * 0.1 - 0.5).collect();
        let w: Vec<f32> = (0..vocab * d).map(|i| ((i * 5 + 2) % 7) as f32 * 0.1 - 0.3).collect();
        let targets: Vec<i32> = vec![0, 5, 12];
        let mut wb: *mut c_void = std::ptr::null_mut();
        if (ctx.rt.malloc)(&mut wb, w.len() * 4) != HIP_OK { return Err("CE 自检 malloc W 失败".into()); }
        if (ctx.rt.memcpy)(wb, w.as_ptr() as *const c_void, w.len() * 4, MEMCPY_H2D) != HIP_OK {
            return Err("CE 自检上传 W 失败".into());
        }
        let lb = n * vocab * 4;
        let lbuf = ctx.buffer(lb).map_err(|e| e.to_string())?;
        ctx.gemm_into_dev("gemm_nt", n, vocab, d, &xh, wb, lbuf, false)
            .map_err(|e| e.to_string())?;
        let tb = n * 4;
        let tbuf = ctx.buffer(tb).map_err(|e| e.to_string())?;
        let lbuf2 = ctx.buffer(tb).map_err(|e| e.to_string())?;
        if (ctx.rt.memcpy)(tbuf, targets.as_ptr() as *const c_void, tb, MEMCPY_H2D) != HIP_OK {
            return Err("CE 自检上传 targets 失败".into());
        }
        let inv_t = 1.0f32 / 3.0;
        let (mut nn, mut vv) = (n as i32, vocab as i32);
        let mut it = inv_t;
        let mut pad = 0i32;
        let mut lp = lbuf;
        let mut tp = tbuf;
        let mut sp = lbuf2;
        let mut args: [*mut c_void; 7] = [
            &mut lp as *mut *mut c_void as *mut c_void,
            &mut tp as *mut *mut c_void as *mut c_void,
            &mut sp as *mut *mut c_void as *mut c_void,
            &mut nn as *mut i32 as *mut c_void,
            &mut vv as *mut i32 as *mut c_void,
            &mut it as *mut f32 as *mut c_void,
            &mut pad as *mut i32 as *mut c_void,
        ];
        ctx.launch_raw("ce_bwd", &mut args, n as u32, 256).map_err(|e| e.to_string())?;
        ctx.sync().map_err(|e| e.to_string())?;
        let mut logs = vec![0.0f32; n * vocab];
        let mut losses = vec![0.0f32; n];
        let ok = (ctx.rt.memcpy)(logs.as_mut_ptr() as *mut c_void, lbuf, lb, MEMCPY_D2H) == HIP_OK
            && (ctx.rt.memcpy)(losses.as_mut_ptr() as *mut c_void, lbuf2, tb, MEMCPY_D2H) == HIP_OK;
        if !ok { return Err("CE 自检下载失败".into()); }
        ctx.release(lbuf, lb);
        ctx.release(lbuf2, tb);
        ctx.release(tbuf, tb);
        let _ = (ctx.rt.free)(wb);
        let mut maxe = 0.0f32;
        for row in 0..n {
            let tgt = targets[row] as usize;
            // logs was overwritten with dlogits; recompute reference from xh/w.
            let mut ref_logits = vec![0.0f32; vocab];
            for j in 0..vocab {
                let mut s = 0.0f32;
                for x in 0..d { s += xh[row * d + x] * w[j * d + x]; }
                ref_logits[j] = s;
            }
            let mut m = f32::NEG_INFINITY;
            for &x in &ref_logits { m = m.max(x); }
            let mut sum = 0.0f32;
            for &x in &ref_logits { sum += (x - m).exp(); }
            let lse = m + sum.ln();
            let want_loss = lse - ref_logits[tgt];
            maxe = maxe.max((losses[row] - want_loss).abs());
            for j in 0..vocab {
                let p = (ref_logits[j] - m).exp() / sum;
                let want = (p - if j == tgt { 1.0 } else { 0.0 }) * inv_t;
                maxe = maxe.max((logs[row * vocab + j] - want).abs());
            }
        }
        if maxe > 2e-4 { return Err(format!("CE 自检误差过大: {maxe:.3e}")); }
        Ok(format!("HIP CE 自检: loss/dlogits 误差 {maxe:.3e}\n"))
    }
}

/// Full resident path smoke test (arena mapping + device-weight GEMM).
pub(crate) fn resident_path_check() -> std::result::Result<String, String> {
    std::env::set_var("MFO_GPU_RESIDENT", "1");
    std::env::set_var("MFO_GPU_BACKEND", "hip");
    let (m, n, k) = (8usize, 8usize, 8usize);
    let len = n * k;
    let mut params: Vec<f32> = (0..len).map(|i| ((i * 3 + 1) % 17) as f32 * 0.02 - 0.1).collect();
    let mut grads = vec![0.0f32; len];
    let ranges = vec![(0usize, len)];
    let mut m_host = vec![0.0f32; len];
    let mut v_host = vec![0.0f32; len];
    if !resident_init(&mut params, &mut grads, &mut m_host, &mut v_host, &ranges) {
        return Err("常驻路径: resident_init 失败".into());
    }
    let x: Vec<f32> = (0..m * k).map(|i| ((i * 5 + 2) % 13) as f32 * 0.02).collect();
    let mut y = vec![0.0f32; m * n];
    let wdev = resident_weight_ptr(&params).ok_or("常驻路径: 权重未注册")?;
    let ok = with_ctx(|c| unsafe { c.gemm_a_dev_b("gemm_nt", m, n, k, &x, wdev, &mut y, false) })
        .and_then(|r| r.ok())
        .is_some();
    if !ok {
        return Err("常驻路径: device-weight fwd 失败".into());
    }
    let mut r = vec![0.0f32; m * n];
    for row in 0..m {
        for col in 0..n {
            let mut s = 0.0f32;
            for t in 0..k { s += x[row * k + t] * params[col * k + t]; }
            r[row * n + col] = s;
        }
    }
    let mut e = 0.0f32;
    for i in 0..y.len() { e = e.max((y[i] - r[i]).abs()); }
    if e > 2e-4 { return Err(format!("常驻路径: 前向误差 {e:.3e}")); }
    resident_zero_grads();
    let dy: Vec<f32> = (0..m * n).map(|i| ((i * 7 + 3) % 11) as f32 * 0.01).collect();
    let gdev = resident_grad_ptr(&grads[0..len]).ok_or("常驻路径: 梯度未注册")?;
    let ok = with_ctx(|c| unsafe { c.gemm_dev_c("gemm_tn", n, k, m, &dy, &x, gdev, true) })
        .and_then(|r| r.ok())
        .is_some();
    if !ok {
        return Err("常驻路径: device-grad bwd_w 失败".into());
    }
    resident_step(0.001, 0.1, 0.9, 0.999, 1e-8, 1, 1.0, 1.0);
    resident_sync_params(&mut params);
    if !params.iter().all(|v| v.is_finite()) {
        return Err("常驻路径: 参数非有限".into());
    }
    std::env::remove_var("MFO_GPU_RESIDENT");
    Ok(format!("常驻路径自检: 前向误差 {e:.3e}, AdamW+同步完成\n"))
}

// ---------------------------------------------------------------------------
// Device-resident FFN activations (RMSNorm -> W1/W3 -> SiLU -> W2 -> residual)
// ---------------------------------------------------------------------------

struct LayerBufs {
    xmid: *mut c_void,
    xn2: *mut c_void,
    gate: *mut c_void,
    up: *mut c_void,
    h: *mut c_void,
}
unsafe impl Send for LayerBufs {}
unsafe impl Sync for LayerBufs {}

struct FfnCache {
    n: usize,
    d: usize,
    f: usize,
    layers: Vec<LayerBufs>,
    dffn: *mut c_void,
    dgate: *mut c_void,
    dup: *mut c_void,
    tmp: *mut c_void,
}
unsafe impl Send for FfnCache {}
unsafe impl Sync for FfnCache {}

static FFN_CACHE: OnceLock<Mutex<Option<FfnCache>>> = OnceLock::new();

fn ffn_cache() -> &'static Mutex<Option<FfnCache>> {
    FFN_CACHE.get_or_init(|| Mutex::new(None))
}

impl Ctx {
    unsafe fn alloc_bytes(&self, bytes: usize) -> Result<*mut c_void> {
        let mut p: *mut c_void = std::ptr::null_mut();
        if (self.rt.malloc)(&mut p, bytes) != HIP_OK {
            return Err(Error::msg("attention 设备分配失败"));
        }
        Ok(p)
    }

    unsafe fn alloc_f32(&self, len: usize) -> Result<*mut c_void> {
        let mut p: *mut c_void = std::ptr::null_mut();
        if (self.rt.malloc)(&mut p, len * 4) != HIP_OK {
            return Err(Error::msg("FFN 设备分配失败"));
        }
        Ok(p)
    }

    unsafe fn up(&self, dst: *mut c_void, src: &[f32]) -> Result<()> {
        let e = (self.rt.memcpy)(dst, src.as_ptr() as *const c_void, src.len() * 4, MEMCPY_H2D);
        if e != HIP_OK { return Err(Error::msg("FFN 上传失败")); }
        Ok(())
    }

    unsafe fn down(&self, src: *mut c_void, dst: &mut [f32]) -> Result<()> {
        let e = (self.rt.memcpy)(dst.as_mut_ptr() as *mut c_void, src, dst.len() * 4, MEMCPY_D2H);
        if e != HIP_OK { return Err(Error::msg("FFN 下载失败")); }
        Ok(())
    }


    unsafe fn gemm_dev3_async(
        &self,
        kind: &'static str,
        m: usize,
        n: usize,
        k: usize,
        a: *mut c_void,
        b: *mut c_void,
        c: *mut c_void,
        add: bool,
    ) -> Result<()> {
        if bf16_active() {
            let ab = self.bf16_cached(a, m * k)?;
            let bb = if let Some(wb) = resident_bf16_weight(b) {
                wb
            } else {
                self.bf16_cached(b, k * n)?
            };
            // On gfx1100 hipBLAS BF16->F32 is ~6x slower than BF16->BF16
            // (10.6T vs 67T), and NN is 67T while TN is 24T.  For forward
            // linear GEMMs (`gemm_nt` with a resident weight) transpose the
            // resident BF16 weight [n,k] -> [k,n] and run `gemm_nn`.
            let mut wbt: *mut c_void = std::ptr::null_mut();
            let (gkind, gb) = if kind == "gemm_nt" {
                if let Some(wb) = resident_bf16_weight(b) {
                    let t = self.buffer(k * n * 2)?;
                    let r = self.dev_transpose_bf16(wb, t, n, k);
                    if let Err(e) = r {
                        self.release(t, k * n * 2);
                        return Err(e);
                    }
                    wbt = t;
                    ("gemm_nn", t)
                } else {
                    (kind, bb)
                }
            } else {
                (kind, bb)
            };
            let out_elems = m * n;
            let tmp = self.buffer(out_elems * 2)?;
            let ok = self.blas_gemm_bf16_c16(gkind, m, n, k, ab, gb, tmp);
            if let Some(true) = ok {
                let r = self.dev_bf16_to_f32_add(tmp, c, out_elems, add);
                self.release(tmp, out_elems * 2);
                if !wbt.is_null() { self.release(wbt, k * n * 2); }
                return r;
            }
            self.release(tmp, out_elems * 2);
            if !wbt.is_null() { self.release(wbt, k * n * 2); }
            // BF16 unsupported/failed: fall through to the FP32 path.
        }
        self.enqueue(kind, m, n, k, a, b, c, add)
    }

    unsafe fn dev_convert_bf16(&self, src: *mut c_void, dst: *mut c_void, len: usize) -> Result<()> {
        let grid = ((((len as u64 + 3) / 4) + 255) / 256).min(4096) as u32;
        let mut sp = src;
        let mut dp = dst;
        let mut n = len as i64;
        let mut args: [*mut c_void; 3] = [
            &mut sp as *mut *mut c_void as *mut c_void,
            &mut dp as *mut *mut c_void as *mut c_void,
            &mut n as *mut i64 as *mut c_void,
        ];
        self.launch_raw("k_f32_to_bf16", &mut args, grid, 256)
    }

    unsafe fn dev_transpose_bf16(&self, src: *mut c_void, dst: *mut c_void, rows: usize, cols: usize) -> Result<()> {
        if rows == 0 || cols == 0 { return Ok(()); }
        if std::env::var_os("MFO_GPU_TRACE").is_some() {
            eprintln!("[hip] bf16 transpose rows={rows} cols={cols}");
        }
        let tiles_c = ((cols + 31) / 32) as u32;
        let tiles_r = ((rows + 31) / 32) as u32;
        let mut sp = src;
        let mut dp = dst;
        let mut rr = rows as i32;
        let mut cc = cols as i32;
        let mut args: [*mut c_void; 4] = [
            &mut sp as *mut *mut c_void as *mut c_void,
            &mut dp as *mut *mut c_void as *mut c_void,
            &mut rr as *mut i32 as *mut c_void,
            &mut cc as *mut i32 as *mut c_void,
        ];
        let f = self.kernel("k_bf16_transpose")?;
        let e = (self.rt.launch)(
            f, tiles_c, tiles_r, 1, 256, 1, 1, 0,
            std::ptr::null_mut(), args.as_mut_ptr(), std::ptr::null_mut(),
        );
        if e != HIP_OK {
            return Err(Error::msg(format!("hip launch k_bf16_transpose 失败: {}", err(&self.rt, e))));
        }
        Ok(())
    }

    /// dW = A^T * B, where A/B are [n, d] f32 and the result is [d, d].
    /// Attention dW shapes are square 2048x2048; on gfx1100 NT is much slower
    /// than NN, so transpose A to BF16 [d, n] and run a BF16->BF16 NN GEMM.
    unsafe fn gemm_dw_nn(
        &self,
        a: *mut c_void, b: *mut c_void, c: *mut c_void,
        n: usize, d: usize,
    ) -> Result<()> {
        if !bf16_active() {
            return self.gemm_dev3_async("gemm_tn", d, d, n, a, b, c, false);
        }
        let at = self.buffer(d * n * 2)?;
        if let Err(e) = self.dev_transpose_f32_to_bf16(a, at, n, d) {
            self.release(at, d * n * 2);
            return Err(e);
        }
        let bt = self.bf16_cached(b, n * d)?;
        let tmp = self.buffer(d * d * 2)?;
        let r = if let Some(true) = self.blas_gemm_bf16_c16("gemm_nn", d, d, n, at, bt, tmp) {
            self.dev_bf16_to_f32_add(tmp, c, d * d, false)
        } else {
            self.gemm_dev3_async("gemm_tn", d, d, n, a, b, c, false)
        };
        self.release(tmp, d * d * 2);
        self.release(at, d * n * 2);
        r
    }

    unsafe fn dev_transpose_f32_to_bf16(&self, src: *mut c_void, dst: *mut c_void, rows: usize, cols: usize) -> Result<()> {
        if rows == 0 || cols == 0 { return Ok(()); }
        if std::env::var_os("MFO_GPU_TRACE").is_some() {
            eprintln!("[hip] f32->bf16 transpose rows={rows} cols={cols}");
        }
        let tiles_c = ((cols + 31) / 32) as u32;
        let tiles_r = ((rows + 31) / 32) as u32;
        let mut sp = src;
        let mut dp = dst;
        let mut rr = rows as i32;
        let mut cc = cols as i32;
        let mut args: [*mut c_void; 4] = [
            &mut sp as *mut *mut c_void as *mut c_void,
            &mut dp as *mut *mut c_void as *mut c_void,
            &mut rr as *mut i32 as *mut c_void,
            &mut cc as *mut i32 as *mut c_void,
        ];
        let f = self.kernel("k_f32_to_bf16_transpose")?;
        let e = (self.rt.launch)(
            f, tiles_c, tiles_r, 1, 256, 1, 1, 0,
            std::ptr::null_mut(), args.as_mut_ptr(), std::ptr::null_mut(),
        );
        if e != HIP_OK {
            return Err(Error::msg(format!("hip launch k_f32_to_bf16_transpose 失败: {}", err(&self.rt, e))));
        }
        Ok(())
    }

    unsafe fn dev_bf16_to_f32_add(&self, src: *mut c_void, dst: *mut c_void, len: usize, add: bool) -> Result<()> {
        let grid = ((((len as u64 + 3) / 4) + 255) / 256).min(4096) as u32;
        let mut sp = src;
        let mut dp = dst;
        let mut n = len as i64;
        let mut addi = i32::from(add);
        let mut args: [*mut c_void; 4] = [
            &mut sp as *mut *mut c_void as *mut c_void,
            &mut dp as *mut *mut c_void as *mut c_void,
            &mut n as *mut i64 as *mut c_void,
            &mut addi as *mut i32 as *mut c_void,
        ];
        self.launch_raw("k_bf16_to_f32_add", &mut args, grid, 256)
    }

    unsafe fn bf16_cached(&self, src: *mut c_void, len: usize) -> Result<*mut c_void> {
        if len == 0 { return Ok(src); }
        let key = (src as usize, len);
        if let Some(p) = self.bf16_cache.borrow().iter().find(|e| e.0 == key.0 && e.1 == len).map(|e| e.2) {
            return Ok(p);
        }
        let bytes = len * 2;
        let p = self.buffer(bytes)?;
        if let Err(e) = self.dev_convert_bf16(src, p, len) {
            self.release(p, bytes);
            return Err(e);
        }
        self.bf16_cache.borrow_mut().push((key.0, len, p));
        Ok(p)
    }

    unsafe fn clear_bf16_cache(&self) {
        let entries: Vec<(usize, usize, *mut c_void)> = self.bf16_cache.borrow_mut().drain(..).collect();
        for (_, len, p) in entries {
            self.release(p, len * 2);
        }
    }

    unsafe fn dev_zero_async(&self, p: *mut c_void, len: usize) -> Result<()> {
        let grid = ((((len as u64 + 3) / 4) + 255) / 256).min(4096) as u32;
        let mut pp = p;
        let mut n = len as i64;
        let mut args: [*mut c_void; 2] = [
            &mut pp as *mut *mut c_void as *mut c_void,
            &mut n as *mut i64 as *mut c_void,
        ];
        self.launch_raw("k_zero", &mut args, grid, 256)
    }

    unsafe fn dev_copy(&self, dst: *mut c_void, src: *mut c_void, len: usize) -> Result<()> {
        let grid = ((((len as u64 + 3) / 4) + 255) / 256).min(4096) as u32;
        let mut dp = dst;
        let mut sp = src;
        let mut n = len as i64;
        let mut args: [*mut c_void; 3] = [
            &mut dp as *mut *mut c_void as *mut c_void,
            &mut sp as *mut *mut c_void as *mut c_void,
            &mut n as *mut i64 as *mut c_void,
        ];
        self.launch_raw("k_copy", &mut args, grid, 256)
    }

    unsafe fn dev_sumsq_async(&self, g: *mut c_void, len: usize, out: *mut c_void) -> Result<()> {
        let cap: u64 = std::env::var("MFO_SUMSQ_BLOCKS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(256)
            .clamp(1, 65536);
        let grid = ((((len as u64 + 3) / 4) + 255) / 256).min(cap) as u32;
        let mut gp = g;
        let mut n = len as i64;
        let mut op = out;
        let mut args: [*mut c_void; 3] = [
            &mut gp as *mut *mut c_void as *mut c_void,
            &mut n as *mut i64 as *mut c_void,
            &mut op as *mut *mut c_void as *mut c_void,
        ];
        self.launch_raw("k_sumsq", &mut args, grid, 256)
    }

    unsafe fn ensure_ffn(&self, layers: usize, n: usize, d: usize, f: usize) -> Result<()> {
        let mut g = ffn_cache().lock().unwrap();
        let need = match g.as_ref() {
            Some(c) if c.n == n && c.d == d && c.f == f && c.layers.len() == layers => false,
            _ => true,
        };
        if !need { return Ok(()); }
        let mut v = Vec::with_capacity(layers);
        for _ in 0..layers {
            v.push(LayerBufs {
                xmid: self.alloc_f32(n * d)?,
                xn2: self.alloc_f32(n * d)?,
                gate: self.alloc_f32(n * f)?,
                up: self.alloc_f32(n * f)?,
                h: self.alloc_f32(n * f)?,
            });
        }
        *g = Some(FfnCache {
            n, d, f, layers: v,
            dffn: self.alloc_f32(n * f)?,
            dgate: self.alloc_f32(n * f)?,
            dup: self.alloc_f32(n * f)?,
            tmp: self.alloc_f32(n * d)?,
        });
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn ffn_forward(
    l: usize, layers: usize, xmid: &[f32], out: &mut [f32], n: usize, f: usize, d: usize,
    w1: &[f32], w3: &[f32], w2: &[f32], gamma: &[f32],
) -> bool {
    if crate::gpu::backend::vendor() == crate::gpu::backend::Vendor::Cuda {
        return crate::gpu::cuda_resident::ffn_forward(l, layers, xmid, out, n, f, d, w1, w3, w2, gamma);
    }
    if crate::gpu::backend::vendor() == crate::gpu::backend::Vendor::Musa {
        return crate::gpu::musa_resident::ffn_forward(l, layers, xmid, out, n, f, d, w1, w3, w2, gamma);
    }
    if !resident_ready() || !enabled() {
        return false;
    }
    let (Some(w1d), Some(w3d), Some(w2d)) = (
        resident_weight_ptr(w1), resident_weight_ptr(w3), resident_weight_ptr(w2),
    ) else { return false; };
    let r = with_ctx(|c| unsafe {
        c.ensure_ffn(layers, n, d, f)?;
        c.clear_bf16_cache();
        let g = ffn_cache().lock().unwrap();
        let cache = g.as_ref().ok_or_else(|| Error::msg("FFN cache 未初始化"))?;
        let xd = cache.layers[l].xmid;
        let gd = c.buffer(d * 4)?;
        let od = c.buffer(n * d * 4)?;
        let res = (|| {
            c.up(xd, xmid)?;
            c.up(gd, gamma)?;
            let mut rows = n as i32;
            let mut dd = d as i32;
            let mut eps = 1e-5f32;
            let mut pad = 0i32;
            let mut xp = xd; let mut gp = gd; let mut op = cache.layers[l].xn2;
            let mut args: [*mut c_void; 7] = [
                &mut xp as *mut *mut c_void as *mut c_void,
                &mut gp as *mut *mut c_void as *mut c_void,
                &mut op as *mut *mut c_void as *mut c_void,
                &mut rows as *mut i32 as *mut c_void,
                &mut dd as *mut i32 as *mut c_void,
                &mut eps as *mut f32 as *mut c_void,
                &mut pad as *mut i32 as *mut c_void,
            ];
            let t0 = std::time::Instant::now();
            c.launch_raw("rmsnorm_fwd_k", &mut args, n as u32, 128)?;
            let t_norm = t0.elapsed();
            let t1 = std::time::Instant::now();
            c.gemm_dev3_async("gemm_nt", n, f, d, cache.layers[l].xn2, w1d, cache.layers[l].gate, false)?;
            c.gemm_dev3_async("gemm_nt", n, f, d, cache.layers[l].xn2, w3d, cache.layers[l].up, false)?;
            let t_w13 = t1.elapsed();
            let total = n * f;
            let mut gp2 = cache.layers[l].gate;
            let mut up2 = cache.layers[l].up;
            let mut hp = cache.layers[l].h;
            let mut nn = total as i64;
            let mut sargs: [*mut c_void; 4] = [
                &mut gp2 as *mut *mut c_void as *mut c_void,
                &mut up2 as *mut *mut c_void as *mut c_void,
                &mut hp as *mut *mut c_void as *mut c_void,
                &mut nn as *mut i64 as *mut c_void,
            ];
            let t2 = std::time::Instant::now();
            c.launch_raw("silu_mul_k", &mut sargs, ((total as u64 + 255) / 256).min(4096) as u32, 256)?;
            let t_silu = t2.elapsed();
            let t3 = std::time::Instant::now();
            c.dev_copy(od, xd, n * d)?;
            c.gemm_dev3_async("gemm_nt", n, d, f, cache.layers[l].h, w2d, od, true)?;
            c.sync()?;
            let t_w2 = t3.elapsed();
            let t4 = std::time::Instant::now();
            c.down(od, out)?;
            if std::env::var_os("MFO_TIME").is_some() {
                eprintln!(
                    "[time] ffn-dev L{l}: norm {:?} w13 {:?} silu {:?} w2 {:?} down {:?}",
                    t_norm, t_w13, t_silu, t_w2, t4.elapsed()
                );
            }
            let _ = pad;
            Ok(())
        })();
        c.release(gd, d * 4);
        c.release(od, n * d * 4);
        res
    });
    match r {
        Some(Ok(())) => true,
        Some(Err(e)) => {
            eprintln!("FFN device 前向内部错误: {e}");
            false
        }
        None => {
            eprintln!("FFN device 前向: HIP context 不可用");
            false
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn ffn_backward(
    l: usize, layers: usize, dcur: &[f32], dxmid: &mut [f32], dgamma: &mut [f32],
    n: usize, f: usize, d: usize, xmid: &[f32], gamma: &[f32],
    w1: &[f32], w3: &[f32], w2: &[f32],
    gw1: &mut [f32], gw3: &mut [f32], gw2: &mut [f32],
) -> bool {
    if crate::gpu::backend::vendor() == crate::gpu::backend::Vendor::Cuda {
        return crate::gpu::cuda_resident::ffn_backward(l, layers, dcur, dxmid, dgamma, n, f, d, xmid, gamma, w1, w3, w2, gw1, gw3, gw2);
    }
    if crate::gpu::backend::vendor() == crate::gpu::backend::Vendor::Musa {
        return crate::gpu::musa_resident::ffn_backward(l, layers, dcur, dxmid, dgamma, n, f, d, xmid, gamma, w1, w3, w2, gw1, gw3, gw2);
    }
    if !resident_ready() || !enabled() {
        return false;
    }
    let (Some(w1d), Some(w3d), Some(w2d)) = (
        resident_weight_ptr(w1), resident_weight_ptr(w3), resident_weight_ptr(w2),
    ) else { return false; };
    let (Some(g1d), Some(g3d), Some(g2d)) = (
        resident_grad_ptr(gw1), resident_grad_ptr(gw3), resident_grad_ptr(gw2),
    ) else { return false; };
    let r = with_ctx(|c| unsafe {
        c.ensure_ffn(layers, n, d, f)?;
        c.clear_bf16_cache();
        let cache = ffn_cache().lock().unwrap();
        let cc = cache.as_ref().ok_or_else(|| Error::msg("FFN cache 未初始化"))?;
        let lay = &cc.layers[l];
        let dd = c.buffer(n * d * 4)?;
        let res = (|| {
            c.up(dd, dcur)?;
            c.gemm_dev3_async("gemm_tn", d, f, n, dd, lay.h, g2d, false)?; // dW2
            c.gemm_dev3_async("gemm_nn", n, f, d, dd, w2d, cc.dffn, false)?; // dffn
            let total = n * f;
            let mut gp = lay.gate;
            let mut up2 = lay.up;
            let mut df = cc.dffn;
            let mut da = cc.dgate;
            let mut dup = cc.dup;
            let mut nn = total as i64;
            let mut args: [*mut c_void; 6] = [
                &mut gp as *mut *mut c_void as *mut c_void,
                &mut up2 as *mut *mut c_void as *mut c_void,
                &mut df as *mut *mut c_void as *mut c_void,
                &mut da as *mut *mut c_void as *mut c_void,
                &mut dup as *mut *mut c_void as *mut c_void,
                &mut nn as *mut i64 as *mut c_void,
            ];
            c.launch_raw("silu_bwd_k", &mut args, ((total as u64 + 255) / 256).min(4096) as u32, 256)?;
            c.gemm_dev3_async("gemm_tn", f, d, n, cc.dgate, lay.xn2, g1d, false)?; // dW1
            c.gemm_dev3_async("gemm_tn", f, d, n, cc.dup, lay.xn2, g3d, false)?; // dW3
            c.gemm_dev3_async("gemm_nn", n, d, f, cc.dgate, w1d, cc.tmp, false)?;
            c.gemm_dev3_async("gemm_nn", n, d, f, cc.dup, w3d, cc.tmp, true)?;
            c.sync()?;
            let mut dxn2 = vec![0.0f32; n * d];
            c.down(cc.tmp, &mut dxn2)?;
            crate::transformer::rmsnorm_bwd_batch(xmid, gamma, &dxn2, dxmid, dgamma, n, d);
            for i in 0..n * d {
                dxmid[i] += dcur[i];
            }
            Ok(())
        })();
        c.release(dd, n * d * 4);
        res
    });
    match r {
        Some(Ok(())) => true,
        Some(Err(e)) => {
            eprintln!("FFN device 反向内部错误: {e}");
            false
        }
        None => {
            eprintln!("FFN device 反向: HIP context 不可用");
            false
        }
    }
}

// ---------------------------------------------------------------------------
// Device-resident attention activations (q/k/v/ctx stay in VRAM).
// ---------------------------------------------------------------------------

struct AttnBufs {
    xin: *mut c_void,
    xn1: *mut c_void,
    q: *mut c_void,
    ctx: *mut c_void,
    kv_k: *mut c_void,
    kv_v: *mut c_void,
    p: *mut c_void,
    p_bf: *mut c_void,
}
unsafe impl Send for AttnBufs {}
unsafe impl Sync for AttnBufs {}

struct AttnCache {
    b: usize,
    t: usize,
    cap: usize,
    d: usize,
    nh: usize,
    hd: usize,
    layers: Vec<AttnBufs>,
    dctx: *mut c_void,
    dq: *mut c_void,
    dk: *mut c_void,
    dv: *mut c_void,
    dxn1: *mut c_void,
    probs: *mut c_void,
    dsmat: *mut c_void,
    probs_half: bool,
    batched: bool,
    attn_bf16: bool,
    qh: *mut c_void,
    kh: *mut c_void,
    vh: *mut c_void,
    doh: *mut c_void,
    ds_bf: *mut c_void,
    tmp_bf: *mut c_void,
    scores_bf: *mut c_void,
}
unsafe impl Send for AttnCache {}
unsafe impl Sync for AttnCache {}

static ATTN_CACHE: OnceLock<Mutex<Option<AttnCache>>> = OnceLock::new();
fn attn_cache() -> &'static Mutex<Option<AttnCache>> {
    ATTN_CACHE.get_or_init(|| Mutex::new(None))
}

impl Ctx {
    unsafe fn ensure_attn(
        &self, layers: usize, b: usize, t: usize, cap: usize,
        d: usize, nh: usize, hd: usize,
    ) -> Result<()> {
        let mut g = attn_cache().lock().unwrap();
        let need = match g.as_ref() {
            Some(c) if c.b == b && c.t == t && c.cap == cap && c.d == d && c.nh == nh && c.hd == hd && c.layers.len() == layers => false,
            _ => true,
        };
        if !need { return Ok(()); }
        let batched = self.blas.as_ref().and_then(|x| x.batched).is_some();
        let attn_bf16 = bf16_active()
            && std::env::var("MFO_ATTN_BF16").ok().as_deref() != Some("0")
            && self.blas.as_ref().and_then(|x| x.batched_ex).is_some();
        let mut v = Vec::with_capacity(layers);
        for _ in 0..layers {
            v.push(AttnBufs {
                xin: self.alloc_f32(b * t * d)?,
                xn1: self.alloc_f32(b * t * d)?,
                q: self.alloc_f32(b * t * d)?,
                ctx: self.alloc_f32(b * t * d)?,
                kv_k: self.alloc_f32(b * cap * d)?,
                kv_v: self.alloc_f32(b * cap * d)?,
                p: if batched { self.alloc_f32(b * nh * t * t)? } else { std::ptr::null_mut() },
                p_bf: if attn_bf16 { self.alloc_bytes(b * nh * t * t * 2)? } else { std::ptr::null_mut() },
            });
        }
        let probs_half = !batched && t >= 128 && std::env::var_os("MFO_ATTN_FP32").is_none();
        let mat_elems = b * nh * t * t;
        let tmp_elems = mat_elems.max(b * t * d);
        let mat_bytes = mat_elems * if probs_half { 2 } else { 4 };
        *g = Some(AttnCache {
            b, t, cap, d, nh, hd, layers: v,
            dctx: self.alloc_f32(b * t * d)?,
            dq: self.alloc_f32(b * t * d)?,
            dk: self.alloc_f32(b * t * d)?,
            dv: self.alloc_f32(b * t * d)?,
            dxn1: self.alloc_f32(b * t * d)?,
            probs: self.alloc_bytes(mat_bytes)?,
            dsmat: self.alloc_bytes(mat_bytes)?,
            probs_half,
            batched,
            attn_bf16,
            qh: if attn_bf16 { self.alloc_bytes(b * t * d * 2)? } else { std::ptr::null_mut() },
            kh: if attn_bf16 { self.alloc_bytes(b * t * d * 2)? } else { std::ptr::null_mut() },
            vh: if attn_bf16 { self.alloc_bytes(b * t * d * 2)? } else { std::ptr::null_mut() },
            doh: if attn_bf16 { self.alloc_bytes(b * t * d * 2)? } else { std::ptr::null_mut() },
            ds_bf: if attn_bf16 { self.alloc_bytes(b * nh * t * t * 2)? } else { std::ptr::null_mut() },
            tmp_bf: if attn_bf16 { self.alloc_bytes(tmp_elems * 2)? } else { std::ptr::null_mut() },
            scores_bf: if attn_bf16 { self.alloc_bytes(b * nh * t * t * 2)? } else { std::ptr::null_mut() },
        });
        Ok(())
    }

    unsafe fn attn_fwd_dev(
        &self, q: *mut c_void, k: *mut c_void, v: *mut c_void, out: *mut c_void,
        b: usize, t: usize, cap: usize, d: usize, nh: usize, hd: usize, scale: f32,
    ) -> Result<()> {
        let (mut bi, mut ti, mut ci, mut di, mut ni, mut hi) =
            (b as i32, t as i32, cap as i32, d as i32, nh as i32, hd as i32);
        let mut sc = scale;
        let mut pad = 0i32;
        let mut qp = q; let mut kp = k; let mut vp = v; let mut op = out;
        let mut args: [*mut c_void; 12] = [
            &mut qp as *mut *mut c_void as *mut c_void,
            &mut kp as *mut *mut c_void as *mut c_void,
            &mut vp as *mut *mut c_void as *mut c_void,
            &mut op as *mut *mut c_void as *mut c_void,
            &mut bi as *mut i32 as *mut c_void,
            &mut ti as *mut i32 as *mut c_void,
            &mut ci as *mut i32 as *mut c_void,
            &mut di as *mut i32 as *mut c_void,
            &mut ni as *mut i32 as *mut c_void,
            &mut hi as *mut i32 as *mut c_void,
            &mut sc as *mut f32 as *mut c_void,
            &mut pad as *mut i32 as *mut c_void,
        ];
        self.launch_raw("attn_fwd", &mut args, (b * t * nh) as u32, 256)
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn attn_bwd_dev(
        &self, q: *mut c_void, dctx: *mut c_void, k: *mut c_void, v: *mut c_void,
        dq: *mut c_void, dk: *mut c_void, dv: *mut c_void,
        probs: *mut c_void, dsmat: *mut c_void,
        b: usize, t: usize, cap: usize, d: usize, nh: usize, hd: usize, scale: f32,
        half: bool,
    ) -> Result<()> {
        self.dev_zero_async(dk, b * cap * d)?;
        self.dev_zero_async(dv, b * cap * d)?;
        let (mut bi, mut ti, mut ci, mut di, mut ni, mut hi) =
            (b as i32, t as i32, cap as i32, d as i32, nh as i32, hd as i32);
        let mut sc = scale;
        let mut hf = if half { 1i32 } else { 0i32 };
        let mut pad = 0i32;
        let mut qp = q; let mut dp = dctx; let mut kp = k; let mut vp = v;
        let mut dqp = dq; let mut prp = probs; let mut dsp = dsmat;
        let mut args_a: [*mut c_void; 16] = [
            &mut qp as *mut *mut c_void as *mut c_void,
            &mut dp as *mut *mut c_void as *mut c_void,
            &mut kp as *mut *mut c_void as *mut c_void,
            &mut vp as *mut *mut c_void as *mut c_void,
            &mut dqp as *mut *mut c_void as *mut c_void,
            &mut prp as *mut *mut c_void as *mut c_void,
            &mut dsp as *mut *mut c_void as *mut c_void,
            &mut bi as *mut i32 as *mut c_void,
            &mut ti as *mut i32 as *mut c_void,
            &mut ci as *mut i32 as *mut c_void,
            &mut di as *mut i32 as *mut c_void,
            &mut ni as *mut i32 as *mut c_void,
            &mut hi as *mut i32 as *mut c_void,
            &mut sc as *mut f32 as *mut c_void,
            &mut hf as *mut i32 as *mut c_void,
            &mut pad as *mut i32 as *mut c_void,
        ];
        if std::env::var_os("MFO_GPU_TRACE").is_some() {
            eprintln!("[hip] attn_bwd_a launch b={b} t={t} cap={cap} d={d} nh={nh} hd={hd}");
        }
        self.launch_raw("attn_bwd_a_m", &mut args_a, (b * t * nh) as u32, 256)?;
        let mut dkp = dk; let mut dvp = dv;
        let mut args_b: [*mut c_void; 17] = [
            &mut qp as *mut *mut c_void as *mut c_void,
            &mut dp as *mut *mut c_void as *mut c_void,
            &mut kp as *mut *mut c_void as *mut c_void,
            &mut vp as *mut *mut c_void as *mut c_void,
            &mut dkp as *mut *mut c_void as *mut c_void,
            &mut dvp as *mut *mut c_void as *mut c_void,
            &mut prp as *mut *mut c_void as *mut c_void,
            &mut dsp as *mut *mut c_void as *mut c_void,
            &mut bi as *mut i32 as *mut c_void,
            &mut ti as *mut i32 as *mut c_void,
            &mut ci as *mut i32 as *mut c_void,
            &mut di as *mut i32 as *mut c_void,
            &mut ni as *mut i32 as *mut c_void,
            &mut hi as *mut i32 as *mut c_void,
            &mut sc as *mut f32 as *mut c_void,
            &mut hf as *mut i32 as *mut c_void,
            &mut pad as *mut i32 as *mut c_void,
        ];
        if std::env::var_os("MFO_GPU_TRACE").is_some() {
            eprintln!("[hip] attn_bwd_b launch b={b} t={t} cap={cap} d={d} nh={nh} hd={hd}");
        }
        self.launch_raw("attn_bwd_b_m", &mut args_b, (b * t * nh) as u32, 256)
    }

    unsafe fn pack_heads_bf16(&self, src: *mut c_void, dst: *mut c_void, b: usize, t: usize, nh: usize, hd: usize) -> Result<()> {
        let grid = (b * t) as u32;
        let (mut bi, mut ti, mut ni, mut hi) = (b as i32, t as i32, nh as i32, hd as i32);
        let mut sp = src; let mut dp = dst;
        let mut args: [*mut c_void; 6] = [
            &mut sp as *mut *mut c_void as *mut c_void,
            &mut dp as *mut *mut c_void as *mut c_void,
            &mut bi as *mut i32 as *mut c_void,
            &mut ti as *mut i32 as *mut c_void,
            &mut ni as *mut i32 as *mut c_void,
            &mut hi as *mut i32 as *mut c_void,
        ];
        self.launch_raw("pack_heads_bf16_k", &mut args, grid.max(1), 256)
    }

    unsafe fn unpack_heads(&self, src: *mut c_void, dst: *mut c_void, b: usize, t: usize, nh: usize, hd: usize) -> Result<()> {
        let grid = (b * t) as u32;
        let (mut bi, mut ti, mut ni, mut hi) = (b as i32, t as i32, nh as i32, hd as i32);
        let mut sp = src; let mut dp = dst;
        let mut args: [*mut c_void; 6] = [
            &mut sp as *mut *mut c_void as *mut c_void,
            &mut dp as *mut *mut c_void as *mut c_void,
            &mut bi as *mut i32 as *mut c_void,
            &mut ti as *mut i32 as *mut c_void,
            &mut ni as *mut i32 as *mut c_void,
            &mut hi as *mut i32 as *mut c_void,
        ];
        self.launch_raw("unpack_heads_k", &mut args, grid.max(1), 256)
    }

    unsafe fn unpack_heads_bf16(&self, src: *mut c_void, dst: *mut c_void, b: usize, t: usize, nh: usize, hd: usize) -> Result<()> {
        let grid = (b * t) as u32;
        let (mut bi, mut ti, mut ni, mut hi) = (b as i32, t as i32, nh as i32, hd as i32);
        let mut sp = src; let mut dp = dst;
        let mut args: [*mut c_void; 6] = [
            &mut sp as *mut *mut c_void as *mut c_void,
            &mut dp as *mut *mut c_void as *mut c_void,
            &mut bi as *mut i32 as *mut c_void,
            &mut ti as *mut i32 as *mut c_void,
            &mut ni as *mut i32 as *mut c_void,
            &mut hi as *mut i32 as *mut c_void,
        ];
        self.launch_raw("unpack_heads_bf16_k", &mut args, grid.max(1), 256)
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn attn_fwd_batched_bf16(
        &self, q: *mut c_void, k: *mut c_void, v: *mut c_void, out: *mut c_void,
        p_bf: *mut c_void, scores_bf: *mut c_void,
        qh: *mut c_void, kh: *mut c_void, vh: *mut c_void, tmp_bf: *mut c_void,
        b: usize, t: usize, _d: usize, nh: usize, hd: usize, scale: f32,
    ) -> Result<()> {
        let heads = b * nh;
        let prof = std::env::var_os("MFO_ATTN_PROFILE").is_some();
        let t0 = std::time::Instant::now();
        self.pack_heads_bf16(q, qh, b, t, nh, hd)?;
        self.pack_heads_bf16(k, kh, b, t, nh, hd)?;
        self.pack_heads_bf16(v, vh, b, t, nh, hd)?;
        if prof { self.sync()?; }
        let t1 = std::time::Instant::now();
        self.batched_gemm_bf16_c16(112, 111, t, t, hd, kh, hd, t * hd, qh, hd, t * hd, scores_bf, t, t * t, heads)?;
        if prof { self.sync()?; }
        let t2 = std::time::Instant::now();
        let mut sp = scores_bf;
        let mut pp = p_bf;
        let mut ti = t as i32;
        let mut sc = scale;
        let mut pad = 0i32;
        let mut rows = (heads * t) as i32;
        let mut args: [*mut c_void; 6] = [
            &mut sp as *mut *mut c_void as *mut c_void,
            &mut pp as *mut *mut c_void as *mut c_void,
            &mut ti as *mut i32 as *mut c_void,
            &mut sc as *mut f32 as *mut c_void,
            &mut pad as *mut i32 as *mut c_void,
            &mut rows as *mut i32 as *mut c_void,
        ];
        self.launch_raw("attn_softmax_bf16_scores_k", &mut args, ((heads * t + 7) / 8) as u32, 256)?;
        if prof { self.sync()?; }
        let t3 = std::time::Instant::now();
        self.batched_gemm_bf16_c16(111, 111, hd, t, t, vh, hd, t * hd, p_bf, t, t * t, tmp_bf, hd, t * hd, heads)?;
        if prof { self.sync()?; }
        let t4 = std::time::Instant::now();
        self.unpack_heads_bf16(tmp_bf, out, b, t, nh, hd)?;
        if prof {
            self.sync()?;
            let t5 = std::time::Instant::now();
            eprintln!("[attn-fwd] pack={:?} qk={:?} softmax={:?} pv={:?} unpack={:?} total={:?}",
                t1-t0, t2-t1, t3-t2, t4-t3, t5-t4, t5-t0);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn attn_bwd_batched_bf16(
        &self, q: *mut c_void, k: *mut c_void, v: *mut c_void, p_bf: *mut c_void,
        dctx: *mut c_void, dq: *mut c_void, dk: *mut c_void, dv: *mut c_void,
        dprob_bf: *mut c_void, ds_bf: *mut c_void,
        qh: *mut c_void, kh: *mut c_void, vh: *mut c_void,
        doh: *mut c_void, tmp_bf: *mut c_void,
        b: usize, t: usize, _d: usize, nh: usize, hd: usize, scale: f32,
    ) -> Result<()> {
        let heads = b * nh;
        let prof = std::env::var_os("MFO_ATTN_PROFILE").is_some();
        let t0 = std::time::Instant::now();
        self.pack_heads_bf16(q, qh, b, t, nh, hd)?;
        self.pack_heads_bf16(k, kh, b, t, nh, hd)?;
        self.pack_heads_bf16(v, vh, b, t, nh, hd)?;
        self.pack_heads_bf16(dctx, doh, b, t, nh, hd)?;
        if prof { self.sync()?; }
        let t1 = std::time::Instant::now();
        self.batched_gemm_bf16_c16(112, 111, t, t, hd, vh, hd, t * hd, doh, hd, t * hd, dprob_bf, t, t * t, heads)?;
        if prof { self.sync()?; }
        let t2 = std::time::Instant::now();
        let mut pp = p_bf;
        let mut dpp = dprob_bf;
        let mut dsp = ds_bf;
        let mut ti = t as i32;
        let mut sc = scale;
        let mut pad = 0i32;
        let mut rows = (heads * t) as i32;
        let mut args: [*mut c_void; 7] = [
            &mut pp as *mut *mut c_void as *mut c_void,
            &mut dpp as *mut *mut c_void as *mut c_void,
            &mut dsp as *mut *mut c_void as *mut c_void,
            &mut ti as *mut i32 as *mut c_void,
            &mut sc as *mut f32 as *mut c_void,
            &mut pad as *mut i32 as *mut c_void,
            &mut rows as *mut i32 as *mut c_void,
        ];
        self.launch_raw("attn_ds_bf16_scores_k", &mut args, ((heads * t + 7) / 8) as u32, 256)?;
        if prof { self.sync()?; }
        let t3 = std::time::Instant::now();
        self.batched_gemm_bf16_c16(111, 112, hd, t, t, doh, hd, t * hd, p_bf, t, t * t, tmp_bf, hd, t * hd, heads)?;
        self.unpack_heads_bf16(tmp_bf, dv, b, t, nh, hd)?;
        self.batched_gemm_bf16_c16(111, 111, hd, t, t, kh, hd, t * hd, ds_bf, t, t * t, tmp_bf, hd, t * hd, heads)?;
        self.unpack_heads_bf16(tmp_bf, dq, b, t, nh, hd)?;
        self.batched_gemm_bf16_c16(111, 112, hd, t, t, qh, hd, t * hd, ds_bf, t, t * t, tmp_bf, hd, t * hd, heads)?;
        self.unpack_heads_bf16(tmp_bf, dk, b, t, nh, hd)?;
        if prof {
            self.sync()?;
            let t4 = std::time::Instant::now();
            eprintln!("[attn-bwd] pack={:?} dP={:?} ds={:?} dV/dQ/dK={:?} total={:?}",
                t1-t0, t2-t1, t3-t2, t4-t3, t4-t0);
        }
        Ok(())
    }

    /// Attention forward with strided-batched hipBLAS SGEMM.
    #[allow(clippy::too_many_arguments)]
    unsafe fn attn_fwd_batched(
        &self, q: *mut c_void, k: *mut c_void, v: *mut c_void, out: *mut c_void,
        p: *mut c_void, scores: *mut c_void,
        b: usize, t: usize, d: usize, nh: usize, hd: usize, scale: f32,
    ) -> Result<()> {
        let off = |base: *mut c_void, elems: usize| -> *mut c_void {
            (base as *mut u8).add(elems * 4) as *mut c_void
        };
        for bi in 0..b {
            let qb = off(q, bi * t * d);
            let kb = off(k, bi * t * d);
            let sb = off(scores, bi * nh * t * t);
            self.batched_gemm(112, 111, t, t, hd, kb, d, hd, qb, d, hd, sb, t, t * t, nh)?;
        }
        let mut sp = scores;
        let mut pp = p;
        let mut ti = t as i32;
        let mut sc = scale;
        let mut pad = 0i32;
        let mut args: [*mut c_void; 5] = [
            &mut sp as *mut *mut c_void as *mut c_void,
            &mut pp as *mut *mut c_void as *mut c_void,
            &mut ti as *mut i32 as *mut c_void,
            &mut sc as *mut f32 as *mut c_void,
            &mut pad as *mut i32 as *mut c_void,
        ];
        self.launch_raw("attn_softmax_k", &mut args, (b * nh * t) as u32, 128)?;
        for bi in 0..b {
            let pb = off(p, bi * nh * t * t);
            let vb = off(v, bi * t * d);
            let ob = off(out, bi * t * d);
            self.batched_gemm(111, 111, hd, t, t, vb, d, hd, pb, t, t * t, ob, d, hd, nh)?;
        }
        Ok(())
    }

    /// Attention backward with strided-batched hipBLAS SGEMM.
    #[allow(clippy::too_many_arguments)]
    unsafe fn attn_bwd_batched(
        &self, q: *mut c_void, k: *mut c_void, v: *mut c_void, p: *mut c_void,
        dctx: *mut c_void, dq: *mut c_void, dk: *mut c_void, dv: *mut c_void,
        dprob: *mut c_void, ds: *mut c_void,
        b: usize, t: usize, d: usize, nh: usize, hd: usize, scale: f32,
    ) -> Result<()> {
        let off = |base: *mut c_void, elems: usize| -> *mut c_void {
            (base as *mut u8).add(elems * 4) as *mut c_void
        };
        for bi in 0..b {
            let vb = off(v, bi * t * d);
            let dob = off(dctx, bi * t * d);
            let dpb = off(dprob, bi * nh * t * t);
            self.batched_gemm(112, 111, t, t, hd, vb, d, hd, dob, d, hd, dpb, t, t * t, nh)?;
        }
        let mut pp = p;
        let mut dpp = dprob;
        let mut dsp = ds;
        let mut ti = t as i32;
        let mut sc = scale;
        let mut pad = 0i32;
        let mut args: [*mut c_void; 6] = [
            &mut pp as *mut *mut c_void as *mut c_void,
            &mut dpp as *mut *mut c_void as *mut c_void,
            &mut dsp as *mut *mut c_void as *mut c_void,
            &mut ti as *mut i32 as *mut c_void,
            &mut sc as *mut f32 as *mut c_void,
            &mut pad as *mut i32 as *mut c_void,
        ];
        self.launch_raw("attn_ds_k", &mut args, (b * nh * t) as u32, 128)?;
        for bi in 0..b {
            let dob = off(dctx, bi * t * d);
            let pb = off(p, bi * nh * t * t);
            let dvb = off(dv, bi * t * d);
            self.batched_gemm(111, 112, hd, t, t, dob, d, hd, pb, t, t * t, dvb, d, hd, nh)?;
        }
        for bi in 0..b {
            let kb = off(k, bi * t * d);
            let dsb = off(ds, bi * nh * t * t);
            let dqb = off(dq, bi * t * d);
            self.batched_gemm(111, 111, hd, t, t, kb, d, hd, dsb, t, t * t, dqb, d, hd, nh)?;
        }
        for bi in 0..b {
            let qb = off(q, bi * t * d);
            let dsb = off(ds, bi * nh * t * t);
            let dkb = off(dk, bi * t * d);
            self.batched_gemm(111, 112, hd, t, t, qb, d, hd, dsb, t, t * t, dkb, d, hd, nh)?;
        }
        Ok(())
    }

    unsafe fn rope_dev(
        &self, q: *mut c_void, k: *mut c_void, cosv: *mut c_void, sinv: *mut c_void,
        rows: usize, t: usize, nh: usize, half: usize, d: usize, backward: bool,
    ) -> Result<()> {
        let (mut r, mut tt, mut n, mut hf, mut dd, mut bw, mut pad) =
            (rows as i32, t as i32, nh as i32, half as i32, d as i32, backward as i32, 0i32);
        let mut qp = q; let mut kp = k; let mut cp = cosv; let mut spp = sinv;
        let mut args: [*mut c_void; 11] = [
            &mut qp as *mut *mut c_void as *mut c_void,
            &mut kp as *mut *mut c_void as *mut c_void,
            &mut cp as *mut *mut c_void as *mut c_void,
            &mut spp as *mut *mut c_void as *mut c_void,
            &mut r as *mut i32 as *mut c_void,
            &mut tt as *mut i32 as *mut c_void,
            &mut n as *mut i32 as *mut c_void,
            &mut hf as *mut i32 as *mut c_void,
            &mut dd as *mut i32 as *mut c_void,
            &mut bw as *mut i32 as *mut c_void,
            &mut pad as *mut i32 as *mut c_void,
        ];
        let grid = (((rows * nh * half) as u64 + 255) / 256).min(65535) as u32;
        self.launch_raw("rope_k", &mut args, grid, 256)
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn attention_forward_resident(
    l: usize, layers: usize, x_in: &[f32], out_xmid: &mut [f32], cos: &[f32], sin: &[f32],
    n: usize, d: usize, nh: usize, hd: usize, b: usize, t: usize, cap: usize,
    wq: &[f32], wk: &[f32], wv: &[f32], wo: &[f32], gamma1: &[f32],
) -> bool {
    if crate::gpu::backend::vendor() == crate::gpu::backend::Vendor::Cuda {
        return crate::gpu::cuda_resident::attention_forward_resident(l, layers, x_in, out_xmid, cos, sin, n, d, nh, hd, b, t, cap, wq, wk, wv, wo, gamma1);
    }
    if crate::gpu::backend::vendor() == crate::gpu::backend::Vendor::Musa {
        return crate::gpu::musa_resident::attention_forward_resident(l, layers, x_in, out_xmid, cos, sin, n, d, nh, hd, b, t, cap, wq, wk, wv, wo, gamma1);
    }
    if !resident_ready() || !enabled() || cap != t {
        return false;
    }
    let (Some(qd), Some(kd), Some(vd), Some(od)) = (
        resident_weight_ptr(wq), resident_weight_ptr(wk),
        resident_weight_ptr(wv), resident_weight_ptr(wo),
    ) else { return false; };
    let r = with_ctx(|c| unsafe {
        c.ensure_attn(layers, b, t, cap, d, nh, hd)?;
        let cache = attn_cache().lock().unwrap();
        let cc = cache.as_ref().ok_or_else(|| Error::msg("attention cache 未初始化"))?;
        c.clear_bf16_cache();
        let lay = &cc.layers[l];
        let xd = lay.xin;
        let gd = c.buffer(d * 4)?;
        let kt = c.buffer(n * d * 4)?;
        let vt = c.buffer(n * d * 4)?;
        let cob = c.buffer(t * (hd / 2) * 4)?;
        let sib = c.buffer(t * (hd / 2) * 4)?;
        let odb = c.buffer(n * d * 4)?;
        let res = (|| {
            c.up(xd, x_in)?;
            c.up(gd, gamma1)?;
            c.up(cob, cos)?;
            c.up(sib, sin)?;
            let mut rows = n as i32;
            let mut dd = d as i32;
            let mut eps = 1e-5f32;
            let mut pad = 0i32;
            let mut xp = xd; let mut gp = gd; let mut op = lay.xn1;
            let mut args: [*mut c_void; 7] = [
                &mut xp as *mut *mut c_void as *mut c_void,
                &mut gp as *mut *mut c_void as *mut c_void,
                &mut op as *mut *mut c_void as *mut c_void,
                &mut rows as *mut i32 as *mut c_void,
                &mut dd as *mut i32 as *mut c_void,
                &mut eps as *mut f32 as *mut c_void,
                &mut pad as *mut i32 as *mut c_void,
            ];
            c.launch_raw("rmsnorm_fwd_k", &mut args, n as u32, 128)?;
            c.sync()?;
            c.gemm_dev3_async("gemm_nt", n, d, d, lay.xn1, qd, lay.q, false)?;
            c.gemm_dev3_async("gemm_nt", n, d, d, lay.xn1, kd, kt, false)?;
            c.gemm_dev3_async("gemm_nt", n, d, d, lay.xn1, vd, vt, false)?;
            c.rope_dev(lay.q, kt, cob, sib, n, t, nh, hd / 2, d, false)?;
            // copy post-RoPE K and V into the layer cache (cap == t)
            c.dev_copy(lay.kv_k, kt, n * d)?;
            c.dev_copy(lay.kv_v, vt, n * d)?;
            let scale = 1.0f32 / (hd as f32).sqrt();
            if cc.attn_bf16 {
                c.attn_fwd_batched_bf16(
                    lay.q, lay.kv_k, lay.kv_v, lay.ctx, lay.p_bf, cc.scores_bf,
                    cc.qh, cc.kh, cc.vh, cc.tmp_bf,
                    b, t, d, nh, hd, scale,
                )?;
            } else if cc.batched {
                c.attn_fwd_batched(
                    lay.q, lay.kv_k, lay.kv_v, lay.ctx, lay.p, cc.probs,
                    b, t, d, nh, hd, scale,
                )?;
            } else {
                c.attn_fwd_dev(lay.q, lay.kv_k, lay.kv_v, lay.ctx, b, t, cap, d, nh, hd, scale)?;
            }
            c.dev_copy(odb, xd, n * d)?;
            c.gemm_dev3_async("gemm_nt", n, d, d, lay.ctx, od, odb, true)?;
            c.sync()?;
            c.down(odb, out_xmid)?;
            Ok(())
        })();
        c.release(gd, d * 4);
        c.release(kt, n * d * 4);
        c.release(vt, n * d * 4);
        c.release(cob, t * (hd / 2) * 4);
        c.release(sib, t * (hd / 2) * 4);
        c.release(odb, n * d * 4);
        res
    });
    match r {
        Some(Ok(())) => true,
        Some(Err(e)) => {
            eprintln!("attention device 前向内部错误: {e}");
            false
        }
        None => {
            eprintln!("attention device 前向: HIP context 不可用");
            false
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn attention_backward_resident(
    l: usize, layers: usize, d_xmid: &[f32], dx_in: &mut [f32], dgamma1: &mut [f32],
    cos: &[f32], sin: &[f32], n: usize, d: usize, nh: usize, hd: usize,
    b: usize, t: usize, cap: usize, x_in: &[f32], gamma1: &[f32],
    wq: &[f32], wk: &[f32], wv: &[f32], wo: &[f32],
    gwq: &mut [f32], gwk: &mut [f32], gwv: &mut [f32], gwo: &mut [f32],
) -> bool {
    if crate::gpu::backend::vendor() == crate::gpu::backend::Vendor::Cuda {
        return crate::gpu::cuda_resident::attention_backward_resident(l, layers, d_xmid, dx_in, dgamma1, cos, sin, n, d, nh, hd, b, t, cap, x_in, gamma1, wq, wk, wv, wo, gwq, gwk, gwv, gwo);
    }
    if crate::gpu::backend::vendor() == crate::gpu::backend::Vendor::Musa {
        return crate::gpu::musa_resident::attention_backward_resident(l, layers, d_xmid, dx_in, dgamma1, cos, sin, n, d, nh, hd, b, t, cap, x_in, gamma1, wq, wk, wv, wo, gwq, gwk, gwv, gwo);
    }
    if !resident_ready() || !enabled() || cap != t {
        return false;
    }
    let (Some(qd), Some(kd), Some(vd), Some(od)) = (
        resident_weight_ptr(wq), resident_weight_ptr(wk),
        resident_weight_ptr(wv), resident_weight_ptr(wo),
    ) else { return false; };
    let (Some(gqd), Some(gkd), Some(gvd), Some(god)) = (
        resident_grad_ptr(gwq), resident_grad_ptr(gwk),
        resident_grad_ptr(gwv), resident_grad_ptr(gwo),
    ) else { return false; };
    let r = with_ctx(|c| unsafe {
        c.ensure_attn(layers, b, t, cap, d, nh, hd)?;
        let cache = attn_cache().lock().unwrap();
        let cc = cache.as_ref().ok_or_else(|| Error::msg("attention cache 未初始化"))?;
        c.clear_bf16_cache();
        let lay = &cc.layers[l];
        let dd = c.buffer(n * d * 4)?;
        let cob = c.buffer(t * (hd / 2) * 4)?;
        let sib = c.buffer(t * (hd / 2) * 4)?;
        let res = (|| {
            c.up(dd, d_xmid)?;
            c.up(cob, cos)?;
            c.up(sib, sin)?;
            // dWo = d_xmid^T · ctx
            c.gemm_dev3_async("gemm_tn", d, d, n, dd, lay.ctx, god, false)?;
            // d_ctx = d_xmid · Wo^T
            c.gemm_dev3_async("gemm_nn", n, d, d, dd, od, cc.dctx, false)?;
            let scale = 1.0f32 / (hd as f32).sqrt();
            if cc.attn_bf16 {
                c.attn_bwd_batched_bf16(
                    lay.q, lay.kv_k, lay.kv_v, lay.p_bf,
                    cc.dctx, cc.dq, cc.dk, cc.dv, cc.scores_bf, cc.ds_bf,
                    cc.qh, cc.kh, cc.vh, cc.doh, cc.tmp_bf,
                    b, t, d, nh, hd, scale,
                )?;
            } else if cc.batched {
                c.attn_bwd_batched(
                    lay.q, lay.kv_k, lay.kv_v, lay.p,
                    cc.dctx, cc.dq, cc.dk, cc.dv, cc.probs, cc.dsmat,
                    b, t, d, nh, hd, scale,
                )?;
            } else {
                c.attn_bwd_dev(
                    lay.q, cc.dctx, lay.kv_k, lay.kv_v,
                    cc.dq, cc.dk, cc.dv, cc.probs, cc.dsmat, b, t, cap, d, nh, hd, scale,
                    cc.probs_half,
                )?;
            }
            c.rope_dev(cc.dq, cc.dk, cob, sib, n, t, nh, hd / 2, d, true)?;
            // dWq/dWk/dWv
            c.gemm_dev3_async("gemm_tn", d, d, n, cc.dq, lay.xn1, gqd, false)?;
            c.gemm_dev3_async("gemm_tn", d, d, n, cc.dk, lay.xn1, gkd, false)?;
            c.gemm_dev3_async("gemm_tn", d, d, n, cc.dv, lay.xn1, gvd, false)?;
            // d_xn1 = dq·Wq^T + dk·Wk^T + dv·Wv^T
            c.gemm_dev3_async("gemm_nn", n, d, d, cc.dq, qd, cc.dxn1, false)?;
            c.gemm_dev3_async("gemm_nn", n, d, d, cc.dk, kd, cc.dxn1, true)?;
            c.gemm_dev3_async("gemm_nn", n, d, d, cc.dv, vd, cc.dxn1, true)?;
            c.sync()?;
            let mut dxn1 = vec![0.0f32; n * d];
            c.down(cc.dxn1, &mut dxn1)?;
            crate::transformer::rmsnorm_bwd_batch(x_in, gamma1, &dxn1, dx_in, dgamma1, n, d);
            for i in 0..n * d {
                dx_in[i] += d_xmid[i];
            }
            Ok(())
        })();
        c.release(dd, n * d * 4);
        c.release(cob, t * (hd / 2) * 4);
        c.release(sib, t * (hd / 2) * 4);
        res
    });
    match r {
        Some(Ok(())) => true,
        Some(Err(e)) => {
            eprintln!("attention device 反向内部错误: {e}");
            false
        }
        None => {
            eprintln!("attention device 反向: HIP context 不可用");
            false
        }
    }
}

/// End-to-end resident training equivalence check on a tiny model.
///
/// Runs the same batch twice: once through the non-resident HIP path and once
/// through the device-resident path, then compares loss and post-AdamW params.
/// Fully device-resident forward across all layers (currently MUSA only).
#[allow(clippy::too_many_arguments)]
pub(crate) fn forward_layers_device(
    cfg: &crate::transformer::TransformerConfig,
    p: &[f32],
    x0: &[f32],
    cos: &[f32],
    sin: &[f32],
    n: usize,
    b: usize,
    t: usize,
) -> Option<Vec<f32>> {
    if std::env::var("MFO_DEV_LAYERS").ok().as_deref() == Some("0") { return None; }
    if crate::gpu::backend::vendor() == crate::gpu::backend::Vendor::Musa {
        return crate::gpu::musa_resident::forward_layers_device(cfg, p, x0, cos, sin, n, b, t);
    }
    if crate::gpu::backend::vendor() == crate::gpu::backend::Vendor::Cuda {
        return crate::gpu::cuda_resident::forward_layers_device(cfg, p, x0, cos, sin, n, b, t);
    }
    forward_layers_device_hip(cfg, p, x0, cos, sin, n, b, t)
}

/// Fully device-resident backward across all layers (currently MUSA only).
#[allow(clippy::too_many_arguments)]
pub(crate) fn backward_layers_device(
    cfg: &crate::transformer::TransformerConfig,
    p: &[f32],
    g: &mut [f32],
    dcur: &[f32],
    cos: &[f32],
    sin: &[f32],
    n: usize,
    b: usize,
    t: usize,
) -> Option<Vec<f32>> {
    if std::env::var("MFO_DEV_LAYERS").ok().as_deref() == Some("0") { return None; }
    if crate::gpu::backend::vendor() == crate::gpu::backend::Vendor::Musa {
        return crate::gpu::musa_resident::backward_layers_device(cfg, p, g, dcur, cos, sin, n, b, t);
    }
    if crate::gpu::backend::vendor() == crate::gpu::backend::Vendor::Cuda {
        return crate::gpu::cuda_resident::backward_layers_device(cfg, p, g, dcur, cos, sin, n, b, t);
    }
    backward_layers_device_hip(cfg, p, g, dcur, cos, sin, n, b, t)
}

/// Fully device-resident forward for all layers (HIP).
///
/// The token-embedding output / RoPE tables are prepared on the host; layer
/// inputs, attention outputs, FFN inputs and caches stay in VRAM and only the
/// final layer output is downloaded.
#[allow(clippy::too_many_arguments)]
pub(crate) fn forward_layers_device_hip(
    cfg: &crate::transformer::TransformerConfig,
    p: &[f32],
    x0: &[f32],
    cos: &[f32],
    sin: &[f32],
    n: usize,
    b: usize,
    t: usize,
) -> Option<Vec<f32>> {
    if !resident_ready() || !enabled() || t == 0 || t > cfg.max_seq {
        return None;
    }
    let d = cfg.d_model;
    let f = cfg.d_ff;
    let nh = cfg.n_heads;
    let hd = d / nh;
    let layers = cfg.n_layers;
    let specs = crate::transformer::tensor_specs(cfg);
    let mut offs: HashMap<String, usize> = HashMap::new();
    for s in &specs {
        offs.insert(s.name.clone(), s.offset);
    }
    let off = |name: &str| -> Option<usize> { offs.get(name).copied() };
    let r = with_ctx(|c| -> Result<Vec<f32>> {
        unsafe {
            c.ensure_ffn(layers, n, d, f)?;
            c.ensure_attn(layers, b, t, t, d, nh, hd)?;
            let ffn = ffn_cache().lock().unwrap();
            let fc = ffn.as_ref().ok_or_else(|| Error::msg("FFN cache 未初始化"))?;
            let attn = attn_cache().lock().unwrap();
            let ac = attn.as_ref().ok_or_else(|| Error::msg("attention cache 未初始化"))?;
            let xfinal = c.buffer(n * d * 4)?;
            let normbuf = c.buffer(2 * layers * d * 4)?;
            let cosb = c.buffer(t * (hd / 2) * 4)?;
            let sinb = c.buffer(t * (hd / 2) * 4)?;
            let res = (|| -> Result<Vec<f32>> {
                c.up(cosb, cos)?;
                c.up(sinb, sin)?;
                c.up(ac.layers[0].xin, x0)?;
                // Upload all norm gammas once per step: per-layer H2D copies
                // serialize the HIP queue and cost far more than the copy.
                let mut gammas = vec![0.0f32; 2 * layers * d];
                for l in 0..layers {
                    let fo = off(&format!("blk.{l}.ffn_norm.weight"))
                        .ok_or_else(|| Error::msg(format!("找不到张量 blk.{l}.ffn_norm.weight")))?;
                    let ao = off(&format!("blk.{l}.attn_norm.weight"))
                        .ok_or_else(|| Error::msg(format!("找不到张量 blk.{l}.attn_norm.weight")))?;
                    gammas[(2 * l) * d..(2 * l + 1) * d].copy_from_slice(&p[fo..fo + d]);
                    gammas[(2 * l + 1) * d..(2 * l + 2) * d].copy_from_slice(&p[ao..ao + d]);
                }
                c.up(normbuf, &gammas)?;
                for l in 0..layers {
                    let t_lay = std::time::Instant::now();
                    c.clear_bf16_cache();
                    let al = &ac.layers[l];
                    let fl = &fc.layers[l];
                    let base = |name: &str| -> Result<usize> {
                        off(&format!("blk.{l}.{name}"))
                            .ok_or_else(|| Error::msg(format!("找不到张量 blk.{l}.{name}")))
                    };
                    let wqo = base("attn_q.weight")?;
                    let wko = base("attn_k.weight")?;
                    let wvo = base("attn_v.weight")?;
                    let woo = base("attn_output.weight")?;
                    let n1o = base("attn_norm.weight")?;
                    let w1o = base("ffn_gate.weight")?;
                    let w3o = base("ffn_up.weight")?;
                    let w2o = base("ffn_down.weight")?;
                    let n2o = base("ffn_norm.weight")?;
                    let (Some(qd), Some(kd), Some(vd), Some(od)) = (
                        resident_weight_ptr(&p[wqo..wqo + d * d]),
                        resident_weight_ptr(&p[wko..wko + d * d]),
                        resident_weight_ptr(&p[wvo..wvo + d * d]),
                        resident_weight_ptr(&p[woo..woo + d * d]),
                    ) else { return Err(Error::msg("attention 权重未常驻")) };
                    let (Some(w1d), Some(w3d), Some(w2d)) = (
                        resident_weight_ptr(&p[w1o..w1o + f * d]),
                        resident_weight_ptr(&p[w3o..w3o + f * d]),
                        resident_weight_ptr(&p[w2o..w2o + d * f]),
                    ) else { return Err(Error::msg("FFN 权重未常驻")) };
                    // ---------- attention ----------
                    let xin = al.xin;
                    let (mut rows, mut dd, mut eps, mut pad) = (n as i32, d as i32, 1e-5f32, 0i32);
                    let mut xp = xin;
                    let mut gp = (normbuf as *mut u8).add((2 * l + 1) * d * 4) as *mut c_void;
                    let mut op = al.xn1;
                    let mut args: [*mut c_void; 7] = [
                        &mut xp as *mut *mut c_void as *mut c_void,
                        &mut gp as *mut *mut c_void as *mut c_void,
                        &mut op as *mut *mut c_void as *mut c_void,
                        &mut rows as *mut i32 as *mut c_void,
                        &mut dd as *mut i32 as *mut c_void,
                        &mut eps as *mut f32 as *mut c_void,
                        &mut pad as *mut i32 as *mut c_void,
                    ];
                    c.launch_raw("rmsnorm_fwd_k", &mut args, n as u32, 128)?;
                    c.gemm_dev3_async("gemm_nt", n, d, d, al.xn1, qd, al.q, false)?;
                    c.gemm_dev3_async("gemm_nt", n, d, d, al.xn1, kd, al.kv_k, false)?;
                    c.gemm_dev3_async("gemm_nt", n, d, d, al.xn1, vd, al.kv_v, false)?;
                    c.rope_dev(al.q, al.kv_k, cosb, sinb, n, t, nh, hd / 2, d, false)?;
                    let scale = 1.0f32 / (hd as f32).sqrt();
                    if ac.attn_bf16 {
                        c.attn_fwd_batched_bf16(
                            al.q, al.kv_k, al.kv_v, al.ctx, al.p_bf, ac.scores_bf,
                            ac.qh, ac.kh, ac.vh, ac.tmp_bf,
                            b, t, d, nh, hd, scale,
                        )?;
                    } else if ac.batched {
                        c.attn_fwd_batched(
                            al.q, al.kv_k, al.kv_v, al.ctx, al.p, ac.probs,
                            b, t, d, nh, hd, scale,
                        )?;
                    } else {
                        c.attn_fwd_dev(
                            al.q, al.kv_k, al.kv_v, al.ctx, b, t, t, d, nh, hd, scale,
                        )?;
                    }
                    let xmid = fl.xmid;
                    c.dev_copy(xmid, xin, n * d)?;
                    c.gemm_dev3_async("gemm_nt", n, d, d, al.ctx, od, xmid, true)?;
                    let t_attn = t_lay.elapsed();
                    let t_ffn0 = std::time::Instant::now();
                    // ---------- FFN ----------
                    c.clear_bf16_cache();
                    let mut xp2 = xmid;
                    let mut gp2 = (normbuf as *mut u8).add((2 * l) * d * 4) as *mut c_void;
                    let mut op2 = fl.xn2;
                    let mut args2: [*mut c_void; 7] = [
                        &mut xp2 as *mut *mut c_void as *mut c_void,
                        &mut gp2 as *mut *mut c_void as *mut c_void,
                        &mut op2 as *mut *mut c_void as *mut c_void,
                        &mut rows as *mut i32 as *mut c_void,
                        &mut dd as *mut i32 as *mut c_void,
                        &mut eps as *mut f32 as *mut c_void,
                        &mut pad as *mut i32 as *mut c_void,
                    ];
                    c.launch_raw("rmsnorm_fwd_k", &mut args2, n as u32, 128)?;
                    c.gemm_dev3_async("gemm_nt", n, f, d, fl.xn2, w1d, fl.gate, false)?;
                    c.gemm_dev3_async("gemm_nt", n, f, d, fl.xn2, w3d, fl.up, false)?;
                    let total = n * f;
                    let mut gtp = fl.gate; let mut upp = fl.up; let mut hp = fl.h;
                    let mut nn = total as i64;
                    let mut sargs: [*mut c_void; 4] = [
                        &mut gtp as *mut *mut c_void as *mut c_void,
                        &mut upp as *mut *mut c_void as *mut c_void,
                        &mut hp as *mut *mut c_void as *mut c_void,
                        &mut nn as *mut i64 as *mut c_void,
                    ];
                    c.launch_raw("silu_mul_k", &mut sargs, ((total as u64 + 255) / 256).min(4096) as u32, 256)?;
                    let next = if l + 1 < layers { ac.layers[l + 1].xin } else { xfinal };
                    c.dev_copy(next, xmid, n * d)?;
                    c.gemm_dev3_async("gemm_nt", n, d, f, fl.h, w2d, next, true)?;
                    if (l == 0 || l + 1 == layers) && std::env::var_os("MFO_LAYER_TIME").is_some() {
                        eprintln!("[devfwd] l={l} attn={:?} ffn={:?} total={:?}", t_attn, t_ffn0.elapsed(), t_lay.elapsed());
                    }
                }
                c.sync()?;
                let mut out = vec![0.0f32; n * d];
                c.down(xfinal, &mut out)?;
                Ok(out)
            })();
            let _ = (c.release(xfinal, n * d * 4), c.release(normbuf, 2 * layers * d * 4));
            let _ = (c.release(cosb, t * (hd / 2) * 4), c.release(sinb, t * (hd / 2) * 4));
            res
        }
    });
    match r {
        Some(Ok(v)) => Some(v),
        Some(Err(e)) => {
            eprintln!("device 前向循环失败: {e}");
            None
        }
        None => None,
    }
}

/// Fully device-resident backward for all layers (HIP).
///
/// `x_in`/`xmid` are cached by the forward pass; dcur stays on the device
/// between layers and is downloaded once at the end.  Norm gains are host
/// parameters (1D tensors are not in `resident_ranges`), so gamma is uploaded
/// per layer and all dgamma segments are written to device scratch and added
/// to the host gradient buffer once at the end.
#[allow(clippy::too_many_arguments)]
pub(crate) fn backward_layers_device_hip(
    cfg: &crate::transformer::TransformerConfig,
    p: &[f32],
    g: &mut [f32],
    dcur: &[f32],
    cos: &[f32],
    sin: &[f32],
    n: usize,
    b: usize,
    t: usize,
) -> Option<Vec<f32>> {
    if !resident_ready() || !enabled() || t == 0 || t > cfg.max_seq {
        return None;
    }
    let d = cfg.d_model;
    let f = cfg.d_ff;
    let nh = cfg.n_heads;
    let hd = d / nh;
    let layers = cfg.n_layers;
    let add_w = !crate::transformer::fresh_grads();
    let specs = crate::transformer::tensor_specs(cfg);
    let mut offs: HashMap<String, usize> = HashMap::new();
    for s in &specs {
        offs.insert(s.name.clone(), s.offset);
    }
    let off = |name: &str| -> Option<usize> { offs.get(name).copied() };
    let r = with_ctx(|c| -> Result<Vec<f32>> {
        unsafe {
            c.ensure_ffn(layers, n, d, f)?;
            c.ensure_attn(layers, b, t, t, d, nh, hd)?;
            let ffn = ffn_cache().lock().unwrap();
            let fc = ffn.as_ref().ok_or_else(|| Error::msg("FFN cache 未初始化"))?;
            let attn = attn_cache().lock().unwrap();
            let ac = attn.as_ref().ok_or_else(|| Error::msg("attention cache 未初始化"))?;
            let dcur_dev = c.buffer(n * d * 4)?;
            let dg_dev = c.buffer(2 * layers * d * 4)?;
            let invbuf = c.buffer(n * 4)?;
            let normbuf = c.buffer(2 * layers * d * 4)?;
            let cosb = c.buffer(t * (hd / 2) * 4)?;
            let sinb = c.buffer(t * (hd / 2) * 4)?;
            let res = (|| -> Result<Vec<f32>> {
                c.up(dcur_dev, dcur)?;
                c.up(cosb, cos)?;
                c.up(sinb, sin)?;
                let mut gammas = vec![0.0f32; 2 * layers * d];
                for l in 0..layers {
                    let fo = off(&format!("blk.{l}.ffn_norm.weight"))
                        .ok_or_else(|| Error::msg(format!("找不到张量 blk.{l}.ffn_norm.weight")))?;
                    let ao = off(&format!("blk.{l}.attn_norm.weight"))
                        .ok_or_else(|| Error::msg(format!("找不到张量 blk.{l}.attn_norm.weight")))?;
                    gammas[(2 * l) * d..(2 * l + 1) * d].copy_from_slice(&p[fo..fo + d]);
                    gammas[(2 * l + 1) * d..(2 * l + 2) * d].copy_from_slice(&p[ao..ao + d]);
                }
                c.up(normbuf, &gammas)?;
                for l in (0..layers).rev() {
                    let t_lay = std::time::Instant::now();
                    c.clear_bf16_cache();
                    // ---------------- FFN ----------------
                    let lay = &fc.layers[l];
                    let base = |name: &str| -> Result<usize> {
                        off(&format!("blk.{l}.{name}"))
                            .ok_or_else(|| Error::msg(format!("找不到张量 blk.{l}.{name}")))
                    };
                    let w1o = base("ffn_gate.weight")?;
                    let w3o = base("ffn_up.weight")?;
                    let w2o = base("ffn_down.weight")?;
                    let n2o = base("ffn_norm.weight")?;
                    let (Some(w1d), Some(w3d), Some(w2d)) = (
                        resident_weight_ptr(&p[w1o..w1o + f * d]),
                        resident_weight_ptr(&p[w3o..w3o + f * d]),
                        resident_weight_ptr(&p[w2o..w2o + d * f]),
                    ) else { return Err(Error::msg("FFN 权重未常驻")) };
                    let (Some(g1d), Some(g3d), Some(g2d)) = (
                        resident_grad_ptr(&g[w1o..w1o + f * d]),
                        resident_grad_ptr(&g[w3o..w3o + f * d]),
                        resident_grad_ptr(&g[w2o..w2o + d * f]),
                    ) else { return Err(Error::msg("FFN 梯度未常驻")) };
                    c.gemm_dev3_async("gemm_tn", d, f, n, dcur_dev, lay.h, g2d, add_w)?;
                    c.gemm_dev3_async("gemm_nn", n, f, d, dcur_dev, w2d, fc.dffn, false)?;
                    let total = n * f;
                    let mut gp = lay.gate;
                    let mut up2 = lay.up;
                    let mut df = fc.dffn;
                    let mut da = fc.dgate;
                    let mut dup = fc.dup;
                    let mut nn = total as i64;
                    let mut args: [*mut c_void; 6] = [
                        &mut gp as *mut *mut c_void as *mut c_void,
                        &mut up2 as *mut *mut c_void as *mut c_void,
                        &mut df as *mut *mut c_void as *mut c_void,
                        &mut da as *mut *mut c_void as *mut c_void,
                        &mut dup as *mut *mut c_void as *mut c_void,
                        &mut nn as *mut i64 as *mut c_void,
                    ];
                    c.launch_raw("silu_bwd_k", &mut args, ((total as u64 + 255) / 256).min(4096) as u32, 256)?;
                    c.gemm_dev3_async("gemm_tn", f, d, n, fc.dgate, lay.xn2, g1d, add_w)?;
                    c.gemm_dev3_async("gemm_tn", f, d, n, fc.dup, lay.xn2, g3d, add_w)?;
                    c.gemm_dev3_async("gemm_nn", n, d, f, fc.dgate, w1d, fc.tmp, false)?;
                    c.gemm_dev3_async("gemm_nn", n, d, f, fc.dup, w3d, fc.tmp, true)?;
                    let mut xp = lay.xmid;
                    let mut dyp = fc.tmp;
                    let mut wp = (normbuf as *mut u8).add((2 * l) * d * 4) as *mut c_void;
                    let mut dxp = dcur_dev;
                    let mut resp = dcur_dev;
                    let mut invp = invbuf;
                    let mut ni = n as i32;
                    let mut di = d as i32;
                    let mut eps = 1e-5f32;
                    let mut rargs: [*mut c_void; 9] = [
                        &mut xp as *mut *mut c_void as *mut c_void,
                        &mut dyp as *mut *mut c_void as *mut c_void,
                        &mut wp as *mut *mut c_void as *mut c_void,
                        &mut dxp as *mut *mut c_void as *mut c_void,
                        &mut resp as *mut *mut c_void as *mut c_void,
                        &mut invp as *mut *mut c_void as *mut c_void,
                        &mut ni as *mut i32 as *mut c_void,
                        &mut di as *mut i32 as *mut c_void,
                        &mut eps as *mut f32 as *mut c_void,
                    ];
                    c.launch_raw("rmsnorm_bwd_dx_add_k", &mut rargs, n as u32, 256)?;
                    let mut xp2 = lay.xmid;
                    let mut dyp2 = fc.tmp;
                    let mut invp2 = invbuf;
                    let mut dgp = (dg_dev as *mut u8).add((2 * l) * d * 4) as *mut c_void;
                    let mut ni2 = n as i32;
                    let mut di2 = d as i32;
                    let mut gargs: [*mut c_void; 6] = [
                        &mut xp2 as *mut *mut c_void as *mut c_void,
                        &mut dyp2 as *mut *mut c_void as *mut c_void,
                        &mut invp2 as *mut *mut c_void as *mut c_void,
                        &mut dgp as *mut *mut c_void as *mut c_void,
                        &mut ni2 as *mut i32 as *mut c_void,
                        &mut di2 as *mut i32 as *mut c_void,
                    ];
                    c.launch_raw("rmsnorm_bwd_dgamma_k", &mut gargs, d.div_ceil(256) as u32, 256)?;

                    let t_ffn = t_lay.elapsed();
                    let t_a0 = std::time::Instant::now();
                    c.clear_bf16_cache();
                    // ---------------- Attention ----------------
                    let lay = &ac.layers[l];
                    let wqo = base("attn_q.weight")?;
                    let wko = base("attn_k.weight")?;
                    let wvo = base("attn_v.weight")?;
                    let woo = base("attn_output.weight")?;
                    let n1o = base("attn_norm.weight")?;
                    let (Some(qd), Some(kd), Some(vd), Some(od)) = (
                        resident_weight_ptr(&p[wqo..wqo + d * d]),
                        resident_weight_ptr(&p[wko..wko + d * d]),
                        resident_weight_ptr(&p[wvo..wvo + d * d]),
                        resident_weight_ptr(&p[woo..woo + d * d]),
                    ) else { return Err(Error::msg("attention 权重未常驻")) };
                    let (Some(gqd), Some(gkd), Some(gvd), Some(god)) = (
                        resident_grad_ptr(&g[wqo..wqo + d * d]),
                        resident_grad_ptr(&g[wko..wko + d * d]),
                        resident_grad_ptr(&g[wvo..wvo + d * d]),
                        resident_grad_ptr(&g[woo..woo + d * d]),
                    ) else { return Err(Error::msg("attention 梯度未常驻")) };
                    c.gemm_dev3_async("gemm_tn", d, d, n, dcur_dev, lay.ctx, god, add_w)?;
                    c.gemm_dev3_async("gemm_nn", n, d, d, dcur_dev, od, ac.dctx, false)?;
                    let scale = 1.0f32 / (hd as f32).sqrt();
                    if ac.attn_bf16 {
                        c.attn_bwd_batched_bf16(
                            lay.q, lay.kv_k, lay.kv_v, lay.p_bf,
                            ac.dctx, ac.dq, ac.dk, ac.dv, ac.scores_bf, ac.ds_bf,
                            ac.qh, ac.kh, ac.vh, ac.doh, ac.tmp_bf,
                            b, t, d, nh, hd, scale,
                        )?;
                    } else if ac.batched {
                        c.attn_bwd_batched(
                            lay.q, lay.kv_k, lay.kv_v, lay.p,
                            ac.dctx, ac.dq, ac.dk, ac.dv, ac.probs, ac.dsmat,
                            b, t, d, nh, hd, scale,
                        )?;
                    } else {
                        c.attn_bwd_dev(
                            lay.q, ac.dctx, lay.kv_k, lay.kv_v,
                            ac.dq, ac.dk, ac.dv, ac.probs, ac.dsmat,
                            b, t, t, d, nh, hd, scale, ac.probs_half,
                        )?;
                    }
                    c.rope_dev(ac.dq, ac.dk, cosb, sinb, n, t, nh, hd / 2, d, true)?;
                    c.gemm_dev3_async("gemm_tn", d, d, n, ac.dq, lay.xn1, gqd, add_w)?;
                    c.gemm_dev3_async("gemm_tn", d, d, n, ac.dk, lay.xn1, gkd, add_w)?;
                    c.gemm_dev3_async("gemm_tn", d, d, n, ac.dv, lay.xn1, gvd, add_w)?;
                    c.gemm_dev3_async("gemm_nn", n, d, d, ac.dq, qd, ac.dxn1, false)?;
                    c.gemm_dev3_async("gemm_nn", n, d, d, ac.dk, kd, ac.dxn1, true)?;
                    c.gemm_dev3_async("gemm_nn", n, d, d, ac.dv, vd, ac.dxn1, true)?;
                    let mut xp = lay.xin;
                    let mut dyp = ac.dxn1;
                    let mut wp = (normbuf as *mut u8).add((2 * l + 1) * d * 4) as *mut c_void;
                    let mut dxp = dcur_dev;
                    let mut resp = dcur_dev;
                    let mut invp = invbuf;
                    let mut ni = n as i32;
                    let mut di = d as i32;
                    let mut eps = 1e-5f32;
                    let mut rargs: [*mut c_void; 9] = [
                        &mut xp as *mut *mut c_void as *mut c_void,
                        &mut dyp as *mut *mut c_void as *mut c_void,
                        &mut wp as *mut *mut c_void as *mut c_void,
                        &mut dxp as *mut *mut c_void as *mut c_void,
                        &mut resp as *mut *mut c_void as *mut c_void,
                        &mut invp as *mut *mut c_void as *mut c_void,
                        &mut ni as *mut i32 as *mut c_void,
                        &mut di as *mut i32 as *mut c_void,
                        &mut eps as *mut f32 as *mut c_void,
                    ];
                    c.launch_raw("rmsnorm_bwd_dx_add_k", &mut rargs, n as u32, 256)?;
                    let mut xp2 = lay.xin;
                    let mut dyp2 = ac.dxn1;
                    let mut invp2 = invbuf;
                    let mut dgp = (dg_dev as *mut u8).add((2 * l + 1) * d * 4) as *mut c_void;
                    let mut ni2 = n as i32;
                    let mut di2 = d as i32;
                    let mut gargs: [*mut c_void; 6] = [
                        &mut xp2 as *mut *mut c_void as *mut c_void,
                        &mut dyp2 as *mut *mut c_void as *mut c_void,
                        &mut invp2 as *mut *mut c_void as *mut c_void,
                        &mut dgp as *mut *mut c_void as *mut c_void,
                        &mut ni2 as *mut i32 as *mut c_void,
                        &mut di2 as *mut i32 as *mut c_void,
                    ];
                    c.launch_raw("rmsnorm_bwd_dgamma_k", &mut gargs, d.div_ceil(256) as u32, 256)?;
                    if (l == 0 || l + 1 == layers) && std::env::var_os("MFO_LAYER_TIME").is_some() {
                        eprintln!("[devbwd] l={l} ffn={:?} attn={:?} total={:?}", t_ffn, t_a0.elapsed(), t_lay.elapsed());
                    }
                }
                c.sync()?;
                let mut out = vec![0.0f32; n * d];
                c.down(dcur_dev, &mut out)?;
                let mut dgh = vec![0.0f32; 2 * layers * d];
                c.down(dg_dev, &mut dgh)?;
                let mask = 0x3f;
                for (i, &v) in dgh.iter().enumerate() {
                    let l = (i / (2 * d)).min(layers - 1);
                    let kind = (i / d) % 2;
                    let col = i % d;
                    let name = if kind == 0 {
                        format!("blk.{l}.ffn_norm.weight")
                    } else {
                        format!("blk.{l}.attn_norm.weight")
                    };
                    if let Some(o) = off(&name) {
                        let idx = o + col;
                        if idx < g.len() { g[idx] += v; }
                    }
                }
                let _ = mask;
                Ok(out)
            })();
            let _ = (c.release(dcur_dev, n * d * 4), c.release(dg_dev, 2 * layers * d * 4));
            let _ = (c.release(invbuf, n * 4), c.release(normbuf, 2 * layers * d * 4));
            let _ = (c.release(cosb, t * (hd / 2) * 4), c.release(sinb, t * (hd / 2) * 4));
            res
        }
    });
    match r {
        Some(Ok(v)) => Some(v),
        Some(Err(e)) => {
            eprintln!("device 反向循环失败: {e}");
            None
        }
        None => None,
    }
}

pub(crate) fn resident_train_check() -> std::result::Result<String, String> {
    if crate::gpu::backend::vendor() == crate::gpu::backend::Vendor::Cuda {
        return crate::gpu::cuda_resident::resident_train_check();
    }
    if crate::gpu::backend::vendor() == crate::gpu::backend::Vendor::Musa {
        return crate::gpu::musa_resident::resident_train_check();
    }
    std::env::set_var("MFO_GPU_BACKEND", "hip");
    std::env::set_var("MFO_GPU_RESIDENT", "1");
    std::env::set_var("MFO_GPU_ATTN", "1");
    use crate::optim::AdamW;
    use crate::rng::Rng;
    use crate::transformer::{Transformer, TransformerConfig};
    let cfg = TransformerConfig {
        vocab_size: 64,
        d_model: 16,
        n_heads: 2,
        n_layers: 1,
        d_ff: 32,
        max_seq: 16,
        rope_theta: 10000.0,
        tie_embeddings: false,
    };
    cfg.validate().map_err(|e| e.to_string())?;
    let mut rng = Rng::new(7);
    let base = Transformer::new(cfg.clone(), &mut rng).map_err(|e| e.to_string())?;
    let p0 = base.params.clone();
    let (b, t) = (2usize, 8usize);
    let n = b * t;
    let tokens: Vec<u32> = (0..n).map(|i| ((i * 7 + 3) % 64) as u32).collect();
    let targets: Vec<u32> = (0..n).map(|i| ((i * 11 + 5) % 64) as u32).collect();
    let lr = 1e-4f32;
    let wd = 0.1f32;

    // Reference: non-resident HIP path.
    let mut ref_net = Transformer::from_params(cfg.clone(), p0.clone()).map_err(|e| e.to_string())?;
    let mut ref_opt = AdamW::new(ref_net.param_count(), lr, wd).map_err(|e| e.to_string())?;
    let ref_loss = ref_net
        .loss_and_backward_batch(&tokens, &targets, b, t)
        .map_err(|e| e.to_string())?;
    let ref_norm = crate::optim::global_norm(&ref_net.grads);
    ref_opt
        .step_pre_scaled(&mut ref_net.params, &ref_net.grads, None, 1.0)
        .map_err(|e| e.to_string())?;

    // Resident: params/grads/Adam/activations on device.
    let mut net = Transformer::from_params(cfg.clone(), p0).map_err(|e| e.to_string())?;
    let mut opt = AdamW::new(net.param_count(), lr, wd).map_err(|e| e.to_string())?;
    let ranges = crate::transformer::resident_ranges(&net.cfg);
    let (m_host, v_host) = opt.moments_mut();
    if !resident_init(&mut net.params, &mut net.grads, m_host, v_host, &ranges) {
        return Err("resident-check: 显存常驻初始化失败".into());
    }
    let loss = net
        .loss_and_backward_batch(&tokens, &targets, b, t)
        .map_err(|e| e.to_string())?;
    let host_norm = crate::optim::global_norm_skip(&net.grads, &ranges);
    let dev_norm = resident_grad_norm();
    let norm = ((host_norm as f64).powi(2) + (dev_norm as f64).powi(2)).sqrt() as f32;
    let (b1, b2) = opt.betas();
    opt.step_masked(&mut net.params, &net.grads, 1.0, &ranges)
        .map_err(|e| e.to_string())?;
    if !resident_step(lr, wd, b1, b2, opt.eps(), opt.t(), 1.0, 1.0) {
        return Err("resident-check: resident AdamW 失败".into());
    }
    let (m_host, v_host) = opt.moments_mut();
    resident_sync_state(&mut net.params, m_host, v_host);
    let dl = (loss - ref_loss).abs();
    let dn = (norm - ref_norm).abs();
    let mut dp = 0.0f32;
    for (a, c) in net.params.iter().zip(&ref_net.params) {
        dp = dp.max((a - c).abs());
    }
    if !loss.is_finite() || !norm.is_finite() {
        return Err("resident-check: loss/gnorm 非有限".into());
    }
    if dl > 2e-2 || dn > 2e-2 * (1.0 + ref_norm.abs()) || dp > 2e-4 {
        return Err(format!(
            "resident 训练与参考不一致: dloss={dl:.3e} dgnorm={dn:.3e} dparam={dp:.3e}"
        ));
    }
    Ok(format!(
        "resident 训练对比: loss {loss:.6}/{ref_loss:.6}, gnorm {norm:.4}/{ref_norm:.4}, dparam {dp:.2e}\n"
    ))
}

#[cfg(test)]
mod blas_layout_tests {
    // Emulates hipBLAS column-major SGEMM on row-major buffers and checks that
    // the op/lda/ldb/ldc mapping used by `Ctx::blas_gemm` is correct.
    fn col_get(buf: &[f32], row: usize, col: usize, ld: usize) -> f32 {
        buf[col * ld + row]
    }

    fn emulate(
        op_a: i32,
        op_b: i32,
        m: usize,
        n: usize,
        k: usize,
        a: &[f32],
        lda: usize,
        b: &[f32],
        ldb: usize,
        c: &mut [f32],
        ldc: usize,
    ) {
        for i in 0..m {
            for j in 0..n {
                let mut s = 0.0f32;
                for p in 0..k {
                    let av = if op_a == 112 {
                        col_get(a, p, i, lda)
                    } else {
                        col_get(a, i, p, lda)
                    };
                    let bv = if op_b == 112 {
                        col_get(b, j, p, ldb)
                    } else {
                        col_get(b, p, j, ldb)
                    };
                    s += av * bv;
                }
                c[j * ldc + i] = s;
            }
        }
    }

    #[test]
    fn row_major_gemm_mappings() {
        let (m, n, k) = (5usize, 7usize, 3usize);
        let a: Vec<f32> = (0..m * k).map(|i| i as f32 * 0.1 + 1.0).collect();
        let b_nt: Vec<f32> = (0..n * k).map(|i| i as f32 * 0.2 - 1.0).collect();
        let b_nn: Vec<f32> = (0..k * n).map(|i| i as f32 * 0.2 - 1.0).collect();
        let mut want = vec![0.0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut s = 0.0f32;
                for p in 0..k {
                    s += a[i * k + p] * b_nt[j * k + p];
                }
                want[i * n + j] = s;
            }
        }
        // nt: A'=B row-major [n,k] -> col k x n (T), B'=A [m,k] -> col k x m (N)
        let mut got = vec![0.0f32; n * m];
        emulate(112, 111, n, m, k, &b_nt, k, &a, k, &mut got, n);
        for i in 0..m {
            for j in 0..n {
                assert!((got[i * n + j] - want[i * n + j]).abs() < 1e-5);
            }
        }
        // nn
        let mut want_nn = vec![0.0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut s = 0.0f32;
                for p in 0..k {
                    s += a[i * k + p] * b_nn[p * n + j];
                }
                want_nn[i * n + j] = s;
            }
        }
        let mut got_nn = vec![0.0f32; n * m];
        emulate(111, 111, n, m, k, &b_nn, n, &a, k, &mut got_nn, n);
        for i in 0..m {
            for j in 0..n {
                assert!((got_nn[i * n + j] - want_nn[i * n + j]).abs() < 1e-5);
            }
        }
        // tn: C_row[m,n] = A_row[k,m]^T * B_row[k,n]
        let a_tn: Vec<f32> = (0..k * m).map(|i| i as f32 * 0.3 + 0.5).collect();
        let mut want_tn = vec![0.0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut s = 0.0f32;
                for p in 0..k {
                    s += a_tn[p * m + i] * b_nn[p * n + j];
                }
                want_tn[i * n + j] = s;
            }
        }
        let mut got_tn = vec![0.0f32; n * m];
        emulate(111, 112, n, m, k, &b_nn, n, &a_tn, m, &mut got_tn, n);
        for i in 0..m {
            for j in 0..n {
                assert!((got_tn[i * n + j] - want_tn[i * n + j]).abs() < 1e-5);
            }
        }
    }
}

#[cfg(test)]
mod bf16_tests {
    #[test]
    fn bf16_roundtrip() {
        for &x in &[0.0f32, 1.0, -1.0, 0.125, 1234.5, -0.0001, 1e30] {
            let b = super::f32_to_bf16(x);
            let y = super::bf16_to_f32(b);
            let rel = if x == 0.0 { y.abs() } else { ((y - x) / x).abs() };
            assert!(rel < 0.01, "x={x} y={y} rel={rel}");
        }
    }
}
