//! NVIDIA CUDA backend: runtime-compiled GEMM kernels via NVRTC + driver API.
//!
//! No build-time CUDA toolkit and no third-party crates: `libcuda.so` and
//! `libnvrtc.so` are loaded with `dlopen`, kernels are compiled at runtime for
//! the device's compute capability, and dispatched through the CUDA driver API.
//! OpenCL is no longer part of the automatic transformer path.

#![allow(non_snake_case, dead_code)]

use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::{c_char, c_void, CStr, CString};
use std::sync::{Mutex, OnceLock};

use super::dl::LibHandle;
use crate::error::{Error, Result};

type CuResult = i32;
type NvrtcResult = i32;
const CU_OK: CuResult = 0;
const NV_OK: NvrtcResult = 0;
type CUdeviceptr = u64;
type CUmodule = *mut c_void;
type CUfunction = *mut c_void;
type CUcontext = *mut c_void;
type NvrtcProgram = *mut c_void;

type FnInit = unsafe extern "C" fn(u32) -> CuResult;
type FnCount = unsafe extern "C" fn(*mut i32) -> CuResult;
type FnGet = unsafe extern "C" fn(*mut i32, i32) -> CuResult;
type FnCtxRetain = unsafe extern "C" fn(*mut CUcontext, i32) -> CuResult;
type FnCtxSet = unsafe extern "C" fn(CUcontext) -> CuResult;
type FnSync = unsafe extern "C" fn() -> CuResult;
type FnMalloc = unsafe extern "C" fn(*mut CUdeviceptr, usize) -> CuResult;
type FnFree = unsafe extern "C" fn(CUdeviceptr) -> CuResult;
type FnMemcpyH = unsafe extern "C" fn(CUdeviceptr, *const c_void, usize) -> CuResult;
type FnMemcpyD = unsafe extern "C" fn(*mut c_void, CUdeviceptr, usize) -> CuResult;
type FnModLoad = unsafe extern "C" fn(*mut CUmodule, *const c_void) -> CuResult;
type FnModFunc = unsafe extern "C" fn(*mut CUfunction, CUmodule, *const c_char) -> CuResult;
type FnLaunch = unsafe extern "C" fn(
    CUfunction,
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
) -> CuResult;
type FnErrName = unsafe extern "C" fn(CuResult) -> *const c_char;
type FnDevName = unsafe extern "C" fn(*mut c_char, i32, i32) -> CuResult;
type FnDevAttr = unsafe extern "C" fn(*mut i32, i32, i32) -> CuResult;
type FnRtcCreate = unsafe extern "C" fn(
    *mut NvrtcProgram,
    *const c_char,
    *const c_char,
    i32,
    *const *const c_char,
    *const *const c_char,
) -> NvrtcResult;
type FnRtcCompile = unsafe extern "C" fn(NvrtcProgram, i32, *const *const c_char) -> NvrtcResult;
type FnRtcSize = unsafe extern "C" fn(NvrtcProgram, *mut usize) -> NvrtcResult;
type FnRtcText = unsafe extern "C" fn(NvrtcProgram, *mut c_char) -> NvrtcResult;

struct Cu {
    init: FnInit,
    count: FnCount,
    get: FnGet,
    ctx_retain: FnCtxRetain,
    ctx_set: FnCtxSet,
    sync: FnSync,
    malloc: FnMalloc,
    free: FnFree,
    memcpy_h: FnMemcpyH,
    memcpy_d: FnMemcpyD,
    mod_load: FnModLoad,
    mod_func: FnModFunc,
    launch: FnLaunch,
    err_name: FnErrName,
    dev_name: FnDevName,
    dev_attr: FnDevAttr,
}

struct Rtc {
    create: FnRtcCreate,
    compile: FnRtcCompile,
    log_size: FnRtcSize,
    log: FnRtcText,
    ptx_size: FnRtcSize,
    ptx: FnRtcText,
}

const CUDA_ATTR_CC_MAJOR: i32 = 75;
const CUDA_ATTR_CC_MINOR: i32 = 76;

struct Ctx {
    _lib: LibHandle,
    _rtc_lib: LibHandle,
    cu: Cu,
    module: CUmodule,
    kernels: RefCell<HashMap<&'static str, CUfunction>>,
    name: String,
    sm: String,
}

unsafe impl Send for Ctx {}
unsafe impl Sync for Ctx {}

fn ordinal() -> usize {
    std::env::var("MFO_GPU_DEVICE").ok().and_then(|v| v.parse().ok()).unwrap_or(0)
}

fn cu_err(cu: &Cu, e: CuResult) -> String {
    unsafe {
        let p = (cu.err_name)(e);
        if p.is_null() { format!("CUDA error {e}") } else { CStr::from_ptr(p).to_string_lossy().into_owned() }
    }
}

fn cuda_libs() -> Vec<String> {
    let mut v = Vec::new();
    if let Ok(p) = std::env::var("MFO_CUDA_LIB") { v.push(p); }
    for name in ["libcuda.so.1", "libcuda.so", "/usr/lib/x86_64-linux-gnu/libcuda.so.1"] {
        v.push(name.into());
    }
    v
}

fn nvrtc_libs() -> Vec<String> {
    let mut v = Vec::new();
    if let Ok(p) = std::env::var("MFO_NVRTC_LIB") { v.push(p); }
    for name in [
        "libnvrtc.so", "libnvrtc.so.13", "libnvrtc.so.12", "libnvrtc.so.11.2", "libnvrtc.so.11.0",
        "/usr/local/cuda/lib64/libnvrtc.so",
        "/usr/local/cuda-13.0/lib64/libnvrtc.so",
        "/usr/local/cuda-12.8/lib64/libnvrtc.so",
    ] {
        v.push(name.into());
    }
    v
}

pub(crate) fn libs_present() -> bool {
    nvrtc_libs().iter().any(|p| LibHandle::open(p).is_some())
        && cuda_libs().iter().any(|p| LibHandle::open(p).is_some())
}

impl Ctx {
    fn open() -> std::result::Result<Self, String> {
        let mut last = String::from("未找到 CUDA 驱动/库");
        let rtc_path = nvrtc_libs().into_iter().find(|p| LibHandle::open(p).is_some())
            .ok_or("未找到 libnvrtc（可设 MFO_NVRTC_LIB）")?;
        let rtc_lib = LibHandle::open(&rtc_path).ok_or("libnvrtc 加载失败")?;
        for cand in cuda_libs() {
            let lib = match LibHandle::open(&cand) { Some(l) => l, None => continue };
            macro_rules! sym { ($l:expr,$n:literal,$t:ty) => {{ match $l.symbol($n) { Some(p)=>std::mem::transmute::<*mut c_void,$t>(p), None=>{last=format!("缺少符号 {}",$n); continue;} } }}; }
            let cu = unsafe { Cu {
                init: sym!(lib,"cuInit",FnInit), count: sym!(lib,"cuDeviceGetCount",FnCount),
                get: sym!(lib,"cuDeviceGet",FnGet), ctx_retain: sym!(lib,"cuDevicePrimaryCtxRetain",FnCtxRetain),
                ctx_set: sym!(lib,"cuCtxSetCurrent",FnCtxSet), sync: sym!(lib,"cuCtxSynchronize",FnSync),
                malloc: sym!(lib,"cuMemAlloc_v2",FnMalloc), free: sym!(lib,"cuMemFree_v2",FnFree),
                memcpy_h: sym!(lib,"cuMemcpyHtoD_v2",FnMemcpyH), memcpy_d: sym!(lib,"cuMemcpyDtoH_v2",FnMemcpyD),
                mod_load: sym!(lib,"cuModuleLoadData",FnModLoad), mod_func: sym!(lib,"cuModuleGetFunction",FnModFunc),
                launch: sym!(lib,"cuLaunchKernel",FnLaunch), err_name: sym!(lib,"cuGetErrorName",FnErrName),
                dev_name: sym!(lib,"cuDeviceGetName",FnDevName), dev_attr: sym!(lib,"cuDeviceGetAttribute",FnDevAttr),
            } };
            let rtc = unsafe { Rtc {
                create: sym!(rtc_lib,"nvrtcCreateProgram",FnRtcCreate),
                compile: sym!(rtc_lib,"nvrtcCompileProgram",FnRtcCompile),
                log_size: sym!(rtc_lib,"nvrtcGetProgramLogSize",FnRtcSize),
                log: sym!(rtc_lib,"nvrtcGetProgramLog",FnRtcText),
                ptx_size: sym!(rtc_lib,"nvrtcGetPTXSize",FnRtcSize),
                ptx: sym!(rtc_lib,"nvrtcGetPTX",FnRtcText),
            } };
            unsafe {
                if (cu.init)(0) != CU_OK { last = "cuInit 失败（无 NVIDIA 驱动）".into(); continue; }
                let mut count = 0i32;
                if (cu.count)(&mut count) != CU_OK || count <= 0 { last = "没有 CUDA 设备".into(); continue; }
                let ord = ordinal();
                if ord >= count as usize { last = format!("CUDA 设备序号 {ord} 越界"); continue; }
                let mut dev = 0i32;
                if (cu.get)(&mut dev, ord as i32) != CU_OK { last = "cuDeviceGet 失败".into(); continue; }
                let mut ctx: CUcontext = std::ptr::null_mut();
                if (cu.ctx_retain)(&mut ctx, dev) != CU_OK || ctx.is_null() { last = "创建 CUDA 上下文失败".into(); continue; }
                if (cu.ctx_set)(ctx) != CU_OK { last = "cuCtxSetCurrent 失败".into(); continue; }
                let mut buf = vec![0u8; 256];
                let name = if (cu.dev_name)(buf.as_mut_ptr() as *mut c_char, 256, dev) == CU_OK {
                    let end = buf.iter().position(|&b| b == 0).unwrap_or(256);
                    String::from_utf8_lossy(&buf[..end]).into_owned()
                } else { "CUDA device".into() };
                let mut maj = 0i32; let mut min = 0i32;
                let _ = (cu.dev_attr)(&mut maj, CUDA_ATTR_CC_MAJOR, dev);
                let _ = (cu.dev_attr)(&mut min, CUDA_ATTR_CC_MINOR, dev);
                if maj <= 0 { last = "无法读取 CUDA compute capability".into(); continue; }
                let sm = format!("sm_{maj}{min}");
                let ptx = match compile(&rtc, maj, min) { Ok(p) => p, Err(e) => { last = e; continue; } };
                let mut module: CUmodule = std::ptr::null_mut();
                let e = (cu.mod_load)(&mut module, ptx.as_ptr() as *const c_void);
                if e != CU_OK || module.is_null() { last = format!("cuModuleLoadData 失败: {}", cu_err(&cu, e)); continue; }
                crate::gpu::gemm::watchdog_start();
                return Ok(Ctx { _lib: lib, _rtc_lib: rtc_lib, cu, module, kernels: RefCell::new(HashMap::new()), name, sm });
            }
        }
        Err(last)
    }

    fn kernel(&self, name: &'static str) -> Result<CUfunction> {
        if let Some(&f) = self.kernels.borrow().get(name) { return Ok(f); }
        let c = CString::new(name).map_err(|e| Error::msg(e.to_string()))?;
        let mut f: CUfunction = std::ptr::null_mut();
        unsafe {
            let e = (self.cu.mod_func)(&mut f, self.module, c.as_ptr());
            if e != CU_OK || f.is_null() { return Err(Error::msg(format!("cuModuleGetFunction {name} 失败: {}", cu_err(&self.cu, e)))); }
        }
        self.kernels.borrow_mut().insert(name, f);
        Ok(f)
    }

    fn gemm(&self, kind: &'static str, m: usize, n: usize, k: usize,
            a: &[f32], b: &[f32], c: &mut [f32], add: bool) -> Result<()> {
        let f = self.kernel(kind)?;
        unsafe {
            let mut pa: CUdeviceptr = 0; let mut pb: CUdeviceptr = 0; let mut pc: CUdeviceptr = 0;
            let (ab, bb, cb) = (a.len() * 4, b.len() * 4, c.len() * 4);
            if (self.cu.malloc)(&mut pa, ab.max(4)) != CU_OK { return Err(Error::msg("cuMemAlloc A 失败")); }
            if (self.cu.malloc)(&mut pb, bb.max(4)) != CU_OK { let _=(self.cu.free)(pa); return Err(Error::msg("cuMemAlloc B 失败")); }
            if (self.cu.malloc)(&mut pc, cb.max(4)) != CU_OK { let _=(self.cu.free)(pa); let _=(self.cu.free)(pb); return Err(Error::msg("cuMemAlloc C 失败")); }
            let free_all = || { let _=(self.cu.free)(pa); let _=(self.cu.free)(pb); let _=(self.cu.free)(pc); };
            if (self.cu.memcpy_h)(pa, a.as_ptr() as *const c_void, ab) != CU_OK
                || (self.cu.memcpy_h)(pb, b.as_ptr() as *const c_void, bb) != CU_OK
                || (add && (self.cu.memcpy_h)(pc, c.as_ptr() as *const c_void, cb) != CU_OK)
            { free_all(); return Err(Error::msg("cuMemcpy H2D 失败")); }
            let mut p_m = m as i32; let mut p_n = n as i32; let mut p_k = k as i32; let mut p_add = i32::from(add);
            let mut aa = pa; let mut bb2 = pb; let mut cc = pc;
            let mut args: Vec<*mut c_void> = vec![
                &mut p_m as *mut i32 as *mut c_void, &mut p_n as *mut i32 as *mut c_void,
                &mut p_k as *mut i32 as *mut c_void, &mut aa as *mut CUdeviceptr as *mut c_void,
                &mut bb2 as *mut CUdeviceptr as *mut c_void, &mut cc as *mut CUdeviceptr as *mut c_void,
                &mut p_add as *mut i32 as *mut c_void,
            ];
            let gx = (n.div_ceil(64) * 16) as u32; let gy = (m.div_ceil(64) * 16) as u32;
            let e = (self.cu.launch)(f, gx, gy, 1, 16, 16, 1, 0, std::ptr::null_mut(), args.as_mut_ptr(), std::ptr::null_mut());
            if e != CU_OK { free_all(); return Err(Error::msg(format!("cuLaunchKernel 失败: {}", cu_err(&self.cu, e)))); }
            if (self.cu.sync)() != CU_OK { free_all(); return Err(Error::msg("cuCtxSynchronize 失败")); }
            let e = (self.cu.memcpy_d)(c.as_mut_ptr() as *mut c_void, pc, cb);
            free_all();
            if e != CU_OK { return Err(Error::msg("cuMemcpy D2H 失败")); }
        }
        if !c.iter().all(|v| v.is_finite()) { return Err(Error::msg("CUDA GEMM 输出非有限")); }
        Ok(())
    }
}

fn compile(rtc: &Rtc, maj: i32, min: i32) -> std::result::Result<Vec<u8>, String> {
    let src_noinc = super::hip::SRC.replace("#include <hip/hip_runtime.h>", "");
    let src = CString::new(src_noinc).map_err(|e| e.to_string())?;
    let name = CString::new("microforge_cuda.cu").unwrap();
    unsafe {
        let mut prog: NvrtcProgram = std::ptr::null_mut();
        if (rtc.create)(&mut prog, src.as_ptr(), name.as_ptr(), 0, std::ptr::null(), std::ptr::null()) != NV_OK {
            return Err("nvrtcCreateProgram 失败".into());
        }
        let opts = [format!("--gpu-architecture=compute_{maj}{min}")];
        let oc: Vec<CString> = opts.iter().map(|o| CString::new(o.as_str()).unwrap()).collect();
        let op: Vec<*const c_char> = oc.iter().map(|o| o.as_ptr()).collect();
        if (rtc.compile)(prog, op.len() as i32, op.as_ptr()) != NV_OK {
            let mut sz = 0usize; let _ = (rtc.log_size)(prog, &mut sz);
            let mut log = vec![0u8; sz.max(1)];
            let _ = (rtc.log)(prog, log.as_mut_ptr() as *mut c_char);
            return Err(format!("nvrtc 编译失败: {}", String::from_utf8_lossy(&log).trim()));
        }
        let mut sz = 0usize;
        if (rtc.ptx_size)(prog, &mut sz) != NV_OK || sz == 0 { return Err("nvrtcGetPTXSize 失败".into()); }
        let mut ptx = vec![0u8; sz];
        if (rtc.ptx)(prog, ptx.as_mut_ptr() as *mut c_char) != NV_OK { return Err("nvrtcGetPTX 失败".into()); }
        Ok(ptx)
    }
}

static GLOBAL: OnceLock<Mutex<Option<Ctx>>> = OnceLock::new();
static ENABLED: OnceLock<bool> = OnceLock::new();
static PROBE: OnceLock<std::result::Result<String, String>> = OnceLock::new();

fn global() -> &'static Mutex<Option<Ctx>> { GLOBAL.get_or_init(|| Mutex::new(None)) }

pub(crate) fn enabled() -> bool {
    *ENABLED.get_or_init(|| match Ctx::open() {
        Ok(c) => { eprintln!("CUDA 后端: {} ({})", c.name, c.sm); *global().lock().unwrap() = Some(c); true }
        Err(e) => { eprintln!("CUDA 后端不可用: {e}"); false }
    })
}

fn with_ctx<R>(f: impl FnOnce(&Ctx) -> Result<R>) -> Option<Result<R>> {
    let mut g = global().lock().ok()?;
    Some(f(g.as_mut()?))
}

fn cpu_ref(kind: &str, m: usize, n: usize, k: usize, a: &[f32], b: &[f32], c: &mut [f32]) {
    for row in 0..m { for col in 0..n { let mut s=0.0f32;
        for t in 0..k { s += match kind {
            "gemm_nt" => a[row*k+t] * b[col*k+t],
            "gemm_nn" => a[row*k+t] * b[t*n+col],
            _ => a[t*m+row] * b[t*n+col],
        }; }
        c[row*n+col]=s;
    } }
}

fn maxdiff(a: &[f32], b: &[f32]) -> f32 { a.iter().zip(b).map(|(x,y)|(x-y).abs()).fold(0.0,f32::max) }

pub(crate) fn gpu_check() -> std::result::Result<String, String> {
    let ctx = Ctx::open()?;
    let mut out = format!("CUDA 设备: {} ({})\n", ctx.name, ctx.sm);
    let shapes = [(37usize,53usize,29usize),(512,320,128),(512,128,320),(64,320,512)];
    for kind in ["gemm_nt","gemm_nn","gemm_tn"] {
        for &(m,n,k) in &shapes {
            let a: Vec<f32> = (0..m*k).map(|i| ((i*7+3)%17) as f32*0.1-0.8).collect();
            let b: Vec<f32> = (0..k*n).map(|i| ((i*5+1)%13) as f32*0.1-0.6).collect();
            let mut c = vec![0.0f32; m*n];
            ctx.gemm(kind, m, n, k, &a, &b, &mut c, false).map_err(|e| format!("{kind} {m}x{n}x{k} 失败: {e}"))?;
            let mut r = vec![0.0f32; m*n];
            cpu_ref(kind, m, n, k, &a, &b, &mut r);
            let e = maxdiff(&c, &r);
            out.push_str(&format!("{kind} {m}x{n}x{k} 误差 {e:.3e}\n"));
            if e > 2e-2*(1.0 + r.iter().fold(0.0f32,|m,v|m.max(v.abs()))) { return Err(format!("{kind} {m}x{n}x{k} 误差过大: {e}")); }
        }
    }
    PROBE.get_or_init(|| Ok(out.clone()));
    Ok(format!("{out}CUDA GEMM kernel 编译并执行成功"))
}

pub(crate) fn probe_ok() -> bool {
    match PROBE.get_or_init(|| {
        let mut g = match global().lock() { Ok(g)=>g, Err(_)=>return Err("CUDA 全局锁失败".into()) };
        match g.as_mut() { Some(c)=>gpu_check_ctx(c), None=>Err("CUDA context 未初始化".into()) }
    }) { Ok(_)=>true, Err(e)=>{ eprintln!("CUDA 自检失败: {e}"); false } }
}

fn gpu_check_ctx(ctx: &Ctx) -> std::result::Result<String, String> {
    let mut out = format!("CUDA 设备: {} ({})\n", ctx.name, ctx.sm);
    let shapes = [(37usize,53usize,29usize),(512,320,128)];
    for kind in ["gemm_nt","gemm_nn","gemm_tn"] {
        for &(m,n,k) in &shapes {
            let a: Vec<f32> = (0..m*k).map(|i| ((i*7+3)%17) as f32*0.1-0.8).collect();
            let b: Vec<f32> = (0..k*n).map(|i| ((i*5+1)%13) as f32*0.1-0.6).collect();
            let mut c = vec![0.0f32; m*n];
            ctx.gemm(kind, m, n, k, &a, &b, &mut c, false).map_err(|e| format!("{kind} 失败: {e}"))?;
            let mut r = vec![0.0f32; m*n];
            cpu_ref(kind, m, n, k, &a, &b, &mut r);
            let e = maxdiff(&c, &r);
            if e > 2e-2*(1.0 + r.iter().fold(0.0f32,|m,v|m.max(v.abs()))) { return Err(format!("{kind} 误差过大: {e}")); }
            out.push_str(&format!("{kind} {m}x{n}x{k} 误差 {e:.3e}\n"));
        }
    }
    Ok(format!("{out}CUDA GEMM kernel 编译并执行成功"))
}

pub(crate) fn linear_fwd(w: &[f32], x: &[f32], y: &mut [f32], n: usize, o: usize, i: usize) -> bool {
    if !enabled() || !probe_ok() { return false; }
    with_ctx(|c| c.gemm("gemm_nt", n, o, i, x, w, y, false)).is_some_and(|r| r.is_ok())
}

pub(crate) fn linear_bwd_x(w: &[f32], dy: &[f32], dx: &mut [f32], n: usize, o: usize, i: usize) -> bool {
    if !enabled() || !probe_ok() { return false; }
    if !crate::gpu::hip::bwd_allowed_pub(n, o, i) { return false; }
    with_ctx(|c| c.gemm("gemm_nn", n, i, o, dy, w, dx, false)).is_some_and(|r| r.is_ok())
}

pub(crate) fn linear_bwd_w(gw: &mut [f32], dy: &[f32], x: &[f32], n: usize, o: usize, i: usize) -> bool {
    if !enabled() || !probe_ok() { return false; }
    if !crate::gpu::hip::bwd_allowed_pub(n, o, i) { return false; }
    let add = !crate::transformer::fresh_grads();
    with_ctx(|c| c.gemm("gemm_tn", o, i, n, dy, x, gw, add)).is_some_and(|r| r.is_ok())
}
