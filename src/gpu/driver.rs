//! Unified GPU driver FFI shared by the NVIDIA and MUSA backends.
//!
//! Both vendors expose the *same* low-level driver API shape: NVIDIA's
//! `cu*` functions and Moore Threads' `musa*` functions mirror each other
//! (MUSA was designed as a CUDA-source-compatible stack).  We exploit that:
//!
//! * one function-pointer table [`Driver`], resolved at runtime via
//!   [`crate::gpu::dl`];
//! * one opaque handle convention: device = `i32`, context/module/function/
//!   stream = `*mut c_void`, device pointer = `u64`, result = `i32` (0 = ok);
//! * one kernel source (`src/gpu/kernel.cu`) compiled by `nvcc` to PTX for
//!   NVIDIA and by `mcc` to a cubin for MUSA.
//!
//! This keeps the launch logic in `mod.rs` vendor-neutral.  If a particular
//! MUSA SDK version spells a symbol slightly differently, it only needs to be
//! adjusted in [`musa_symbol`] below — everything else stays the same.

use std::ffi::{c_char, c_int, c_uint, c_void};
use std::sync::Arc;

use crate::error::{Error, Result};
use crate::gpu::dl::LibHandle;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Vendor {
    Nvidia,
    Musa,
}

impl Vendor {
    pub fn label(&self) -> &'static str {
        match self {
            Vendor::Nvidia => "CUDA",
            Vendor::Musa => "MUSA",
        }
    }

    /// Library names tried in order until one `dlopen`s.
    fn lib_candidates(&self) -> &'static [&'static str] {
        if cfg!(windows) {
            match self {
                Vendor::Nvidia => &["nvcuda.dll"],
                Vendor::Musa => &["musa.dll", "libmusa.dll", "mthreads.dll"],
            }
        } else {
            match self {
                Vendor::Nvidia => &["libcuda.so.1", "libcuda.so"],
                // libmusa.so is the current MUSA driver; libmusart.so is the MUSA
                // runtime and older SDKs shipped libmthreads.so.  Try them all.
                Vendor::Musa => &[
                    "libmusa.so.1",
                    "libmusa.so",
                    "libmusart.so.1",
                    "libmusart.so",
                    "libmthreads.so",
                ],
            }
        }
    }
}

// ---- function-pointer types (identical ABI for cu* and musa*) --------------

type FnInit = unsafe extern "C" fn(c_uint) -> c_int;
type FnDevGet = unsafe extern "C" fn(*mut c_int, c_int) -> c_int;
type FnDevCount = unsafe extern "C" fn(*mut c_int) -> c_int;
type FnDevName = unsafe extern "C" fn(*mut c_char, c_int, c_int) -> c_int;
type FnDevAttr = unsafe extern "C" fn(*mut c_int, c_int, c_int) -> c_int;
type FnCtxCreate = unsafe extern "C" fn(*mut *mut c_void, c_uint, c_int) -> c_int;
type FnCtxSync = unsafe extern "C" fn() -> c_int;
type FnModLoad = unsafe extern "C" fn(*mut *mut c_void, *const c_void) -> c_int;
type FnModGetFn = unsafe extern "C" fn(*mut *mut c_void, *mut c_void, *const c_char) -> c_int;
#[allow(clippy::type_complexity)]
type FnLaunch = unsafe extern "C" fn(
    *mut c_void,        // CUfunction / MUSfunction
    c_uint, c_uint, c_uint, // grid
    c_uint, c_uint, c_uint, // block
    c_uint,             // shared memory bytes
    *mut c_void,        // stream (null = default)
    *mut *mut c_void,   // kernelParams
    *mut *mut c_void,   // extra
) -> c_int;
type FnMemAlloc = unsafe extern "C" fn(*mut u64, usize) -> c_int;
type FnMemFree = unsafe extern "C" fn(u64) -> c_int;
type FnMemcpy = unsafe extern "C" fn(u64, *const c_void, usize) -> c_int;
type FnMemcpyBack = unsafe extern "C" fn(*mut c_void, u64, usize) -> c_int;
type FnMemset = unsafe extern "C" fn(u64, c_uint, usize) -> c_int;
type FnErrStr = unsafe extern "C" fn(c_int, *mut *const c_char) -> c_int;

/// A resolved driver: the loaded library handle plus its entry points.
///
/// `Clone` shares the library handle (Arc) and copies the function pointers,
/// so cheap RAII guards can hold their own copy without premature `dlclose`.
#[derive(Clone)]
pub struct Driver {
    pub vendor: Vendor,
    _lib: Arc<LibHandle>,
    init: FnInit,
    device_get: FnDevGet,
    device_count: FnDevCount,
    device_get_name: FnDevName,
    device_get_attribute: FnDevAttr,
    ctx_create: FnCtxCreate,
    ctx_synchronize: FnCtxSync,
    module_load_data: FnModLoad,
    module_get_function: FnModGetFn,
    launch_kernel: FnLaunch,
    mem_alloc: FnMemAlloc,
    mem_free: FnMemFree,
    memcpy_htod: FnMemcpy,
    memcpy_dtoh: FnMemcpyBack,
    memset_d8: FnMemset,
    get_error_name: FnErrStr,
    get_error_string: FnErrStr,
}

// ---- fn-pointer resolution helpers -----------------------------------------

fn nvidia_symbols() -> Vec<&'static str> {
    vec![
        "cuInit",
        "cuDeviceGet",
        "cuDeviceGetCount",
        "cuDeviceGetName",
        "cuDeviceGetAttribute",
        "cuCtxCreate_v2",
        "cuCtxSynchronize",
        "cuModuleLoadData",
        "cuModuleGetFunction",
        "cuLaunchKernel",
        "cuMemAlloc_v2",
        "cuMemFree_v2",
        "cuMemcpyHtoD_v2",
        "cuMemcpyDtoH_v2",
        "cuMemsetD8_v2",
        "cuGetErrorName",
        "cuGetErrorString",
    ]
}

/// MUSA `musa*` driver symbols, mirroring the CUDA driver API.  Adjust here if
/// a specific MUSA SDK uses a different spelling (e.g. an explicit `_v2`).
fn musa_symbols() -> Vec<&'static str> {
    vec![
        "musaInit",
        "musaDeviceGet",
        "musaDeviceGetCount",
        "musaDeviceGetName",
        "musaDeviceGetAttribute",
        "musaCtxCreate",
        "musaCtxSynchronize",
        "musaModuleLoadData",
        "musaModuleGetFunction",
        "musaLaunchKernel",
        "musaMemAlloc",
        "musaMemFree",
        "musaMemcpyHtoD",
        "musaMemcpyDtoH",
        "musaMemsetD8",
        "musaGetErrorName",
        "musaGetErrorString",
    ]
}

impl Driver {
    /// Locate and load the vendor driver, resolving every entry point.
    pub fn load(vendor: Vendor) -> Result<Self> {
        let lib = open_lib(vendor)?;
        let names = match vendor {
            Vendor::Nvidia => nvidia_symbols(),
            Vendor::Musa => musa_symbols(),
        };
        // Resolve all symbols up front; a missing one surfaces here with the
        // exact name, instead of a late crash mid-training.
        let mut it = names.into_iter();
        let mut next = |label: &str| -> Result<*mut c_void> {
            let n = it.next().unwrap_or(label);
            lib.symbol(n).ok_or_else(|| {
                Error::msg(format!(
                    "{} 驱动缺少符号 `{n}`：{}",
                    vendor.label(),
                    LibHandle::last_error()
                ))
            })
        };
        macro_rules! cast {
            ($label:expr, $ty:ty) => {{
                let p = next($label)?;
                unsafe { std::mem::transmute::<*mut c_void, $ty>(p) }
            }};
        }

        let init: FnInit = cast!("cuInit", FnInit);
        let device_get: FnDevGet = cast!("device_get", FnDevGet);
        let device_count: FnDevCount = cast!("device_count", FnDevCount);
        let device_get_name: FnDevName = cast!("device_get_name", FnDevName);
        let device_get_attribute: FnDevAttr = cast!("device_get_attribute", FnDevAttr);
        let ctx_create: FnCtxCreate = cast!("ctx_create", FnCtxCreate);
        let ctx_synchronize: FnCtxSync = cast!("ctx_synchronize", FnCtxSync);
        let module_load_data: FnModLoad = cast!("module_load_data", FnModLoad);
        let module_get_function: FnModGetFn = cast!("module_get_function", FnModGetFn);
        let launch_kernel: FnLaunch = cast!("launch_kernel", FnLaunch);
        let mem_alloc: FnMemAlloc = cast!("mem_alloc", FnMemAlloc);
        let mem_free: FnMemFree = cast!("mem_free", FnMemFree);
        let memcpy_htod: FnMemcpy = cast!("memcpy_htod", FnMemcpy);
        let memcpy_dtoh: FnMemcpyBack = cast!("memcpy_dtoh", FnMemcpyBack);
        let memset_d8: FnMemset = cast!("memset_d8", FnMemset);
        let get_error_name: FnErrStr = cast!("get_error_name", FnErrStr);
        let get_error_string: FnErrStr = cast!("get_error_string", FnErrStr);
        drop(next);
        Ok(Driver {
            vendor,
            _lib: Arc::new(lib),
            init,
            device_get,
            device_count,
            device_get_name,
            device_get_attribute,
            ctx_create,
            ctx_synchronize,
            module_load_data,
            module_get_function,
            launch_kernel,
            mem_alloc,
            mem_free,
            memcpy_htod,
            memcpy_dtoh,
            memset_d8,
            get_error_name,
            get_error_string,
        })
    }

    /// `cuInit` / `musaInit`.
    pub fn init(&self) -> Result<()> {
        let code = unsafe { (self.init)(0) };
        self.check(code)
    }

    pub fn device_count(&self) -> Result<i32> {
        let mut n: c_int = 0;
        self.check(unsafe { (self.device_count)(&mut n) })?;
        Ok(n)
    }

    /// Get the device handle for `ordinal`.
    pub fn device_get(&self, ordinal: i32) -> Result<i32> {
        let mut dev: c_int = 0;
        let code = unsafe { (self.device_get)(&mut dev, ordinal) };
        self.check(code)?;
        Ok(dev)
    }

    pub fn device_name(&self, dev: i32) -> Result<String> {
        let mut buf = [0u8; 256];
        let code = unsafe {
            (self.device_get_name)(buf.as_mut_ptr() as *mut c_char, buf.len() as c_int, dev)
        };
        self.check(code)?;
        let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
        Ok(String::from_utf8_lossy(&buf[..end]).into_owned())
    }

    /// Read one device attribute.  The attribute id is vendor-specific (the
    /// caller passes the right enum value).
    pub fn device_attribute(&self, dev: i32, attrib: c_int) -> Result<i32> {
        let mut v: c_int = 0;
        let code = unsafe { (self.device_get_attribute)(&mut v, attrib, dev) };
        self.check(code)?;
        Ok(v)
    }

    pub fn ctx_create(&self, dev: i32) -> Result<*mut c_void> {
        let mut ctx: *mut c_void = std::ptr::null_mut();
        let code = unsafe { (self.ctx_create)(&mut ctx, 0, dev) };
        self.check(code)?;
        Ok(ctx)
    }

    pub fn ctx_synchronize(&self) -> Result<()> {
        self.check(unsafe { (self.ctx_synchronize)() })
    }

    /// Load device code (PTX for NVIDIA, cubin for MUSA).
    pub fn module_load(&self, image: &[u8]) -> Result<*mut c_void> {
        let mut module: *mut c_void = std::ptr::null_mut();
        let code = unsafe { (self.module_load_data)(&mut module, image.as_ptr() as *const c_void) };
        self.check(code)?;
        Ok(module)
    }

    pub fn module_function(&self, module: *mut c_void, name: &str) -> Result<*mut c_void> {
        let cname = std::ffi::CString::new(name)
            .map_err(|_| Error::msg(format!("非法内核名 `{name}`")))?;
        let mut f: *mut c_void = std::ptr::null_mut();
        let code =
            unsafe { (self.module_get_function)(&mut f, module, cname.as_ptr()) };
        self.check(code)?;
        Ok(f)
    }

    /// Launch a kernel.  `args` holds each kernel parameter as a `u64`: device
    /// pointers verbatim, and 32-bit scalars zero-extended in the low half.
    /// This relies on little-endian (x86_64 / aarch64), which is all we target.
    pub fn launch(
        &self,
        f: *mut c_void,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        shared_bytes: u32,
        args: &[u64],
    ) -> Result<()> {
        let params: Vec<*mut c_void> = args
            .iter()
            .map(|v| v as *const u64 as *mut c_void)
            .collect();
        let code = unsafe {
            (self.launch_kernel)(
                f,
                grid.0, grid.1, grid.2,
                block.0, block.1, block.2,
                shared_bytes,
                std::ptr::null_mut(),                        // default stream
                params.as_ptr() as *mut *mut c_void,
                std::ptr::null_mut(),                        // extra
            )
        };
        self.check(code)
    }

    pub fn mem_alloc(&self, bytes: usize) -> Result<u64> {
        if bytes == 0 {
            return Ok(0);
        }
        let mut p: u64 = 0;
        let code = unsafe { (self.mem_alloc)(&mut p, bytes) };
        self.check(code)?;
        Ok(p)
    }

    pub fn mem_free(&self, ptr: u64) -> Result<()> {
        if ptr == 0 {
            return Ok(());
        }
        self.check(unsafe { (self.mem_free)(ptr) })
    }

    pub fn htod(&self, dst: u64, bytes: &[u8]) -> Result<()> {
        if bytes.is_empty() {
            return Ok(());
        }
        let code = unsafe { (self.memcpy_htod)(dst, bytes.as_ptr() as *const c_void, bytes.len()) };
        self.check(code)
    }

    pub fn dtoh(&self, dst: &mut [u8], src: u64) -> Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
        let code = unsafe {
            (self.memcpy_dtoh)(dst.as_mut_ptr() as *mut c_void, src, dst.len())
        };
        self.check(code)
    }

    pub fn memset_d8(&self, dst: u64, value: u8, bytes: usize) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        let code = unsafe { (self.memset_d8)(dst, value as c_uint, bytes) };
        self.check(code)
    }

    fn check(&self, code: c_int) -> Result<()> {
        if code == 0 {
            return Ok(());
        }
        let name = self.error_text(code, true);
        let desc = self.error_text(code, false);
        Err(Error::msg(format!(
            "{} 驱动错误 {code}: {name} — {desc}",
            self.vendor.label()
        )))
    }

    fn error_text(&self, code: c_int, name: bool) -> String {
        let f = if name {
            self.get_error_name
        } else {
            self.get_error_string
        };
        let mut s: *const c_char = std::ptr::null();
        let r = unsafe { (f)(code, &mut s) };
        if r == 0 && !s.is_null() {
            unsafe { std::ffi::CStr::from_ptr(s).to_string_lossy().into_owned() }
        } else {
            String::from("?")
        }
    }
}

fn open_lib(vendor: Vendor) -> Result<LibHandle> {
    let mut tried = Vec::new();
    for name in vendor.lib_candidates() {
        match LibHandle::open(name) {
            Some(h) => return Ok(h),
            None => tried.push(name.to_string()),
        }
    }
    Err(Error::msg(format!(
        "无法加载 {} 驱动（已尝试 {}）：{}。请确认已安装对应驱动。",
        vendor.label(),
        tried.join(", "),
        LibHandle::last_error()
    )))
}
