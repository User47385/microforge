//! Minimal dynamic-loading FFI used by the GPU backend.
//!
//! On Unix this wraps `dlopen`/`dlsym` (system `libdl`); on Windows it wraps
//! `LoadLibraryA`/`GetProcAddress` (system `kernel32`).  The GPU backend still
//! has no third-party crate, and one binary can load the vendor driver at
//! runtime: `libcuda.so` / `libmusa.so` on Linux, `nvcuda.dll` on Windows.
//!
//! Only compiled with `--features gpu`; the default CPU-only build never uses it.

use std::ffi::c_void;

pub struct LibHandle(*mut c_void);

unsafe impl Send for LibHandle {}
unsafe impl Sync for LibHandle {}

#[cfg(unix)]
mod sys {
    use std::ffi::{c_char, c_int, c_void};

    const RTLD_NOW: c_int = 2;

    #[link(name = "dl")]
    extern "C" {
        fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        fn dlclose(handle: *mut c_void) -> c_int;
        fn dlerror() -> *const c_char;
    }

    pub fn open(name: &str) -> Option<*mut c_void> {
        let cname = std::ffi::CString::new(name).ok()?;
        let h = unsafe { dlopen(cname.as_ptr(), RTLD_NOW) };
        if h.is_null() {
            None
        } else {
            Some(h)
        }
    }

    pub fn sym(handle: *mut c_void, name: &str) -> Option<*mut c_void> {
        let cname = std::ffi::CString::new(name).ok()?;
        let p = unsafe { dlsym(handle, cname.as_ptr()) };
        if p.is_null() {
            None
        } else {
            Some(p)
        }
    }

    pub unsafe fn close(handle: *mut c_void) {
        dlclose(handle);
    }

    pub fn err() -> String {
        unsafe {
            let e = dlerror();
            if e.is_null() {
                String::from("未知动态加载错误")
            } else {
                std::ffi::CStr::from_ptr(e).to_string_lossy().into_owned()
            }
        }
    }
}

#[cfg(windows)]
mod sys {
    use std::ffi::{c_char, c_void};

    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryA(name: *const c_char) -> *mut c_void;
        fn GetProcAddress(module: *mut c_void, name: *const c_char) -> *mut c_void;
        fn FreeLibrary(module: *mut c_void) -> i32;
        fn GetLastError() -> u32;
    }

    pub fn open(name: &str) -> Option<*mut c_void> {
        let cname = std::ffi::CString::new(name).ok()?;
        let h = unsafe { LoadLibraryA(cname.as_ptr()) };
        if h.is_null() {
            None
        } else {
            Some(h)
        }
    }

    pub fn sym(handle: *mut c_void, name: &str) -> Option<*mut c_void> {
        let cname = std::ffi::CString::new(name).ok()?;
        let p = unsafe { GetProcAddress(handle, cname.as_ptr()) };
        if p.is_null() {
            None
        } else {
            Some(p)
        }
    }

    pub unsafe fn close(handle: *mut c_void) {
        FreeLibrary(handle);
    }

    pub fn err() -> String {
        let code = unsafe { GetLastError() };
        format!("Windows LoadLibrary 错误码 {code}")
    }
}

impl LibHandle {
    pub fn open(name: &str) -> Option<Self> {
        sys::open(name).map(LibHandle)
    }

    pub fn symbol(&self, name: &str) -> Option<*mut c_void> {
        sys::sym(self.0, name)
    }

    pub fn last_error() -> String {
        sys::err()
    }
}

impl Drop for LibHandle {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe {
                sys::close(self.0);
            }
        }
    }
}
