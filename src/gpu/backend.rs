//! Automatic GPU backend selection for the transformer GEMM path.
//!
//! * AMD   -> HIP/ROCm (`libamdhip64` + `libhiprtc`)
//! * NVIDIA-> CUDA (`libcuda` + `libnvrtc`)
//! * Ascend-> detected, but transformer GEMM currently falls back to CPU
//! * other -> CPU
//!
//! OpenCL is no longer part of the automatic path; it is kept only as an
//! explicit debugging backend via `MFO_GPU_BACKEND=opencl`.

use std::sync::OnceLock;
use std::sync::Mutex;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Vendor {
    Hip,
    Cuda,
    Musa,
    Ascend,
    Cpu,
}

static VENDOR: OnceLock<Vendor> = OnceLock::new();
static WARNED: Mutex<bool> = Mutex::new(false);

fn ascend_present() -> bool {
    if std::env::var("MFO_ASCEND_HOME").is_ok() {
        return true;
    }
    if let Ok(p) = std::env::var("ASCEND_HOME") {
        if std::path::Path::new(&p).exists() {
            return true;
        }
    }
    std::path::Path::new("/usr/local/Ascend").exists()
}

fn detect() -> Vendor {
    match std::env::var("MFO_GPU_BACKEND").ok().as_deref() {
        Some("hip") | Some("rocm") | Some("amd") => Vendor::Hip,
        Some("cuda") | Some("nvidia") => Vendor::Cuda,
        Some("musa") | Some("mthreads") => Vendor::Musa,
        Some("ascend") | Some("npu") => Vendor::Ascend,
        Some("cpu") => Vendor::Cpu,
        Some("opencl") => Vendor::Cpu,
        _ => {
            if crate::gpu::hip::libs_present() {
                Vendor::Hip
            } else if crate::gpu::cuda::libs_present() {
                Vendor::Cuda
            } else if crate::gpu::musa_resident::libs_present() {
                Vendor::Musa
            } else if ascend_present() {
                Vendor::Ascend
            } else {
                Vendor::Cpu
            }
        }
    }
}

pub(crate) fn vendor() -> Vendor {
    *VENDOR.get_or_init(|| {
        let v = detect();
        if v != Vendor::Cpu {
            // Let the vendor module's `enabled()` gate on its own env flag.
            let name = match v {
                Vendor::Hip => "hip",
                Vendor::Cuda => "cuda",
                Vendor::Musa => "musa",
                Vendor::Ascend => "ascend",
                Vendor::Cpu => "cpu",
            };
            std::env::set_var("MFO_GPU_BACKEND", name);
        }
        v
    })
}

pub(crate) fn opencl_active() -> bool {
    matches!(
        std::env::var("MFO_GPU_BACKEND").ok().as_deref(),
        Some("opencl")
    )
}

pub(crate) fn enabled() -> bool {
    match vendor() {
        Vendor::Hip => crate::gpu::hip::enabled(),
        Vendor::Cuda => crate::gpu::cuda_resident::enabled(),
        Vendor::Musa => crate::gpu::musa_resident::enabled(),
        Vendor::Ascend => {
            let mut w = WARNED.lock().unwrap();
            if !*w {
                *w = true;
                eprintln!("昇腾设备已检测到：Transformer GEMM 尚未接入 ACL，自动回退 CPU（MLP 可用 ascend 设备）");
            }
            false
        }
        Vendor::Cpu => false,
    }
}

pub(crate) fn linear_fwd(w: &[f32], x: &[f32], y: &mut [f32], n: usize, o: usize, i: usize) -> bool {
    match vendor() {
        Vendor::Hip => crate::gpu::hip::linear_fwd(w, x, y, n, o, i),
        Vendor::Cuda => crate::gpu::cuda_resident::linear_fwd(w, x, y, n, o, i),
        Vendor::Musa => crate::gpu::musa_resident::linear_fwd(w, x, y, n, o, i),
        _ => false,
    }
}

pub(crate) fn linear_bwd_x(w: &[f32], dy: &[f32], dx: &mut [f32], n: usize, o: usize, i: usize) -> bool {
    match vendor() {
        Vendor::Hip => crate::gpu::hip::linear_bwd_x(w, dy, dx, n, o, i),
        Vendor::Cuda => crate::gpu::cuda_resident::linear_bwd_x(w, dy, dx, n, o, i),
        Vendor::Musa => crate::gpu::musa_resident::linear_bwd_x(w, dy, dx, n, o, i),
        _ => false,
    }
}

pub(crate) fn linear_bwd_w(gw: &mut [f32], dy: &[f32], x: &[f32], n: usize, o: usize, i: usize) -> bool {
    match vendor() {
        Vendor::Hip => crate::gpu::hip::linear_bwd_w(gw, dy, x, n, o, i),
        Vendor::Cuda => crate::gpu::cuda_resident::linear_bwd_w(gw, dy, x, n, o, i),
        Vendor::Musa => crate::gpu::musa_resident::linear_bwd_w(gw, dy, x, n, o, i),
        _ => false,
    }
}

pub(crate) fn linear_fwd_multi(
    ws: &[&[f32]], x: &[f32], ys: &mut [&mut [f32]], n: usize, o: usize, i: usize,
) -> bool {
    match vendor() {
        Vendor::Hip => crate::gpu::hip::linear_fwd_multi(ws, x, ys, n, o, i),
        Vendor::Cuda => {
            for (w, y) in ws.iter().zip(ys.iter_mut()) {
                if !crate::gpu::cuda_resident::linear_fwd(w, x, y, n, o, i) {
                    return false;
                }
            }
            true
        }
        _ => false,
    }
}

pub(crate) fn linear_bwd_w_multi(
    gws: &mut [&mut [f32]], dys: &[&[f32]], x: &[f32], n: usize, o: usize, i: usize,
) -> bool {
    match vendor() {
        Vendor::Hip => crate::gpu::hip::linear_bwd_w_multi(gws, dys, x, n, o, i),
        Vendor::Cuda => {
            for (gw, dy) in gws.iter_mut().zip(dys.iter()) {
                if !crate::gpu::cuda_resident::linear_bwd_w(gw, dy, x, n, o, i) {
                    return false;
                }
            }
            true
        }
        _ => false,
    }
}
