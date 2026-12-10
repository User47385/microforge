//! Build script: detect whether the MUSA device binary has been generated.
//!
//! The NVIDIA backend ships precompiled PTX (it only needs nvcc at PTX-
//! generation time, not at build time).  The MUSA backend needs a cubin
//! produced by Moore Threads' `mcc` from `src/gpu/kernel.cu`:
//!
//!     ./scripts/gen_musa_cubin.sh
//!
//! When that file is present we set `--cfg musa_cubin` so `src/gpu/driver.rs`
//! embeds it; otherwise the MUSA path still compiles and reports a clear
//! "cubin 未嵌入" error at runtime if a MUSA device is requested.

fn main() {
    println!("cargo:rustc-check-cfg=cfg(musa_cubin)");
    // Let cargo know to rebuild if the cubin appears or disappears.
    let cubin = "src/gpu/kernel_musa/mlp.cubin";
    println!("cargo:rerun-if-changed={cubin}");
    if std::path::Path::new(cubin).exists() {
        println!("cargo:rustc-cfg=musa_cubin");
    }
}
