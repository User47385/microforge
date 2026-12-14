//! Vendor-neutral GPU backend: one launch path, NVIDIA (PTX) or MUSA (cubin).
//!
//! This replaces the old NVIDIA-only `cudarc` backend with a hand-written
//! `dlopen` layer (see [`dl`] and [`driver`]) that loads either `libcuda.so`
//! or `libmusa.so` at runtime.  The host still owns the authoritative f32
//! parameters and optimizer state: each shard uploads samples (and weights, on
//! change) and downloads the gradient sum, so checkpoints and the CPU path stay
//! byte-compatible regardless of which GPU vendor runs the kernel.
//!
//! One process = one GPU.  Multi-GPU remains "one worker per GPU" aggregated by
//! the `MFCP/1` master, unchanged.
//!
//! The kernel source `src/gpu/kernel.cu` is plain CUDA C (no NVIDIA-specific
//! intrinsics beyond `atomicAdd`/`tanhf`, which MUSA also provides), compiled:
//! * NVIDIA: `nvcc -ptx` → `ptx/mlp_sm*.ptx` (embedded, picked by compute
//!   capability; no toolkit needed at runtime).
//! * MUSA: `mcc` → `kernel_musa/mlp.cubin` (embedded when present; see
//!   `build.rs` and `scripts/gen_musa_cubin.sh`).

mod dl;
mod driver;
mod ascend;
pub(crate) mod gemm;
pub(crate) mod hip;
pub(crate) mod cuda_resident;
pub(crate) mod musa_resident;
pub(crate) mod cuda;
pub(crate) mod backend;
mod opencl;

use std::ffi::c_void;

use ascend::AscendBackend;
use opencl::OpenClBackend;
use driver::{Driver, Vendor};

use crate::dataset::Dataset;
use crate::error::{Error, Result};
use crate::mlp::Mlp;

pub use driver::Vendor as GpuVendor;

const BLOCK: u32 = 128;

/// Compute-capability attribute ids (CUDA driver API).
const CU_ATTR_CC_MAJOR: i32 = 75;
const CU_ATTR_CC_MINOR: i32 = 76;

/// Pick an embedded PTX variant for the device's compute capability.
fn ptx_for(major: i32, minor: i32) -> (&'static str, &'static str) {
    match major {
        5 => (include_str!("ptx/mlp_sm52.ptx"), "sm52"),
        6 => (include_str!("ptx/mlp_sm60.ptx"), "sm60"),
        7 if minor >= 5 => (include_str!("ptx/mlp_sm75.ptx"), "sm75"),
        7 => (include_str!("ptx/mlp_sm70.ptx"), "sm70"),
        8 if minor >= 9 => (include_str!("ptx/mlp_sm89.ptx"), "sm89"),
        8 if minor >= 6 => (include_str!("ptx/mlp_sm86.ptx"), "sm86"),
        8 => (include_str!("ptx/mlp_sm80.ptx"), "sm80"),
        // Hopper and newer.  PTX is forward compatible; a newer driver JITs
        // sm_90 PTX for e.g. sm_100.
        _ => (include_str!("ptx/mlp_sm90.ptx"), "sm90"),
    }
}

/// The embedded MUSA cubin, or an empty slice when it was not generated.
#[cfg(musa_cubin)]
const MUSA_CUBIN: &[u8] = include_bytes!("kernel_musa/mlp.cubin");

/// Device metadata: network layout plus its uploaded (device-side) copies.
struct Meta {
    sizes: Vec<usize>,
    layer_count: i32,
    total_units: i32,
    max_dim: i32,
    param_count: usize,
    d_in: u64,
    d_out: u64,
    d_wo: u64,
    d_bo: u64,
    d_ao: u64,
}

pub struct DriverBackend {
    ordinal: usize,
    vendor: Vendor,
    name: String,
    cc: (i32, i32),
    variant: String,
    driver: Driver,
    ctx: *mut c_void,
    module: *mut c_void,
    shard_fn: *mut c_void,
    predict_fn: *mut c_void,
    meta: Option<Meta>,
    d_weights: Option<u64>,
    weights_digest: u32,
}

impl DriverBackend {
    /// Open `ordinal` on the requested vendor.  `vendor == None` auto-detects:
    /// probe NVIDIA first, then MUSA.
    pub fn new(ordinal: usize, vendor: Option<Vendor>) -> Result<Self> {
        let vendors: Vec<Vendor> = match vendor {
            Some(v) => vec![v],
            None => vec![Vendor::Nvidia, Vendor::Musa],
        };
        let mut last_err = None;
        for &v in &vendors {
            match Self::open(ordinal, v) {
                Ok(b) => return Ok(b),
                Err(e) => last_err = Some(e),
            }
        }
        Err(last_err.unwrap_or_else(|| Error::msg("无可用 GPU 厂商驱动")))
    }

    fn open(ordinal: usize, vendor: Vendor) -> Result<Self> {
        let driver = Driver::load(vendor)?;
        driver.init()?;
        let dev = driver.device_get(ordinal as i32)?;
        let name = driver.device_name(dev)?;
        let ctx = driver.ctx_create(dev)?;

        let (image, cc, variant): (Vec<u8>, (i32, i32), String) = match vendor {
            Vendor::Nvidia => {
                let cc = nvidia_capability(&driver, dev)?;
                let (ptx, name) = ptx_for(cc.0, cc.1);
                (ptx.as_bytes().to_vec(), cc, name.to_string())
            }
            Vendor::Musa => (musa_image()?, (0, 0), "musa".to_string()),
        };

        let module = driver.module_load(&image)?;
        let shard_fn = driver.module_function(module, "mlp_shard")?;
        let predict_fn = driver.module_function(module, "mlp_predict")?;

        Ok(DriverBackend {
            ordinal,
            vendor,
            name,
            cc,
            variant,
            driver,
            ctx,
            module,
            shard_fn,
            predict_fn,
            meta: None,
            d_weights: None,
            weights_digest: 0,
        })
    }

    pub fn info(&self) -> String {
        match self.vendor {
            Vendor::Nvidia => format!(
                "CUDA:{} {} sm_{}.{} [PTX {}]",
                self.ordinal, self.name, self.cc.0, self.cc.1, self.variant
            ),
            Vendor::Musa => format!("MUSA:{} {} [cubin]", self.ordinal, self.name),
        }
    }

    fn sync_meta(&mut self, net: &Mlp) -> Result<()> {
        if self
            .meta
            .as_ref()
            .map(|m| m.sizes == net.sizes && m.param_count == net.params.len())
            .unwrap_or(false)
        {
            return Ok(());
        }
        let m = build_meta(net)?;
        let mut uploaded: Vec<u64> = Vec::with_capacity(5);
        let result = (|| -> Result<[u64; 5]> {
            let d_in = self.upload_i32(&m.in_dims)?;
            uploaded.push(d_in);
            let d_out = self.upload_i32(&m.out_dims)?;
            uploaded.push(d_out);
            let d_wo = self.upload_i32(&m.w_offs)?;
            uploaded.push(d_wo);
            let d_bo = self.upload_i32(&m.b_offs)?;
            uploaded.push(d_bo);
            let d_ao = self.upload_i32(&m.act_offs)?;
            uploaded.push(d_ao);
            Ok([d_in, d_out, d_wo, d_bo, d_ao])
        })();

        match result {
            Ok([d_in, d_out, d_wo, d_bo, d_ao]) => {
                if let Some(old) = self.meta.take() {
                    for p in [old.d_in, old.d_out, old.d_wo, old.d_bo, old.d_ao] {
                        let _ = self.driver.mem_free(p);
                    }
                }
                self.meta = Some(Meta {
                    sizes: net.sizes.clone(),
                    layer_count: m.layer_count,
                    total_units: m.total_units,
                    max_dim: m.max_dim,
                    param_count: net.params.len(),
                    d_in,
                    d_out,
                    d_wo,
                    d_bo,
                    d_ao,
                });
                Ok(())
            }
            Err(e) => {
                for p in uploaded {
                    let _ = self.driver.mem_free(p);
                }
                Err(e)
            }
        }
    }

    fn sync_weights(&mut self, net: &Mlp) -> Result<()> {
        let digest = net.digest();
        if self.d_weights.is_some() && self.weights_digest == digest {
            return Ok(());
        }
        let p = self.upload_f32(&net.params)?;
        if let Some(old) = self.d_weights.replace(p) {
            let _ = self.driver.mem_free(old);
        }
        self.weights_digest = digest;
        Ok(())
    }

    fn upload_i32(&self, v: &[i32]) -> Result<u64> {
        self.upload_bytes(i32_bytes(v))
    }

    fn upload_f32(&self, v: &[f32]) -> Result<u64> {
        self.upload_bytes(f32_bytes(v))
    }

    fn upload_bytes(&self, bytes: &[u8]) -> Result<u64> {
        let p = self.driver.mem_alloc(bytes.len())?;
        if let Err(e) = self.driver.htod(p, bytes) {
            let _ = self.driver.mem_free(p);
            return Err(e);
        }
        Ok(p)
    }

    /// Forward + backward for one shard, returning the gradient sum.
    pub fn compute_shard(
        &mut self,
        net: &Mlp,
        samples: &[f32],
        feat_dim: usize,
        target_dim: usize,
        count: usize,
    ) -> Result<(Vec<f32>, f64, usize)> {
        if count == 0 {
            return Err(Error::msg("GPU: 空 shard"));
        }
        if feat_dim != net.sizes[0] || target_dim != *net.sizes.last().unwrap() {
            return Err(Error::msg("GPU: 数据维度与网络不符"));
        }
        let stride = feat_dim + target_dim;
        if samples.len() != count * stride {
            return Err(Error::msg("GPU: 样本缓冲区长度不符"));
        }
        if count > u32::MAX as usize {
            return Err(Error::msg("GPU: shard 过大"));
        }
        self.sync_meta(net)?;
        self.sync_weights(net)?;
        let meta = self.meta.as_ref().expect("meta");
        let total = count
            .checked_mul(meta.total_units as usize)
            .ok_or_else(|| Error::msg("GPU: 激活缓冲区溢出"))?;
        let deltas = count
            .checked_mul(meta.max_dim as usize)
            .ok_or_else(|| Error::msg("GPU: delta 缓冲区溢出"))?;

        let d_samples = DevBuf::alloc(&self.driver, samples.len() * 4)?;
        self.driver.htod(d_samples.ptr, f32_bytes(samples))?;
        // Only the gradient buffer needs zeroing (the kernel accumulates into it
        // with atomicAdd); every other buffer is fully written before it is read.
        let d_grads = DevBuf::alloc_zeroed(&self.driver, meta.param_count * 4)?;
        let d_losses = DevBuf::alloc(&self.driver, count * 8)?;
        let d_acts = DevBuf::alloc(&self.driver, total * 4)?;
        let d_da = DevBuf::alloc(&self.driver, deltas * 4)?;
        let d_db = DevBuf::alloc(&self.driver, deltas * 4)?;

        let weights = *self.d_weights.as_ref().expect("weights");
        let args: Vec<u64> = vec![
            weights,
            d_samples.ptr,
            d_grads.ptr,
            d_losses.ptr,
            d_acts.ptr,
            d_da.ptr,
            d_db.ptr,
            count as u32 as u64,
            feat_dim as u32 as u64,
            target_dim as u32 as u64,
            meta.layer_count as u32 as u64,
            meta.d_in,
            meta.d_out,
            meta.d_wo,
            meta.d_bo,
            meta.d_ao,
            meta.total_units as u32 as u64,
            meta.max_dim as u32 as u64,
        ];
        let grid = ((count as u32).div_ceil(BLOCK), 1, 1);
        self.driver
            .launch(self.shard_fn, grid, (BLOCK, 1, 1), 0, &args)?;
        self.driver.ctx_synchronize()?;

        let mut grads = vec![0u8; meta.param_count * 4];
        self.driver.dtoh(&mut grads, d_grads.ptr)?;
        let mut losses = vec![0u8; count * 8];
        self.driver.dtoh(&mut losses, d_losses.ptr)?;

        let grads = f32_slice(&grads).to_vec();
        let loss_sum: f64 = f64_slice(&losses).iter().sum();
        Ok((grads, loss_sum, count))
    }

    /// Forward-only over packed features (`count * feat_dim`).
    pub fn predict_features(
        &mut self,
        net: &Mlp,
        features: &[f32],
        count: usize,
        feat_dim: usize,
    ) -> Result<Vec<f32>> {
        if count == 0 {
            return Ok(Vec::new());
        }
        if feat_dim != net.sizes[0] {
            return Err(Error::msg("GPU: 预测输入维度不符"));
        }
        if features.len() != count * feat_dim {
            return Err(Error::msg("GPU: 预测缓冲区长度不符"));
        }
        if count > u32::MAX as usize {
            return Err(Error::msg("GPU: 预测样本过多"));
        }
        self.sync_meta(net)?;
        self.sync_weights(net)?;
        let meta = self.meta.as_ref().expect("meta");
        let target_dim = *net.sizes.last().unwrap();
        let total = count
            .checked_mul(meta.total_units as usize)
            .ok_or_else(|| Error::msg("GPU: 激活缓冲区溢出"))?;
        let out_len = count
            .checked_mul(target_dim)
            .ok_or_else(|| Error::msg("GPU: 输出缓冲区溢出"))?;

        let d_x = DevBuf::alloc(&self.driver, features.len() * 4)?;
        self.driver.htod(d_x.ptr, f32_bytes(features))?;
        let d_pred = DevBuf::alloc(&self.driver, out_len * 4)?;
        let d_acts = DevBuf::alloc(&self.driver, total * 4)?;

        let weights = *self.d_weights.as_ref().expect("weights");
        let args: Vec<u64> = vec![
            weights,
            d_x.ptr,
            d_pred.ptr,
            d_acts.ptr,
            count as u32 as u64,
            feat_dim as u32 as u64,
            target_dim as u32 as u64,
            meta.layer_count as u32 as u64,
            meta.d_in,
            meta.d_out,
            meta.d_wo,
            meta.d_bo,
            meta.d_ao,
            meta.total_units as u32 as u64,
        ];
        let grid = ((count as u32).div_ceil(BLOCK), 1, 1);
        self.driver
            .launch(self.predict_fn, grid, (BLOCK, 1, 1), 0, &args)?;
        self.driver.ctx_synchronize()?;

        let mut preds = vec![0u8; out_len * 4];
        self.driver.dtoh(&mut preds, d_pred.ptr)?;
        Ok(f32_slice(&preds).to_vec())
    }

    pub fn predict_dataset(&mut self, net: &Mlp, ds: &Dataset) -> Result<Vec<f32>> {
        // Bound device memory for large datasets.
        const CHUNK: usize = 4096;
        let mut out = Vec::with_capacity(ds.count * ds.target_dim);
        let mut start = 0usize;
        while start < ds.count {
            let end = (start + CHUNK).min(ds.count);
            let n = end - start;
            let mut feats = Vec::with_capacity(n * ds.feature_dim);
            for i in start..end {
                let (x, _) = ds.sample(i);
                feats.extend_from_slice(x);
            }
            let preds = self.predict_features(net, &feats, n, ds.feature_dim)?;
            out.extend_from_slice(&preds);
            start = end;
        }
        Ok(out)
    }
}

impl Drop for DriverBackend {
    fn drop(&mut self) {
        if let Some(p) = self.d_weights.take() {
            let _ = self.driver.mem_free(p);
        }
        if let Some(m) = self.meta.take() {
            for p in [m.d_in, m.d_out, m.d_wo, m.d_bo, m.d_ao] {
                let _ = self.driver.mem_free(p);
            }
        }
        // The context and module are released by the driver at process exit;
        // freeing them here would require two more symbols per vendor.
        let _ = (self.ctx, self.module);
    }
}

fn nvidia_capability(driver: &Driver, dev: i32) -> Result<(i32, i32)> {
    Ok((
        driver.device_attribute(dev, CU_ATTR_CC_MAJOR)?,
        driver.device_attribute(dev, CU_ATTR_CC_MINOR)?,
    ))
}

fn musa_image() -> Result<Vec<u8>> {
    #[cfg(musa_cubin)]
    {
        Ok(MUSA_CUBIN.to_vec())
    }
    #[cfg(not(musa_cubin))]
    {
        Err(Error::msg(
            "本二进制未嵌入 MUSA cubin：请在装有 MUSA SDK 的机器上运行 \
             scripts/gen_musa_cubin.sh 生成 src/gpu/kernel_musa/mlp.cubin 后，\
             用 --features gpu 重新构建。",
        ))
    }
}

/// RAII device buffer: freed on drop.  Holds a `Driver` clone (Arc) so the
/// driver library cannot be unloaded before the buffer is released.
struct DevBuf {
    driver: Driver,
    ptr: u64,
}

impl DevBuf {
    fn alloc(driver: &Driver, bytes: usize) -> Result<Self> {
        let ptr = driver.mem_alloc(bytes)?;
        Ok(DevBuf {
            driver: driver.clone(),
            ptr,
        })
    }

    fn alloc_zeroed(driver: &Driver, bytes: usize) -> Result<Self> {
        let b = Self::alloc(driver, bytes)?;
        driver.memset_d8(b.ptr, 0, bytes)?;
        Ok(b)
    }
}

impl Drop for DevBuf {
    fn drop(&mut self) {
        if self.ptr != 0 {
            let _ = self.driver.mem_free(self.ptr);
        }
    }
}

// ---- byte-view helpers (no-padding primitive slices) -----------------------

fn f32_bytes(v: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }
}

fn f32_slice(bytes: &[u8]) -> &[f32] {
    debug_assert_eq!(bytes.len() % 4, 0);
    unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const f32, bytes.len() / 4) }
}

fn f64_slice(bytes: &[u8]) -> &[f64] {
    debug_assert_eq!(bytes.len() % 8, 0);
    unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const f64, bytes.len() / 8) }
}

fn i32_bytes(v: &[i32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }
}

pub(crate) struct MetaArrays {
    in_dims: Vec<i32>,
    out_dims: Vec<i32>,
    w_offs: Vec<i32>,
    b_offs: Vec<i32>,
    act_offs: Vec<i32>,
    layer_count: i32,
    total_units: i32,
    max_dim: i32,
}

/// Pure host-side layout computation, unit-testable without a GPU.
pub(crate) fn build_meta(net: &Mlp) -> Result<MetaArrays> {
    let mut in_dims = Vec::with_capacity(net.layers.len());
    let mut out_dims = Vec::with_capacity(net.layers.len());
    let mut w_offs = Vec::with_capacity(net.layers.len());
    let mut b_offs = Vec::with_capacity(net.layers.len());
    for l in &net.layers {
        in_dims.push(i32::try_from(l.in_dim).map_err(|_| Error::msg("GPU: 层输入维度过大"))?);
        out_dims.push(i32::try_from(l.out_dim).map_err(|_| Error::msg("GPU: 层输出维度过大"))?);
        w_offs.push(i32::try_from(l.w_off).map_err(|_| Error::msg("GPU: 权重偏移过大"))?);
        b_offs.push(i32::try_from(l.b_off).map_err(|_| Error::msg("GPU: bias 偏移过大"))?);
    }
    let mut act_offs = Vec::with_capacity(net.sizes.len() + 1);
    let mut acc = 0usize;
    act_offs.push(0i32);
    for &sz in &net.sizes {
        acc += sz;
        act_offs.push(i32::try_from(acc).map_err(|_| Error::msg("GPU: 激活尺寸过大"))?);
    }
    let total_units = *act_offs.last().unwrap();
    let max_dim = i32::try_from(*net.sizes.iter().max().unwrap())
        .map_err(|_| Error::msg("GPU: 层宽过大"))?;
    let layer_count = i32::try_from(net.layers.len()).map_err(|_| Error::msg("GPU: 层数过多"))?;
    if layer_count <= 0 || total_units <= 0 || max_dim <= 0 {
        return Err(Error::msg("GPU: 非法网络结构"));
    }
    Ok(MetaArrays {
        in_dims,
        out_dims,
        w_offs,
        b_offs,
        act_offs,
        layer_count,
        total_units,
        max_dim,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metadata_matches_flat_layout() {
        let mut rng = crate::rng::Rng::new(7);
        let net = Mlp::new(&[2, 4, 3, 2], &mut rng).unwrap();
        let m = build_meta(&net).unwrap();
        assert_eq!(m.layer_count, 3);
        assert_eq!(m.in_dims, vec![2, 4, 3]);
        assert_eq!(m.out_dims, vec![4, 3, 2]);
        assert_eq!(m.act_offs, vec![0, 2, 6, 9, 11]);
        assert_eq!(m.total_units, 11);
        assert_eq!(m.max_dim, 4);
        for (i, l) in net.layers.iter().enumerate() {
            assert_eq!(m.w_offs[i] as usize, l.w_off);
            assert_eq!(m.b_offs[i] as usize, l.b_off);
        }
    }

    #[test]
    fn embedded_ptx_has_both_kernels() {
        let variants = [
            (5, 2),
            (6, 0),
            (7, 0),
            (7, 5),
            (8, 0),
            (8, 6),
            (8, 9),
            (9, 0),
        ];
        for (major, minor) in variants {
            let (src, name) = ptx_for(major, minor);
            assert!(src.contains(".entry mlp_shard"), "{name} missing shard");
            assert!(src.contains(".entry mlp_predict"), "{name} missing predict");
            assert!(src.contains(&format!(".target sm_{major}{minor}")) || major >= 9);
            assert!(src.starts_with("//"));
        }
    }
}

pub enum GpuBackend {
    Driver(DriverBackend),
    Ascend(AscendBackend),
    OpenCl(OpenClBackend),
}

impl GpuBackend {
    pub fn new(ordinal: usize, force: Option<Vendor>) -> Result<Self> {
        match force {
            Some(v) => Ok(GpuBackend::Driver(DriverBackend::new(ordinal, Some(v))?)),
            None => {
                if let Ok(b) = DriverBackend::new(ordinal, None) {
                    return Ok(GpuBackend::Driver(b));
                }
                if let Ok(a) = AscendBackend::new(ordinal) {
                    return Ok(GpuBackend::Ascend(a));
                }
                if let Ok(o) = OpenClBackend::new(ordinal) {
                    return Ok(GpuBackend::OpenCl(o));
                }
                Err(Error::msg(format!(
                    "未找到可用 GPU（NVIDIA / MUSA / 昇腾 / Intel·AMD OpenCL），设备 {ordinal}"
                )))
            }
        }
    }

    pub fn new_ascend(ordinal: usize) -> Result<Self> {
        Ok(GpuBackend::Ascend(AscendBackend::new(ordinal)?))
    }

    pub fn new_opencl(ordinal: usize) -> Result<Self> {
        Ok(GpuBackend::OpenCl(OpenClBackend::new(ordinal)?))
    }

    pub fn info(&self) -> String {
        match self {
            GpuBackend::Driver(b) => b.info(),
            GpuBackend::Ascend(b) => b.info(),
            GpuBackend::OpenCl(b) => b.info(),
        }
    }

    pub fn compute_shard(
        &mut self,
        net: &Mlp,
        samples: &[f32],
        feat_dim: usize,
        target_dim: usize,
        count: usize,
    ) -> Result<(Vec<f32>, f64, usize)> {
        match self {
            GpuBackend::Driver(b) => b.compute_shard(net, samples, feat_dim, target_dim, count),
            GpuBackend::Ascend(b) => b.compute_shard(net, samples, feat_dim, target_dim, count),
            GpuBackend::OpenCl(b) => b.compute_shard(net, samples, feat_dim, target_dim, count),
        }
    }

    pub fn predict_features(
        &mut self,
        net: &Mlp,
        features: &[f32],
        count: usize,
        feat_dim: usize,
    ) -> Result<Vec<f32>> {
        match self {
            GpuBackend::Driver(b) => b.predict_features(net, features, count, feat_dim),
            GpuBackend::Ascend(b) => b.predict_features(net, features, count, feat_dim),
            GpuBackend::OpenCl(b) => b.predict_features(net, features, count, feat_dim),
        }
    }

    pub fn predict_dataset(&mut self, net: &Mlp, ds: &Dataset) -> Result<Vec<f32>> {
        match self {
            GpuBackend::Driver(b) => b.predict_dataset(net, ds),
            GpuBackend::Ascend(b) => b.predict_dataset(net, ds),
            GpuBackend::OpenCl(b) => b.predict_dataset(net, ds),
        }
    }
}

pub fn enumerate_devices() -> Vec<String> {
    let mut out = Vec::new();
    for vendor in [Vendor::Nvidia, Vendor::Musa] {
        if let Ok(d) = Driver::load(vendor) {
            if d.init().is_ok() {
                if let Ok(n) = d.device_count() {
                    let mut i = 0;
                    while i < n {
                        if let Ok(dev) = d.device_get(i) {
                            if let Ok(name) = d.device_name(dev) {
                                out.push(format!("{} {} [{}:{}]", vendor.label(), name, vendor.label(), i));
                            }
                        }
                        i += 1;
                    }
                }
            }
        }
    }
    for (_, s) in opencl::enumerate() {
        out.push(s);
    }
    out
}
