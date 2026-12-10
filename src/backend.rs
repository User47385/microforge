//! Compute backend selection: CPU lanes or one GPU (NVIDIA CUDA / MUSA).
//!
//! The rest of the program is device agnostic: training, evaluation and the
//! worker loop only call `compute_shard` / `predict`.  The GPU path (whether
//! NVIDIA or MUSA) produces the same flat f32 gradient layout as the CPU path,
//! so checkpoints and the wire protocol are unchanged.

use crate::dataset::Dataset;
use crate::error::{Error, Result};
use crate::mlp::{compute_indices, compute_shard, evaluate, Metrics, Mlp};

#[cfg(feature = "gpu")]
use crate::gpu::{GpuBackend, GpuVendor};

/// Compute device request.  `Gpu` is the canonical vendor-neutral spelling and
/// auto-detects NVIDIA/MUSA at runtime; `Nvidia` and `Musa` force a vendor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Device {
    Auto,
    Cpu,
    Gpu(usize),
    Nvidia(usize),
    Musa(usize),
    Ascend(usize),
    OpenCl(usize),
}

impl Device {
    pub fn parse(s: &str) -> Result<Self> {
        let s = s.trim().to_ascii_lowercase();
        match s.as_str() {
            "" | "cpu" => Ok(Device::Cpu),
            "auto" => Ok(Device::Auto),
            "gpu" => Ok(Device::Gpu(0)),
            "cuda" | "nvidia" => Ok(Device::Nvidia(0)),
            "musa" => Ok(Device::Musa(0)),
            "ascend" | "npu" => Ok(Device::Ascend(0)),
            "opencl" | "ocl" => Ok(Device::OpenCl(0)),
            other => {
                if let Some(rest) = other
                    .strip_prefix("gpu:")
                    .or_else(|| other.strip_prefix("cuda:"))
                    .or_else(|| other.strip_prefix("nvidia:"))
                {
                    let idx: usize = rest
                        .parse()
                        .map_err(|_| Error::msg(format!("无效 GPU 编号 `{rest}`")))?;
                    // `gpu:N` auto-detects; `cuda:N`/`nvidia:N` force NVIDIA.
                    let dev = if other.starts_with("gpu:") {
                        Device::Gpu(idx)
                    } else {
                        Device::Nvidia(idx)
                    };
                    Ok(dev)
                } else if let Some(rest) = other.strip_prefix("musa:") {
                    let idx: usize = rest
                        .parse()
                        .map_err(|_| Error::msg(format!("无效 MUSA 编号 `{rest}`")))?;
                    Ok(Device::Musa(idx))
                } else if let Some(rest) = other
                    .strip_prefix("ascend:")
                    .or_else(|| other.strip_prefix("npu:"))
                {
                    let idx: usize = rest
                        .parse()
                        .map_err(|_| Error::msg(format!("无效昇腾编号 `{rest}`")))?;
                    Ok(Device::Ascend(idx))
                } else if let Some(rest) = other
                    .strip_prefix("opencl:")
                    .or_else(|| other.strip_prefix("ocl:"))
                {
                    let idx: usize = rest
                        .parse()
                        .map_err(|_| Error::msg(format!("无效 OpenCL 编号 `{rest}`")))?;
                    Ok(Device::OpenCl(idx))
                } else {
                    Err(Error::msg(format!(
                        "未知设备 `{other}`（支持 cpu / gpu / gpu:N / cuda:N / musa:N / ascend:N / opencl:N / auto）"
                    )))
                }
            }
        }
    }

    pub fn label(&self) -> String {
        match self {
            Device::Auto => "auto".to_string(),
            Device::Cpu => "cpu".to_string(),
            Device::Gpu(i) => format!("gpu:{i}"),
            Device::Nvidia(i) => format!("cuda:{i}"),
            Device::Musa(i) => format!("musa:{i}"),
            Device::Ascend(i) => format!("ascend:{i}"),
            Device::OpenCl(i) => format!("opencl:{i}"),
        }
    }
}

#[cfg(feature = "gpu")]
type GpuSlot = Option<GpuBackend>;
#[cfg(not(feature = "gpu"))]
type GpuSlot = ();

pub struct Backend {
    resolved: Device,
    lanes: usize,
    #[allow(dead_code)]
    gpu: GpuSlot,
}

impl Backend {
    pub fn new(device: Device, lanes: usize) -> Result<Self> {
        if lanes == 0 {
            return Err(Error::msg("lanes 必须大于 0"));
        }
        match device {
            Device::Cpu => Ok(Backend::cpu(lanes)),
            Device::Gpu(n) | Device::Nvidia(n) | Device::Musa(n) => {
                Backend::open_gpu(device, n, lanes)
            }
            Device::Ascend(n) => Backend::open_ascend(device, n, lanes),
            Device::OpenCl(n) => Backend::open_opencl(device, n, lanes),
            Device::Auto => Backend::open_auto(lanes),
        }
    }

    fn cpu(lanes: usize) -> Self {
        #[cfg(feature = "gpu")]
        {
            Backend {
                resolved: Device::Cpu,
                lanes,
                gpu: None,
            }
        }
        #[cfg(not(feature = "gpu"))]
        {
            Backend {
                resolved: Device::Cpu,
                lanes,
                gpu: (),
            }
        }
    }

    #[cfg(feature = "gpu")]
    fn open_gpu(device: Device, ordinal: usize, lanes: usize) -> Result<Self> {
        let vendor = match device {
            Device::Gpu(_) => None, // auto-detect
            Device::Nvidia(_) => Some(GpuVendor::Nvidia),
            Device::Musa(_) => Some(GpuVendor::Musa),
            _ => unreachable!(),
        };
        let gpu = GpuBackend::new(ordinal, vendor)?;
        Ok(Backend {
            resolved: device,
            lanes,
            gpu: Some(gpu),
        })
    }

    #[cfg(not(feature = "gpu"))]
    fn open_gpu(device: Device, _ordinal: usize, _lanes: usize) -> Result<Self> {
        Err(Error::msg(format!(
            "此二进制未启用 GPU（请求 {}）。请用 ./scripts/build-gpu.sh 构建；完全静态 musl 构建无法加载 GPU 驱动。",
            device.label()
        )))
    }

    #[cfg(feature = "gpu")]
    fn open_ascend(device: Device, ordinal: usize, lanes: usize) -> Result<Self> {
        let gpu = GpuBackend::new_ascend(ordinal)?;
        Ok(Backend {
            resolved: device,
            lanes,
            gpu: Some(gpu),
        })
    }

    #[cfg(not(feature = "gpu"))]
    fn open_ascend(device: Device, _ordinal: usize, _lanes: usize) -> Result<Self> {
        Err(Error::msg(format!(
            "此二进制未启用 GPU（请求 {}）。请用 ./scripts/build-gpu.sh 构建；完全静态 musl 构建无法加载 GPU 驱动。",
            device.label()
        )))
    }

    #[cfg(feature = "gpu")]
    fn open_opencl(device: Device, ordinal: usize, lanes: usize) -> Result<Self> {
        let gpu = GpuBackend::new_opencl(ordinal)?;
        Ok(Backend {
            resolved: device,
            lanes,
            gpu: Some(gpu),
        })
    }

    #[cfg(not(feature = "gpu"))]
    fn open_opencl(device: Device, _ordinal: usize, _lanes: usize) -> Result<Self> {
        Err(Error::msg(format!(
            "此二进制未启用 GPU（请求 {}）。请用 ./scripts/build-gpu.sh 构建。",
            device.label()
        )))
    }

    #[cfg(feature = "gpu")]
    fn open_auto(lanes: usize) -> Result<Self> {
        match GpuBackend::new(0, None) {
            Ok(gpu) => Ok(Backend {
                resolved: Device::Gpu(0),
                lanes,
                gpu: Some(gpu),
            }),
            Err(e) => {
                eprintln!("GPU 自动探测失败，回退 CPU: {e}");
                Ok(Backend::cpu(lanes))
            }
        }
    }

    #[cfg(not(feature = "gpu"))]
    fn open_auto(lanes: usize) -> Result<Self> {
        eprintln!("此二进制未启用 GPU，使用 CPU（编译: --features gpu）");
        Ok(Backend::cpu(lanes))
    }

    pub fn describe(&self) -> String {
        #[cfg(feature = "gpu")]
        if let Some(g) = &self.gpu {
            return g.info();
        }
        format!("{} ({} lanes)", self.resolved.label(), self.lanes)
    }

    pub fn is_gpu(&self) -> bool {
        #[cfg(feature = "gpu")]
        {
            self.gpu.is_some()
        }
        #[cfg(not(feature = "gpu"))]
        {
            false
        }
    }

    /// Compute a gradient sum for packed samples (the worker/master path).
    pub fn compute_packed(
        &mut self,
        net: &Mlp,
        samples: &[f32],
        feat_dim: usize,
        target_dim: usize,
        count: usize,
    ) -> Result<(Vec<f32>, f64, usize)> {
        #[cfg(feature = "gpu")]
        if let Some(g) = self.gpu.as_mut() {
            let lanes = self.lanes;
            if count >= 4 && lanes > 0 {
                let gpu_n = count / 2;
                let cpu_n = count - gpu_n;
                let stride = feat_dim + target_dim;
                let split = gpu_n * stride;
                let (s_gpu, s_cpu) = samples.split_at(split);
                let (gpu_res, cpu_res) = std::thread::scope(|s| {
                    let h = s.spawn(move || {
                        crate::priority::raise_thread();
                        compute_shard(net, s_cpu, feat_dim, target_dim, cpu_n, lanes)
                    });
                    let gres = g.compute_shard(net, s_gpu, feat_dim, target_dim, gpu_n);
                    let cres = h.join().unwrap();
                    (gres, cres)
                });
                let (mut grads, gloss, gcount) = gpu_res?;
                let (cgrads, closs, ccount) = cpu_res?;
                crate::kernels::add_into(&mut grads, &cgrads);
                return Ok((grads, gloss + closs, gcount + ccount));
            }
            return g.compute_shard(net, samples, feat_dim, target_dim, count);
        }
        compute_shard(net, samples, feat_dim, target_dim, count, self.lanes)
    }

    pub fn compute_indices(
        &mut self,
        net: &Mlp,
        ds: &Dataset,
        indices: &[usize],
    ) -> Result<(Vec<f32>, f64, usize)> {
        #[cfg(feature = "gpu")]
        if self.gpu.is_some() {
            let packed = ds.pack_indices(indices);
            return self.compute_packed(net, &packed, ds.feature_dim, ds.target_dim, indices.len());
        }
        compute_indices(net, ds, indices, self.lanes)
    }

    /// Row-major `count * target_dim` predictions.
    pub fn predict_dataset(&mut self, net: &Mlp, ds: &Dataset) -> Result<Vec<f32>> {
        #[cfg(feature = "gpu")]
        if let Some(g) = self.gpu.as_mut() {
            return g.predict_dataset(net, ds);
        }
        let mut preds = Vec::with_capacity(ds.count * ds.target_dim);
        for i in 0..ds.count {
            let (x, _) = ds.sample(i);
            preds.extend_from_slice(&net.forward(x));
        }
        Ok(preds)
    }

    pub fn predict_one(&mut self, net: &Mlp, x: &[f32]) -> Result<Vec<f32>> {
        #[cfg(feature = "gpu")]
        if let Some(g) = self.gpu.as_mut() {
            return g.predict_features(net, x, 1, x.len());
        }
        net.validate_input(x)?;
        Ok(net.forward(x))
    }

    pub fn evaluate(&mut self, net: &Mlp, ds: &Dataset) -> Result<Metrics> {
        #[cfg(feature = "gpu")]
        if self.gpu.is_some() {
            let preds = self.predict_dataset(net, ds)?;
            return Ok(crate::mlp::metrics_from_predictions(ds, &preds));
        }
        Ok(evaluate(net, ds))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_device_names() {
        assert_eq!(Device::parse("cpu").unwrap(), Device::Cpu);
        assert_eq!(Device::parse("auto").unwrap(), Device::Auto);
        assert_eq!(Device::parse("gpu").unwrap(), Device::Gpu(0));
        assert_eq!(Device::parse("gpu:3").unwrap(), Device::Gpu(3));
        assert_eq!(Device::parse("cuda").unwrap(), Device::Nvidia(0));
        assert_eq!(Device::parse("cuda:3").unwrap(), Device::Nvidia(3));
        assert_eq!(Device::parse("nvidia:2").unwrap(), Device::Nvidia(2));
        assert_eq!(Device::parse("musa").unwrap(), Device::Musa(0));
        assert_eq!(Device::parse("musa:1").unwrap(), Device::Musa(1));
        assert_eq!(Device::parse("ascend").unwrap(), Device::Ascend(0));
        assert_eq!(Device::parse("ascend:2").unwrap(), Device::Ascend(2));
        assert_eq!(Device::parse("npu").unwrap(), Device::Ascend(0));
        assert_eq!(Device::parse("npu:3").unwrap(), Device::Ascend(3));
        assert_eq!(Device::parse("opencl").unwrap(), Device::OpenCl(0));
        assert_eq!(Device::parse("opencl:2").unwrap(), Device::OpenCl(2));
        assert_eq!(Device::parse("ocl:1").unwrap(), Device::OpenCl(1));
        assert!(Device::parse("tpu").is_err());
        assert!(Device::parse("gpu:x").is_err());
        assert!(Device::parse("musa:x").is_err());
    }

    #[test]
    fn cpu_backend_describe() {
        let b = Backend::new(Device::Cpu, 3).unwrap();
        assert!(!b.is_gpu());
        assert!(b.describe().contains("3 lanes"));
    }
}
