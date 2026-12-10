use std::ffi::{c_char, c_void};
use std::sync::Arc;

use crate::dataset::Dataset;
use crate::error::{Error, Result};
use crate::mlp::Mlp;

use super::build_meta;
use super::dl::LibHandle;

type ClInt = i32;
type ClUint = u32;
type ClUlong = u64;

pub(super) const CL_SUCCESS: ClInt = 0;
const CL_DEVICE_TYPE_ALL: ClUlong = 0xFFFF_FFFF;
pub(super) const CL_MEM_READ_WRITE: ClUlong = 1;
pub(super) const CL_TRUE: ClUint = 1;
pub(super) const CL_DEVICE_NAME: ClUint = 0x102B;
pub(super) const CL_DEVICE_VENDOR: ClUint = 0x102C;
pub(super) const CL_PROGRAM_BUILD_LOG: ClUint = 0x1183;

pub(super) type FnGetPlatformIDs = unsafe extern "C" fn(ClUint, *mut *mut c_void, *mut ClUint) -> ClInt;
pub(super) type FnGetDeviceIDs =
    unsafe extern "C" fn(*mut c_void, ClUlong, ClUint, *mut *mut c_void, *mut ClUint) -> ClInt;
pub(super) type FnGetDeviceInfo =
    unsafe extern "C" fn(*mut c_void, ClUint, usize, *mut c_void, *mut usize) -> ClInt;
pub(super) type FnCreateContext = unsafe extern "C" fn(
    *const isize,
    ClUint,
    *const *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut ClInt,
) -> *mut c_void;
pub(super) type FnCreateQueue =
    unsafe extern "C" fn(*mut c_void, *mut c_void, ClUlong, *mut ClInt) -> *mut c_void;
pub(super) type FnCreateProgram = unsafe extern "C" fn(
    *mut c_void,
    ClUint,
    *const *const c_char,
    *const usize,
    *mut ClInt,
) -> *mut c_void;
pub(super) type FnBuildProgram = unsafe extern "C" fn(
    *mut c_void,
    ClUint,
    *const *mut c_void,
    *const c_char,
    *mut c_void,
    *mut c_void,
) -> ClInt;
pub(super) type FnBuildInfo =
    unsafe extern "C" fn(*mut c_void, *mut c_void, ClUint, usize, *mut c_void, *mut usize) -> ClInt;
pub(super) type FnCreateKernel = unsafe extern "C" fn(*mut c_void, *const c_char, *mut ClInt) -> *mut c_void;
pub(super) type FnSetArg = unsafe extern "C" fn(*mut c_void, ClUint, usize, *const c_void) -> ClInt;
pub(super) type FnCreateBuffer = unsafe extern "C" fn(
    *mut c_void,
    ClUlong,
    usize,
    *mut c_void,
    *mut ClInt,
) -> *mut c_void;
pub(super) type FnEnqueueWrite = unsafe extern "C" fn(
    *mut c_void,
    *mut c_void,
    ClUint,
    usize,
    usize,
    *const c_void,
    ClUint,
    *const *mut c_void,
    *mut *mut c_void,
) -> ClInt;
pub(super) type FnEnqueueRead = unsafe extern "C" fn(
    *mut c_void,
    *mut c_void,
    ClUint,
    usize,
    usize,
    *mut c_void,
    ClUint,
    *const *mut c_void,
    *mut *mut c_void,
) -> ClInt;
pub(super) type FnEnqueueRange = unsafe extern "C" fn(
    *mut c_void,
    *mut c_void,
    ClUint,
    *const usize,
    *const usize,
    *const usize,
    ClUint,
    *const *mut c_void,
    *mut *mut c_void,
) -> ClInt;
pub(super) type FnFinish = unsafe extern "C" fn(*mut c_void) -> ClInt;
pub(super) type FnRelease = unsafe extern "C" fn(*mut c_void) -> ClInt;

pub(super) struct Ffi {
    pub(super) get_platforms: FnGetPlatformIDs,
    pub(super) get_devices: FnGetDeviceIDs,
    pub(super) get_device_info: FnGetDeviceInfo,
    pub(super) create_context: FnCreateContext,
    pub(super) create_queue: FnCreateQueue,
    pub(super) create_program: FnCreateProgram,
    pub(super) build_program: FnBuildProgram,
    pub(super) build_info: FnBuildInfo,
    pub(super) create_kernel: FnCreateKernel,
    pub(super) set_arg: FnSetArg,
    pub(super) create_buffer: FnCreateBuffer,
    pub(super) enqueue_write: FnEnqueueWrite,
    pub(super) enqueue_read: FnEnqueueRead,
    pub(super) enqueue_range: FnEnqueueRange,
    pub(super) finish: FnFinish,
    pub(super) release: FnRelease,
}

fn sym<T: Copy>(lib: &LibHandle, name: &str) -> Result<T> {
    let p = lib
        .symbol(name)
        .ok_or_else(|| Error::msg(format!("OpenCL 运行时缺少符号 `{name}`")))?;
    Ok(unsafe { std::mem::transmute_copy::<*mut c_void, T>(&p) })
}

impl Ffi {
    pub(super) fn load(lib: &LibHandle) -> Result<Ffi> {
        Ok(Ffi {
            get_platforms: sym(lib, "clGetPlatformIDs")?,
            get_devices: sym(lib, "clGetDeviceIDs")?,
            get_device_info: sym(lib, "clGetDeviceInfo")?,
            create_context: sym(lib, "clCreateContext")?,
            create_queue: sym(lib, "clCreateCommandQueue")?,
            create_program: sym(lib, "clCreateProgramWithSource")?,
            build_program: sym(lib, "clBuildProgram")?,
            build_info: sym(lib, "clGetProgramBuildInfo")?,
            create_kernel: sym(lib, "clCreateKernel")?,
            set_arg: sym(lib, "clSetKernelArg")?,
            create_buffer: sym(lib, "clCreateBuffer")?,
            enqueue_write: sym(lib, "clEnqueueWriteBuffer")?,
            enqueue_read: sym(lib, "clEnqueueReadBuffer")?,
            enqueue_range: sym(lib, "clEnqueueNDRangeKernel")?,
            finish: sym(lib, "clFinish")?,
            release: sym(lib, "clReleaseMemObject")?,
        })
    }
}

const KERNEL_SRC: &str = r#"
__kernel void mlp_predict(__global const float* w, __global const float* x,
    __global float* pred, __global float* acts_all, int count, int feat, int target,
    int layers, __global const int* in_d, __global const int* out_d,
    __global const int* w_off, __global const int* b_off, __global const int* act_off,
    int total_units)
{
    int idx = (int)get_global_id(0);
    if (idx >= count) { return; }
    __global float* a = acts_all + (long)idx * total_units;
    for (int j = 0; j < feat; ++j) { a[j] = x[(long)idx * feat + j]; }
    for (int l = 0; l < layers; ++l) {
        int in = in_d[l], out = out_d[l], wo = w_off[l], bo = b_off[l];
        int ai = act_off[l], ao = act_off[l + 1];
        for (int i = 0; i < out; ++i) {
            float z = w[bo + i];
            __global const float* row = w + wo + i * in;
            for (int j = 0; j < in; ++j) { z += row[j] * a[ai + j]; }
            a[ao + i] = (l == layers - 1) ? z : tanh(z);
        }
    }
    int o = act_off[layers];
    for (int i = 0; i < target; ++i) { pred[(long)idx * target + i] = a[o + i]; }
}

inline void atomic_add_f(__global float* p, float v)
{
    __global uint* u = (__global uint*)p;
    uint old = *u;
    uint neu;
    do {
        neu = as_uint(as_float(old) + v);
    } while (atomic_cmpxchg(u, old, neu) != old);
}

__kernel void mlp_shard(__global const float* w, __global const float* samples,
    __global float* grads, __global float* loss, __global float* acts_all,
    __global float* da_all, __global float* db_all, int count, int feat, int target,
    int layers, __global const int* in_d, __global const int* out_d,
    __global const int* w_off, __global const int* b_off, __global const int* act_off,
    int total_units, int max_dim)
{
    int idx = (int)get_global_id(0);
    if (idx >= count) { return; }
    int stride = feat + target;
    __global const float* x = samples + (long)idx * stride;
    __global const float* y = x + feat;
    __global float* a = acts_all + (long)idx * total_units;
    __global float* da = da_all + (long)idx * max_dim;
    __global float* db = db_all + (long)idx * max_dim;

    for (int j = 0; j < feat; ++j) { a[j] = x[j]; }
    for (int l = 0; l < layers; ++l) {
        int in = in_d[l], out = out_d[l], wo = w_off[l], bo = b_off[l];
        int ai = act_off[l], ao = act_off[l + 1];
        for (int i = 0; i < out; ++i) {
            float z = w[bo + i];
            __global const float* row = w + wo + i * in;
            for (int j = 0; j < in; ++j) { z += row[j] * a[ai + j]; }
            a[ao + i] = (l == layers - 1) ? z : tanh(z);
        }
    }
    int oo = act_off[layers];
    float inv = 1.0f / (float)target;
    float lsum = 0.0f;
    for (int i = 0; i < target; ++i) {
        float d = a[oo + i] - y[i];
        lsum += d * d * inv;
        da[i] = 2.0f * d * inv;
    }
    atomic_add_f(loss, lsum);

    int cur = target;
    for (int l = layers - 1; l >= 0; --l) {
        int in = in_d[l], out = out_d[l], wo = w_off[l], bo = b_off[l];
        int ai = act_off[l];
        for (int i = 0; i < out; ++i) {
            float d = da[i];
            if (d != 0.0f) {
                int base = wo + i * in;
                for (int j = 0; j < in; ++j) {
                    atomic_add_f(grads + base + j, d * a[ai + j]);
                }
                atomic_add_f(grads + bo + i, d);
            }
        }
        if (l == 0) { break; }
        for (int j = 0; j < in; ++j) {
            float s = 0.0f;
            for (int i = 0; i < cur; ++i) { s += w[wo + i * in + j] * da[i]; }
            float av = a[ai + j];
            db[j] = s * (1.0f - av * av);
        }
        for (int j = 0; j < cur; ++j) { da[j] = db[j]; }
        cur = in;
    }
}
"#;


pub(super) fn ka_buf(ffi: &Ffi, k: *mut c_void, idx: &mut u32, v: *mut c_void) -> Result<()> {
    let e = unsafe {
        (ffi.set_arg)(
            k,
            *idx,
            std::mem::size_of::<*mut c_void>(),
            &v as *const *mut c_void as *const c_void,
        )
    };
    *idx += 1;
    if e != CL_SUCCESS {
        Err(Error::msg(format!("OpenCL set_arg 失败 {e}")))
    } else {
        Ok(())
    }
}

pub(super) fn ka_i32(ffi: &Ffi, k: *mut c_void, idx: &mut u32, v: i32) -> Result<()> {
    let e = unsafe { (ffi.set_arg)(k, *idx, 4, &v as *const i32 as *const c_void) };
    *idx += 1;
    if e != CL_SUCCESS {
        Err(Error::msg(format!("OpenCL set_arg 失败 {e}")))
    } else {
        Ok(())
    }
}

pub struct OMeta {
    sizes: Vec<usize>,
    param_count: usize,
    d_meta: *mut c_void,
    d_in: *mut c_void,
    d_out: *mut c_void,
    d_wo: *mut c_void,
    d_bo: *mut c_void,
    d_ao: *mut c_void,
    n_in: u32,
    n_act: u32,
}

pub struct OpenClBackend {
    lib: Arc<LibHandle>,
    ffi: Ffi,
    platform: *mut c_void,
    device: *mut c_void,
    ctx: *mut c_void,
    queue: *mut c_void,
    program: *mut c_void,
    k_shard: *mut c_void,
    k_predict: *mut c_void,
    name: String,
    vendor: String,
    ordinal: usize,
    meta: Option<OMeta>,
    d_weights: Option<*mut c_void>,
    weights_digest: u32,
}

impl OpenClBackend {
    pub fn new(ordinal: usize) -> Result<Self> {
        let mut tried = 0usize;
        for cand in candidate_names() {
            tried += 1;
            let lib = match LibHandle::open(&cand) {
                Some(l) => l,
                None => continue,
            };
            let ffi = match Ffi::load(&lib) {
                Ok(f) => f,
                Err(_) => continue,
            };
            let (platform, device, name, vendor) = match pick_device(&ffi, ordinal) {
                Ok(p) => p,
                Err(_) => continue,
            };
            return Self::init(lib, ffi, platform, device, name, vendor, ordinal);
        }
        Err(Error::msg(format!(
            "无法初始化 OpenCL（尝试了 {tried} 个加载器/ICD 候选）。AMD/Intel 核显请安装显卡驱动的 OpenCL（Linux: mesa-opencl-icd 或 rocm-opencl-runtime；Windows: 显卡驱动自带）"
        )))
    }

    fn init(
        lib: LibHandle,
        ffi: Ffi,
        platform: *mut c_void,
        device: *mut c_void,
        name: String,
        vendor: String,
        ordinal: usize,
    ) -> Result<Self> {
        let mut err: ClInt = 0;
        let devs = [device];
        let ctx = unsafe {
            (ffi.create_context)(std::ptr::null(), 1, devs.as_ptr(), std::ptr::null_mut(), std::ptr::null_mut(), &mut err)
        };
        if ctx.is_null() || err != CL_SUCCESS {
            return Err(Error::msg(format!("OpenCL 创建上下文失败 {err}")));
        }
        let queue = unsafe { (ffi.create_queue)(ctx, device, 0, &mut err) };
        if queue.is_null() || err != CL_SUCCESS {
            return Err(Error::msg(format!("OpenCL 创建命令队列失败 {err}")));
        }
        let src = std::ffi::CString::new(KERNEL_SRC).unwrap();
        let strings = [src.as_ptr()];
        let program = unsafe {
            (ffi.create_program)(ctx, 1, strings.as_ptr(), std::ptr::null(), &mut err)
        };
        if program.is_null() || err != CL_SUCCESS {
            return Err(Error::msg(format!("OpenCL 创建程序失败 {err}")));
        }
        let build = unsafe {
            (ffi.build_program)(program, 1, devs.as_ptr(), std::ptr::null(), std::ptr::null_mut(), std::ptr::null_mut())
        };
        if build != CL_SUCCESS {
            let mut log = vec![0u8; 8192];
            let mut got: usize = 0;
            unsafe {
                (ffi.build_info)(program, device, CL_PROGRAM_BUILD_LOG, log.len(), log.as_mut_ptr() as *mut c_void, &mut got);
            }
            let end = log.iter().position(|&b| b == 0).unwrap_or(got.min(log.len()));
            return Err(Error::msg(format!(
                "OpenCL 编译内核失败: {}",
                String::from_utf8_lossy(&log[..end])
            )));
        }
        let shard = unsafe { (ffi.create_kernel)(program, b"mlp_shard\0".as_ptr() as *const c_char, &mut err) };
        let predict = unsafe { (ffi.create_kernel)(program, b"mlp_predict\0".as_ptr() as *const c_char, &mut err) };
        if shard.is_null() || predict.is_null() {
            return Err(Error::msg(format!("OpenCL 创建内核失败 {err}")));
        }
        Ok(OpenClBackend {
            lib: Arc::new(lib),
            ffi,
            platform,
            device,
            ctx,
            queue,
            program,
            k_shard: shard,
            k_predict: predict,
            name,
            vendor,
            ordinal,
            meta: None,
            d_weights: None,
            weights_digest: 0,
        })
    }

    pub fn info(&self) -> String {
        format!("{} {} [OpenCL:{}]", self.vendor, self.name, self.ordinal)
    }

    fn buffer(&self, bytes: usize) -> Result<*mut c_void> {
        let mut err: ClInt = 0;
        let b = unsafe {
            (self.ffi.create_buffer)(self.ctx, CL_MEM_READ_WRITE, bytes.max(4), std::ptr::null_mut(), &mut err)
        };
        if b.is_null() || err != CL_SUCCESS {
            return Err(Error::msg(format!("OpenCL 分配缓冲失败 {err}")));
        }
        Ok(b)
    }

    fn write(&self, buf: *mut c_void, bytes: &[u8]) -> Result<()> {
        let err = unsafe {
            (self.ffi.enqueue_write)(self.queue, buf, CL_TRUE, 0, bytes.len(), bytes.as_ptr() as *const c_void, 0, std::ptr::null(), std::ptr::null_mut())
        };
        if err != CL_SUCCESS {
            return Err(Error::msg(format!("OpenCL 写入缓冲失败 {err}")));
        }
        Ok(())
    }

    fn read(&self, dst: &mut [u8], buf: *mut c_void) -> Result<()> {
        let err = unsafe {
            (self.ffi.enqueue_read)(self.queue, buf, CL_TRUE, 0, dst.len(), dst.as_mut_ptr() as *mut c_void, 0, std::ptr::null(), std::ptr::null_mut())
        };
        if err != CL_SUCCESS {
            return Err(Error::msg(format!("OpenCL 读取缓冲失败 {err}")));
        }
        Ok(())
    }

    fn release(&self, obj: *mut c_void) {
        if !obj.is_null() {
            unsafe {
                (self.ffi.release)(obj);
            }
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
        if let Some(old) = self.meta.take() {
            for p in [old.d_meta, old.d_in, old.d_out, old.d_wo, old.d_bo, old.d_ao] {
                self.release(p);
            }
        }
        let feat = *net.sizes.first().unwrap() as i32;
        let target = *net.sizes.last().unwrap() as i32;
        let meta_vals = [feat, target, m.layer_count, m.total_units, m.max_dim];
        let d_meta = self.buffer(meta_vals.len() * 4)?;
        self.write(d_meta, i32_bytes(&meta_vals))?;
        let d_in = self.buffer(m.in_dims.len() * 4)?;
        self.write(d_in, i32_bytes(&m.in_dims))?;
        let d_out = self.buffer(m.out_dims.len() * 4)?;
        self.write(d_out, i32_bytes(&m.out_dims))?;
        let d_wo = self.buffer(m.w_offs.len() * 4)?;
        self.write(d_wo, i32_bytes(&m.w_offs))?;
        let d_bo = self.buffer(m.b_offs.len() * 4)?;
        self.write(d_bo, i32_bytes(&m.b_offs))?;
        let d_ao = self.buffer(m.act_offs.len() * 4)?;
        self.write(d_ao, i32_bytes(&m.act_offs))?;
        self.meta = Some(OMeta {
            sizes: net.sizes.clone(),
            param_count: net.params.len(),
            d_meta,
            d_in,
            d_out,
            d_wo,
            d_bo,
            d_ao,
            n_in: m.in_dims.len() as u32,
            n_act: m.act_offs.len() as u32,
        });
        Ok(())
    }

    fn sync_weights(&mut self, net: &Mlp) -> Result<()> {
        let digest = net.digest();
        if self.d_weights.is_some() && self.weights_digest == digest {
            return Ok(());
        }
        let b = self.buffer(net.params.len() * 4)?;
        self.write(b, f32_bytes(&net.params))?;
        if let Some(old) = self.d_weights.replace(b) {
            self.release(old);
        }
        self.weights_digest = digest;
        Ok(())
    }

    pub fn compute_shard(
        &mut self,
        net: &Mlp,
        samples: &[f32],
        feat_dim: usize,
        target_dim: usize,
        count: usize,
    ) -> Result<(Vec<f32>, f64, usize)> {
        if count == 0 {
            return Err(Error::msg("OpenCL: 空 shard"));
        }
        if feat_dim != net.sizes[0] || target_dim != *net.sizes.last().unwrap() {
            return Err(Error::msg("OpenCL: 数据维度与网络不符"));
        }
        if samples.len() != count * (feat_dim + target_dim) {
            return Err(Error::msg("OpenCL: 样本缓冲区长度不符"));
        }
        self.sync_meta(net)?;
        self.sync_weights(net)?;
        let meta = self.meta.as_ref().expect("meta");
        let param_count = meta.param_count;
        let total_units: usize = meta.sizes.iter().sum();
        let max_dim = *meta.sizes.iter().max().unwrap();
        let weights = *self.d_weights.as_ref().expect("weights");
        let d_ma = (meta.d_meta, meta.d_in, meta.d_out, meta.d_wo, meta.d_bo, meta.d_ao, meta.n_in, meta.n_act);

        let d_samples = self.buffer(samples.len() * 4)?;
        self.write(d_samples, f32_bytes(samples))?;
        let d_grads = self.buffer(param_count * 4)?;
        self.write(d_grads, &vec![0u8; param_count * 4])?;
        let d_loss = self.buffer(4)?;
        self.write(d_loss, &[0u8; 4])?;
        let d_acts = self.buffer(count * total_units * 4)?;
        self.write(d_acts, &vec![0u8; count * total_units * 4])?;
        let d_da = self.buffer(count * max_dim * 4)?;
        let d_db = self.buffer(count * max_dim * 4)?;

        let k = self.k_shard;
        let mut i: u32 = 0;
        ka_buf(&self.ffi, k, &mut i, weights)?;
        ka_buf(&self.ffi, k, &mut i, d_samples)?;
        ka_buf(&self.ffi, k, &mut i, d_grads)?;
        ka_buf(&self.ffi, k, &mut i, d_loss)?;
        ka_buf(&self.ffi, k, &mut i, d_acts)?;
        ka_buf(&self.ffi, k, &mut i, d_da)?;
        ka_buf(&self.ffi, k, &mut i, d_db)?;
        ka_i32(&self.ffi, k, &mut i, count as i32)?;
        ka_i32(&self.ffi, k, &mut i, feat_dim as i32)?;
        ka_i32(&self.ffi, k, &mut i, target_dim as i32)?;
        ka_i32(&self.ffi, k, &mut i, meta_sizes_layers(&meta.sizes))?;
        ka_buf(&self.ffi, k, &mut i, d_ma.1)?;
        ka_buf(&self.ffi, k, &mut i, d_ma.2)?;
        ka_buf(&self.ffi, k, &mut i, d_ma.3)?;
        ka_buf(&self.ffi, k, &mut i, d_ma.4)?;
        ka_buf(&self.ffi, k, &mut i, d_ma.5)?;
        ka_i32(&self.ffi, k, &mut i, total_units as i32)?;
        ka_i32(&self.ffi, k, &mut i, max_dim as i32)?;

        let gws = [count as usize];
        let e = unsafe {
            (self.ffi.enqueue_range)(self.queue, k, 1, std::ptr::null(), gws.as_ptr(), std::ptr::null(), 0, std::ptr::null(), std::ptr::null_mut())
        };
        if e != CL_SUCCESS {
            return Err(Error::msg(format!("OpenCL 执行 mlp_shard 失败 {e}")));
        }
        unsafe {
            (self.ffi.finish)(self.queue);
        }

        let mut grads = vec![0u8; param_count * 4];
        self.read(&mut grads, d_grads)?;
        let mut loss = vec![0u8; 4];
        self.read(&mut loss, d_loss)?;
        for p in [d_samples, d_grads, d_loss, d_acts, d_da, d_db] {
            self.release(p);
        }
        Ok((f32_slice(&grads).to_vec(), f32_slice(&loss)[0] as f64, count))
    }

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
        if feat_dim != net.sizes[0] || features.len() != count * feat_dim {
            return Err(Error::msg("OpenCL: 预测输入尺寸不符"));
        }
        self.sync_meta(net)?;
        self.sync_weights(net)?;
        let meta = self.meta.as_ref().expect("meta");
        let total_units: usize = meta.sizes.iter().sum();
        let weights = *self.d_weights.as_ref().expect("weights");
        let target_dim = *meta.sizes.last().unwrap();
        let d_ma = (meta.d_meta, meta.d_in, meta.d_out, meta.d_wo, meta.d_bo, meta.d_ao, meta.n_in, meta.n_act);

        let d_x = self.buffer(features.len() * 4)?;
        self.write(d_x, f32_bytes(features))?;
        let out_len = count * target_dim;
        let d_pred = self.buffer(out_len * 4)?;
        let d_acts = self.buffer(count * total_units * 4)?;
        self.write(d_acts, &vec![0u8; count * total_units * 4])?;

        let k = self.k_predict;
        let mut i: u32 = 0;
        ka_buf(&self.ffi, k, &mut i, weights)?;
        ka_buf(&self.ffi, k, &mut i, d_x)?;
        ka_buf(&self.ffi, k, &mut i, d_pred)?;
        ka_buf(&self.ffi, k, &mut i, d_acts)?;
        ka_i32(&self.ffi, k, &mut i, count as i32)?;
        ka_i32(&self.ffi, k, &mut i, feat_dim as i32)?;
        ka_i32(&self.ffi, k, &mut i, target_dim as i32)?;
        ka_i32(&self.ffi, k, &mut i, meta_sizes_layers(&meta.sizes))?;
        ka_buf(&self.ffi, k, &mut i, d_ma.1)?;
        ka_buf(&self.ffi, k, &mut i, d_ma.2)?;
        ka_buf(&self.ffi, k, &mut i, d_ma.3)?;
        ka_buf(&self.ffi, k, &mut i, d_ma.4)?;
        ka_buf(&self.ffi, k, &mut i, d_ma.5)?;
        ka_i32(&self.ffi, k, &mut i, total_units as i32)?;

        let gws = [count as usize];
        let e = unsafe {
            (self.ffi.enqueue_range)(self.queue, k, 1, std::ptr::null(), gws.as_ptr(), std::ptr::null(), 0, std::ptr::null(), std::ptr::null_mut())
        };
        if e != CL_SUCCESS {
            return Err(Error::msg(format!("OpenCL 执行 mlp_predict 失败 {e}")));
        }
        unsafe {
            (self.ffi.finish)(self.queue);
        }
        let mut preds = vec![0u8; out_len * 4];
        self.read(&mut preds, d_pred)?;
        for p in [d_x, d_pred, d_acts] {
            self.release(p);
        }
        Ok(f32_slice(&preds).to_vec())
    }

    pub fn predict_dataset(&mut self, net: &Mlp, ds: &Dataset) -> Result<Vec<f32>> {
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

impl Drop for OpenClBackend {
    fn drop(&mut self) {
        if let Some(b) = self.d_weights.take() {
            self.release(b);
        }
        if let Some(m) = self.meta.take() {
            for p in [m.d_meta, m.d_in, m.d_out, m.d_wo, m.d_bo, m.d_ao] {
                self.release(p);
            }
        }
        let _ = (&self.lib, self.platform, self.device, self.ctx, self.queue, self.program, self.k_shard, self.k_predict);
    }
}


#[cfg(windows)]
fn registry_icd_libs() -> Vec<String> {
    const HKEY_LOCAL_MACHINE: usize = 0x8000_0002;
    const KEY_READ: u32 = 0x20019;
    const ERROR_NO_MORE_ITEMS: i32 = 259;

    #[link(name = "advapi32")]
    extern "system" {
        fn RegOpenKeyExA(hkey: usize, sub: *const u8, opts: u32, sam: u32, out: *mut usize) -> i32;
        fn RegEnumKeyA(hkey: usize, index: u32, name: *mut u8, len: u32) -> i32;
        fn RegCloseKey(hkey: usize) -> i32;
    }

    let mut out = Vec::new();
    let key = b"SOFTWARE\\Khronos\\OpenCL\\Vendors\0";
    let mut hk: usize = 0;
    let rc = unsafe { RegOpenKeyExA(HKEY_LOCAL_MACHINE, key.as_ptr(), 0, KEY_READ, &mut hk) };
    if rc != 0 {
        return out;
    }
    let mut i: u32 = 0;
    loop {
        let mut buf = [0u8; 512];
        let rc = unsafe { RegEnumKeyA(hk, i, buf.as_mut_ptr(), buf.len() as u32) };
        if rc == ERROR_NO_MORE_ITEMS {
            break;
        }
        if rc != 0 {
            break;
        }
        let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
        if end > 0 {
            out.push(String::from_utf8_lossy(&buf[..end]).into_owned());
        }
        i += 1;
    }
    unsafe {
        RegCloseKey(hk);
    }
    out
}

#[cfg(not(windows))]
fn registry_icd_libs() -> Vec<String> {
    Vec::new()
}

pub(super) fn candidate_names() -> Vec<String> {
    #[cfg(unix)]
    {
        if std::env::var_os("RUSTICL_ENABLE").is_none() {
            std::env::set_var("RUSTICL_ENABLE", "radeonsi,iris");
        }
    }
    let mut v: Vec<String> = Vec::new();
    if cfg!(windows) {
        for n in [
            "OpenCL.dll",
            "amdocl64.dll",
            "amdocl.dll",
            "IntelOpenCL64.dll",
            "igdrcl64.dll",
            "nvopencl64.dll",
            "nvopencl.dll",
        ] {
            v.push(n.to_string());
        }
        v.extend(registry_icd_libs());
    } else {
        for n in [
            "libOpenCL.so.1",
            "libOpenCL.so",
            "libOpenCL.so.2",
            "/opt/rocm/lib/libOpenCL.so",
        ] {
            v.push(n.to_string());
        }
        for d in [
            "/etc/OpenCL/vendors",
            "/opt/rocm/etc/OpenCL/vendors",
            "/usr/share/OpenCL/vendors",
            "/usr/local/etc/OpenCL/vendors",
        ] {
            if let Ok(rd) = std::fs::read_dir(d) {
                for e in rd.flatten() {
                    let p = e.path();
                    if p.extension().and_then(|x| x.to_str()) != Some("icd") {
                        continue;
                    }
                    if let Ok(text) = std::fs::read_to_string(&p) {
                        for line in text.lines() {
                            let l = line.trim();
                            if l.is_empty() || l.starts_with('#') {
                                continue;
                            }
                            v.push(l.to_string());
                            if !l.starts_with('/') {
                                if let Some(parent) = p.parent() {
                                    v.push(parent.join(l).to_string_lossy().into_owned());
                                }
                            }
                        }
                    }
                }
            }
        }
        for n in [
            "libamdocl64.so",
            "libamdocl.so",
            "libigdrcl.so",
            "libintelocl.so",
            "libnvidia-opencl.so.1",
        ] {
            v.push(n.to_string());
        }
    }
    let mut seen = std::collections::HashSet::new();
    let mut out = Vec::new();
    for n in v {
        if seen.insert(n.clone()) {
            out.push(n);
        }
    }
    out
}

const CL_DEVICE_TYPE_GPU: ClUlong = 4;
const CL_DEVICE_TYPE_CPU: ClUlong = 2;

fn platform_devices(ffi: &Ffi, plat: *mut c_void) -> Vec<*mut c_void> {
    for ty in [CL_DEVICE_TYPE_ALL, CL_DEVICE_TYPE_GPU, CL_DEVICE_TYPE_CPU] {
        let mut n: ClUint = 0;
        if unsafe { (ffi.get_devices)(plat, ty, 0, std::ptr::null_mut(), &mut n) } != CL_SUCCESS
            || n == 0
        {
            continue;
        }
        let mut devs = vec![std::ptr::null_mut(); n as usize];
        if unsafe { (ffi.get_devices)(plat, ty, n, devs.as_mut_ptr(), &mut n) } == CL_SUCCESS {
            return devs;
        }
    }
    Vec::new()
}

pub fn enumerate() -> Vec<(usize, String)> {
    let mut out: Vec<(usize, String)> = Vec::new();
    let mut seen: Vec<(String, String)> = Vec::new();
    let mut idx = 0usize;
    for cand in candidate_names() {
        let lib = match LibHandle::open(&cand) {
            Some(l) => l,
            None => continue,
        };
        let ffi = match Ffi::load(&lib) {
            Ok(f) => f,
            Err(_) => continue,
        };
        let mut n: ClUint = 0;
        if unsafe { (ffi.get_platforms)(0, std::ptr::null_mut(), &mut n) } != CL_SUCCESS || n == 0 {
            continue;
        }
        let mut plats = vec![std::ptr::null_mut(); n as usize];
        unsafe {
            (ffi.get_platforms)(n, plats.as_mut_ptr(), &mut n);
        }
        for plat in plats {
            for dev in platform_devices(&ffi, plat) {
                let name = device_str(&ffi, dev, CL_DEVICE_NAME);
                let vendor = device_str(&ffi, dev, CL_DEVICE_VENDOR);
                if seen.iter().any(|(v, nm)| *v == vendor && *nm == name) {
                    continue;
                }
                seen.push((vendor.clone(), name.clone()));
                out.push((idx, format!("{} {} [OpenCL:{}]", vendor, name, idx)));
                idx += 1;
            }
        }
    }
    out
}

pub(super) fn pick_device(ffi: &Ffi, ordinal: usize) -> Result<(*mut c_void, *mut c_void, String, String)> {
    let mut n: ClUint = 0;
    let e = unsafe { (ffi.get_platforms)(0, std::ptr::null_mut(), &mut n) };
    if e != CL_SUCCESS || n == 0 {
        return Err(Error::msg("OpenCL 没有可用平台（未安装显卡驱动？）"));
    }
    let mut plats = vec![std::ptr::null_mut(); n as usize];
    unsafe {
        (ffi.get_platforms)(n, plats.as_mut_ptr(), &mut n);
    }
    let mut idx = 0usize;
    for plat in plats {
        for dev in platform_devices(ffi, plat) {
            if idx == ordinal {
                return Ok((
                    plat,
                    dev,
                    device_str(ffi, dev, CL_DEVICE_NAME),
                    device_str(ffi, dev, CL_DEVICE_VENDOR),
                ));
            }
            idx += 1;
        }
    }
    Err(Error::msg(format!("OpenCL 设备编号 {ordinal} 越界")))
}

fn device_str(ffi: &Ffi, dev: *mut c_void, param: ClUint) -> String {
    let mut buf = [0u8; 256];
    let mut got: usize = 0;
    let e = unsafe {
        (ffi.get_device_info)(dev, param, buf.len(), buf.as_mut_ptr() as *mut c_void, &mut got)
    };
    if e != CL_SUCCESS {
        return String::from("?");
    }
    let end = buf.iter().position(|&b| b == 0).unwrap_or(got.min(buf.len()));
    String::from_utf8_lossy(&buf[..end]).into_owned()
}

fn meta_sizes_layers(sizes: &[usize]) -> i32 {
    sizes.len() as i32 - 1
}

fn f32_bytes(v: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }
}

fn f32_slice(bytes: &[u8]) -> &[f32] {
    debug_assert_eq!(bytes.len() % 4, 0);
    unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const f32, bytes.len() / 4) }
}

fn i32_bytes(v: &[i32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }
}
