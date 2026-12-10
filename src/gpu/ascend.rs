use std::ffi::{c_char, c_int, c_void};
use std::sync::Arc;

use crate::dataset::Dataset;
use crate::error::{Error, Result};
use crate::mlp::Mlp;

use super::build_meta;
use super::dl::LibHandle;

type AclResult = c_int;
const ACL_SUCCESS: AclResult = 0;
const ACL_MEM_MALLOC_HUGE_FIRST: c_int = 0;
const ACL_MEMCPY_HOST_TO_DEVICE: c_int = 1;
const ACL_MEMCPY_DEVICE_TO_HOST: c_int = 2;
const ACL_FORMAT_ND: c_int = 2;
const ACL_FLOAT: c_int = 0;
const ACL_INT32: c_int = 3;

type FnInit = unsafe extern "C" fn(*const c_char) -> AclResult;
type FnDevCount = unsafe extern "C" fn(*mut u32) -> AclResult;
type FnSetDevice = unsafe extern "C" fn(i32) -> AclResult;
type FnSocName = unsafe extern "C" fn(*mut c_char, usize) -> AclResult;
type FnCtxCreate = unsafe extern "C" fn(*mut *mut c_void, i32) -> AclResult;
type FnStreamCreate = unsafe extern "C" fn(*mut *mut c_void) -> AclResult;
type FnStreamSync = unsafe extern "C" fn(*mut c_void) -> AclResult;
type FnMalloc = unsafe extern "C" fn(*mut *mut c_void, usize, c_int) -> AclResult;
type FnFree = unsafe extern "C" fn(*mut c_void) -> AclResult;
type FnMemcpy = unsafe extern "C" fn(*mut c_void, usize, *const c_void, usize, c_int) -> AclResult;
type FnTensorDesc = unsafe extern "C" fn(c_int, c_int, *const i64, c_int) -> *mut c_void;
type FnTensorDescFree = unsafe extern "C" fn(*mut c_void) -> AclResult;
type FnDataBuffer = unsafe extern "C" fn(*mut c_void, usize) -> *mut c_void;
type FnDataBufferFree = unsafe extern "C" fn(*mut c_void) -> AclResult;
type FnExecute = unsafe extern "C" fn(
    *const c_char,
    c_int,
    *mut *mut c_void,
    *mut *mut c_void,
    c_int,
    *mut *mut c_void,
    *mut *mut c_void,
    *mut c_void,
    *mut c_void,
) -> AclResult;

struct Ffi {
    init: FnInit,
    dev_count: FnDevCount,
    set_device: FnSetDevice,
    soc_name: Option<FnSocName>,
    ctx_create: FnCtxCreate,
    stream_create: FnStreamCreate,
    stream_sync: FnStreamSync,
    malloc: FnMalloc,
    free: FnFree,
    memcpy: FnMemcpy,
    tensor_desc: FnTensorDesc,
    tensor_desc_free: FnTensorDescFree,
    data_buffer: FnDataBuffer,
    data_buffer_free: FnDataBufferFree,
    execute: FnExecute,
}

fn sym<T: Copy>(lib: &LibHandle, name: &str) -> Result<T> {
    let p = lib
        .symbol(name)
        .ok_or_else(|| Error::msg(format!("昇腾运行时缺少符号 `{name}`")))?;
    Ok(unsafe { std::mem::transmute_copy::<*mut c_void, T>(&p) })
}

impl Ffi {
    fn load(lib: &LibHandle) -> Result<Ffi> {
        Ok(Ffi {
            init: sym(lib, "aclInit")?,
            dev_count: sym(lib, "aclrtGetDeviceCount")?,
            set_device: sym(lib, "aclrtSetDevice")?,
            soc_name: sym(lib, "aclrtGetSocName").ok(),
            ctx_create: sym(lib, "aclrtCreateContext")?,
            stream_create: sym(lib, "aclrtCreateStream")?,
            stream_sync: sym(lib, "aclrtSynchronizeStream")?,
            malloc: sym(lib, "aclrtMalloc")?,
            free: sym(lib, "aclrtFree")?,
            memcpy: sym(lib, "aclrtMemcpy")?,
            tensor_desc: sym(lib, "aclopCreateTensorDesc")?,
            tensor_desc_free: sym(lib, "aclopDestroyTensorDesc")?,
            data_buffer: sym(lib, "aclopCreateDataBuffer")?,
            data_buffer_free: sym(lib, "aclopDestroyDataBuffer")?,
            execute: sym(lib, "aclopExecuteV2")?,
        })
    }
}

struct AMeta {
    sizes: Vec<usize>,
    param_count: usize,
    d_meta: *mut c_void,
    d_in: *mut c_void,
    d_out: *mut c_void,
    d_wo: *mut c_void,
    d_bo: *mut c_void,
    d_ao: *mut c_void,
    n_in: usize,
    n_act: usize,
}

pub struct AscendBackend {
    lib: Arc<LibHandle>,
    ffi: Ffi,
    ordinal: usize,
    name: String,
    ctx: *mut c_void,
    stream: *mut c_void,
    meta: Option<AMeta>,
    d_weights: Option<*mut c_void>,
    weights_digest: u32,
}

impl AscendBackend {
    pub fn new(ordinal: usize) -> Result<Self> {
        let lib = open_acl()?;
        let ffi = Ffi::load(&lib)?;
        check(unsafe { (ffi.init)(std::ptr::null()) })?;
        let mut count: u32 = 0;
        check(unsafe { (ffi.dev_count)(&mut count) })?;
        if (ordinal as u32) >= count {
            return Err(Error::msg(format!(
                "昇腾设备编号 {ordinal} 越界（共 {count} 个设备）"
            )));
        }
        check(unsafe { (ffi.set_device)(ordinal as i32) })?;
        let mut ctx: *mut c_void = std::ptr::null_mut();
        check(unsafe { (ffi.ctx_create)(&mut ctx, ordinal as i32) })?;
        let mut stream: *mut c_void = std::ptr::null_mut();
        check(unsafe { (ffi.stream_create)(&mut stream) })?;
        let name = soc_name(&ffi).unwrap_or_else(|| format!("Ascend-{ordinal}"));
        Ok(AscendBackend {
            lib: Arc::new(lib),
            ffi,
            ordinal,
            name,
            ctx,
            stream,
            meta: None,
            d_weights: None,
            weights_digest: 0,
        })
    }

    pub fn info(&self) -> String {
        format!("ASCEND:{} {} [CANN/ACL]", self.ordinal, self.name)
    }

    fn alloc(&self, bytes: usize) -> Result<*mut c_void> {
        if bytes == 0 {
            return Ok(std::ptr::null_mut());
        }
        let mut p: *mut c_void = std::ptr::null_mut();
        check(unsafe { (self.ffi.malloc)(&mut p, bytes, ACL_MEM_MALLOC_HUGE_FIRST) })?;
        Ok(p)
    }

    fn free(&self, p: *mut c_void) {
        if !p.is_null() {
            unsafe {
                (self.ffi.free)(p);
            }
        }
    }

    fn htod(&self, dst: *mut c_void, bytes: &[u8]) -> Result<()> {
        if bytes.is_empty() {
            return Ok(());
        }
        check(unsafe {
            (self.ffi.memcpy)(
                dst,
                bytes.len(),
                bytes.as_ptr() as *const c_void,
                bytes.len(),
                ACL_MEMCPY_HOST_TO_DEVICE,
            )
        })
    }

    fn dtoh(&self, dst: &mut [u8], src: *mut c_void) -> Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
        check(unsafe {
            (self.ffi.memcpy)(
                dst.as_mut_ptr() as *mut c_void,
                dst.len(),
                src,
                dst.len(),
                ACL_MEMCPY_DEVICE_TO_HOST,
            )
        })
    }

    fn upload_i32(&self, v: &[i32]) -> Result<*mut c_void> {
        let bytes = i32_bytes(v);
        let p = self.alloc(bytes.len())?;
        if let Err(e) = self.htod(p, bytes) {
            self.free(p);
            return Err(e);
        }
        Ok(p)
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
            self.free(old.d_meta);
            self.free(old.d_in);
            self.free(old.d_out);
            self.free(old.d_wo);
            self.free(old.d_bo);
            self.free(old.d_ao);
        }
        let feat = i32::try_from(*net.sizes.first().unwrap()).unwrap_or(0);
        let target = i32::try_from(*net.sizes.last().unwrap()).unwrap_or(0);
        let meta_vals = [feat, target, m.layer_count, m.total_units, m.max_dim];
        let d_meta = self.upload_i32(&meta_vals)?;
        let d_in = self.upload_i32(&m.in_dims)?;
        let d_out = self.upload_i32(&m.out_dims)?;
        let d_wo = self.upload_i32(&m.w_offs)?;
        let d_bo = self.upload_i32(&m.b_offs)?;
        let d_ao = self.upload_i32(&m.act_offs)?;
        self.meta = Some(AMeta {
            sizes: net.sizes.clone(),
            param_count: net.params.len(),
            d_meta,
            d_in,
            d_out,
            d_wo,
            d_bo,
            d_ao,
            n_in: m.in_dims.len(),
            n_act: m.act_offs.len(),
        });
        Ok(())
    }

    fn sync_weights(&mut self, net: &Mlp) -> Result<()> {
        let digest = net.digest();
        if self.d_weights.is_some() && self.weights_digest == digest {
            return Ok(());
        }
        let bytes = f32_bytes(&net.params);
        let p = self.alloc(bytes.len())?;
        self.htod(p, bytes)?;
        if let Some(old) = self.d_weights.replace(p) {
            self.free(old);
        }
        self.weights_digest = digest;
        Ok(())
    }

    fn exec(
        &self,
        op: &str,
        inputs: &[(*mut c_void, c_int, i32)],
        outputs: &[(*mut c_void, c_int, i32)],
    ) -> Result<()> {
        let mut in_desc: Vec<*mut c_void> = Vec::new();
        let mut in_buf: Vec<*mut c_void> = Vec::new();
        for &(ptr, dt, len) in inputs {
            let dims: [i64; 1] = [len as i64];
            let d = unsafe { (self.ffi.tensor_desc)(dt, 1, dims.as_ptr(), ACL_FORMAT_ND) };
            let b = unsafe { (self.ffi.data_buffer)(ptr, len as usize * dtype_size(dt)) };
            in_desc.push(d);
            in_buf.push(b);
        }
        let mut out_desc: Vec<*mut c_void> = Vec::new();
        let mut out_buf: Vec<*mut c_void> = Vec::new();
        for &(ptr, dt, len) in outputs {
            let dims: [i64; 1] = [len as i64];
            let d = unsafe { (self.ffi.tensor_desc)(dt, 1, dims.as_ptr(), ACL_FORMAT_ND) };
            let b = unsafe { (self.ffi.data_buffer)(ptr, len as usize * dtype_size(dt)) };
            out_desc.push(d);
            out_buf.push(b);
        }
        let cname = std::ffi::CString::new(op)
            .map_err(|_| Error::msg(format!("非法算子名 `{op}`")))?;
        let code = unsafe {
            (self.ffi.execute)(
                cname.as_ptr(),
                in_desc.len() as c_int,
                in_desc.as_mut_ptr(),
                in_buf.as_mut_ptr(),
                out_desc.len() as c_int,
                out_desc.as_mut_ptr(),
                out_buf.as_mut_ptr(),
                std::ptr::null_mut(),
                self.stream,
            )
        };
        if code == ACL_SUCCESS {
            let _ = unsafe { (self.ffi.stream_sync)(self.stream) };
        }
        for p in in_desc.iter().chain(out_desc.iter()) {
            unsafe {
                (self.ffi.tensor_desc_free)(*p);
            }
        }
        for p in in_buf.iter().chain(out_buf.iter()) {
            unsafe {
                (self.ffi.data_buffer_free)(*p);
            }
        }
        check(code)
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
            return Err(Error::msg("昇腾: 空 shard"));
        }
        if feat_dim != net.sizes[0] || target_dim != *net.sizes.last().unwrap() {
            return Err(Error::msg("昇腾: 数据维度与网络不符"));
        }
        if samples.len() != count * (feat_dim + target_dim) {
            return Err(Error::msg("昇腾: 样本缓冲区长度不符"));
        }
        self.sync_meta(net)?;
        self.sync_weights(net)?;
        let meta = self.meta.as_ref().expect("meta");
        let param_count = meta.param_count;
        let n_in = meta.n_in as i32;
        let n_act = meta.n_act as i32;
        let weights = *self.d_weights.as_ref().expect("weights");
        let d_calc = (meta.d_meta, meta.d_in, meta.d_out, meta.d_wo, meta.d_bo, meta.d_ao);

        let d_samples = self.alloc(samples.len() * 4)?;
        self.htod(d_samples, f32_bytes(samples))?;
        let d_grads = self.alloc(param_count * 4)?;
        let zeros = vec![0u8; param_count * 4];
        self.htod(d_grads, &zeros)?;
        let d_loss = self.alloc(4)?;
        let d_scalars = self.upload_i32(&[count as i32])?;

        let (d_meta, d_in, d_out, d_wo, d_bo, d_ao) = d_calc;
        let inputs = [
            (weights, ACL_FLOAT, param_count as i32),
            (d_samples, ACL_FLOAT, samples.len() as i32),
            (d_meta, ACL_INT32, 5),
            (d_in, ACL_INT32, n_in),
            (d_out, ACL_INT32, n_in),
            (d_wo, ACL_INT32, n_in),
            (d_bo, ACL_INT32, n_in),
            (d_ao, ACL_INT32, n_act),
            (d_scalars, ACL_INT32, 1),
        ];
        let outputs = [
            (d_grads, ACL_FLOAT, param_count as i32),
            (d_loss, ACL_FLOAT, 1),
        ];
        let r = self.exec("MlpShard", &inputs, &outputs);
        self.free(d_samples);
        self.free(d_scalars);
        if let Err(e) = r {
            self.free(d_grads);
            self.free(d_loss);
            return Err(e);
        }

        let mut grads_bytes = vec![0u8; param_count * 4];
        self.dtoh(&mut grads_bytes, d_grads)?;
        let mut loss_bytes = vec![0u8; 4];
        self.dtoh(&mut loss_bytes, d_loss)?;
        self.free(d_grads);
        self.free(d_loss);
        let grads = f32_slice(&grads_bytes).to_vec();
        let loss = f32_slice(&loss_bytes)[0] as f64;
        Ok((grads, loss, count))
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
        if feat_dim != net.sizes[0] {
            return Err(Error::msg("昇腾: 预测输入维度不符"));
        }
        if features.len() != count * feat_dim {
            return Err(Error::msg("昇腾: 预测缓冲区长度不符"));
        }
        self.sync_meta(net)?;
        self.sync_weights(net)?;
        let meta = self.meta.as_ref().expect("meta");
        let param_count = meta.param_count;
        let n_in = meta.n_in as i32;
        let n_act = meta.n_act as i32;
        let weights = *self.d_weights.as_ref().expect("weights");
        let d_calc = (meta.d_meta, meta.d_in, meta.d_out, meta.d_wo, meta.d_bo, meta.d_ao);
        let target_dim = *net.sizes.last().unwrap();

        let d_x = self.alloc(features.len() * 4)?;
        self.htod(d_x, f32_bytes(features))?;
        let out_len = count * target_dim;
        let d_pred = self.alloc(out_len * 4)?;
        let d_scalars = self.upload_i32(&[count as i32])?;

        let (d_meta, d_in, d_out, d_wo, d_bo, d_ao) = d_calc;
        let inputs = [
            (weights, ACL_FLOAT, param_count as i32),
            (d_x, ACL_FLOAT, features.len() as i32),
            (d_meta, ACL_INT32, 5),
            (d_in, ACL_INT32, n_in),
            (d_out, ACL_INT32, n_in),
            (d_wo, ACL_INT32, n_in),
            (d_bo, ACL_INT32, n_in),
            (d_ao, ACL_INT32, n_act),
            (d_scalars, ACL_INT32, 1),
        ];
        let outputs = [(d_pred, ACL_FLOAT, out_len as i32)];
        let r = self.exec("MlpPredict", &inputs, &outputs);
        self.free(d_x);
        self.free(d_scalars);
        if let Err(e) = r {
            self.free(d_pred);
            return Err(e);
        }
        let mut pred_bytes = vec![0u8; out_len * 4];
        self.dtoh(&mut pred_bytes, d_pred)?;
        self.free(d_pred);
        Ok(f32_slice(&pred_bytes).to_vec())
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

impl Drop for AscendBackend {
    fn drop(&mut self) {
        if let Some(p) = self.d_weights.take() {
            self.free(p);
        }
        if let Some(m) = self.meta.take() {
            self.free(m.d_meta);
            self.free(m.d_in);
            self.free(m.d_out);
            self.free(m.d_wo);
            self.free(m.d_bo);
            self.free(m.d_ao);
        }
        let _ = (&self.lib, self.ctx, self.stream);
    }
}

fn open_acl() -> Result<LibHandle> {
    for name in ["libascendcl.so", "libascendcl.so.1"] {
        if let Some(h) = LibHandle::open(name) {
            return Ok(h);
        }
    }
    Err(Error::msg(
        "无法加载昇腾运行时 libascendcl.so：请确认已安装 CANN 并 source set_env.sh",
    ))
}

fn soc_name(ffi: &Ffi) -> Option<String> {
    let f = ffi.soc_name?;
    let mut buf = [0u8; 64];
    let r = unsafe { f(buf.as_mut_ptr() as *mut c_char, buf.len()) };
    if r != ACL_SUCCESS {
        return None;
    }
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    Some(String::from_utf8_lossy(&buf[..end]).into_owned())
}

fn check(code: AclResult) -> Result<()> {
    if code == ACL_SUCCESS {
        Ok(())
    } else {
        Err(Error::msg(format!(
            "昇腾 ACL 错误码 {code}（请确认 CANN 安装、算子 MlpShard/MlpPredict 已安装）"
        )))
    }
}

fn dtype_size(_dt: c_int) -> usize {
    4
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
