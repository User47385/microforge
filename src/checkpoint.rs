//! Checkpoint format `MFCK` (version 1).
//!
//! A checkpoint stores the *whole* training state needed to resume exactly:
//! architecture, parameters, momentum buffers, optimizer hyper-parameters, RNG
//! state, global step/epoch and the dataset fingerprint.  Writing is atomic
//! (`.tmp` + rename) so a crash during a save can not destroy the last good
//! checkpoint.

use std::fs::{self, File};
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};

use crate::crc::crc32;
use crate::dataset::Dataset;
use crate::error::{Error, Result};
use crate::mlp::Mlp;

pub const MAGIC: [u8; 4] = *b"MFCK";
pub const VERSION: u16 = 1;

#[derive(Clone, Debug)]
pub struct Checkpoint {
    pub sizes: Vec<usize>,
    pub params: Vec<f32>,
    pub momentum: Vec<f32>,
    pub step: u64,
    pub epoch: u64,
    pub best_loss: f32,
    pub lr: f32,
    pub momentum_coef: f32,
    pub rng_state: u64,
    pub data_path: String,
    pub data_crc: u32,
    pub data_count: u32,
    pub feature_dim: u32,
    pub target_dim: u32,
}

impl Checkpoint {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        net: &Mlp,
        step: u64,
        epoch: u64,
        best_loss: f32,
        lr: f32,
        momentum_coef: f32,
        rng_state: u64,
        ds: &Dataset,
        data_path: &str,
    ) -> Self {
        Checkpoint {
            sizes: net.sizes.clone(),
            params: net.params.clone(),
            momentum: net.momentum.clone(),
            step,
            epoch,
            best_loss,
            lr,
            momentum_coef,
            rng_state,
            data_path: data_path.to_string(),
            data_crc: ds.crc,
            data_count: ds.count as u32,
            feature_dim: ds.feature_dim as u32,
            target_dim: ds.target_dim as u32,
        }
    }

    pub fn to_mlp(&self) -> Result<Mlp> {
        let mut net = Mlp::from_params(&self.sizes, self.params.clone())?;
        if self.momentum.len() != net.param_count() {
            return Err(Error::msg(format!(
                "检查点 momentum 长度 {} != 参数数 {}",
                self.momentum.len(),
                net.param_count()
            )));
        }
        net.momentum.copy_from_slice(&self.momentum);
        Ok(net)
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        let mut b = Writer::new();
        b.raw(&MAGIC);
        b.u16(VERSION);
        b.u16(0);
        b.u64(self.step);
        b.u64(self.epoch);
        b.f32(self.best_loss);
        b.f32(self.lr);
        b.f32(self.momentum_coef);
        b.u64(self.rng_state);
        b.u32s(&self.sizes.iter().map(|&x| x as u32).collect::<Vec<_>>());
        b.f32s(&self.params);
        b.f32s(&self.momentum);
        b.str(&self.data_path);
        b.u32(self.data_crc);
        b.u32(self.data_count);
        b.u32(self.feature_dim);
        b.u32(self.target_dim);
        let body_crc = crc32(&b.buf);
        b.u32(body_crc);

        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let tmp = tmp_path(path);
        let file = File::create(&tmp)?;
        let mut w = BufWriter::new(file);
        w.write_all(&b.buf)?;
        w.flush()?;
        let file = w
            .into_inner()
            .map_err(|e| Error::msg(format!("写检查点失败: {}", e.into_error())))?;
        file.sync_all()?;
        drop(file);
        crate::platform::replace_file(&tmp, path)?;
        Ok(())
    }

    pub fn load(path: &Path) -> Result<Self> {
        let mut f = File::open(path)
            .map_err(|e| Error::msg(format!("打开检查点 {} 失败: {e}", path.display())))?;
        let len = f.metadata()?.len() as usize;
        if len < 8 {
            return Err(Error::msg("检查点文件过短"));
        }
        let mut bytes = Vec::with_capacity(len);
        f.read_to_end(&mut bytes)?;
        let body_len = len - 4;
        let want = u32::from_le_bytes([
            bytes[body_len],
            bytes[body_len + 1],
            bytes[body_len + 2],
            bytes[body_len + 3],
        ]);
        let got = crc32(&bytes[..body_len]);
        if got != want {
            return Err(Error::msg(format!(
                "检查点 CRC 校验失败: 文件尾 {want:#010x}, 实际 {got:#010x}"
            )));
        }
        let mut r = Reader::new(&bytes[..body_len]);
        let mut magic = [0u8; 4];
        r.raw(&mut magic)?;
        if magic != MAGIC {
            return Err(Error::msg("不是 MFCK 检查点"));
        }
        let version = r.u16()?;
        if version != VERSION {
            return Err(Error::msg(format!("不支持的检查点版本 {version}")));
        }
        let _flags = r.u16()?;
        let step = r.u64()?;
        let epoch = r.u64()?;
        let best_loss = r.f32()?;
        let lr = r.f32()?;
        let momentum_coef = r.f32()?;
        let rng_state = r.u64()?;
        let sizes_u32 = r.u32s()?;
        if sizes_u32.is_empty() || sizes_u32.len() > 1024 {
            return Err(Error::msg("检查点 sizes 非法"));
        }
        let sizes: Vec<usize> = sizes_u32.iter().map(|&x| x as usize).collect();
        let params = r.f32s()?;
        let momentum = r.f32s()?;
        let data_path = r.str()?;
        let data_crc = r.u32()?;
        let data_count = r.u32()?;
        let feature_dim = r.u32()?;
        let target_dim = r.u32()?;
        if !r.at_end() {
            return Err(Error::msg("检查点尾部有多余字节"));
        }
        // Validate against the architecture.
        let net = Mlp::from_params(&sizes, params.clone())?;
        if params.len() != net.param_count() || momentum.len() != net.param_count() {
            return Err(Error::msg("检查点参数数量与结构不符"));
        }
        Ok(Checkpoint {
            sizes,
            params,
            momentum,
            step,
            epoch,
            best_loss,
            lr,
            momentum_coef,
            rng_state,
            data_path,
            data_crc,
            data_count,
            feature_dim,
            target_dim,
        })
    }

    /// Reject a dataset that does not match the checkpoint architecture.
    pub fn check_dataset(&self, ds: &Dataset, allow_new: bool) -> Result<()> {
        if ds.feature_dim != self.feature_dim as usize || ds.target_dim != self.target_dim as usize
        {
            return Err(Error::msg(format!(
                "数据集维度 ({}, {}) 与检查点 ({}, {}) 不一致",
                ds.feature_dim, ds.target_dim, self.feature_dim, self.target_dim
            )));
        }
        if self.sizes.first() != Some(&ds.feature_dim) || self.sizes.last() != Some(&ds.target_dim)
        {
            return Err(Error::msg("检查点网络结构与数据集维度不一致"));
        }
        if !allow_new && ds.crc != self.data_crc {
            eprintln!(
                "警告: 数据集 CRC 与检查点不同（{:#010x} vs {:#010x}），按新数据继续断点训练",
                ds.crc, self.data_crc
            );
        }
        Ok(())
    }
}

fn tmp_path(path: &Path) -> PathBuf {
    let mut name = path
        .file_name()
        .map(|s| s.to_os_string())
        .unwrap_or_else(|| "model.ckpt".into());
    name.push(".tmp");
    path.with_file_name(name)
}

struct Writer {
    buf: Vec<u8>,
}

impl Writer {
    fn new() -> Self {
        Writer {
            buf: Vec::with_capacity(4096),
        }
    }
    fn raw(&mut self, b: &[u8]) {
        self.buf.extend_from_slice(b);
    }
    fn u16(&mut self, v: u16) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    fn u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    fn u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    fn f32(&mut self, v: f32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    fn u32s(&mut self, v: &[u32]) {
        self.u32(v.len() as u32);
        for &x in v {
            self.u32(x);
        }
    }
    fn f32s(&mut self, v: &[f32]) {
        self.u32(v.len() as u32);
        for &x in v {
            self.f32(x);
        }
    }
    fn str(&mut self, s: &str) {
        let b = s.as_bytes();
        self.u32(b.len() as u32);
        self.buf.extend_from_slice(b);
    }
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Reader { buf, pos: 0 }
    }
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        if self.buf.len() - self.pos < n {
            return Err(Error::msg("检查点数据被截断"));
        }
        let s = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }
    fn raw(&mut self, out: &mut [u8]) -> Result<()> {
        out.copy_from_slice(self.take(out.len())?);
        Ok(())
    }
    fn u16(&mut self) -> Result<u16> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }
    fn u32(&mut self) -> Result<u32> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn u64(&mut self) -> Result<u64> {
        let b = self.take(8)?;
        let mut a = [0u8; 8];
        a.copy_from_slice(b);
        Ok(u64::from_le_bytes(a))
    }
    fn f32(&mut self) -> Result<f32> {
        Ok(f32::from_bits(self.u32()?))
    }
    fn u32s(&mut self) -> Result<Vec<u32>> {
        let n = self.u32()? as usize;
        if n > (self.buf.len() - self.pos) / 4 {
            return Err(Error::msg("检查点数组长度非法"));
        }
        let mut v = Vec::with_capacity(n);
        for _ in 0..n {
            v.push(self.u32()?);
        }
        Ok(v)
    }
    fn f32s(&mut self) -> Result<Vec<f32>> {
        let n = self.u32()? as usize;
        if n > (self.buf.len() - self.pos) / 4 {
            return Err(Error::msg("检查点数组长度非法"));
        }
        let mut v = Vec::with_capacity(n);
        for _ in 0..n {
            v.push(self.f32()?);
        }
        Ok(v)
    }
    fn str(&mut self) -> Result<String> {
        let n = self.u32()? as usize;
        if n > 64 * 1024 {
            return Err(Error::msg("检查点字符串过长"));
        }
        let b = self.take(n)?;
        String::from_utf8(b.to_vec()).map_err(|_| Error::msg("检查点字符串不是 UTF-8"))
    }
    fn at_end(&self) -> bool {
        self.pos == self.buf.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset::Dataset;
    use crate::rng::Rng;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn checkpoint_roundtrip() {
        let mut rng = Rng::new(1);
        let mut net = Mlp::new(&[3, 5, 2], &mut rng).unwrap();
        net.momentum[0] = 0.5;
        let ds = Dataset {
            feature_dim: 3,
            target_dim: 2,
            count: 1,
            labels: vec![],
            features: vec![0.0; 3],
            targets: vec![0.0; 2],
            crc: 0x1234_5678,
        };
        let ck = Checkpoint::new(&net, 7, 3, 0.25, 0.05, 0.9, 99, &ds, "data.bin");
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir =
            std::env::temp_dir().join(format!("microforge-ck-{}-{nanos}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("m.ckpt");
        ck.save(&path).unwrap();
        let got = Checkpoint::load(&path).unwrap();
        assert_eq!(got.sizes, vec![3, 5, 2]);
        assert_eq!(got.step, 7);
        assert_eq!(got.epoch, 3);
        assert_eq!(got.params, net.params);
        assert_eq!(got.momentum, net.momentum);
        assert_eq!(got.data_path, "data.bin");
        let restored = got.to_mlp().unwrap();
        assert_eq!(restored.params, net.params);
        fs::remove_dir_all(&dir).ok();
    }
}
