//! Checkpoint format `MFLM` for the Transformer LM path.
//!
//! It stores the full training state needed to resume: architecture, f32
//! master weights, AdamW first/second moments + step, LR/weight decay, global
//! step, best loss, RNG state and the BPE/corpus paths.  It is intentionally
//! separate from the MLP `MFCK` format.

use std::fs::{self, File};
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};

use crate::crc::crc32;
use crate::error::{Error, Result};
use crate::optim::AdamW;
use crate::transformer::{Transformer, TransformerConfig};

pub const MAGIC: [u8; 4] = *b"MFLM";
/// Current format: params f32, Adam moments bf16 (matches resident storage).
pub const VERSION: u16 = 2;
const VERSION_F32: u16 = 1;

#[derive(Clone, Debug)]
pub struct LlmCheckpoint {
    pub cfg: TransformerConfig,
    pub seq_len: usize,
    pub params: Vec<f32>,
    pub adam_m: Vec<f32>,
    pub adam_v: Vec<f32>,
    pub adam_t: u64,
    pub step: u64,
    pub lr: f32,
    pub weight_decay: f32,
    pub best_loss: f32,
    pub rng_state: u64,
    pub bpe_path: String,
    pub corpus_path: String,
    pub corpus_tokens: u64,
    pub corpus_docs: u32,
}

impl LlmCheckpoint {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        net: &Transformer,
        opt: &AdamW,
        seq_len: usize,
        step: u64,
        lr: f32,
        weight_decay: f32,
        best_loss: f32,
        rng_state: u64,
        bpe_path: &Path,
        corpus_path: &Path,
        corpus_tokens: u64,
        corpus_docs: u32,
    ) -> Self {
        let (m, v) = opt.state();
        LlmCheckpoint {
            cfg: net.cfg.clone(),
            seq_len,
            params: net.params.clone(),
            adam_m: m.to_vec(),
            adam_v: v.to_vec(),
            adam_t: opt.t,
            step,
            lr,
            weight_decay,
            best_loss,
            rng_state,
            bpe_path: bpe_path.to_string_lossy().to_string(),
            corpus_path: corpus_path.to_string_lossy().to_string(),
            corpus_tokens,
            corpus_docs,
        }
    }

    pub fn to_transformer(&self) -> Result<Transformer> {
        Transformer::from_params(self.cfg.clone(), self.params.clone())
    }

    pub fn to_adam(&self) -> Result<AdamW> {
        let mut opt = AdamW::new(self.params.len(), self.lr, self.weight_decay)?;
        opt.load_state(&self.adam_m, &self.adam_v, self.adam_t)?;
        Ok(opt)
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        self.cfg.validate()?;
        if self.params.len() != self.cfg.param_count() {
            return Err(Error::msg(format!(
                "checkpoint 参数数 {} != 配置 {}",
                self.params.len(),
                self.cfg.param_count()
            )));
        }
        if self.adam_m.len() != self.params.len() || self.adam_v.len() != self.params.len() {
            return Err(Error::msg("checkpoint AdamW 状态长度不匹配"));
        }
        let mut b = Writer::new();
        b.raw(&MAGIC);
        let bf16 = std::env::var_os("MFO_CKPT_FP32").is_none();
        b.u16(if bf16 { VERSION } else { VERSION_F32 });
        b.u16(if self.cfg.tie_embeddings { 1 } else { 0 });
        b.u32(self.cfg.vocab_size as u32);
        b.u32(self.cfg.d_model as u32);
        b.u32(self.cfg.n_heads as u32);
        b.u32(self.cfg.n_layers as u32);
        b.u32(self.cfg.d_ff as u32);
        b.u32(self.cfg.max_seq as u32);
        b.f32(self.cfg.rope_theta);
        b.u32(self.seq_len as u32);
        b.u64(self.adam_t);
        b.u64(self.step);
        b.f32(self.lr);
        b.f32(self.weight_decay);
        b.f32(self.best_loss);
        b.u64(self.rng_state);
        b.u64(self.corpus_tokens);
        b.u32(self.corpus_docs);
        b.str(&self.bpe_path);
        b.str(&self.corpus_path);
        b.f32s(&self.params);
        if bf16 {
            b.bf16s(&self.adam_m);
            b.bf16s(&self.adam_v);
        } else {
            b.f32s(&self.adam_m);
            b.f32s(&self.adam_v);
        }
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
        let f = w
            .into_inner()
            .map_err(|e| Error::msg(format!("写 LM 检查点失败: {}", e.into_error())))?;
        f.sync_all()?;
        drop(f);
        crate::platform::replace_file(&tmp, path)?;
        Ok(())
    }

    pub fn load(path: &Path) -> Result<Self> {
        let mut f = File::open(path)
            .map_err(|e| Error::msg(format!("打开 LM 检查点 {} 失败: {e}", path.display())))?;
        let len = f.metadata()?.len() as usize;
        if len < 8 {
            return Err(Error::msg("LM 检查点过短"));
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
                "LM 检查点 CRC 失败: 文件 {want:#010x}, 实际 {got:#010x}"
            )));
        }
        let mut r = Reader::new(&bytes[..body_len]);
        let mut magic = [0u8; 4];
        r.raw(&mut magic)?;
        if magic != MAGIC {
            return Err(Error::msg("不是 MFLM 检查点"));
        }
        let version = r.u16()?;
        if version != VERSION && version != VERSION_F32 {
            return Err(Error::msg(format!("不支持的 MFLM 版本 {version}")));
        }
        let flags = r.u16()?;
        let tie_embeddings = flags & 1 != 0;
        let vocab_size = r.u32()? as usize;
        let d_model = r.u32()? as usize;
        let n_heads = r.u32()? as usize;
        let n_layers = r.u32()? as usize;
        let d_ff = r.u32()? as usize;
        let max_seq = r.u32()? as usize;
        let rope_theta = r.f32()?;
        let seq_len = r.u32()? as usize;
        let adam_t = r.u64()?;
        let step = r.u64()?;
        let lr = r.f32()?;
        let weight_decay = r.f32()?;
        let best_loss = r.f32()?;
        let rng_state = r.u64()?;
        let corpus_tokens = r.u64()?;
        let corpus_docs = r.u32()?;
        let bpe_path = r.str()?;
        let corpus_path = r.str()?;
        let params = r.f32s()?;
        let (adam_m, adam_v) = if version == VERSION_F32 {
            (r.f32s()?, r.f32s()?)
        } else {
            (r.bf16s()?, r.bf16s()?)
        };
        if !r.at_end() {
            return Err(Error::msg("LM 检查点尾部有多余字节"));
        }
        let cfg = TransformerConfig {
            vocab_size,
            d_model,
            n_heads,
            n_layers,
            d_ff,
            max_seq,
            rope_theta,
            tie_embeddings,
        };
        cfg.validate()?;
        if params.len() != cfg.param_count() {
            return Err(Error::msg("LM 检查点参数数与配置不符"));
        }
        if adam_m.len() != params.len() || adam_v.len() != params.len() {
            return Err(Error::msg("LM 检查点 AdamW 状态长度不符"));
        }
        Ok(LlmCheckpoint {
            cfg,
            seq_len,
            params,
            adam_m,
            adam_v,
            adam_t,
            step,
            lr,
            weight_decay,
            best_loss,
            rng_state,
            bpe_path,
            corpus_path,
            corpus_tokens,
            corpus_docs,
        })
    }
}

fn tmp_path(path: &Path) -> PathBuf {
    let mut name = path
        .file_name()
        .map(|s| s.to_os_string())
        .unwrap_or_else(|| "model.mflm".into());
    name.push(".tmp");
    path.with_file_name(name)
}

struct Writer {
    buf: Vec<u8>,
}

impl Writer {
    fn new() -> Self {
        Writer {
            buf: Vec::with_capacity(8192),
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
    fn str(&mut self, s: &str) {
        let b = s.as_bytes();
        self.u32(b.len() as u32);
        self.buf.extend_from_slice(b);
    }
    fn f32s(&mut self, v: &[f32]) {
        self.u32(v.len() as u32);
        for &x in v {
            self.f32(x);
        }
    }
    fn bf16s(&mut self, v: &[f32]) {
        self.u32(v.len() as u32);
        for &x in v {
            let mut u = x.to_bits();
            if (u & 0x7fff_ffff) > 0x7f80_0000 {
                u |= 0x0040_0000;
            } else {
                u = u.wrapping_add(0x0000_7fff + ((u >> 16) & 1));
            }
            self.u16((u >> 16) as u16);
        }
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
            return Err(Error::msg("LM 检查点数据被截断"));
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
    fn str(&mut self) -> Result<String> {
        let n = self.u32()? as usize;
        if n > 64 * 1024 {
            return Err(Error::msg("LM 检查点字符串过长"));
        }
        let b = self.take(n)?;
        String::from_utf8(b.to_vec()).map_err(|_| Error::msg("LM 检查点字符串非 UTF-8"))
    }
    fn bf16s(&mut self) -> Result<Vec<f32>> {
        let n = self.u32()? as usize;
        if n > (self.buf.len() - self.pos) / 2 {
            return Err(Error::msg("LM 检查点 bf16 数组长度非法"));
        }
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            let b = self.u16()?;
            out.push(f32::from_bits((b as u32) << 16));
        }
        Ok(out)
    }

    fn f32s(&mut self) -> Result<Vec<f32>> {
        let n = self.u32()? as usize;
        if n > (self.buf.len() - self.pos) / 4 {
            return Err(Error::msg("LM 检查点数组长度非法"));
        }
        let mut v = Vec::with_capacity(n);
        for _ in 0..n {
            v.push(self.f32()?);
        }
        Ok(v)
    }
    fn at_end(&self) -> bool {
        self.pos == self.buf.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::optim::AdamW;
    use crate::transformer::{Transformer, TransformerConfig};
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_path() -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!(
            "microforge-mflm-{}-{nanos}.mflm",
            std::process::id()
        ))
    }

    #[test]
    fn checkpoint_roundtrip_and_optimizer_state() {
        let cfg = TransformerConfig {
            vocab_size: 32,
            d_model: 16,
            n_heads: 2,
            n_layers: 1,
            d_ff: 32,
            max_seq: 16,
            rope_theta: 10_000.0,
            tie_embeddings: false,
        };
        let mut rng = crate::rng::Rng::new(7);
        let net = Transformer::new(cfg.clone(), &mut rng).unwrap();
        let mut opt = AdamW::new(net.param_count(), 0.001, 0.1).unwrap();
        let mut params = net.params.clone();
        let grads = vec![0.01f32; params.len()];
        opt.step(&mut params, &grads, Some(1.0)).unwrap();
        let ck = LlmCheckpoint::new(
            &net,
            &opt,
            4,
            4,
            0.001,
            0.1,
            0.25,
            99,
            Path::new("model.bpe"),
            Path::new("corpus.bin"),
            123,
            7,
        );
        let path = temp_path();
        ck.save(&path).unwrap();
        let got = LlmCheckpoint::load(&path).unwrap();
        assert_eq!(got.cfg.vocab_size, 32);
        assert_eq!(got.seq_len, 4);
        assert_eq!(got.params, net.params);
        assert_eq!(got.adam_m.len(), net.param_count());
        assert_eq!(got.adam_t, 1);
        let net2 = got.to_transformer().unwrap();
        assert_eq!(net2.params, net.params);
        let opt2 = got.to_adam().unwrap();
        assert_eq!(opt2.t, 1);
        // m/v are stored as bf16 in format v2 (same as the resident GPU state);
        // compare with bf16-appropriate tolerance rather than exact f32.
        for (a, b) in opt2.state().0.iter().zip(opt.state().0.iter()) {
            let tol = 2e-2 * a.abs().max(b.abs()).max(1e-6);
            assert!((a - b).abs() <= tol, "adam_m {a} vs {b}");
        }
        for (a, b) in opt2.state().1.iter().zip(opt.state().1.iter()) {
            let tol = 2e-2 * a.abs().max(b.abs()).max(1e-6);
            assert!((a - b).abs() <= tol, "adam_v {a} vs {b}");
        }
        std::fs::remove_file(path).ok();
    }
}
