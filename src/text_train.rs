use std::fs;
use std::path::{Path, PathBuf};

use crate::bpe::Bpe;
use crate::corpus::{Dtype, TokenCorpus, TokenShardWriter};
use crate::error::{Error, Result};
use crate::llm_train::{self, LmTrainOptions};

pub struct TextTrainOptions {
    pub txt: PathBuf,
    pub params: usize,
    pub context: usize,
    pub ckpt: Option<PathBuf>,
    pub steps: u64,
    pub lr: f32,
    pub batch_size: usize,
    pub workers: usize,
    pub save_every: u64,
    pub log_every: u64,
    pub seed: u64,
    pub retrain_bpe: bool,
    /// Bytes of corpus sampled for BPE training (bounded memory).
    pub bpe_bytes: usize,
    /// `--IAcceptNoAutoSave`: disable Ctrl+C checkpointing.
    pub accept_no_autosave: bool,
}

impl TextTrainOptions {
    fn validate(&self) -> Result<()> {
        if self.params == 0 {
            return Err(Error::msg("参数量必须大于 0"));
        }
        if self.context < 2 {
            return Err(Error::msg("上下文长度必须至少为 2"));
        }
        if self.steps == 0 {
            return Err(Error::msg("steps 必须大于 0"));
        }
        if !(self.lr > 0.0 && self.lr.is_finite()) {
            return Err(Error::msg("学习率必须为正的有限数"));
        }
        if self.batch_size == 0 || self.workers == 0 {
            return Err(Error::msg("batch/workers 必须大于 0"));
        }
        if self.bpe_bytes == 0 {
            return Err(Error::msg("bpe-bytes 必须大于 0"));
        }
        if self.save_every == 0 || self.log_every == 0 {
            return Err(Error::msg("save-every/log-every 必须大于 0"));
        }
        Ok(())
    }
}

pub fn parse_size(s: &str) -> Result<usize> {
    let s = s.trim();
    if s.is_empty() {
        return Err(Error::msg("数量为空"));
    }
    let last = s.chars().last().unwrap();
    let (digits, mult) = match last.to_ascii_uppercase() {
        'K' => (&s[..s.len() - 1], 1_000u64),
        'M' => (&s[..s.len() - 1], 1_000_000u64),
        'B' => (&s[..s.len() - 1], 1_000_000_000u64),
        _ => (s, 1u64),
    };
    let v: f64 = digits
        .trim()
        .parse()
        .map_err(|_| Error::msg(format!("无法解析数量 `{s}`（例：512 / 1K / 1.5M / 1B）")))?;
    if !v.is_finite() || v < 0.0 {
        return Err(Error::msg(format!("数量 `{s}` 必须为非负有限数")));
    }
    let out = (v * mult as f64).round();
    if out >= usize::MAX as f64 {
        return Err(Error::msg(format!("数量 `{s}` 过大")));
    }
    Ok(out as usize)
}

fn default_ckpt(txt: &Path) -> PathBuf {
    let stem = txt
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "model".to_string());
    PathBuf::from("runs").join(format!("{stem}.mflm"))
}

pub fn run(opts: &TextTrainOptions) -> Result<()> {
    opts.validate()?;
    let meta = fs::metadata(&opts.txt)
        .map_err(|e| Error::msg(format!("读取 {} 失败: {e}", opts.txt.display())))?;
    if meta.len() == 0 {
        return Err(Error::msg("文本为空"));
    }
    let ckpt = opts.ckpt.clone().unwrap_or_else(|| default_ckpt(&opts.txt));
    let bpe_path = ckpt.with_extension("bpe");
    let bin_path = ckpt.with_extension("bin");
    if let Some(parent) = ckpt.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }

    let cached = bpe_path.is_file() && bin_path.is_file() && !opts.retrain_bpe;
    let bpe = if cached {
        println!("使用已有 BPE: {}", bpe_path.display());
        Bpe::load(&bpe_path)?
    } else {
        let target_vocab = 4096usize;
        println!(
            "训练 BPE（目标词表 {target_vocab}，采样上限 {} MB，线程 {}）...",
            opts.bpe_bytes / 1_000_000,
            crate::kernels::par_threads()
        );
        let b = Bpe::train_sampled(
            std::slice::from_ref(&opts.txt),
            target_vocab,
            200_000,
            opts.bpe_bytes,
        )?;
        b.save(&bpe_path)?;
        b
    };

    let corpus = if cached {
        TokenCorpus::open_verified(&bin_path)?
    } else {
        println!(
            "流式分词（{} 线程，内存与文件大小无关）...",
            crate::kernels::par_threads()
        );
        let mut writer = TokenShardWriter::new(&bin_path, Dtype::U16, bpe.vocab_size())?;
        let (_, toks) = crate::stream_encode::encode_file_blocks(
            &opts.txt,
            &bpe,
            &mut writer,
            4_000_000,
            crate::kernels::par_threads(),
        )?;
        if toks == 0 {
            return Err(Error::msg("文本编码为空"));
        }
        writer.finish()?;
        TokenCorpus::open_verified(&bin_path)?
    };

    let vocab = corpus.vocab_size() as usize;
    let tokens = corpus.token_count() as usize;
    if tokens < 3 {
        return Err(Error::msg(format!("文本太短：仅 {tokens} 个 token，至少需要 3 个")));
    }
    let seq_len = opts.context.min(tokens - 1).min(1 << 20).max(2);
    let max_seq = seq_len.max(opts.context.min(1 << 20));

    let (d_model, n_heads, n_layers, d_ff, actual) = derive_config(vocab, opts.params);
    println!(
        "文本 {} 字节 → token {}，BPE 词表 {}",
        meta.len(),
        tokens,
        vocab
    );
    println!(
        "参数量目标 {} → 实际约 {}（d_model {} / heads {} / layers {} / d_ff {}）",
        opts.params, actual, d_model, n_heads, n_layers, d_ff
    );
    println!("上下文: 请求 {}，使用 {}", opts.context, seq_len);

    let lm = LmTrainOptions {
        bpe: bpe_path,
        data: bin_path,
        ckpt,
        d_model,
        n_heads,
        n_layers,
        d_ff,
        seq_len,
        max_seq,
        batch_size: opts.batch_size,
        grad_accum: 1,
        workers: opts.workers,
        steps: opts.steps,
        lr: opts.lr,
        weight_decay: 0.1,
        grad_clip: 1.0,
        warmup: (opts.steps / 20).max(1).min(opts.steps),
        log_every: opts.log_every,
        save_every: opts.save_every,
        seed: opts.seed,
        rope_theta: 10_000.0,
        tie_embeddings: false,
        resume: false,
        accept_no_autosave: opts.accept_no_autosave,
    };
    llm_train::train(&lm)
}

pub(crate) fn derive_config(vocab: usize, target: usize) -> (usize, usize, usize, usize, usize) {
    const D: &[usize] = &[
        64, 128, 192, 256, 320, 384, 512, 640, 768, 1024, 1280, 1536, 2048,
        3072, 4096, 6144, 8192, 12288, 16384, 24576,
    ];
    // Large layer counts are needed for multi-hundred-billion targets when
    // d_model is capped at a realistic width (e.g. 500B ~= d16384 x 116).
    const L: &[usize] = &[
        2, 4, 6, 8, 12, 16, 24, 32, 48, 64, 80, 96, 116, 128, 160, 192, 256,
    ];
    let mut best = (64usize, 2usize, usize::MAX);
    let mut best_diff = usize::MAX;
    for &layers in L {
        for &d in D {
            let ff = d * 4;
            let p = 2 * vocab * d + layers * (2 * d + 4 * d * d + 3 * ff * d) + d;
            let diff = p.abs_diff(target);
            if diff < best_diff || (diff == best_diff && d < best.0) {
                best_diff = diff;
                best = (d, layers, p);
            }
        }
    }
    let (d, layers, p) = best;
    let heads = (d / 64).max(1);
    (d, heads, layers, d * 4, p)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_sizes() {
        assert_eq!(parse_size("512").unwrap(), 512);
        assert_eq!(parse_size("1K").unwrap(), 1_000);
        assert_eq!(parse_size("10k").unwrap(), 10_000);
        assert_eq!(parse_size("1M").unwrap(), 1_000_000);
        assert_eq!(parse_size("1.5M").unwrap(), 1_500_000);
        assert_eq!(parse_size("2B").unwrap(), 2_000_000_000);
        assert!(parse_size("x").is_err());
        assert!(parse_size("-1").is_err());
    }

    #[test]
    fn derive_hits_target_order() {
        let (d, h, l, f, p) = derive_config(256, 1_000_000);
        assert!(d % 64 == 0);
        assert_eq!(d / 64, h);
        assert!(l >= 2);
        assert_eq!(f, d * 4);
        assert!(p.abs_diff(1_000_000) < 250_000);
    }
}
