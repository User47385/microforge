//! P1 single-GPU/CPU Transformer language-model training and generation.
//!
//! This path is deliberately separate from the MLP trainer: it consumes BPE
//! token shards through the mmap DataLoader, uses AdamW + global grad clipping,
//! and stores `MFLM` checkpoints.  The Transformer math lives in
//! `src/transformer.rs` (hand-written f32 forward/backward).

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use crate::bpe::Bpe;
use crate::corpus::{DataLoader, TokenCorpus};
use crate::error::{Error, Result};
use crate::llm_checkpoint::LlmCheckpoint;
use crate::optim::AdamW;
use crate::rng::Rng;
use crate::transformer::{Transformer, TransformerConfig};

#[derive(Clone, Debug)]
pub struct LmTrainOptions {
    pub bpe: PathBuf,
    pub data: PathBuf,
    pub ckpt: PathBuf,
    pub d_model: usize,
    pub n_heads: usize,
    pub n_layers: usize,
    pub d_ff: usize,
    pub seq_len: usize,
    pub max_seq: usize,
    pub batch_size: usize,
    /// Number of micro-batches accumulated into one optimizer step.
    pub grad_accum: usize,
    pub workers: usize,
    pub steps: u64,
    pub lr: f32,
    pub weight_decay: f32,
    pub grad_clip: f32,
    pub warmup: u64,
    pub log_every: u64,
    pub save_every: u64,
    pub seed: u64,
    pub rope_theta: f32,
    /// Tie the output projection to the token embedding (saves V*D params).
    pub tie_embeddings: bool,
    pub resume: bool,
    /// `--IAcceptNoAutoSave`: do not install the Ctrl+C auto-save handler.
    pub accept_no_autosave: bool,
}

impl LmTrainOptions {
    fn validate(&self) -> Result<()> {
        if !self.bpe.is_file() {
            return Err(Error::msg(format!(
                "BPE 模型 {} 不存在",
                self.bpe.display()
            )));
        }
        if !self.data.is_file() {
            return Err(Error::msg(format!("语料 {} 不存在", self.data.display())));
        }
        if self.batch_size == 0 || self.grad_accum == 0 || self.seq_len < 2 || self.workers == 0 {
            return Err(Error::msg("batch/grad-accum/seq/workers 必须有效（seq>=2）"));
        }
        if self.max_seq < self.seq_len {
            return Err(Error::msg("max-seq 不能小于 seq"));
        }
        if self.steps == 0 {
            return Err(Error::msg("steps 必须大于 0"));
        }
        if self.lr <= 0.0 || !self.lr.is_finite() {
            return Err(Error::msg("lr 必须为正的有限数"));
        }
        if self.grad_clip <= 0.0 || !self.grad_clip.is_finite() {
            return Err(Error::msg("grad-clip 必须为正的有限数"));
        }
        if self.save_every == 0 {
            return Err(Error::msg("save-every 必须大于 0"));
        }
        if self.log_every == 0 {
            return Err(Error::msg("log-every 必须大于 0"));
        }
        Ok(())
    }
}

fn cosine_lr(base: f32, step: u64, warmup: u64, total: u64) -> f32 {
    if warmup > 0 && step < warmup {
        return base * ((step + 1) as f32 / warmup as f32).min(1.0);
    }
    let denom = total.saturating_sub(warmup).max(1);
    let p = ((step.saturating_sub(warmup)) as f32 / denom as f32).min(1.0);
    let min_ratio = 0.1f32;
    base * (min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
}

pub fn train(opts: &LmTrainOptions) -> Result<()> {
    opts.validate()?;
    let bpe = Bpe::load(&opts.bpe)?;
    let corpus = Arc::new(TokenCorpus::open_verified(&opts.data)?);
    if corpus.vocab_size() != bpe.vocab_size() {
        return Err(Error::msg(format!(
            "语料词表 {} 与 BPE 模型 {} 不一致",
            corpus.vocab_size(),
            bpe.vocab_size()
        )));
    }
    if corpus.token_count() == 0 {
        return Err(Error::msg("语料为空"));
    }

    let mut rng = Rng::new(opts.seed);
    let (mut net, mut opt, start_step, best_loss, loader_seed, train_seq) = if opts.resume {
        if !opts.ckpt.is_file() {
            return Err(Error::msg(format!(
                "检查点 {} 不存在，无法续训",
                opts.ckpt.display()
            )));
        }
        let ck = LlmCheckpoint::load(&opts.ckpt)?;
        if ck.bpe_path != opts.bpe.to_string_lossy()
            || ck.corpus_path != opts.data.to_string_lossy()
        {
            eprintln!(
                "警告: 检查点数据路径 ({}, {}) 与当前 ({}, {}) 不同",
                ck.bpe_path,
                ck.corpus_path,
                opts.bpe.display(),
                opts.data.display()
            );
        }
        if opts.seq_len != ck.seq_len {
            eprintln!(
                "提示: 检查点训练 seq_len={}，忽略命令行 --seq={}",
                ck.seq_len, opts.seq_len
            );
        }
        let net = ck.to_transformer()?;
        let opt = ck.to_adam()?;
        rng = Rng::from_state(ck.rng_state);
        println!(
            "续训: step {} best loss {:.6} params {} cfg {:?}",
            ck.step,
            ck.best_loss,
            net.param_count(),
            net.cfg
        );
        (net, opt, ck.step, ck.best_loss, ck.rng_state, ck.seq_len)
    } else {
        let cfg = TransformerConfig {
            vocab_size: corpus.vocab_size() as usize,
            d_model: opts.d_model,
            n_heads: opts.n_heads,
            n_layers: opts.n_layers,
            d_ff: opts.d_ff,
            max_seq: opts.max_seq,
            rope_theta: opts.rope_theta,
            tie_embeddings: opts.tie_embeddings,
        };
        cfg.validate()?;
        let net = Transformer::new(cfg, &mut rng)?;
        println!("新模型: params {}  cfg {:?}", net.param_count(), net.cfg);
        let opt = AdamW::new(net.param_count(), opts.lr, opts.weight_decay)?;
        (net, opt, 0u64, f32::INFINITY, opts.seed, opts.seq_len)
    };
    let mut resident_ranges: Vec<(usize, usize)> = Vec::new();
    let mut resident = false;
    if crate::gpu::hip::resident_requested() {
        resident_ranges = crate::transformer::resident_ranges(&net.cfg);
        let (m_host, v_host) = opt.moments_mut();
        resident = crate::gpu::hip::resident_init(
            &mut net.params,
            &mut net.grads,
            m_host,
            v_host,
            &resident_ranges,
        );
        if resident {
            println!(
                "显存常驻训练: params/grads/AdamW 在 GPU，host 端只更新非投影参数（{} 个张量）",
                resident_ranges.len()
            );
        }
    }

    let mut loader = DataLoader::new(
        corpus.clone(),
        opts.batch_size,
        train_seq,
        opts.workers,
        loader_seed ^ start_step,
    )?;
    println!(
        "语料: {} docs, {} tokens; batch {} x seq {}; workers {}; device CPU (NEON SIMD + 多线程)",
        corpus.doc_count(),
        corpus.token_count(),
        opts.batch_size,
        train_seq,
        opts.workers
    );
    println!(
        "训练 +{} step: lr={} wd={} clip={} warmup={} grad_accum={}",
        opts.steps, opts.lr, opts.weight_decay, opts.grad_clip, opts.warmup, opts.grad_accum
    );

    let auto_save_on_interrupt = !opts.accept_no_autosave;
    if auto_save_on_interrupt {
        crate::interrupt::install();
        eprintln!("Ctrl+C 将保存当前进度后退出（--IAcceptNoAutoSave 可关闭）");
    }
    let t0 = Instant::now();
    let mut tokens_seen = 0u64;
    let mut best = best_loss;
    let mut interrupted = false;
    let accum = opts.grad_accum.max(1);
    let eff_batch = opts.batch_size * accum;
    for i in 0..opts.steps {
        let step = start_step + i + 1;
        let tz = std::time::Instant::now();
        net.zero_grads_fast();
        if resident {
            // Every resident weight produces exactly one dW per step and the
            // device backward now overwrites it (beta=0), so a full 3GB grad
            // zero pass is unnecessary.  MFO_SAFE_ZERO restores the old
            // behaviour for debugging.
            if std::env::var_os("MFO_SAFE_ZERO").is_some() {
                crate::gpu::hip::resident_zero_grads();
            }
        }
        let t_zero = tz.elapsed();
        // Gradient accumulation: micro-batch 0 overwrites gradients, later
        // micro-batches add into them.  The optimizer sees the sum and scales
        // by 1/(batch*accum), while clipping uses the mean gradient norm.
        let tl = std::time::Instant::now();
        let mut loss_sum = 0.0f32;
        for m in 0..accum {
            let batch = loader.next_batch()?;
            debug_assert_eq!(batch.batch_size, opts.batch_size);
            debug_assert_eq!(batch.seq_len, train_seq);
            if m > 0 {
                net.mark_accumulating();
            }
            loss_sum += net.loss_and_backward_batch(
                &batch.input, &batch.target, opts.batch_size, train_seq,
            )?;
        }
        let loss = loss_sum;
        let t_loss = tl.elapsed();
        let inv = 1.0f32 / eff_batch as f32;
        opt.lr = cosine_lr(opts.lr, step, opts.warmup, start_step + opts.steps);
        let to = std::time::Instant::now();
        let norm = if resident {
            let tg = std::time::Instant::now();
            let host_norm = crate::optim::global_norm_skip(&net.grads, &resident_ranges);
            let dev_norm = crate::gpu::hip::resident_grad_norm();
            let gnorm_t = tg.elapsed();
            let total = ((host_norm as f64).powi(2) + (dev_norm as f64).powi(2)).sqrt() as f32;
            let norm = total / accum as f32;
            let clip = if norm > opts.grad_clip && norm > 0.0 {
                opts.grad_clip / norm
            } else {
                1.0
            };
            let (b1, b2) = opt.betas();
            let th = std::time::Instant::now();
            opt.step_masked(&mut net.params, &net.grads, inv * clip, &resident_ranges)?;
            let host_opt = th.elapsed();
            let td = std::time::Instant::now();
            if !crate::gpu::hip::resident_step(
                opt.lr,
                opts.weight_decay,
                b1,
                b2,
                opt.eps(),
                opt.t(),
                clip,
                inv,
            ) {
                return Err(crate::error::Error::msg("显存常驻 AdamW 执行失败"));
            }
            let dev_opt = td.elapsed();
            if std::env::var_os("MFO_TIME").is_some() {
                eprintln!("[time] gnorm {gnorm_t:?} hostopt {host_opt:?} devopt {dev_opt:?}");
            }
            norm
        } else {
            let norm_sum = opt.step_pre_scaled(
                &mut net.params, &net.grads, Some(opts.grad_clip * accum as f32), inv,
            )?;
            norm_sum / accum as f32
        };
        #[cfg(feature = "gpu")]
        crate::gpu::gemm::bump_param_generation();
        let t_opt = to.elapsed();
        if std::env::var_os("MFO_TIME").is_some() {
            eprintln!("[time] zero {t_zero:?} lossbwd {t_loss:?} opt {t_opt:?}");
        }
        tokens_seen += (eff_batch * train_seq) as u64;
        let avg_loss = loss / eff_batch as f32;
        if avg_loss < best {
            best = avg_loss;
        }
        if step % opts.log_every == 0 || i == 0 {
            let secs = t0.elapsed().as_secs_f64().max(1e-9);
            println!(
                "step {:6}  loss {:.6}  lr {:.6e}  gnorm {:.4}  {:.0} tok/s",
                step,
                avg_loss,
                opt.lr,
                norm,
                tokens_seen as f64 / secs
            );
        }
        let mut sig = auto_save_on_interrupt && crate::interrupt::requested();
        let mut saved_this_step = false;
        if std::env::var_os("MFO_NO_CKPT").is_none()
            && (sig || step % opts.save_every == 0 || i + 1 == opts.steps)
        {
            saved_this_step = true;
            if resident {
                let (m_host, v_host) = opt.moments_mut();
                crate::gpu::hip::resident_sync_state(&mut net.params, m_host, v_host);
            }
            let ck = LlmCheckpoint::new(
                &net,
                &opt,
                train_seq,
                step,
                opt.lr,
                opts.weight_decay,
                best,
                rng.state(),
                &opts.bpe,
                &opts.data,
                corpus.token_count(),
                corpus.doc_count(),
            );
            ck.save(&opts.ckpt)?;
            println!(
                "  检查点: {} (step {}, loss {:.6})",
                opts.ckpt.display(),
                step,
                avg_loss
            );
        }
        // A signal that arrived while the checkpoint was being written is
        // already covered by that checkpoint; do not run another step.
        if saved_this_step && auto_save_on_interrupt && crate::interrupt::requested() {
            sig = true;
        }
        if sig {
            interrupted = true;
            if std::env::var_os("MFO_NO_CKPT").is_some() {
                eprintln!("收到 Ctrl+C，但 MFO_NO_CKPT=1，未保存检查点");
            } else {
                println!(
                    "收到 Ctrl+C：已保存进度 step {}（{}），退出",
                    step,
                    opts.ckpt.display()
                );
            }
            break;
        }
    }
    if interrupted {
        println!(
            "训练中断: 已保存进度，best loss {:.6}, elapsed {:.2?}",
            best,
            t0.elapsed()
        );
    } else {
        println!(
            "训练完成: step {}, best loss {:.6}, elapsed {:.2?}",
            start_step + opts.steps,
            best,
            t0.elapsed()
        );
    }
    Ok(())
}

pub struct GenerateOptions {
    pub ckpt: PathBuf,
    pub bpe: PathBuf,
    pub prompt_text: Option<String>,
    pub prompt_tokens: Option<Vec<u32>>,
    pub max_new: usize,
    pub temperature: f32,
    pub top_k: usize,
    pub seed: u64,
    pub tokens_only: bool,
}

pub fn generate(opts: &GenerateOptions) -> Result<()> {
    if opts.max_new == 0 {
        return Err(Error::msg("max-new 必须大于 0"));
    }
    let ck = LlmCheckpoint::load(&opts.ckpt)?;
    let net = ck.to_transformer()?;
    let bpe = Bpe::load(&opts.bpe)?;
    if bpe.vocab_size() != net.cfg.vocab_size as u32 {
        return Err(Error::msg("BPE 词表与检查点不一致"));
    }
    let prompt = match (&opts.prompt_text, &opts.prompt_tokens) {
        (Some(t), None) => bpe.encode(t),
        (None, Some(t)) => t.clone(),
        (None, None) => return Err(Error::msg("需要 --text 或 --prompt-tokens")),
        (Some(_), Some(_)) => return Err(Error::msg("--text 与 --prompt-tokens 只能二选一")),
    };
    if prompt.is_empty() {
        return Err(Error::msg("prompt 为空"));
    }
    if prompt.len() + opts.max_new > net.cfg.max_seq {
        return Err(Error::msg(format!(
            "prompt {} + max-new {} 超过 max_seq {}",
            prompt.len(),
            opts.max_new,
            net.cfg.max_seq
        )));
    }
    for &id in &prompt {
        if id as usize >= net.cfg.vocab_size {
            return Err(Error::msg(format!("prompt token {id} 超出词表")));
        }
    }
    let mut rng = Rng::new(opts.seed);
    let out = net.generate(
        &prompt,
        opts.max_new,
        opts.temperature,
        opts.top_k,
        &mut rng,
    )?;
    if opts.tokens_only {
        println!(
            "{}",
            out.iter()
                .map(|t| t.to_string())
                .collect::<Vec<_>>()
                .join(",")
        );
    } else {
        println!("tokens: {out:?}");
        match bpe.decode(&out) {
            Ok(s) => println!("text:\n{s}"),
            Err(_) => println!("text (lossy):\n{}", bpe.decode_lossy(&out)),
        }
    }
    Ok(())
}


pub struct ChatOptions {
    pub ckpt: PathBuf,
    pub bpe: PathBuf,
    pub max_new: usize,
    pub temperature: f32,
    pub top_k: usize,
    pub seed: u64,
    pub ctx: usize,
}

struct StreamDecoder {
    pending: Vec<u8>,
}

impl StreamDecoder {
    fn new() -> Self {
        StreamDecoder {
            pending: Vec::new(),
        }
    }

    fn feed(&mut self, bytes: &[u8]) {
        self.pending.extend_from_slice(bytes);
        self.drain();
    }

    fn drain(&mut self) {
        use std::io::Write;
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(s) => {
                    if !s.is_empty() {
                        print!("{s}");
                        let _ = std::io::stdout().flush();
                    }
                    self.pending.clear();
                    break;
                }
                Err(e) => {
                    let valid = e.valid_up_to();
                    if valid > 0 {
                        let s = unsafe { std::str::from_utf8_unchecked(&self.pending[..valid]) };
                        print!("{s}");
                        let _ = std::io::stdout().flush();
                        self.pending.drain(..valid);
                    }
                    match e.error_len() {
                        Some(n) => {
                            let lossy = String::from_utf8_lossy(&self.pending[..n]).into_owned();
                            print!("{lossy}");
                            let _ = std::io::stdout().flush();
                            self.pending.drain(..n);
                        }
                        None => break,
                    }
                }
            }
        }
    }

    fn finish(&mut self) {
        use std::io::Write;
        if !self.pending.is_empty() {
            let lossy = String::from_utf8_lossy(&self.pending).into_owned();
            print!("{lossy}");
            let _ = std::io::stdout().flush();
            self.pending.clear();
        }
    }
}

/// Interactive streaming chat: `模型: ...` header, `>>> ` prompt, `AI:` then
/// tokens printed as they are sampled (multi-byte UTF-8 safe).
pub fn chat(opts: &ChatOptions) -> Result<()> {
    use std::io::Write;
    if opts.max_new == 0 {
        return Err(Error::msg("max-new 必须大于 0"));
    }
    if opts.ctx < 16 {
        return Err(Error::msg("ctx 至少为 16"));
    }
    let ck = LlmCheckpoint::load(&opts.ckpt)?;
    let net = ck.to_transformer()?;
    let bpe = Bpe::load(&opts.bpe)?;
    if bpe.vocab_size() != net.cfg.vocab_size as u32 {
        return Err(Error::msg("BPE 词表与检查点不一致"));
    }
    let ctx_limit = opts.ctx.min(net.cfg.max_seq);
    let keep = ctx_limit.saturating_sub(opts.max_new).max(1);
    let mut history: Vec<u32> = Vec::new();
    let mut rng = Rng::new(opts.seed);
    let stdin = std::io::stdin();
    println!("模型: {}", opts.ckpt.display());
    loop {
        print!(">>> ");
        std::io::stdout().flush().ok();
        let mut line = String::new();
        let n = stdin
            .read_line(&mut line)
            .map_err(|e| Error::msg(format!("读取输入失败: {e}")))?;
        if n == 0 {
            println!();
            break;
        }
        let text = line.trim_end_matches(['\n', '\r']);
        if text.trim().is_empty() {
            continue;
        }
        if matches!(text.trim(), "/exit" | "/quit" | "exit" | "quit") {
            break;
        }
        let mut ids = bpe.encode(&format!("{text}\n"));
        if history.len() + ids.len() > keep {
            let drop = history.len() + ids.len() - keep;
            if drop >= history.len() {
                history.clear();
            } else {
                history.drain(..drop);
            }
        }
        history.append(&mut ids);
        if history.len() > keep {
            let d = history.len() - keep;
            history.drain(..d);
        }
        let prompt = history.clone();
        print!("AI:");
        std::io::stdout().flush().ok();
        let mut dec = StreamDecoder::new();
        let out = net.generate_stream(
            &prompt,
            opts.max_new,
            opts.temperature,
            opts.top_k,
            &mut rng,
            |id| dec.feed(bpe.token_bytes(id)),
        )?;
        dec.finish();
        println!();
        history = out;
        if history.len() > ctx_limit {
            let d = history.len() - ctx_limit;
            history.drain(..d);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lr_schedule_warmup_and_decay() {
        let base = 1.0f32;
        assert!((cosine_lr(base, 0, 10, 100) - 0.1).abs() < 1e-6);
        assert!(cosine_lr(base, 9, 10, 100) <= 1.0);
        assert!(cosine_lr(base, 50, 10, 100) < 0.7);
        assert!(cosine_lr(base, 50, 10, 100) > cosine_lr(base, 80, 10, 100));
        assert!(cosine_lr(base, 100, 10, 100) >= 0.099);
    }
}
