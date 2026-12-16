//! GGUF export for microforge checkpoints.
//!
//! The flat transformer layout maps 1:1 onto llama.cpp's `llama` architecture
//! (RMSNorm / RoPE / causal MHA / SwiGLU), so a checkpoint can be exported as a
//! standard GGUF file together with the BBPE vocabulary.

use std::fs::File;
use std::io::Write;
use std::path::PathBuf;

use crate::bpe::Bpe;
use crate::error::{Error, Result};
use crate::llm_checkpoint::LlmCheckpoint;
use crate::transformer::{tensor_specs, TransformerConfig};

pub struct GgufOptions {
    pub ckpt: PathBuf,
    pub bpe: PathBuf,
    pub out: PathBuf,
    pub quant: crate::gguf_quant::QuantType,
    pub name: Option<String>,
}

const ALIGN: usize = 32;

fn align_up(n: usize) -> usize {
    (n + ALIGN - 1) & !(ALIGN - 1)
}

enum Meta {
    Str(String),
    U32(u32),
    F32(f32),
    Bool(bool),
    StrArr(Vec<String>),
    I32Arr(Vec<i32>),
}

struct W {
    buf: Vec<u8>,
}

impl W {
    fn new() -> Self {
        W { buf: Vec::new() }
    }
    fn u8(&mut self, v: u8) {
        self.buf.push(v);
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
    fn raw(&mut self, b: &[u8]) {
        self.buf.extend_from_slice(b);
    }
    fn string(&mut self, s: &str) {
        self.u64(s.len() as u64);
        self.buf.extend_from_slice(s.as_bytes());
    }
}

fn write_meta(w: &mut W, m: &Meta) {
    match m {
        Meta::Str(s) => {
            w.u32(8);
            w.string(s);
        }
        Meta::U32(v) => {
            w.u32(4);
            w.u32(*v);
        }
        Meta::F32(v) => {
            w.u32(6);
            w.f32(*v);
        }
        Meta::Bool(v) => {
            w.u32(7);
            w.u8(u8::from(*v));
        }
        Meta::StrArr(a) => {
            w.u32(9);
            w.u32(8);
            w.u64(a.len() as u64);
            for s in a {
                w.string(s);
            }
        }
        Meta::I32Arr(a) => {
            w.u32(9);
            w.u32(5);
            w.u64(a.len() as u64);
            for v in a {
                w.u32(*v as u32);
            }
        }
    }
}

pub(crate) fn f32_to_half(f: f32) -> u16 {
    let bits = f.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mut mant = bits & 0x7F_FFFF;
    if exp == 0xFF {
        return sign | 0x7C00 | if mant != 0 { 0x200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 0x1F {
        return sign | 0x7C00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        mant |= 0x80_0000;
        let shift = 14 - e;
        let mut m = mant >> shift;
        if mant & ((1 << shift) - 1) > (1 << (shift - 1)) {
            m += 1;
        }
        return sign | m as u16;
    }
    let mut e2 = e;
    let mut m = mant >> 13;
    let rem = mant & 0x1FFF;
    if rem > 0x1000 || (rem == 0x1000 && (m & 1) == 1) {
        m += 1;
        if m == 0x400 {
            m = 0;
            e2 += 1;
            if e2 >= 0x1F {
                return sign | 0x7C00;
            }
        }
    }
    sign | ((e2 as u16) << 10) | m as u16
}

/// GPT-2 byte-to-unicode table (inverse of the byte decoder used by GPT-2 BPE).
fn bytes_to_unicode() -> [char; 256] {
    let mut in_table = [false; 256];
    let mut bs: Vec<u32> = Vec::new();
    for b in 0x21u32..=0x7E {
        bs.push(b);
        in_table[b as usize] = true;
    }
    for b in 0xA1u32..=0xAC {
        bs.push(b);
        in_table[b as usize] = true;
    }
    for b in 0xAEu32..=0xFF {
        bs.push(b);
        in_table[b as usize] = true;
    }
    let mut cs: Vec<u32> = bs.clone();
    let mut extra = 0u32;
    for b in 0..256u32 {
        if !in_table[b as usize] {
            bs.push(b);
            cs.push(256 + extra);
            extra += 1;
        }
    }
    let mut map = ['\0'; 256];
    for (i, &b) in bs.iter().enumerate() {
        map[b as usize] = char::from_u32(cs[i]).expect("valid codepoint");
    }
    map
}

pub fn convert(opts: &GgufOptions) -> Result<()> {
    let ck = LlmCheckpoint::load(&opts.ckpt)?;
    let bpe = Bpe::load(&opts.bpe)?;
    let cfg = &ck.cfg;
    if bpe.vocab_size() != cfg.vocab_size as u32 {
        return Err(Error::msg("BPE 词表与检查点不一致"));
    }
    if ck.params.len() != cfg.param_count() {
        return Err(Error::msg("检查点参数数与配置不符"));
    }
    let specs = tensor_specs(cfg);
    for s in &specs {
        let n: usize = s.dims.iter().product();
        if s.offset + n > ck.params.len() {
            return Err(Error::msg(format!("张量 {} 越界", s.name)));
        }
    }

    let enc = bytes_to_unicode();
    let mut tokens: Vec<String> = Vec::with_capacity(bpe.vocab_size() as usize);
    for id in 0..bpe.vocab_size() {
        let mut s = String::new();
        for &b in bpe.token_bytes(id) {
            s.push(enc[b as usize]);
        }
        tokens.push(s);
    }
    let mut merges: Vec<String> = Vec::with_capacity(bpe.merges().len());
    for &(a, b) in bpe.merges() {
        merges.push(format!(
            "{} {}",
            tokens[a as usize], tokens[b as usize]
        ));
    }
    let token_type: Vec<i32> = vec![1i32; tokens.len()];

    let head_dim = cfg.d_model / cfg.n_heads;
    let name = opts
        .name
        .clone()
        .unwrap_or_else(|| "microforge-lm".to_string());
    let mut meta: Vec<(String, Meta)> = Vec::new();
    let mut push = |k: &str, v: Meta| meta.push((k.to_string(), v));
    push("general.architecture", Meta::Str("llama".into()));
    push("general.name", Meta::Str(name));
    push("general.file_type", Meta::U32(opts.quant.file_type()));
    push("general.quantization_version", Meta::U32(2));
    push("llama.context_length", Meta::U32(cfg.max_seq as u32));
    push("llama.embedding_length", Meta::U32(cfg.d_model as u32));
    push("llama.block_count", Meta::U32(cfg.n_layers as u32));
    push("llama.feed_forward_length", Meta::U32(cfg.d_ff as u32));
    push("llama.attention.head_count", Meta::U32(cfg.n_heads as u32));
    push("llama.attention.head_count_kv", Meta::U32(cfg.n_heads as u32));
    push("llama.attention.layer_norm_rms_epsilon", Meta::F32(1e-5));
    push("llama.rope.dimension_count", Meta::U32(head_dim as u32));
    push("llama.rope.freq_base", Meta::F32(cfg.rope_theta));
    push("llama.vocab_size", Meta::U32(cfg.vocab_size as u32));
    if cfg.tie_embeddings {
        push("llama.tie_word_embeddings", Meta::Bool(true));
    }
    push("tokenizer.ggml.model", Meta::Str("gpt2".into()));
    push("tokenizer.ggml.pre", Meta::Str("default".into()));
    push("tokenizer.ggml.tokens", Meta::StrArr(tokens));
    push("tokenizer.ggml.merges", Meta::StrArr(merges));
    push("tokenizer.ggml.token_type", Meta::I32Arr(token_type));
    push("tokenizer.ggml.add_bos_token", Meta::Bool(false));
    push("tokenizer.ggml.add_eos_token", Meta::Bool(false));

    let sizes: Vec<usize> = specs
        .iter()
        .map(|s| s.dims.iter().product::<usize>())
        .collect();
    // Pick a tensor type per tensor.  Presets may mix K types; a tensor whose
    // row width is not block-aligned falls back to F32.
    let mut types: Vec<crate::gguf_quant::GgmlType> = Vec::with_capacity(specs.len());
    let mut nbytes: Vec<usize> = Vec::with_capacity(specs.len());
    for (spec, &n) in specs.iter().zip(&sizes) {
        let mut ty = opts.quant.tensor_type(&spec.name, spec.dims.len());
        if spec.dims[0] % ty.block_size() != 0 {
            eprintln!(
                "警告: 张量 {} 行宽 {} 不能被 {} 的 block {} 整除，改用 F32",
                spec.name,
                spec.dims[0],
                ty.name(),
                ty.block_size()
            );
            ty = crate::gguf_quant::GgmlType::F32;
        }
        let bytes = crate::gguf_quant::byte_size(n, ty)
            .map_err(|e| crate::error::Error::msg(format!("张量 {}: {e}", spec.name)))?;
        types.push(ty);
        nbytes.push(bytes);
    }
    let mut offsets: Vec<usize> = Vec::with_capacity(specs.len());
    let mut off = 0usize;
    for &bytes in &nbytes {
        offsets.push(off);
        off = align_up(off + bytes);
    }

    let mut w = W::new();
    w.raw(b"GGUF");
    w.u32(3);
    w.u64(specs.len() as u64);
    w.u64(meta.len() as u64);
    for (k, v) in &meta {
        w.string(k);
        write_meta(&mut w, v);
    }
    for (i, (spec, off)) in specs.iter().zip(&offsets).enumerate() {
        w.string(&spec.name);
        w.u32(spec.dims.len() as u32);
        for d in &spec.dims {
            w.u64(*d as u64);
        }
        w.u32(types[i].id());
        w.u64(*off as u64);
    }
    while w.buf.len() % ALIGN != 0 {
        w.u8(0);
    }
    for (i, (spec, ty)) in specs.iter().zip(&types).enumerate() {
        let n: usize = spec.dims.iter().product();
        let data = &ck.params[spec.offset..spec.offset + n];
        let bytes = if *ty == crate::gguf_quant::GgmlType::F32 {
            let mut v = Vec::with_capacity(n * 4);
            for &x in data {
                v.extend_from_slice(&x.to_le_bytes());
            }
            v
        } else {
            crate::gguf_quant::quantize(data, spec.dims[0], *ty)
                .map_err(|e| crate::error::Error::msg(format!("张量 {}: {e}", spec.name)))?
        };
        if bytes.len() != nbytes[i] {
            return Err(Error::msg(format!(
                "张量 {} 量化字节数 {} != 预期 {}",
                spec.name,
                bytes.len(),
                nbytes[i]
            )));
        }
        w.raw(&bytes);
        while w.buf.len() % ALIGN != 0 {
            w.u8(0);
        }
    }

    if let Some(parent) = opts.out.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let mut f = File::create(&opts.out)
        .map_err(|e| Error::msg(format!("创建 {} 失败: {e}", opts.out.display())))?;
    f.write_all(&w.buf)?;
    f.sync_all()?;
    println!(
        "已导出 GGUF: {}（量化 {}, 张量 {} 个, 词表 {}）",
        opts.out.display(),
        opts.quant.name(),
        specs.len(),
        cfg.vocab_size
    );
    println!(
        "架构: llama (d_model {} / heads {} / layers {} / d_ff {} / ctx {})",
        cfg.d_model, cfg.n_heads, cfg.n_layers, cfg.d_ff, cfg.max_seq
    );
    Ok(())
}

#[allow(dead_code)]
fn _assert_cfg(_: &TransformerConfig) {}
