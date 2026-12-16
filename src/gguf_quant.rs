//! GGUF tensor quantization compatible with llama.cpp `ggml` block formats.
#![allow(non_camel_case_types)]
//!
//! The encoders are deliberately simple (per-block max/min scales and nearest
//! grid entries) but produce exactly the same block layout and type IDs as
//! llama.cpp.  K-quants and IQ-quants therefore load in llama.cpp; their
//! quality is somewhat below llama.cpp's optimized reference quantizers.

use crate::error::{Error, Result};
use crate::gguf::f32_to_half;
use crate::gguf_tables::*;

/// ggml tensor type ids (kept stable for GGUF compatibility).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum GgmlType {
    F32,
    F16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q2_K,
    Q3_K,
    Q4_K,
    Q5_K,
    Q6_K,
    IQ2_XXS,
    IQ2_XS,
    IQ3_XXS,
    IQ1_S,
    IQ4_NL,
    IQ3_S,
    IQ4_XS,
    IQ1_M,
    BF16,
}

impl GgmlType {
    pub fn id(self) -> u32 {
        match self {
            GgmlType::F32 => 0,
            GgmlType::F16 => 1,
            GgmlType::Q4_0 => 2,
            GgmlType::Q4_1 => 3,
            GgmlType::Q5_0 => 6,
            GgmlType::Q5_1 => 7,
            GgmlType::Q8_0 => 8,
            GgmlType::Q2_K => 10,
            GgmlType::Q3_K => 11,
            GgmlType::Q4_K => 12,
            GgmlType::Q5_K => 13,
            GgmlType::Q6_K => 14,
            GgmlType::IQ2_XXS => 16,
            GgmlType::IQ2_XS => 17,
            GgmlType::IQ3_XXS => 18,
            GgmlType::IQ1_S => 19,
            GgmlType::IQ4_NL => 20,
            GgmlType::IQ3_S => 21,
            GgmlType::IQ4_XS => 23,
            GgmlType::IQ1_M => 29,
            GgmlType::BF16 => 30,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            GgmlType::F32 => "F32",
            GgmlType::F16 => "F16",
            GgmlType::Q4_0 => "Q4_0",
            GgmlType::Q4_1 => "Q4_1",
            GgmlType::Q5_0 => "Q5_0",
            GgmlType::Q5_1 => "Q5_1",
            GgmlType::Q8_0 => "Q8_0",
            GgmlType::Q2_K => "Q2_K",
            GgmlType::Q3_K => "Q3_K",
            GgmlType::Q4_K => "Q4_K",
            GgmlType::Q5_K => "Q5_K",
            GgmlType::Q6_K => "Q6_K",
            GgmlType::IQ2_XXS => "IQ2_XXS",
            GgmlType::IQ2_XS => "IQ2_XS",
            GgmlType::IQ3_XXS => "IQ3_XXS",
            GgmlType::IQ1_S => "IQ1_S",
            GgmlType::IQ4_NL => "IQ4_NL",
            GgmlType::IQ3_S => "IQ3_S",
            GgmlType::IQ4_XS => "IQ4_XS",
            GgmlType::IQ1_M => "IQ1_M",
            GgmlType::BF16 => "BF16",
        }
    }

    pub fn block_size(self) -> usize {
        match self {
            GgmlType::F32 | GgmlType::F16 | GgmlType::BF16 => 1,
            GgmlType::Q4_0 | GgmlType::Q4_1 | GgmlType::Q5_0 | GgmlType::Q5_1
            | GgmlType::Q8_0 | GgmlType::IQ4_NL => 32,
            _ => 256,
        }
    }

    pub fn block_bytes(self) -> usize {
        match self {
            GgmlType::F32 => 4,
            GgmlType::F16 | GgmlType::BF16 => 2,
            GgmlType::Q4_0 => 18,
            GgmlType::Q4_1 => 20,
            GgmlType::Q5_0 => 22,
            GgmlType::Q5_1 => 24,
            GgmlType::Q8_0 => 34,
            GgmlType::Q2_K => 84,
            GgmlType::Q3_K => 110,
            GgmlType::Q4_K => 144,
            GgmlType::Q5_K => 176,
            GgmlType::Q6_K => 210,
            GgmlType::IQ2_XXS => 66,
            GgmlType::IQ2_XS => 74,
            GgmlType::IQ3_XXS => 98,
            GgmlType::IQ1_S => 50,
            GgmlType::IQ4_NL => 18,
            GgmlType::IQ3_S => 110,
            GgmlType::IQ4_XS => 136,
            GgmlType::IQ1_M => 56,
        }
    }
}

/// User-facing quantization scheme / preset.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum QuantType {
    F32,
    F16,
    BF16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q2_K,
    Q3_K_S,
    Q3_K_M,
    Q3_K_L,
    Q4_K_S,
    Q4_K_M,
    Q5_K_S,
    Q5_K_M,
    Q6_K,
    IQ1_S,
    IQ1_M,
    IQ2_XXS,
    IQ2_XS,
    IQ3_XXS,
    IQ3_S,
    IQ4_XS,
    IQ4_NL,
}

impl QuantType {
    pub fn parse(s: &str) -> Result<Self> {
        let u = s.trim().to_ascii_uppercase();
        Ok(match u.as_str() {
            "F32" | "FP32" => QuantType::F32,
            "F16" | "FP16" | "HALF" => QuantType::F16,
            "BF16" => QuantType::BF16,
            "Q4_0" => QuantType::Q4_0,
            "Q4_1" => QuantType::Q4_1,
            "Q5_0" => QuantType::Q5_0,
            "Q5_1" => QuantType::Q5_1,
            "Q8_0" => QuantType::Q8_0,
            "Q2_K" => QuantType::Q2_K,
            "Q3_K" | "Q3_K_M" => QuantType::Q3_K_M,
            "Q3_K_S" => QuantType::Q3_K_S,
            "Q3_K_L" => QuantType::Q3_K_L,
            "Q4_K" | "Q4_K_M" => QuantType::Q4_K_M,
            "Q4_K_S" => QuantType::Q4_K_S,
            "Q5_K" | "Q5_K_M" => QuantType::Q5_K_M,
            "Q5_K_S" => QuantType::Q5_K_S,
            "Q6_K" => QuantType::Q6_K,
            "IQ1_S" => QuantType::IQ1_S,
            "IQ1_M" => QuantType::IQ1_M,
            "IQ2_XXS" => QuantType::IQ2_XXS,
            "IQ2_XS" | "IQ2_X" => QuantType::IQ2_XS,
            "IQ3_XXS" => QuantType::IQ3_XXS,
            "IQ3_S" => QuantType::IQ3_S,
            "IQ4_XS" => QuantType::IQ4_XS,
            "IQ4_NL" => QuantType::IQ4_NL,
            _ => {
                return Err(Error::msg(format!(
                    "未知量化格式 {s}；支持 F32/F16/BF16 Q4_0/Q4_1/Q5_0/Q5_1/Q8_0 Q2_K/Q3_K_S/M/L/Q4_K_S/M/Q5_K_S/M/Q6_K IQ1_S/M IQ2_XXS/XS IQ3_XXS/S IQ4_XS/NL"
                )))
            }
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            QuantType::F32 => "F32",
            QuantType::F16 => "F16",
            QuantType::BF16 => "BF16",
            QuantType::Q4_0 => "Q4_0",
            QuantType::Q4_1 => "Q4_1",
            QuantType::Q5_0 => "Q5_0",
            QuantType::Q5_1 => "Q5_1",
            QuantType::Q8_0 => "Q8_0",
            QuantType::Q2_K => "Q2_K",
            QuantType::Q3_K_S => "Q3_K_S",
            QuantType::Q3_K_M => "Q3_K_M",
            QuantType::Q3_K_L => "Q3_K_L",
            QuantType::Q4_K_S => "Q4_K_S",
            QuantType::Q4_K_M => "Q4_K_M",
            QuantType::Q5_K_S => "Q5_K_S",
            QuantType::Q5_K_M => "Q5_K_M",
            QuantType::Q6_K => "Q6_K",
            QuantType::IQ1_S => "IQ1_S",
            QuantType::IQ1_M => "IQ1_M",
            QuantType::IQ2_XXS => "IQ2_XXS",
            QuantType::IQ2_XS => "IQ2_XS",
            QuantType::IQ3_XXS => "IQ3_XXS",
            QuantType::IQ3_S => "IQ3_S",
            QuantType::IQ4_XS => "IQ4_XS",
            QuantType::IQ4_NL => "IQ4_NL",
        }
    }

    /// `general.file_type` (llama_ftype values).
    pub fn file_type(self) -> u32 {
        match self {
            QuantType::F32 => 0,
            QuantType::F16 => 1,
            QuantType::Q4_0 => 2,
            QuantType::Q4_1 => 3,
            QuantType::Q8_0 => 7,
            QuantType::Q5_0 => 8,
            QuantType::Q5_1 => 9,
            QuantType::Q2_K => 10,
            QuantType::Q3_K_S => 11,
            QuantType::Q3_K_M => 12,
            QuantType::Q3_K_L => 13,
            QuantType::Q4_K_S => 14,
            QuantType::Q4_K_M => 15,
            QuantType::Q5_K_S => 16,
            QuantType::Q5_K_M => 17,
            QuantType::Q6_K => 18,
            QuantType::IQ2_XXS => 19,
            QuantType::IQ2_XS => 20,
            QuantType::IQ3_XXS => 23,
            QuantType::IQ1_S => 24,
            QuantType::IQ4_NL => 25,
            QuantType::IQ3_S => 26,
            QuantType::IQ4_XS => 30,
            QuantType::IQ1_M => 31,
            QuantType::BF16 => 32,
        }
    }

    /// Per-tensor type.  1D tensors (RMSNorm gains) stay F32 as llama.cpp expects.
    pub fn tensor_type(self, name: &str, ndims: usize) -> GgmlType {
        let base = match self {
            QuantType::F32 => GgmlType::F32,
            QuantType::F16 => GgmlType::F16,
            QuantType::BF16 => GgmlType::BF16,
            QuantType::Q4_0 => GgmlType::Q4_0,
            QuantType::Q4_1 => GgmlType::Q4_1,
            QuantType::Q5_0 => GgmlType::Q5_0,
            QuantType::Q5_1 => GgmlType::Q5_1,
            QuantType::Q8_0 => GgmlType::Q8_0,
            QuantType::Q2_K => GgmlType::Q2_K,
            QuantType::Q3_K_S => GgmlType::Q3_K,
            QuantType::Q3_K_M => GgmlType::Q3_K,
            QuantType::Q3_K_L => GgmlType::Q3_K,
            QuantType::Q4_K_S => GgmlType::Q4_K,
            QuantType::Q4_K_M => GgmlType::Q4_K,
            QuantType::Q5_K_S => GgmlType::Q5_K,
            QuantType::Q5_K_M => GgmlType::Q5_K,
            QuantType::Q6_K => GgmlType::Q6_K,
            QuantType::IQ1_S => GgmlType::IQ1_S,
            QuantType::IQ1_M => GgmlType::IQ1_M,
            QuantType::IQ2_XXS => GgmlType::IQ2_XXS,
            QuantType::IQ2_XS => GgmlType::IQ2_XS,
            QuantType::IQ3_XXS => GgmlType::IQ3_XXS,
            QuantType::IQ3_S => GgmlType::IQ3_S,
            QuantType::IQ4_XS => GgmlType::IQ4_XS,
            QuantType::IQ4_NL => GgmlType::IQ4_NL,
        };
        if matches!(self, QuantType::F32 | QuantType::F16 | QuantType::BF16) {
            return base;
        }
        if ndims != 2 {
            return GgmlType::F32;
        }
        let special = name.ends_with("attn_v.weight")
            || name.ends_with("ffn_down.weight")
            || name == "output.weight";
        // Low-bit IQ presets keep the embedding/output heads at Q6_K, as
        // llama.cpp does, otherwise the tiny codebooks hurt logits badly.
        if matches!(
            self,
            QuantType::IQ1_S
                | QuantType::IQ1_M
                | QuantType::IQ2_XXS
                | QuantType::IQ2_XS
                | QuantType::IQ3_XXS
                | QuantType::IQ3_S
        ) && (name == "token_embd.weight" || name == "output.weight")
        {
            return GgmlType::Q6_K;
        }
        match self {
            QuantType::Q4_K_M => {
                if special { GgmlType::Q6_K } else { GgmlType::Q4_K }
            }
            QuantType::Q5_K_M => {
                if special { GgmlType::Q6_K } else { GgmlType::Q5_K }
            }
            QuantType::Q3_K_M => {
                if special { GgmlType::Q4_K } else { GgmlType::Q3_K }
            }
            QuantType::Q3_K_L => {
                if special { GgmlType::Q5_K } else { GgmlType::Q3_K }
            }
            _ => base,
        }
    }
}

fn bf16_bits(x: f32) -> u16 {
    let mut u = x.to_bits();
    if (u & 0x7fff_ffff) > 0x7f80_0000 {
        u |= 0x0040_0000;
    } else {
        u = u.wrapping_add(0x0000_7fff + ((u >> 16) & 1));
    }
    (u >> 16) as u16
}

fn half_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let mant = (h & 0x03ff) as u32;
    if exp == 0 {
        if mant == 0 {
            f32::from_bits(sign)
        } else {
            // Subnormal f16: mant * 2^-24.
            let v = (mant as f32) * (1.0f32 / 16_777_216.0);
            if sign != 0 { -v } else { v }
        }
    } else if exp == 31 {
        f32::from_bits(sign | 0x7f80_0000 | (mant << 13))
    } else {
        f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
    }
}

fn h16(x: f32) -> f32 {
    half_to_f32(f32_to_half(x))
}

fn push_f16(out: &mut Vec<u8>, x: f32) {
    out.extend_from_slice(&f32_to_half(x).to_le_bytes());
}

/// Number of bytes needed for `n` elements of `ty` (n must be block-aligned).
pub fn byte_size(n: usize, ty: GgmlType) -> Result<usize> {
    let bs = ty.block_size();
    if n % bs != 0 {
        return Err(Error::msg(format!(
            "张量元素数 {n} 不能被 {} 的 block {bs} 整除",
            ty.name()
        )));
    }
    Ok(n / bs * ty.block_bytes())
}

/// Quantize one flat tensor.  `ne0` is the innermost GGUF dimension; every
/// row is quantized independently.
pub fn quantize(data: &[f32], ne0: usize, ty: GgmlType) -> Result<Vec<u8>> {
    if ne0 == 0 || data.len() % ne0 != 0 {
        return Err(Error::msg("量化张量维度非法"));
    }
    let bs = ty.block_size();
    if ne0 % bs != 0 {
        return Err(Error::msg(format!(
            "行宽 {ne0} 不能被 {} 的 block {bs} 整除",
            ty.name()
        )));
    }
    let rows = data.len() / ne0;
    let mut out = Vec::with_capacity(rows * (ne0 / bs) * ty.block_bytes());
    for r in 0..rows {
        for b in 0..ne0 / bs {
            let x = &data[r * ne0 + b * bs..r * ne0 + (b + 1) * bs];
            encode_block(ty, x, &mut out)?;
        }
    }
    Ok(out)
}

fn encode_block(ty: GgmlType, x: &[f32], out: &mut Vec<u8>) -> Result<()> {
    match ty {
        GgmlType::F32 => {
            for &v in x {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        GgmlType::F16 => {
            for &v in x {
                push_f16(out, v);
            }
        }
        GgmlType::BF16 => {
            for &v in x {
                out.extend_from_slice(&bf16_bits(v).to_le_bytes());
            }
        }
        GgmlType::Q4_0 => enc_q4_0(x, out),
        GgmlType::Q4_1 => enc_q4_1(x, out),
        GgmlType::Q5_0 => enc_q5_0(x, out),
        GgmlType::Q5_1 => enc_q5_1(x, out),
        GgmlType::Q8_0 => enc_q8_0(x, out),
        GgmlType::Q2_K => enc_q2_k(x, out),
        GgmlType::Q3_K => enc_q3_k(x, out),
        GgmlType::Q4_K => enc_q4_k(x, out),
        GgmlType::Q5_K => enc_q5_k(x, out),
        GgmlType::Q6_K => enc_q6_k(x, out),
        GgmlType::IQ4_NL => enc_iq4_nl(x, out),
        GgmlType::IQ4_XS => enc_iq4_xs(x, out),
        GgmlType::IQ2_XXS => enc_iq2_xxs(x, out)?,
        GgmlType::IQ2_XS => enc_iq2_xs(x, out)?,
        GgmlType::IQ3_XXS => enc_iq3_xxs(x, out)?,
        GgmlType::IQ3_S => enc_iq3_s(x, out)?,
        GgmlType::IQ1_S => enc_iq1_s(x, out)?,
        GgmlType::IQ1_M => enc_iq1_m(x, out)?,
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Legacy 32-element block formats
// ---------------------------------------------------------------------------

fn enc_q4_0(x: &[f32], out: &mut Vec<u8>) {
    let mut amax = 0.0f32;
    let mut max = 0.0f32;
    for &v in x {
        if amax < v.abs() {
            amax = v.abs();
            max = v;
        }
    }
    let d = max / -8.0;
    let id = if d != 0.0 { 1.0 / d } else { 0.0 };
    push_f16(out, d);
    let mut lo = [0u8; 16];
    let mut hi = [0u8; 16];
    for j in 0..16 {
        let a = (x[j] * id + 8.5).trunc().clamp(0.0, 15.0) as u8;
        let b = (x[j + 16] * id + 8.5).trunc().clamp(0.0, 15.0) as u8;
        lo[j] = a;
        hi[j] = b;
    }
    for j in 0..16 {
        out.push(lo[j] | (hi[j] << 4));
    }
}

fn enc_q4_1(x: &[f32], out: &mut Vec<u8>) {
    let mut min = f32::MAX;
    let mut max = f32::MIN;
    for &v in x {
        min = min.min(v);
        max = max.max(v);
    }
    let d = (max - min) / 15.0;
    let id = if d != 0.0 { 1.0 / d } else { 0.0 };
    push_f16(out, d);
    push_f16(out, min);
    for j in 0..16 {
        let a = ((x[j] - min) * id + 0.5).trunc().clamp(0.0, 15.0) as u8;
        let b = ((x[j + 16] - min) * id + 0.5).trunc().clamp(0.0, 15.0) as u8;
        out.push(a | (b << 4));
    }
}

fn enc_q5_0(x: &[f32], out: &mut Vec<u8>) {
    let mut amax = 0.0f32;
    let mut max = 0.0f32;
    for &v in x {
        if amax < v.abs() {
            amax = v.abs();
            max = v;
        }
    }
    let d = max / -16.0;
    let id = if d != 0.0 { 1.0 / d } else { 0.0 };
    push_f16(out, d);
    let mut qh = 0u32;
    let mut qs = [0u8; 16];
    for j in 0..16 {
        let a = (x[j] * id + 16.5).trunc().clamp(0.0, 31.0) as u8;
        let b = (x[j + 16] * id + 16.5).trunc().clamp(0.0, 31.0) as u8;
        qs[j] = (a & 0x0f) | ((b & 0x0f) << 4);
        qh |= (((a & 0x10) >> 4) as u32) << j;
        qh |= (((b & 0x10) >> 4) as u32) << (j + 16);
    }
    out.extend_from_slice(&qh.to_le_bytes());
    out.extend_from_slice(&qs);
}

fn enc_q5_1(x: &[f32], out: &mut Vec<u8>) {
    let mut min = f32::MAX;
    let mut max = f32::MIN;
    for &v in x {
        min = min.min(v);
        max = max.max(v);
    }
    let d = (max - min) / 31.0;
    let id = if d != 0.0 { 1.0 / d } else { 0.0 };
    push_f16(out, d);
    push_f16(out, min);
    let mut qh = 0u32;
    let mut qs = [0u8; 16];
    for j in 0..16 {
        let a = ((x[j] - min) * id + 0.5).trunc().clamp(0.0, 31.0) as u8;
        let b = ((x[j + 16] - min) * id + 0.5).trunc().clamp(0.0, 31.0) as u8;
        qs[j] = (a & 0x0f) | ((b & 0x0f) << 4);
        qh |= (((a & 0x10) >> 4) as u32) << j;
        qh |= (((b & 0x10) >> 4) as u32) << (j + 16);
    }
    out.extend_from_slice(&qh.to_le_bytes());
    out.extend_from_slice(&qs);
}

fn enc_q8_0(x: &[f32], out: &mut Vec<u8>) {
    let mut amax = 0.0f32;
    for &v in x {
        amax = amax.max(v.abs());
    }
    let d = amax / 127.0;
    let id = if d != 0.0 { 1.0 / d } else { 0.0 };
    push_f16(out, d);
    for &v in x {
        let q = (v * id).round().clamp(-127.0, 127.0) as i8;
        out.push(q as u8);
    }
}

// ---------------------------------------------------------------------------
// K-quants
// ---------------------------------------------------------------------------

fn enc_q2_k(x: &[f32], out: &mut Vec<u8>) {
    let mut min_a = [0.0f32; 16]; // -min(group), always >=0
    let mut scale_a = [0.0f32; 16]; // (max-min)/3
    for g in 0..16 {
        let mut mn = 0.0f32;
        let mut mx = 0.0f32;
        for &v in &x[g * 16..g * 16 + 16] {
            mn = mn.min(v);
            mx = mx.max(v);
        }
        min_a[g] = -mn;
        scale_a[g] = (mx - mn) / 3.0;
    }
    let max_scale = scale_a.iter().cloned().fold(0.0f32, f32::max);
    let max_min = min_a.iter().cloned().fold(0.0f32, f32::max);
    let d = if max_scale > 0.0 { h16(max_scale / 15.0) } else { 0.0 };
    let dmin = if max_min > 0.0 { h16(max_min / 15.0) } else { 0.0 };
    let mut scales = [0u8; 16];
    let mut sc = [0i32; 16];
    let mut mi = [0i32; 16];
    for g in 0..16 {
        let s = if d > 0.0 { (scale_a[g] / d).round().clamp(0.0, 15.0) as i32 } else { 0 };
        let m = if dmin > 0.0 { (min_a[g] / dmin).round().clamp(0.0, 15.0) as i32 } else { 0 };
        sc[g] = s;
        mi[g] = m;
        scales[g] = (s as u8) | ((m as u8) << 4);
    }
    let mut q = [0u8; 256];
    for g in 0..16 {
        let ds = d * sc[g] as f32;
        let dm = dmin * mi[g] as f32;
        if ds == 0.0 {
            continue;
        }
        for l in 0..16 {
            let v = x[g * 16 + l] + dm;
            q[g * 16 + l] = (v / ds).round().clamp(0.0, 3.0) as u8;
        }
    }
    out.extend_from_slice(&scales);
    let mut qs = [0u8; 64];
    for j in (0..256).step_by(128) {
        for l in 0..32 {
            qs[j / 4 + l] = q[j + l]
                | (q[j + l + 32] << 2)
                | (q[j + l + 64] << 4)
                | (q[j + l + 96] << 6);
        }
    }
    out.extend_from_slice(&qs);
    push_f16(out, d);
    push_f16(out, dmin);
}

fn enc_q3_k(x: &[f32], out: &mut Vec<u8>) {
    // 16 groups of 16, symmetric q in [-4,3], 6-bit scales biased by 32.
    let mut a = [0.0f32; 16];
    for g in 0..16 {
        let mut amax = 0.0f32;
        for &v in &x[g * 16..g * 16 + 16] {
            amax = amax.max(v.abs());
        }
        a[g] = amax / 4.0;
    }
    let max_a = a.iter().cloned().fold(0.0f32, f32::max);
    let d = if max_a > 0.0 { h16(max_a / 31.0) } else { 0.0 };
    let mut ls = [0u8; 16];
    let mut sc = [0i32; 16];
    for g in 0..16 {
        let s = if d > 0.0 { (a[g] / d).round().clamp(0.0, 31.0) as i32 } else { 0 };
        sc[g] = s;
        ls[g] = (s + 32) as u8;
    }
    let mut q = [0i32; 256];
    for g in 0..16 {
        let ds = d * sc[g] as f32;
        if ds == 0.0 {
            continue;
        }
        for l in 0..16 {
            q[g * 16 + l] = (x[g * 16 + l] / ds).round().clamp(-4.0, 3.0) as i32;
        }
    }
    // Pack scales exactly like llama.cpp's reference quantizer.
    let mut scales = [0u8; 12];
    for j in 0..16 {
        let mut l = ls[j];
        if j < 8 {
            scales[j] = l & 0xf;
        } else {
            scales[j - 8] |= (l & 0xf) << 4;
        }
        l >>= 4;
        scales[j % 4 + 8] |= l << (2 * (j / 4));
    }
    let mut hmask = [0u8; 32];
    let mut lq = [0i32; 256];
    for i in 0..256 {
        if q[i] >= 0 {
            lq[i] = q[i];
            hmask[i % 32] |= 1u8 << (i / 32);
        } else {
            lq[i] = q[i] + 4;
        }
    }
    let mut qs = [0u8; 64];
    for j in (0..256).step_by(128) {
        for l in 0..32 {
            qs[j / 4 + l] = (lq[j + l] as u8)
                | ((lq[j + l + 32] as u8) << 2)
                | ((lq[j + l + 64] as u8) << 4)
                | ((lq[j + l + 96] as u8) << 6);
        }
    }
    out.extend_from_slice(&hmask);
    out.extend_from_slice(&qs);
    out.extend_from_slice(&scales);
    push_f16(out, d);
}

fn pack_k_scales(scales: &mut [u8; 12], ls: &[u8; 8], lm: &[u8; 8]) {
    for j in 0..8 {
        let s = ls[j] & 63;
        let m = lm[j] & 63;
        if j < 4 {
            scales[j] = s;
            scales[j + 4] = m;
        } else {
            scales[j + 4] = (s & 0xf) | ((m & 0xf) << 4);
            scales[j - 4] |= (s >> 4) << 6;
            scales[j] |= (m >> 4) << 6;
        }
    }
}

fn enc_q4_k(x: &[f32], out: &mut Vec<u8>) {
    let mut a = [0.0f32; 8];
    let mut m = [0.0f32; 8];
    for g in 0..8 {
        let mut mn = 0.0f32;
        let mut mx = 0.0f32;
        for &v in &x[g * 32..g * 32 + 32] {
            mn = mn.min(v);
            mx = mx.max(v);
        }
        m[g] = -mn;
        a[g] = (mx - mn) / 15.0;
    }
    let max_a = a.iter().cloned().fold(0.0f32, f32::max);
    let max_m = m.iter().cloned().fold(0.0f32, f32::max);
    let d = if max_a > 0.0 { h16(max_a / 63.0) } else { 0.0 };
    let dmin = if max_m > 0.0 { h16(max_m / 63.0) } else { 0.0 };
    let mut ls = [0u8; 8];
    let mut lm = [0u8; 8];
    let mut sc = [0i32; 8];
    let mut mi = [0i32; 8];
    for g in 0..8 {
        let s = if d > 0.0 { (a[g] / d).round().clamp(0.0, 63.0) as i32 } else { 0 };
        let mm = if dmin > 0.0 { (m[g] / dmin).round().clamp(0.0, 63.0) as i32 } else { 0 };
        sc[g] = s;
        mi[g] = mm;
        ls[g] = s as u8;
        lm[g] = mm as u8;
    }
    let mut scales = [0u8; 12];
    pack_k_scales(&mut scales, &ls, &lm);
    let mut q = [0u8; 256];
    for g in 0..8 {
        let ds = d * sc[g] as f32;
        let dm = dmin * mi[g] as f32;
        if ds == 0.0 {
            continue;
        }
        for l in 0..32 {
            q[g * 32 + l] = ((x[g * 32 + l] + dm) / ds).round().clamp(0.0, 15.0) as u8;
        }
    }
    let mut qs = [0u8; 128];
    for j in (0..256).step_by(64) {
        for l in 0..32 {
            qs[j / 2 + l] = q[j + l] | (q[j + l + 32] << 4);
        }
    }
    push_f16(out, d);
    push_f16(out, dmin);
    out.extend_from_slice(&scales);
    out.extend_from_slice(&qs);
}

fn enc_q5_k(x: &[f32], out: &mut Vec<u8>) {
    let mut a = [0.0f32; 8];
    let mut m = [0.0f32; 8];
    for g in 0..8 {
        let mut mn = 0.0f32;
        let mut mx = 0.0f32;
        for &v in &x[g * 32..g * 32 + 32] {
            mn = mn.min(v);
            mx = mx.max(v);
        }
        m[g] = -mn;
        a[g] = (mx - mn) / 31.0;
    }
    let max_a = a.iter().cloned().fold(0.0f32, f32::max);
    let max_m = m.iter().cloned().fold(0.0f32, f32::max);
    let d = if max_a > 0.0 { h16(max_a / 63.0) } else { 0.0 };
    let dmin = if max_m > 0.0 { h16(max_m / 63.0) } else { 0.0 };
    let mut ls = [0u8; 8];
    let mut lm = [0u8; 8];
    let mut sc = [0i32; 8];
    let mut mi = [0i32; 8];
    for g in 0..8 {
        let s = if d > 0.0 { (a[g] / d).round().clamp(0.0, 63.0) as i32 } else { 0 };
        let mm = if dmin > 0.0 { (m[g] / dmin).round().clamp(0.0, 63.0) as i32 } else { 0 };
        sc[g] = s;
        mi[g] = mm;
        ls[g] = s as u8;
        lm[g] = mm as u8;
    }
    let mut scales = [0u8; 12];
    pack_k_scales(&mut scales, &ls, &lm);
    let mut q = [0u8; 256];
    for g in 0..8 {
        let ds = d * sc[g] as f32;
        let dm = dmin * mi[g] as f32;
        if ds == 0.0 {
            continue;
        }
        for l in 0..32 {
            q[g * 32 + l] = ((x[g * 32 + l] + dm) / ds).round().clamp(0.0, 31.0) as u8;
        }
    }
    let mut qh = [0u8; 32];
    let mut qs = [0u8; 128];
    let mut m1 = 0x01u8;
    let mut m2 = 0x02u8;
    for n in (0..256).step_by(64) {
        for j in 0..32 {
            let mut l1 = q[n + j];
            if l1 > 15 {
                l1 -= 16;
                qh[j] |= m1;
            }
            let mut l2 = q[n + j + 32];
            if l2 > 15 {
                l2 -= 16;
                qh[j] |= m2;
            }
            qs[n / 2 + j] = l1 | (l2 << 4);
        }
        m1 <<= 2;
        m2 <<= 2;
    }
    push_f16(out, d);
    push_f16(out, dmin);
    out.extend_from_slice(&scales);
    out.extend_from_slice(&qh);
    out.extend_from_slice(&qs);
}

fn enc_q6_k(x: &[f32], out: &mut Vec<u8>) {
    let mut a = [0.0f32; 16];
    for g in 0..16 {
        let mut amax = 0.0f32;
        for &v in &x[g * 16..g * 16 + 16] {
            amax = amax.max(v.abs());
        }
        a[g] = amax / 31.0;
    }
    let max_a = a.iter().cloned().fold(0.0f32, f32::max);
    let d = if max_a > 0.0 { h16(max_a / 127.0) } else { 0.0 };
    let mut scales = [0i8; 16];
    let mut sc = [0i32; 16];
    for g in 0..16 {
        let s = if d > 0.0 { (a[g] / d).round().clamp(0.0, 127.0) as i32 } else { 0 };
        sc[g] = s;
        scales[g] = s as i8;
    }
    let mut lq = [0u8; 256];
    for g in 0..16 {
        let ds = d * sc[g] as f32;
        if ds == 0.0 {
            continue;
        }
        for l in 0..16 {
            let q = (x[g * 16 + l] / ds).round().clamp(-32.0, 31.0) as i32;
            lq[g * 16 + l] = (q + 32) as u8;
        }
    }
    let mut ql = [0u8; 128];
    let mut qh = [0u8; 64];
    for j in (0..256).step_by(128) {
        for l in 0..32 {
            let q1 = lq[j + l] & 0xf;
            let q2 = lq[j + l + 32] & 0xf;
            let q3 = lq[j + l + 64] & 0xf;
            let q4 = lq[j + l + 96] & 0xf;
            ql[j / 2 + l] = q1 | (q3 << 4);
            ql[j / 2 + 32 + l] = q2 | (q4 << 4);
            qh[j / 4 + l] = (lq[j + l] >> 4)
                | ((lq[j + l + 32] >> 4) << 2)
                | ((lq[j + l + 64] >> 4) << 4)
                | ((lq[j + l + 96] >> 4) << 6);
        }
    }
    out.extend_from_slice(&ql);
    out.extend_from_slice(&qh);
    for &s in &scales {
        out.push(s as u8);
    }
    push_f16(out, d);
}

// ---------------------------------------------------------------------------
// IQ4 (non-linear 16-value table)
// ---------------------------------------------------------------------------

fn iq4_index(v: f32) -> u8 {
    let mut best = 0usize;
    let mut err = f32::INFINITY;
    for (i, &g) in KVALUES_IQ4NL.iter().enumerate() {
        let e = (v - g as f32).abs();
        if e < err {
            err = e;
            best = i;
        }
    }
    best as u8
}

fn enc_iq4_nl(x: &[f32], out: &mut Vec<u8>) {
    let mut amax = 0.0f32;
    for &v in x {
        amax = amax.max(v.abs());
    }
    let d = if amax > 0.0 { h16(amax / 127.0) } else { 0.0 };
    push_f16(out, d);
    let id = if d != 0.0 { 1.0 / d } else { 0.0 };
    let mut q = [0u8; 32];
    for i in 0..32 {
        q[i] = iq4_index(x[i] * id);
    }
    for j in 0..16 {
        out.push(q[j] | (q[j + 16] << 4));
    }
}

fn enc_iq4_xs(x: &[f32], out: &mut Vec<u8>) {
    let mut a = [0.0f32; 8];
    for g in 0..8 {
        let mut amax = 0.0f32;
        for &v in &x[g * 32..g * 32 + 32] {
            amax = amax.max(v.abs());
        }
        a[g] = amax / 127.0;
    }
    let max_a = a.iter().cloned().fold(0.0f32, f32::max);
    let d = if max_a > 0.0 { h16(max_a / 31.0) } else { 0.0 };
    let mut ls = [0u8; 8];
    let mut sc = [0i32; 8];
    for g in 0..8 {
        let s = if d > 0.0 { (a[g] / d).round().clamp(0.0, 31.0) as i32 } else { 0 };
        sc[g] = s;
        ls[g] = (s + 32) as u8;
    }
    let mut q = [0u8; 256];
    for g in 0..8 {
        // ls = s + 32, so the decoder's (ls - 32) equals s.
        let dl = d * sc[g] as f32;
        if dl == 0.0 {
            continue;
        }
        for l in 0..32 {
            q[g * 32 + l] = iq4_index(x[g * 32 + l] / dl);
        }
    }
    let mut scales_l = [0u8; 4];
    let mut scales_h = 0u16;
    for ib in 0..8 {
        scales_l[ib / 2] |= (ls[ib] & 0xf) << (4 * (ib % 2));
        scales_h |= (((ls[ib] >> 4) & 3) as u16) << (2 * ib);
    }
    push_f16(out, d);
    out.extend_from_slice(&scales_h.to_le_bytes());
    out.extend_from_slice(&scales_l);
    for g in 0..8 {
        for j in 0..16 {
            out.push(q[g * 32 + j] | (q[g * 32 + j + 16] << 4));
        }
    }
}

// ---------------------------------------------------------------------------
// IQ1/IQ2/IQ3 (true low-bit codebooks)
// ---------------------------------------------------------------------------

const IQ2_LEVELS: [f32; 3] = [8.0, 25.0, 43.0];
const IQ3XXS_LEVELS: [f32; 8] = [4.0, 12.0, 20.0, 28.0, 36.0, 44.0, 52.0, 62.0];
const IQ3S_LEVELS: [f32; 8] = [1.0, 3.0, 5.0, 7.0, 9.0, 11.0, 13.0, 15.0];
const IQ1_LEVELS: [f32; 3] = [-1.0, 0.0, 1.0];

fn nearest_level(v: f32, levels: &[f32]) -> usize {
    let mut best = 0usize;
    let mut err = f32::INFINITY;
    for (i, &l) in levels.iter().enumerate() {
        let e = (v - l).abs();
        if e < err {
            err = e;
            best = i;
        }
    }
    best
}

fn sign_inverse() -> &'static [i8; 256] {
    static INV: std::sync::OnceLock<[i8; 256]> = std::sync::OnceLock::new();
    INV.get_or_init(|| {
        let mut a = [-1i8; 256];
        for (i, &m) in KSIGNS_IQ2XS.iter().enumerate() {
            a[m as usize] = i as i8;
        }
        a
    })
}

fn build_iq2_lookup(grid: &[u64]) -> Vec<u16> {
    let mut out = vec![0u16; 3usize.pow(8)];
    for p in 0..out.len() {
        let mut q = p;
        let mut target = [0f32; 8];
        for j in 0..8 {
            target[j] = IQ2_LEVELS[q % 3];
            q /= 3;
        }
        let mut best = 0usize;
        let mut best_e = f32::INFINITY;
        for (i, &g) in grid.iter().enumerate() {
            let mut e = 0f32;
            for j in 0..8 {
                let gv = ((g >> (8 * j)) & 0xff) as f32;
                e += (gv - target[j]) * (gv - target[j]);
            }
            if e < best_e {
                best_e = e;
                best = i;
            }
        }
        out[p] = best as u16;
    }
    out
}

fn iq2xxs_lookup() -> &'static [u16] {
    static L: std::sync::OnceLock<Vec<u16>> = std::sync::OnceLock::new();
    L.get_or_init(|| build_iq2_lookup(&IQ2XXS_GRID))
}
fn iq2xs_lookup() -> &'static [u16] {
    static L: std::sync::OnceLock<Vec<u16>> = std::sync::OnceLock::new();
    L.get_or_init(|| build_iq2_lookup(&IQ2XS_GRID))
}

fn build_iq3_lookup(grid: &[u32], levels: &[f32; 8]) -> Vec<u16> {
    let mut out = vec![0u16; 8usize.pow(4)];
    for p in 0..out.len() {
        let mut q = p;
        let mut target = [0f32; 4];
        for j in 0..4 {
            target[j] = levels[q % 8];
            q /= 8;
        }
        let mut best = 0usize;
        let mut best_e = f32::INFINITY;
        for (i, &g) in grid.iter().enumerate() {
            let mut e = 0f32;
            for j in 0..4 {
                let gv = ((g >> (8 * j)) & 0xff) as f32;
                e += (gv - target[j]) * (gv - target[j]);
            }
            if e < best_e {
                best_e = e;
                best = i;
            }
        }
        out[p] = best as u16;
    }
    out
}

fn iq3xxs_lookup() -> &'static [u16] {
    static L: std::sync::OnceLock<Vec<u16>> = std::sync::OnceLock::new();
    L.get_or_init(|| build_iq3_lookup(&IQ3XXS_GRID, &IQ3XXS_LEVELS))
}
fn iq3s_lookup() -> &'static [u16] {
    static L: std::sync::OnceLock<Vec<u16>> = std::sync::OnceLock::new();
    L.get_or_init(|| build_iq3_lookup(&IQ3S_GRID, &IQ3S_LEVELS))
}

fn build_iq1_lookup() -> Vec<u16> {
    let mut out = vec![0u16; 3usize.pow(8)];
    for p in 0..out.len() {
        let mut q = p;
        let mut target = [0f32; 8];
        for j in 0..8 {
            target[j] = IQ1_LEVELS[q % 3];
            q /= 3;
        }
        let mut best = 0usize;
        let mut best_e = f32::INFINITY;
        for (i, &g) in IQ1S_GRID.iter().enumerate() {
            let mut e = 0f32;
            for j in 0..8 {
                let gv = ((g >> (8 * j)) & 0xff) as u8 as i8 as f32;
                e += (gv - target[j]) * (gv - target[j]);
            }
            if e < best_e {
                best_e = e;
                best = i;
            }
        }
        out[p] = best as u16;
    }
    out
}

fn iq1_lookup() -> &'static [u16] {
    static L: std::sync::OnceLock<Vec<u16>> = std::sync::OnceLock::new();
    L.get_or_init(build_iq1_lookup)
}

fn iq2_pattern(abs: &[f32; 8]) -> usize {
    let mut p = 0usize;
    let mut mul = 1usize;
    for &v in abs {
        p += nearest_level(v, &IQ2_LEVELS) * mul;
        mul *= 3;
    }
    p
}

fn iq3_pattern(abs: &[f32; 4], levels: &[f32; 8]) -> usize {
    let mut p = 0usize;
    let mut mul = 1usize;
    for &v in abs {
        p += nearest_level(v, levels) * mul;
        mul *= 8;
    }
    p
}

fn iq1_pattern(vals: &[f32; 8]) -> usize {
    let mut p = 0usize;
    let mut mul = 1usize;
    for &v in vals {
        p += nearest_level(v, &IQ1_LEVELS) * mul;
        mul *= 3;
    }
    p
}

/// Even-parity sign index for 8 values; returns (sign mask, ksigns index).
fn iq2_signs(vals: &[f32; 8]) -> (u8, usize) {
    let mut mask = 0u8;
    for (j, &v) in vals.iter().enumerate() {
        if v < 0.0 {
            mask |= 1 << j;
        }
    }
    if (mask.count_ones() & 1) == 1 {
        let mut idx = 0usize;
        let mut best = f32::INFINITY;
        for (j, &v) in vals.iter().enumerate() {
            let a = v.abs();
            if a < best {
                best = a;
                idx = j;
            }
        }
        mask ^= 1 << idx;
    }
    let inv = sign_inverse();
    let si = inv[mask as usize];
    (mask, if si < 0 { 0 } else { si as usize })
}

fn enc_iq2_xxs(x: &[f32], out: &mut Vec<u8>) -> Result<()> {
    let mut max_abs = 0.0f32;
    for &v in x {
        max_abs = max_abs.max(v.abs());
    }
    // db = d * (2q+1) / 8, q <= 15; grid max = 43.
    let d = if max_abs > 0.0 { h16(max_abs / (43.0 * 31.0 / 8.0)) } else { 0.0 };
    let mut qs = [0u8; 64];
    for g in 0..8 {
        let mut max_g = 0.0f32;
        for &v in &x[g * 32..g * 32 + 32] {
            max_g = max_g.max(v.abs());
        }
        let qscl = if d > 0.0 {
            (((max_g * 8.0 / (43.0 * d)) - 1.0) / 2.0).round().clamp(0.0, 15.0) as u32
        } else { 0 };
        let db = d * (2 * qscl + 1) as f32 / 8.0;
        let mut sign_idx = [0usize; 4];
        for l in 0..4 {
            let mut vals = [0f32; 8];
            let mut abs = [0f32; 8];
            for j in 0..8 {
                vals[j] = x[g * 32 + l * 8 + j];
                abs[j] = if db > 0.0 { vals[j].abs() / db } else { 0.0 };
            }
            let p = iq2_pattern(&abs);
            let gi = iq2xxs_lookup()[p] as u8;
            qs[g * 8 + l] = gi;
            let (_, si) = iq2_signs(&vals);
            sign_idx[l] = si;
        }
        let mut aux = qscl << 28;
        for l in 0..4 {
            aux |= (sign_idx[l] as u32) << (7 * l);
        }
        qs[g * 8 + 4..g * 8 + 8].copy_from_slice(&aux.to_le_bytes());
    }
    push_f16(out, d);
    out.extend_from_slice(&qs);
    Ok(())
}

fn enc_iq2_xs(x: &[f32], out: &mut Vec<u8>) -> Result<()> {
    let mut max_abs = 0.0f32;
    for &v in x {
        max_abs = max_abs.max(v.abs());
    }
    let d = if max_abs > 0.0 { h16(max_abs / (43.0 * 31.0 / 8.0)) } else { 0.0 };
    let mut qs = [0u8; 64];
    let mut scales = [0u8; 8];
    for g in 0..8 {
        let mut q16 = [0u32; 2];
        for half in 0..2 {
            let mut max_g = 0.0f32;
            for &v in &x[g * 32 + half * 16..g * 32 + half * 16 + 16] {
                max_g = max_g.max(v.abs());
            }
            q16[half] = if d > 0.0 {
                (((max_g * 8.0 / (43.0 * d)) - 1.0) / 2.0).round().clamp(0.0, 15.0) as u32
            } else { 0 };
        }
        scales[g] = (q16[0] as u8) | ((q16[1] as u8) << 4);
        for l in 0..4 {
            let db = d * (2 * q16[l / 2] + 1) as f32 / 8.0;
            let mut vals = [0f32; 8];
            let mut abs = [0f32; 8];
            for j in 0..8 {
                vals[j] = x[g * 32 + l * 8 + j];
                abs[j] = if db > 0.0 { vals[j].abs() / db } else { 0.0 };
            }
            let p = iq2_pattern(&abs);
            let gi = iq2xs_lookup()[p] as u16;
            let (_, si) = iq2_signs(&vals);
            let v = gi | ((si as u16) << 9);
            qs[g * 8 + l * 2..g * 8 + l * 2 + 2].copy_from_slice(&v.to_le_bytes());
        }
    }
    push_f16(out, d);
    out.extend_from_slice(&qs);
    out.extend_from_slice(&scales);
    Ok(())
}

fn enc_iq3_xxs(x: &[f32], out: &mut Vec<u8>) -> Result<()> {
    let mut max_abs = 0.0f32;
    for &v in x {
        max_abs = max_abs.max(v.abs());
    }
    // db = d * (2q+1) / 4, q <= 15; grid max 62.
    let d = if max_abs > 0.0 { h16(max_abs / (62.0 * 31.0 / 4.0)) } else { 0.0 };
    let mut qs = [0u8; 64];
    let mut ss = [0u8; 32];
    for g in 0..8 {
        let mut max_g = 0.0f32;
        for &v in &x[g * 32..g * 32 + 32] {
            max_g = max_g.max(v.abs());
        }
        let qscl = if d > 0.0 {
            (((max_g * 4.0 / (62.0 * d)) - 1.0) / 2.0).round().clamp(0.0, 15.0) as u32
        } else { 0 };
        let db = d * (2 * qscl + 1) as f32 / 4.0;
        let mut sign_idx = [0usize; 4];
        for l in 0..4 {
            let mut vals = [0f32; 8];
            let mut abs = [0f32; 8];
            for j in 0..8 {
                vals[j] = x[g * 32 + l * 8 + j];
                abs[j] = if db > 0.0 { vals[j].abs() / db } else { 0.0 };
            }
            let mut a4 = [0f32; 4];
            a4.copy_from_slice(&abs[0..4]);
            let gi1 = iq3xxs_lookup()[iq3_pattern(&a4, &IQ3XXS_LEVELS)] as u8;
            a4.copy_from_slice(&abs[4..8]);
            let gi2 = iq3xxs_lookup()[iq3_pattern(&a4, &IQ3XXS_LEVELS)] as u8;
            qs[g * 8 + 2 * l] = gi1;
            qs[g * 8 + 2 * l + 1] = gi2;
            let (_, si) = iq2_signs(&vals);
            sign_idx[l] = si;
        }
        let mut aux = qscl << 28;
        for l in 0..4 {
            aux |= (sign_idx[l] as u32) << (7 * l);
        }
        ss[g * 4..g * 4 + 4].copy_from_slice(&aux.to_le_bytes());
    }
    push_f16(out, d);
    out.extend_from_slice(&qs);
    out.extend_from_slice(&ss);
    Ok(())
}

fn enc_iq3_s(x: &[f32], out: &mut Vec<u8>) -> Result<()> {
    let mut max_abs = 0.0f32;
    for &v in x {
        max_abs = max_abs.max(v.abs());
    }
    // db = d * (1 + 2q), q <= 15; grid max 15.
    let d = if max_abs > 0.0 { h16(max_abs / (15.0 * 31.0)) } else { 0.0 };
    let mut qs = [0u8; 64];
    let mut qh = [0u8; 8];
    let mut signs = [0u8; 32];
    let mut scales = [0u8; 4];
    for pair in 0..4 {
        for sub in 0..2 {
            let g = pair * 2 + sub;
            let mut max_g = 0.0f32;
            for &v in &x[g * 32..g * 32 + 32] {
                max_g = max_g.max(v.abs());
            }
            let qscl = if d > 0.0 {
                ((((max_g / 15.0) / d) - 1.0) / 2.0).round().clamp(0.0, 15.0) as u8
            } else { 0 };
            if sub == 0 {
                scales[pair] = qscl;
            } else {
                scales[pair] |= qscl << 4;
            }
            let db = d * (1.0 + 2.0 * qscl as f32);
            let mut sign_mask = [0u8; 4];
            for l in 0..4 {
                let mut vals = [0f32; 8];
                let mut abs = [0f32; 8];
                for j in 0..8 {
                    vals[j] = x[g * 32 + l * 8 + j];
                    abs[j] = if db > 0.0 { vals[j].abs() / db } else { 0.0 };
                }
                let mut a4 = [0f32; 4];
                a4.copy_from_slice(&abs[0..4]);
                let gi1 = iq3s_lookup()[iq3_pattern(&a4, &IQ3S_LEVELS)];
                a4.copy_from_slice(&abs[4..8]);
                let gi2 = iq3s_lookup()[iq3_pattern(&a4, &IQ3S_LEVELS)];
                qs[g * 8 + 2 * l] = (gi1 & 0xff) as u8;
                qs[g * 8 + 2 * l + 1] = (gi2 & 0xff) as u8;
                if (gi1 >> 8) & 1 != 0 {
                    qh[g] |= 1 << (2 * l);
                }
                if (gi2 >> 8) & 1 != 0 {
                    qh[g] |= 1 << (2 * l + 1);
                }
                for (j, &v) in vals.iter().enumerate() {
                    if v < 0.0 {
                        sign_mask[l] |= 1 << j;
                    }
                }
            }
            for l in 0..4 {
                signs[g * 4 + l] = sign_mask[l];
            }
        }
    }
    push_f16(out, d);
    out.extend_from_slice(&qs);
    out.extend_from_slice(&qh);
    out.extend_from_slice(&signs);
    out.extend_from_slice(&scales);
    Ok(())
}

fn iq1_scale_q(max_g: f32, d: f32) -> u8 {
    if d > 0.0 && max_g > 0.0 {
        (((max_g / 1.125 / d) - 1.0) / 2.0).round().clamp(0.0, 7.0) as u8
    } else {
        0
    }
}

/// Encode one 8-value IQ1 group; returns (grid index, delta negative?).
fn iq1_group(vals: &[f32; 8], dl: f32) -> (usize, bool) {
    let mut sum = 0f32;
    for &v in vals {
        sum += v;
    }
    let neg = sum < 0.0;
    let delta = if neg { -0.125f32 } else { 0.125f32 };
    let mut target = [0f32; 8];
    let mut abs = [0f32; 8];
    for j in 0..8 {
        target[j] = if dl > 0.0 { vals[j] / dl - delta } else { 0.0 };
        abs[j] = target[j];
    }
    let p = iq1_pattern(&abs);
    (iq1_lookup()[p] as usize, neg)
}

fn enc_iq1_s(x: &[f32], out: &mut Vec<u8>) -> Result<()> {
    let mut max_abs = 0.0f32;
    for &v in x {
        max_abs = max_abs.max(v.abs());
    }
    // dl = d * (2q+1), q <= 7; grid + delta max 1.125.
    let d = if max_abs > 0.0 { h16(max_abs / (1.125 * 15.0)) } else { 0.0 };
    let mut qs = [0u8; 32];
    let mut qh = [0u16; 8];
    for g in 0..8 {
        let mut max_g = 0.0f32;
        for &v in &x[g * 32..g * 32 + 32] {
            max_g = max_g.max(v.abs());
        }
        let q = iq1_scale_q(max_g, d);
        let dl = d * (2.0 * q as f32 + 1.0);
        let mut h = (q as u16) << 12;
        for l in 0..4 {
            let mut vals = [0f32; 8];
            for j in 0..8 {
                vals[j] = x[g * 32 + l * 8 + j];
            }
            let (gi, neg) = iq1_group(&vals, dl);
            qs[g * 4 + l] = (gi & 0xff) as u8;
            h |= (((gi >> 8) & 7) as u16) << (3 * l);
            if neg {
                h |= 0x8000;
            }
        }
        qh[g] = h;
    }
    push_f16(out, d);
    out.extend_from_slice(&qs);
    for h in qh {
        out.extend_from_slice(&h.to_le_bytes());
    }
    Ok(())
}

fn enc_iq1_m(x: &[f32], out: &mut Vec<u8>) -> Result<()> {
    let mut max_abs = 0.0f32;
    for &v in x {
        max_abs = max_abs.max(v.abs());
    }
    let d = if max_abs > 0.0 { h16(max_abs / (1.125 * 15.0)) } else { 0.0 };
    let dbits = f32_to_half(if max_abs > 0.0 { max_abs / (1.125 * 15.0) } else { 0.0 });
    let mut sc = [0u16; 4];
    // scatter the fp16 scale bits into the top nibbles of the four scale words
    for i in 0..4 {
        sc[i] = ((dbits >> (4 * i)) & 0x000f) << 12;
    }
    let mut qs = [0u8; 32];
    let mut qh = [0u8; 16];
    for g in 0..8 {
        let mut max1 = 0.0f32;
        let mut max2 = 0.0f32;
        for &v in &x[g * 32..g * 32 + 16] {
            max1 = max1.max(v.abs());
        }
        for &v in &x[g * 32 + 16..g * 32 + 32] {
            max2 = max2.max(v.abs());
        }
        let q1 = iq1_scale_q(max1, d);
        let q2 = iq1_scale_q(max2, d);
        let dl1 = d * (2.0 * q1 as f32 + 1.0);
        let dl2 = d * (2.0 * q2 as f32 + 1.0);
        let sh = 6 * (g % 2);
        sc[g / 2] |= (q1 as u16) << sh;
        sc[g / 2] |= (q2 as u16) << (sh + 3);
        let mut h0 = 0u8;
        let mut h1 = 0u8;
        for l in 0..4 {
            let dl = if l < 2 { dl1 } else { dl2 };
            let mut vals = [0f32; 8];
            for j in 0..8 {
                vals[j] = x[g * 32 + l * 8 + j];
            }
            let (gi, neg) = iq1_group(&vals, dl);
            qs[g * 4 + l] = (gi & 0xff) as u8;
            let hi = ((gi >> 8) & 7) as u8;
            match l {
                0 => {
                    h0 |= hi;
                    if neg { h0 |= 0x08; }
                }
                1 => {
                    h0 |= hi << 4;
                    if neg { h0 |= 0x80; }
                }
                2 => {
                    h1 |= hi;
                    if neg { h1 |= 0x08; }
                }
                _ => {
                    h1 |= hi << 4;
                    if neg { h1 |= 0x80; }
                }
            }
        }
        qh[g * 2] = h0;
        qh[g * 2 + 1] = h1;
    }
    out.extend_from_slice(&qs);
    out.extend_from_slice(&qh);
    for v in sc {
        out.extend_from_slice(&v.to_le_bytes());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepts_all_documented_quant_names() {
        for name in [
            "F32", "F16", "BF16", "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0", "Q2_K", "Q3_K_S",
            "Q3_K_M", "Q3_K_L", "Q4_K_S", "Q4_K_M", "Q5_K_S", "Q5_K_M", "Q6_K", "IQ1_S",
            "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_X", "IQ3_XXS", "IQ3_S", "IQ4_XS", "IQ4_NL",
        ] {
            assert!(QuantType::parse(name).is_ok(), "parse {name}");
        }
        assert_eq!(QuantType::parse("q4_k").unwrap(), QuantType::Q4_K_M);
        assert_eq!(QuantType::parse("IQ2_X").unwrap(), QuantType::IQ2_XS);
        assert!(QuantType::parse("NOPE").is_err());
    }

    #[test]
    fn quantized_sizes_match_block_layout() {
        for ty in [
            GgmlType::F32, GgmlType::F16, GgmlType::BF16, GgmlType::Q4_0, GgmlType::Q4_1,
            GgmlType::Q5_0, GgmlType::Q5_1, GgmlType::Q8_0, GgmlType::Q2_K, GgmlType::Q3_K,
            GgmlType::Q4_K, GgmlType::Q5_K, GgmlType::Q6_K, GgmlType::IQ2_XXS,
            GgmlType::IQ2_XS, GgmlType::IQ3_XXS, GgmlType::IQ1_S, GgmlType::IQ4_NL,
            GgmlType::IQ3_S, GgmlType::IQ4_XS, GgmlType::IQ1_M,
        ] {
            let bs = ty.block_size();
            let n = (256 / bs) * bs;
            let x: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.017).sin()).collect();
            let out = quantize(&x, n, ty).unwrap();
            assert_eq!(out.len(), byte_size(n, ty).unwrap(), "{}", ty.name());
        }
    }

    #[test]
    fn preset_tensor_selection() {
        let q = QuantType::Q4_K_M;
        assert_eq!(q.tensor_type("blk.0.attn_v.weight", 2), GgmlType::Q6_K);
        assert_eq!(q.tensor_type("blk.0.ffn_down.weight", 2), GgmlType::Q6_K);
        assert_eq!(q.tensor_type("output.weight", 2), GgmlType::Q6_K);
        assert_eq!(q.tensor_type("blk.0.attn_q.weight", 2), GgmlType::Q4_K);
        assert_eq!(q.tensor_type("blk.0.attn_norm.weight", 1), GgmlType::F32);
        assert_eq!(QuantType::Q3_K_L.tensor_type("blk.0.attn_v.weight", 2), GgmlType::Q5_K);
        assert_eq!(QuantType::Q4_0.tensor_type("blk.0.attn_q.weight", 2), GgmlType::Q4_0);
        assert_eq!(QuantType::Q4_0.tensor_type("blk.0.attn_norm.weight", 1), GgmlType::F32);
    }
}
