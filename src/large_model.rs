//! Large-model shape/memory planning (500B-class) for microforge.
//!
//! This module is intentionally a *planner*: a 500B model cannot be trained on
//! one 48GB GPU (or one 1TB-RAM machine), so the useful thing is to derive the
//! real shape and compute the per-rank memory budget for ZeRO/TP/PP setups.
//!
//! The activation coefficient is calibrated against the measured 1.7B
//! resident path on W7900D (~168 KiB per token per layer at d=2048, which
//! matches the ~22GB of cached activations at batch16/seq256/32 layers).

use crate::error::{Error, Result};

/// Options for `lm-plan`.
#[derive(Clone, Debug)]
pub struct PlanOptions {
    pub target: usize,
    pub vocab: usize,
    pub world: usize,
    pub tp: usize,
    pub pp: usize,
    /// ZeRO stage 0..3: 0 = plain DP, 1 = optimizer shard, 2 = grad+opt shard,
    /// 3 = param+grad+opt shard.
    pub zero: u8,
    pub batch: usize,
    pub seq: usize,
    pub gpu_mem_gb: f64,
}

#[derive(Clone, Debug)]
pub struct Plan {
    pub target: usize,
    pub d: usize,
    pub heads: usize,
    pub layers: usize,
    pub d_ff: usize,
    pub actual: usize,
    pub dp: usize,
    pub state_gb: f64,
    pub act_gb: f64,
    pub total_gb: f64,
    pub fits: bool,
    pub util: f64,
}

pub fn plan(o: &PlanOptions) -> Result<Plan> {
    if o.target == 0 || o.vocab == 0 || o.world == 0 || o.tp == 0 || o.pp == 0 {
        return Err(Error::msg("target/vocab/world/tp/pp 必须 > 0"));
    }
    if o.zero > 3 {
        return Err(Error::msg("zero 必须在 0..=3"));
    }
    let units = o.tp.checked_mul(o.pp).ok_or_else(|| Error::msg("tp*pp 溢出"))?;
    if o.world % units != 0 {
        return Err(Error::msg(format!(
            "world-size {} 必须能被 tp*pp = {} 整除",
            o.world, units
        )));
    }
    if o.batch == 0 || o.seq == 0 {
        return Err(Error::msg("batch/seq 必须 > 0"));
    }
    let (d, heads, layers, d_ff, actual) = crate::text_train::derive_config(o.vocab, o.target);
    let dp = o.world / units;
    let tp_pp = units as f64;
    let dpf = dp as f64;
    let inv_dp = 1.0 / dpf;
    let p = actual as f64;

    // Per-parameter bytes in the current resident design:
    //   BF16 weight copy 2, F32 master 4, F32 grad 4, BF16 Adam m/v 4.
    // ZeRO-3 shards params+grads+optimizer; ZeRO-2 shards grads+optimizer;
    // ZeRO-1 shards optimizer/master state only.  TP and PP split the model
    // itself; DP/ZeRO shards are independent of the TP/PP split.
    let (p_div, g_div, o_div) = match o.zero {
        0 => (1.0, 1.0, 1.0),
        1 => (1.0, 1.0, inv_dp),
        2 => (1.0, inv_dp, inv_dp),
        _ => (inv_dp, inv_dp, inv_dp),
    };
    let state_bytes = ((2.0 + 4.0) * p * p_div + 4.0 * p * g_div + 4.0 * p * o_div) / tp_pp;

    // Rough activation model: calibration from the 1.7B resident run.
    // It scales linearly with d; the batch*seq product is the local token
    // count and TP splits head/FFN activations.  PP exposes only the stage's
    // layers at a time (activation checkpointing is NOT assumed).
    let act_bytes_per_token_layer = 168.0 * 1024.0 * (d as f64 / 2048.0);
    let stage_layers = (layers as f64 / o.pp as f64).ceil();
    let act_bytes = (o.batch * o.seq) as f64 * stage_layers * act_bytes_per_token_layer / o.tp as f64;

    let state_gb = state_bytes / 1e9;
    let act_gb = act_bytes / 1e9;
    let total_gb = state_gb + act_gb;
    let util = total_gb / o.gpu_mem_gb;
    let fits = total_gb <= o.gpu_mem_gb * 0.90;
    Ok(Plan {
        target: o.target, d, heads, layers, d_ff, actual, dp,
        state_gb, act_gb, total_gb, fits, util,
    })
}

pub fn format_plan(o: &PlanOptions) -> Result<String> {
    let p = plan(o)?;
    let mut s = String::new();
    s.push_str(&format!(
        "目标参数量 {} → 实际约 {:.3}B（d_model={} / heads={} / layers={} / d_ff={}）\n",
        format_count(o.target), p.actual as f64 / 1e9, p.d, p.heads, p.layers, p.d_ff
    ));
    s.push_str(&format!(
        "并行: world={} dp={} tp={} pp={} ZeRO-{} batch={} seq={}\n",
        o.world, p.dp, o.tp, o.pp, o.zero, o.batch, o.seq
    ));
    s.push_str(&format!(
        "每卡训练状态: {:.2} GB（权重/梯度/Adam 分片后）\n每卡激活估算: {:.2} GB（未启用 activation checkpointing）\n每卡合计: {:.2} GB / 可用 {:.1} GB（{:.0}%，{}）\n",
        p.state_gb, p.act_gb, p.total_gb, o.gpu_mem_gb, p.util * 100.0,
        if p.fits { "可放入" } else { "放不下" }
    ));
    if !p.fits {
        // Minimum extra world-size factor needed for the state+activation
        // budget at this tp/pp/zero setting.
        let need = (p.total_gb / (o.gpu_mem_gb * 0.90)).ceil();
        let base = (o.tp * o.pp) as f64;
        let new_world = (base * (p.dp as f64 * need)).ceil() as usize;
        s.push_str(&format!(
            "当前配置放不下；按当前 tp/pp/zero 近似需要 world-size ≈ {}（每卡约 {:.3} 份当前负载）。\n",
            new_world, need
        ));
    }
    s.push_str("注意: 激活为按 1.7B 实机校准的粗略估算；500B 级训练还需要多机多卡 + ZeRO-3/TP/PP + activation checkpointing，单机 48GB 不可能。\n");
    Ok(s)
}

fn format_count(n: usize) -> String {
    if n >= 1_000_000_000 {
        format!("{:.1}B", n as f64 / 1e9)
    } else if n >= 1_000_000 {
        format!("{:.1}M", n as f64 / 1e6)
    } else if n >= 1_000 {
        format!("{:.1}K", n as f64 / 1e3)
    } else {
        n.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn base() -> PlanOptions {
        PlanOptions { target: 500_000_000_000, vocab: 32_000, world: 1024, tp: 8, pp: 8, zero: 3, batch: 1, seq: 4096, gpu_mem_gb: 48.0 }
    }
    #[test]
    fn five_hundred_b_shape() {
        let p = plan(&base()).unwrap();
        assert!(p.actual > 450_000_000_000);
        assert!(p.d >= 8192);
        assert!(p.layers >= 64);
    }
    #[test]
    fn zero3_fits_more_than_zero1() {
        let mut a = base(); a.world = 1024; a.tp = 8; a.pp = 8; a.zero = 3;
        let mut b = a.clone(); b.zero = 1;
        let pa = plan(&a).unwrap(); let pb = plan(&b).unwrap();
        assert!(pa.state_gb < pb.state_gb);
    }
    #[test]
    fn one_gpu_500b_does_not_fit() {
        let mut a = base(); a.world = 1; a.tp = 1; a.pp = 1; a.zero = 0;
        let p = plan(&a).unwrap();
        assert!(!p.fits);
        assert!(p.total_gb > 1_000.0);
    }
}
