//! Flat MLP with hand-written backpropagation.
//!
//! This is the "static graph / llm.c" path: all parameters live in one flat
//! `Vec<f32>`, the forward pass is a few tight loops, and backprop is written
//! out explicitly.  No `Rc<RefCell<_>>` in the hot loop, no allocation per
//! sample (a reusable `Scratch` is passed in).
//!
//! Layout of `params` / `grads` (one contiguous vector for the whole net):
//! for each layer, `out*in` weights in row-major order, then `out` biases.
//!
//! Activations: `tanh` on every hidden layer, linear output layer.  Loss: MSE
//! averaged over output dimensions and then over samples.

use crate::dataset::Dataset;
use crate::error::{Error, Result};
use crate::kernels;
use crate::kernels::par_threads;
use crate::rng::Rng;

/// Fast, accurate-enough float tanh for the CPU hot path.
///
/// glibc's `tanhf` is vectorized, musl's is not; this form uses `exp2f`
/// (which musl implements efficiently) and keeps the absolute error within
/// ~1.2e-7 for f32.  CUDA keeps the hardware `tanhf`; the difference is far
/// below training noise.
#[inline]
fn tanh_f32(x: f32) -> f32 {
    const LOG2_E: f32 = std::f32::consts::LOG2_E;
    let s = x.abs();
    let e = (-2.0 * s * LOG2_E).exp2();
    let r = (1.0 - e) / (1.0 + e);
    r.copysign(x)
}

#[derive(Clone, Debug)]
pub struct Layer {
    pub in_dim: usize,
    pub out_dim: usize,
    pub w_off: usize,
    pub b_off: usize,
}

#[derive(Clone, Debug)]
pub struct Mlp {
    pub sizes: Vec<usize>,
    pub params: Vec<f32>,
    pub grads: Vec<f32>,
    /// Momentum buffers (master / local trainer owns these).
    pub momentum: Vec<f32>,
    pub layers: Vec<Layer>,
}

/// Reusable forward/backward working memory.  One per thread.
pub struct Scratch {
    acts: Vec<f32>,
    offs: Vec<usize>,
    delta_a: Vec<f32>,
    delta_b: Vec<f32>,
}

impl Scratch {
    pub fn new(net: &Mlp) -> Self {
        let mut offs = Vec::with_capacity(net.sizes.len());
        let mut total = 0usize;
        for &s in &net.sizes {
            offs.push(total);
            total += s;
        }
        let max_dim = *net.sizes.iter().max().unwrap_or(&1);
        Scratch {
            acts: vec![0.0; total],
            offs,
            delta_a: vec![0.0; max_dim],
            delta_b: vec![0.0; max_dim],
        }
    }
}

struct Layout {
    layers: Vec<Layer>,
    total: usize,
}

fn layout(sizes: &[usize]) -> Result<Layout> {
    if sizes.len() < 2 {
        return Err(Error::msg("MLP 至少需要输入层和输出层"));
    }
    if sizes.contains(&0) {
        return Err(Error::msg("MLP 每一维必须大于 0"));
    }
    if sizes.iter().any(|&s| s > 1_000_000) {
        return Err(Error::msg("MLP 维度超过上限"));
    }
    let mut layers = Vec::with_capacity(sizes.len() - 1);
    let mut total = 0usize;
    for w in sizes.windows(2) {
        let (i, o) = (w[0], w[1]);
        let w_off = total;
        let b_off = w_off + i * o;
        total = b_off + o;
        layers.push(Layer {
            in_dim: i,
            out_dim: o,
            w_off,
            b_off,
        });
    }
    Ok(Layout { layers, total })
}

impl Mlp {
    pub fn new(sizes: &[usize], rng: &mut Rng) -> Result<Self> {
        let lay = layout(sizes)?;
        let mut params = vec![0.0f32; lay.total];
        for l in &lay.layers {
            // Glorot-uniform: sqrt(6 / (fan_in + fan_out)).
            let limit = (6.0f32 / (l.in_dim + l.out_dim) as f32).sqrt();
            for k in 0..l.in_dim * l.out_dim {
                params[l.w_off + k] = rng.range_f32(-limit, limit);
            }
            // Biases start at zero (already initialised).
        }
        Ok(Mlp {
            sizes: sizes.to_vec(),
            params,
            grads: vec![0.0; lay.total],
            momentum: vec![0.0; lay.total],
            layers: lay.layers,
        })
    }

    /// Rebuild a net from sizes + flat params (worker path).  Grad/momentum
    /// buffers are allocated but unused.
    pub fn from_params(sizes: &[usize], params: Vec<f32>) -> Result<Self> {
        let lay = layout(sizes)?;
        if params.len() != lay.total {
            return Err(Error::msg(format!(
                "参数数量 {} != 结构所需 {}",
                params.len(),
                lay.total
            )));
        }
        Ok(Mlp {
            sizes: sizes.to_vec(),
            params,
            grads: vec![0.0; lay.total],
            momentum: vec![0.0; lay.total],
            layers: lay.layers,
        })
    }

    pub fn param_count(&self) -> usize {
        self.params.len()
    }

    pub fn zero_grads(&mut self) {
        self.grads.iter_mut().for_each(|g| *g = 0.0);
    }

    pub fn validate_input(&self, x: &[f32]) -> Result<()> {
        if x.len() != self.sizes[0] {
            return Err(Error::msg(format!(
                "输入维度 {} != 网络输入维度 {}",
                x.len(),
                self.sizes[0]
            )));
        }
        Ok(())
    }

    #[allow(clippy::needless_range_loop)]
    pub fn forward(&self, x: &[f32]) -> Vec<f32> {
        assert_eq!(x.len(), self.sizes[0], "input dimension");
        let mut cur = x.to_vec();
        let mut next = Vec::with_capacity(self.sizes[1]);
        let last = self.layers.len() - 1;
        for (li, l) in self.layers.iter().enumerate() {
            next.clear();
            next.resize(l.out_dim, 0.0f32);
            for i in 0..l.out_dim {
                let row = &self.params[l.w_off + i * l.in_dim..l.w_off + (i + 1) * l.in_dim];
                let z = self.params[l.b_off + i] + kernels::dot(row, &cur);
                next[i] = if li == last { z } else { tanh_f32(z) };
            }
            std::mem::swap(&mut cur, &mut next);
        }
        cur
    }

    /// Accumulate the gradient of one sample into `g`; returns that sample's
    /// MSE contribution (mean over outputs).
    #[allow(clippy::needless_range_loop)]
    pub fn backward_sample(&self, x: &[f32], y: &[f32], g: &mut [f32], sc: &mut Scratch) -> f32 {
        debug_assert_eq!(x.len(), self.sizes[0]);
        debug_assert_eq!(y.len(), self.sizes[self.sizes.len() - 1]);
        debug_assert_eq!(g.len(), self.params.len());
        debug_assert_eq!(sc.acts.len(), self.sizes.iter().sum::<usize>());

        let last = self.layers.len() - 1;
        sc.acts[..x.len()].copy_from_slice(x);
        for (li, l) in self.layers.iter().enumerate() {
            let in_off = sc.offs[li];
            let out_off = sc.offs[li + 1];
            for i in 0..l.out_dim {
                let row = &self.params[l.w_off + i * l.in_dim..l.w_off + (i + 1) * l.in_dim];
                let z = self.params[l.b_off + i] + kernels::dot(row, &sc.acts[in_off..in_off + l.in_dim]);
                sc.acts[out_off + i] = if li == last { z } else { tanh_f32(z) };
            }
        }

        let out_dim = self.sizes[self.sizes.len() - 1];
        let out_off = sc.offs[last + 1];
        let inv_m = 1.0f32 / out_dim as f32;
        let mut loss = 0.0f32;
        {
            let Scratch { acts, delta_a, .. } = sc;
            for i in 0..out_dim {
                let d = acts[out_off + i] - y[i];
                loss += d * d * inv_m;
                delta_a[i] = 2.0 * d * inv_m;
            }
        }

        // Backprop layer by layer.  `delta_a[..out_dim]` is dL/dz for layer li.
        // Layer dims shrink towards the input, so delta_b is large enough.
        let mut cur_out = out_dim;
        for li in (0..=last).rev() {
            let l = &self.layers[li];
            let in_off = sc.offs[li];
            for i in 0..l.out_dim {
                let d = sc.delta_a[i];
                if d == 0.0 {
                    continue;
                }
                let wbase = l.w_off + i * l.in_dim;
                kernels::scaled_add(
                    &mut g[wbase..wbase + l.in_dim],
                    d,
                    &sc.acts[in_off..in_off + l.in_dim],
                );
                g[l.b_off + i] += d;
            }
            if li == 0 {
                break;
            }
            let prev_dim = l.in_dim;
            // dL/d(prev activation) = W^T dL/dz, then tanh'(prev act).
            {
                let Scratch {
                    acts,
                    delta_a,
                    delta_b,
                    ..
                } = sc;
                kernels::gemv_t_row(
                    &self.params[l.w_off..l.w_off + l.out_dim * l.in_dim],
                    &delta_a[..cur_out],
                    cur_out,
                    l.in_dim,
                    &mut delta_b[..prev_dim],
                );
                for j in 0..prev_dim {
                    let a = acts[in_off + j];
                    delta_b[j] *= 1.0 - a * a;
                }
                sc.delta_a[..prev_dim].copy_from_slice(&sc.delta_b[..prev_dim]);
            }
            cur_out = prev_dim;
        }
        loss
    }

    /// SGD + momentum (+ decoupled-ish L2 via weight decay added to the grad).
    /// `scale` multiplies the accumulated gradient (usually `1 / sample_count`).
    pub fn step(&mut self, lr: f32, momentum: f32, weight_decay: f32, scale: f32) {
        let n = self.params.len();
        let nt = par_threads().min(n);
        if nt > 1 && n >= 4096 {
            let c = n.div_ceil(nt);
            {
                let mut pi = self.params.chunks_mut(c);
                let mut mi = self.momentum.chunks_mut(c);
                let mut gi = self.grads.chunks(c);
                std::thread::scope(|s| {
                    while let (Some(pc), Some(mc), Some(gc)) = (pi.next(), mi.next(), gi.next()) {
                        s.spawn(move || {
                            for i in 0..pc.len() {
                                let g = gc[i] * scale + weight_decay * pc[i];
                                mc[i] = momentum * mc[i] + g;
                                pc[i] -= lr * mc[i];
                            }
                        });
                    }
                });
            }
        } else {
            for i in 0..n {
                let g = self.grads[i] * scale + weight_decay * self.params[i];
                self.momentum[i] = momentum * self.momentum[i] + g;
                self.params[i] -= lr * self.momentum[i];
            }
        }
    }

    pub fn load_grads(&mut self, grads: &[f32]) {
        debug_assert_eq!(grads.len(), self.grads.len());
        self.grads.copy_from_slice(grads);
    }

    pub fn digest(&self) -> u32 {
        crate::crc::crc_f32s(&self.params)
    }
}

/// Gradient sum over a packed sample shard.  `samples` is
/// `count * (feat_dim + target_dim)` row-major with features then targets.
/// Splits the work over `lanes` scoped threads; returns `(grad_sum, loss_sum,
/// count)`.
pub fn compute_shard(
    net: &Mlp,
    samples: &[f32],
    feat_dim: usize,
    target_dim: usize,
    count: usize,
    lanes: usize,
) -> Result<(Vec<f32>, f64, usize)> {
    if feat_dim == 0 || target_dim == 0 {
        return Err(Error::msg("compute_shard: 维度为 0"));
    }
    if feat_dim != net.sizes[0] || target_dim != net.sizes[net.sizes.len() - 1] {
        return Err(Error::msg(format!(
            "compute_shard: 数据维度 ({feat_dim},{target_dim}) 与网络 ({},{}) 不符",
            net.sizes[0],
            net.sizes[net.sizes.len() - 1]
        )));
    }
    let stride = feat_dim
        .checked_add(target_dim)
        .ok_or_else(|| Error::msg("compute_shard: 维度溢出"))?;
    if count == 0 {
        return Err(Error::msg("compute_shard: 空 shard"));
    }
    let expected = count
        .checked_mul(stride)
        .ok_or_else(|| Error::msg("compute_shard: 样本数溢出"))?;
    if samples.len() != expected {
        return Err(Error::msg(format!(
            "compute_shard: 样本缓冲区 {} != count {} * stride {}",
            samples.len(),
            count,
            stride
        )));
    }
    let lanes = lanes.max(1).min(count);
    let nparams = net.params.len();
    if lanes == 1 {
        let mut g = vec![0.0f32; nparams];
        let mut loss = 0.0f64;
        let mut sc = Scratch::new(net);
        for i in 0..count {
            let base = i * stride;
            let x = &samples[base..base + feat_dim];
            let y = &samples[base + feat_dim..base + stride];
            loss += net.backward_sample(x, y, &mut g, &mut sc) as f64;
        }
        return Ok((g, loss, count));
    }

    let mut results: Vec<(Vec<f32>, f64, usize)> = Vec::with_capacity(lanes);
    let chunk = count.div_ceil(lanes);
    std::thread::scope(|scope| -> Result<()> {
        let mut handles = Vec::with_capacity(lanes);
        for lane in 0..lanes {
            let start = lane * chunk;
            let end = ((lane + 1) * chunk).min(count);
            if start >= end {
                continue;
            }
            handles.push(
                std::thread::Builder::new()
                    .name("mf-shard".into())
                    .stack_size(256 * 1024)
                    .spawn_scoped(scope, move || {
                        let mut g = vec![0.0f32; nparams];
                        let mut loss = 0.0f64;
                        let mut sc = Scratch::new(net);
                        for i in start..end {
                            let base = i * stride;
                            let x = &samples[base..base + feat_dim];
                            let y = &samples[base + feat_dim..base + stride];
                            loss += net.backward_sample(x, y, &mut g, &mut sc) as f64;
                        }
                        (g, loss, end - start)
                    })
                    .map_err(|e| Error::msg(format!("创建计算线程失败: {e}")))?,
            );
        }
        for h in handles {
            let r = h
                .join()
                .map_err(|_| Error::msg("compute_shard: 计算线程 panic"))?;
            results.push(r);
        }
        Ok(())
    })?;

    let mut g = vec![0.0f32; nparams];
    let mut loss = 0.0f64;
    let mut got = 0usize;
    for (gi, li, ci) in results {
        for (a, b) in g.iter_mut().zip(gi.iter()) {
            *a += *b;
        }
        loss += li;
        got += ci;
    }
    Ok((g, loss, got))
}

/// Convenience for local training: compute gradients for a list of sample ids.
pub fn compute_indices(
    net: &Mlp,
    ds: &Dataset,
    indices: &[usize],
    lanes: usize,
) -> Result<(Vec<f32>, f64, usize)> {
    let packed = ds.pack_indices(indices);
    compute_shard(
        net,
        &packed,
        ds.feature_dim,
        ds.target_dim,
        indices.len(),
        lanes,
    )
}

#[derive(Clone, Debug)]
pub struct Metrics {
    pub loss: f32,
    pub accuracy: f32,
    pub count: usize,
    pub per_output_mae: Vec<f32>,
}

/// Full-dataset evaluation (MSE + accuracy).  Accuracy is argmax for one-hot
/// targets and sign agreement for scalar targets.
pub fn evaluate(net: &Mlp, ds: &Dataset) -> Metrics {
    let mut preds = Vec::with_capacity(ds.count * ds.target_dim);
    for i in 0..ds.count {
        let (x, _) = ds.sample(i);
        preds.extend_from_slice(&net.forward(x));
    }
    metrics_from_predictions(ds, &preds)
}

/// Compute metrics from a row-major `count * target_dim` prediction buffer.
/// Used by both the CPU path and the CUDA prediction kernel.
pub fn metrics_from_predictions(ds: &Dataset, preds: &[f32]) -> Metrics {
    let out_dim = ds.target_dim;
    assert_eq!(
        preds.len(),
        ds.count * out_dim,
        "prediction buffer must be count * target_dim"
    );
    let binary01 = out_dim == 1 && ds.targets.iter().all(|&v| v == 0.0 || v == 1.0);
    let mut sq = 0.0f64;
    let mut correct = 0usize;
    let mut mae = vec![0.0f64; out_dim];
    for i in 0..ds.count {
        let (_, y) = ds.sample(i);
        let p = &preds[i * out_dim..(i + 1) * out_dim];
        for k in 0..out_dim {
            let d = (p[k] - y[k]) as f64;
            sq += d * d;
            mae[k] += d.abs();
        }
        if out_dim == 1 {
            let (want, got) = if binary01 {
                (
                    if y[0] >= 0.5 { 1u8 } else { 0u8 },
                    if p[0] >= 0.5 { 1u8 } else { 0u8 },
                )
            } else {
                (
                    if y[0] >= 0.0 { 1u8 } else { 0u8 },
                    if p[0] >= 0.0 { 1u8 } else { 0u8 },
                )
            };
            if want == got {
                correct += 1;
            }
        } else {
            let pa = argmax(p);
            let ya = argmax(y);
            if pa == ya {
                correct += 1;
            }
        }
    }
    let n = ds.count as f64;
    Metrics {
        loss: (sq / (n * out_dim as f64)) as f32,
        accuracy: correct as f32 / ds.count as f32,
        count: ds.count,
        per_output_mae: mae.iter().map(|v| (*v / n) as f32).collect(),
    }
}

fn argmax(v: &[f32]) -> usize {
    let mut best = 0;
    for i in 1..v.len() {
        if v[i] > v[best] {
            best = i;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    fn toy_net() -> Mlp {
        let mut rng = Rng::new(3);
        Mlp::new(&[2, 3, 1], &mut rng).unwrap()
    }

    #[test]
    fn forward_shape_and_determinism() {
        let net = toy_net();
        let a = net.forward(&[0.1, -0.2]);
        let b = net.forward(&[0.1, -0.2]);
        assert_eq!(a, b);
        assert_eq!(a.len(), 1);
        assert!(a[0].is_finite());
    }

    #[test]
    fn analytic_gradient_matches_finite_difference() {
        let mut rng = Rng::new(11);
        let mut net = Mlp::new(&[2, 3, 2], &mut rng).unwrap();
        // Use a deterministic, non-degenerate weight vector.
        for (i, p) in net.params.iter_mut().enumerate() {
            *p = ((i as f32) * 0.37).sin() * 0.8 + 0.05;
        }
        let x = [0.3f32, -0.7];
        let y = [0.5f32, -0.2];
        let mut g = vec![0.0f32; net.params.len()];
        let mut sc = Scratch::new(&net);
        let loss = net.backward_sample(&x, &y, &mut g, &mut sc);
        assert!(loss > 0.0);

        let eps = 1e-3f32;
        for i in 0..net.params.len() {
            let orig = net.params[i];
            net.params[i] = orig + eps;
            let lp = mse(&net, &x, &y);
            net.params[i] = orig - eps;
            let lm = mse(&net, &x, &y);
            net.params[i] = orig;
            let numeric = (lp - lm) / (2.0 * eps);
            let analytic = g[i];
            let tol = 2e-2 * (1.0 + numeric.abs());
            assert!(
                (numeric - analytic).abs() <= tol,
                "param {i}: analytic {analytic}, numeric {numeric}"
            );
        }
    }

    fn mse(net: &Mlp, x: &[f32], y: &[f32]) -> f32 {
        let p = net.forward(x);
        p.iter()
            .zip(y.iter())
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f32>()
            / y.len() as f32
    }

    #[test]
    fn shard_equals_single_lane() {
        let net = toy_net();
        let samples = vec![0.0, 0.0, -1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, -1.0];
        let (g1, l1, c1) = compute_shard(&net, &samples, 2, 1, 4, 1).unwrap();
        let (g4, l4, c4) = compute_shard(&net, &samples, 2, 1, 4, 4).unwrap();
        assert_eq!(c1, 4);
        assert_eq!(c4, 4);
        assert!((l1 - l4).abs() < 1e-6);
        for (a, b) in g1.iter().zip(g4.iter()) {
            assert!((a - b).abs() < 1e-5, "{a} vs {b}");
        }
    }

    #[test]
    fn training_reduces_loss() {
        let mut rng = Rng::new(5);
        let mut net = Mlp::new(&[2, 8, 1], &mut rng).unwrap();
        let data = [
            ([0.0f32, 0.0], -1.0f32),
            ([0.0, 1.0], 1.0),
            ([1.0, 0.0], 1.0),
            ([1.0, 1.0], -1.0),
        ];
        let packed: Vec<f32> = data
            .iter()
            .flat_map(|(x, y)| vec![x[0], x[1], *y])
            .collect();
        let mut first = 0.0;
        for step in 0..2000 {
            net.zero_grads();
            let (g, loss, _) = compute_shard(&net, &packed, 2, 1, 4, 2).unwrap();
            net.load_grads(&g);
            net.step(0.2, 0.9, 0.0, 1.0 / 4.0);
            if step == 0 {
                first = loss as f32 / 4.0;
            }
        }
        let last = compute_shard(&net, &packed, 2, 1, 4, 1).unwrap().1 as f32 / 4.0;
        assert!(last < first * 0.2, "loss did not drop: {first} -> {last}");
    }
}
