//! Local (single-process) training, evaluation, inference and fine-tuning.
//!
//! The same `compute_shard` routine is used by the master and by workers, so
//! local and distributed training are numerically identical for the same
//! sample order.

use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::backend::{Backend, Device};
use crate::checkpoint::Checkpoint;
use crate::dataset::Dataset;
use crate::error::{Error, Result};
use crate::mlp::{metrics_from_predictions, Metrics, Mlp};
use crate::rng::Rng;

#[derive(Clone, Debug)]
pub struct TrainOptions {
    /// `None` with resume/finetune means "use the path stored in the checkpoint".
    pub data: Option<PathBuf>,
    pub ckpt: PathBuf,
    pub hidden: Vec<usize>,
    pub epochs: u64,
    pub lr: f32,
    pub momentum: f32,
    pub weight_decay: f32,
    pub round_samples: usize,
    pub seed: u64,
    pub lanes: usize,
    pub resume: bool,
    pub finetune: bool,
    pub reset_momentum: bool,
    pub save_every: u64,
    pub log_every: u64,
    pub device: Device,
}

impl TrainOptions {
    pub fn validate(&self) -> Result<()> {
        if self.lr <= 0.0 || !self.lr.is_finite() {
            return Err(Error::msg("学习率必须为正的有限数"));
        }
        if !(0.0..1.0).contains(&self.momentum) {
            return Err(Error::msg("momentum 必须在 [0, 1) 内"));
        }
        if self.weight_decay < 0.0 || !self.weight_decay.is_finite() {
            return Err(Error::msg("weight-decay 必须为非负有限数"));
        }
        if self.round_samples == 0 {
            return Err(Error::msg("round-samples 必须大于 0"));
        }
        if self.lanes == 0 {
            return Err(Error::msg("lanes 必须大于 0"));
        }
        if self.save_every == 0 {
            return Err(Error::msg("save-every 必须大于 0"));
        }
        if self.resume && self.finetune {
            return Err(Error::msg("--resume 和 --finetune 不能同时使用"));
        }
        Ok(())
    }
}

/// Train (or resume/fine-tune) and write checkpoints.  `epochs` is the number
/// of *additional* epochs to run.
pub fn train(opts: &TrainOptions) -> Result<()> {
    opts.validate()?;
    let mut rng = Rng::new(opts.seed);
    let loaded: Option<(Checkpoint, PathBuf)> = if opts.resume || opts.finetune {
        if !opts.ckpt.is_file() {
            return Err(Error::msg(format!(
                "检查点 {} 不存在，无法{}",
                opts.ckpt.display(),
                if opts.resume { "续训" } else { "微调" }
            )));
        }
        let ck = Checkpoint::load(&opts.ckpt)?;
        let data_path = match &opts.data {
            Some(p) => p.clone(),
            None => resolve_stored_path(&opts.ckpt, &ck.data_path),
        };
        if !data_path.is_file() {
            return Err(Error::msg(format!(
                "数据集 {} 不存在（检查点里记录的是 {}）",
                data_path.display(),
                ck.data_path
            )));
        }
        if opts.finetune {
            println!(
                "微调: 载入 {} (epoch {}, step {})",
                opts.ckpt.display(),
                ck.epoch,
                ck.step
            );
        } else {
            println!(
                "续训: 载入 {} (epoch {}, step {})",
                opts.ckpt.display(),
                ck.epoch,
                ck.step
            );
        }
        Some((ck, data_path))
    } else {
        match &opts.data {
            Some(p) => {
                if !p.is_file() {
                    return Err(Error::msg(format!("数据集 {} 不存在", p.display())));
                }
                None
            }
            None => return Err(Error::msg("新训练需要 --data 数据集")),
        }
    };

    let data_path = match &loaded {
        Some((_, p)) => p.clone(),
        None => opts.data.clone().unwrap(),
    };
    let ds = Dataset::load(&data_path)?;
    println!("数据集: {}", data_path.display());
    print!("{}", ds.summary());

    let (mut net, start_epoch, mut step, mut best_loss) = match loaded {
        Some((ck, _)) => {
            ck.check_dataset(&ds, opts.finetune)?;
            let mut net = ck.to_mlp()?;
            if opts.reset_momentum {
                net.momentum.iter_mut().for_each(|m| *m = 0.0);
            }
            rng = Rng::from_state(ck.rng_state);
            (net, ck.epoch, ck.step, ck.best_loss)
        }
        None => {
            let mut sizes = Vec::with_capacity(opts.hidden.len() + 2);
            sizes.push(ds.feature_dim);
            sizes.extend_from_slice(&opts.hidden);
            sizes.push(ds.target_dim);
            let net = Mlp::new(&sizes, &mut rng)?;
            println!("网络: {:?}  参数: {}", sizes, net.param_count());
            (net, 0, 0, f32::INFINITY)
        }
    };
    if start_epoch > 0 {
        println!(
            "网络: {:?}  参数: {}  已训练 epoch: {}",
            net.sizes,
            net.param_count(),
            start_epoch
        );
    }

    let mut backend = Backend::new(opts.device, opts.lanes)?;
    println!("计算设备: {}", backend.describe());

    let lr = opts.lr;
    let momentum = opts.momentum;
    let wd = opts.weight_decay;
    let total_epochs = opts.epochs;
    let mut order: Vec<usize> = (0..ds.count).collect();
    let mut last_saved_epoch = start_epoch;

    println!(
        "开始训练: +{} epoch, lr={}, momentum={}, wd={}, batch={}, lanes={}",
        total_epochs, lr, momentum, wd, opts.round_samples, opts.lanes
    );

    for e in 0..total_epochs {
        let epoch = start_epoch + e + 1;
        let t0 = Instant::now();
        rng.shuffle(&mut order);
        let mut pos = 0usize;
        let mut batch_loss_sum = 0.0f64;
        let mut batch_count = 0usize;
        let mut since_log = 0usize;

        while pos < ds.count {
            let end = (pos + opts.round_samples).min(ds.count);
            let idx = &order[pos..end];
            let (g, loss, count) = backend.compute_indices(&net, &ds, idx)?;
            if count != idx.len() {
                return Err(Error::msg("内部错误: shard 样本数不匹配"));
            }
            net.load_grads(&g);
            net.step(lr, momentum, wd, 1.0 / count as f32);
            net.zero_grads();
            step += 1;
            batch_loss_sum += loss;
            batch_count += count;
            since_log += 1;
            if opts.log_every > 0 && since_log >= opts.log_every as usize {
                println!(
                    "  step {:6}  epoch {:4}  batch_loss {:.6}",
                    step,
                    epoch,
                    (batch_loss_sum / batch_count as f64) as f32
                );
                batch_loss_sum = 0.0;
                batch_count = 0;
                since_log = 0;
            }
            pos = end;
        }

        let m = backend.evaluate(&net, &ds)?;
        if m.loss < best_loss {
            best_loss = m.loss;
        }
        println!(
            "epoch {:5}  loss {:.6}  acc {:6.2}%  ({} 样本, {:.2?})",
            epoch,
            m.loss,
            m.accuracy * 100.0,
            m.count,
            t0.elapsed()
        );

        let should_save = epoch % opts.save_every == 0 || e + 1 == total_epochs;
        if should_save {
            save_checkpoint(
                &opts.ckpt, &net, step, epoch, best_loss, lr, momentum, &rng, &ds, &data_path,
            )?;
            last_saved_epoch = epoch;
            println!(
                "  检查点已保存: {} (epoch {}, step {}, best loss {:.6})",
                opts.ckpt.display(),
                epoch,
                step,
                best_loss
            );
        }
    }

    if last_saved_epoch != start_epoch + total_epochs && total_epochs > 0 {
        let epoch = start_epoch + total_epochs;
        save_checkpoint(
            &opts.ckpt, &net, step, epoch, best_loss, lr, momentum, &rng, &ds, &data_path,
        )?;
        println!("  检查点已保存: {}", opts.ckpt.display());
    }

    let m = backend.evaluate(&net, &ds)?;
    println!(
        "训练完成: epoch {}  loss {:.6}  acc {:.2}%  best loss {:.6}",
        start_epoch + total_epochs,
        m.loss,
        m.accuracy * 100.0,
        best_loss
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn save_checkpoint(
    path: &Path,
    net: &Mlp,
    step: u64,
    epoch: u64,
    best_loss: f32,
    lr: f32,
    momentum: f32,
    rng: &Rng,
    ds: &Dataset,
    data_path: &Path,
) -> Result<()> {
    let ck = Checkpoint::new(
        net,
        step,
        epoch,
        best_loss,
        lr,
        momentum,
        rng.state(),
        ds,
        &data_path.to_string_lossy(),
    );
    ck.save(path)
}

pub fn print_metrics(m: &Metrics, ds: &Dataset) {
    println!(
        "  样本 {}  loss {:.6}  acc {:.2}%  MAE {:?}",
        m.count,
        m.loss,
        m.accuracy * 100.0,
        m.per_output_mae
    );
    if ds.is_classification() {
        println!("  类别: {:?}", ds.labels);
    }
}

/// Load a checkpoint and either evaluate it on a dataset or run one vector.
/// If both are `None`, reads whitespace-separated vectors from stdin.
pub fn run_model(
    ckpt: &Path,
    data: Option<&Path>,
    vector: Option<&[f32]>,
    device: Device,
) -> Result<()> {
    let ck = Checkpoint::load(ckpt)?;
    let net = ck.to_mlp()?;
    let mut backend = Backend::new(device, 1)?;
    println!("计算设备: {}", backend.describe());
    println!(
        "模型: {:?}  参数 {}  epoch {}  step {}",
        net.sizes,
        net.param_count(),
        ck.epoch,
        ck.step
    );

    if let Some(ds_path) = data {
        let ds = Dataset::load(ds_path)?;
        ck.check_dataset(&ds, true)?;
        let preds = backend.predict_dataset(&net, &ds)?;
        let m = metrics_from_predictions(&ds, &preds);
        print_metrics(&m, &ds);
        println!("前 10 个样本预测:");
        for i in 0..ds.count.min(10) {
            let (x, y) = ds.sample(i);
            let p = &preds[i * ds.target_dim..(i + 1) * ds.target_dim];
            if ds.is_classification() {
                let pi = argmax(p);
                let yi = argmax(y);
                println!(
                    "  [{}] x={:?}  pred={}  target={}  logits={:?}",
                    i,
                    x,
                    ds.labels.get(pi).map(|s| s.as_str()).unwrap_or("?"),
                    ds.labels.get(yi).map(|s| s.as_str()).unwrap_or("?"),
                    p
                );
            } else {
                println!("  [{}] x={:?}  pred={:?}  target={:?}", i, x, p, y);
            }
        }
        return Ok(());
    }

    if let Some(v) = vector {
        let p = backend.predict_one(&net, v)?;
        println!("输入: {:?}", v);
        println!("输出: {:?}", p);
        if !ck.data_path.is_empty() {
            // Labels are not stored in the checkpoint; try the referenced
            // dataset so a classification answer can be printed.
            let label_path = resolve_stored_path(ckpt, &ck.data_path);
            if let Ok(ds) = Dataset::load(&label_path) {
                if ds.is_classification() && p.len() == ds.target_dim {
                    let i = argmax(&p);
                    println!(
                        "预测类别: {}",
                        ds.labels.get(i).map(|s| s.as_str()).unwrap_or("?")
                    );
                }
            }
        }
        return Ok(());
    }

    println!("从 stdin 逐行读取特征向量（空白/逗号分隔），空行或 EOF 结束：");
    run_stdin_vectors(&mut backend, &net)
}

fn run_stdin_vectors(backend: &mut Backend, net: &Mlp) -> Result<()> {
    use std::io::BufRead;
    let stdin = std::io::stdin();
    for (lineno, line) in stdin.lock().lines().enumerate() {
        let line = line?;
        let t = line.trim();
        if t.is_empty() {
            break;
        }
        let v: std::result::Result<Vec<f32>, _> = t
            .split(|c: char| c.is_whitespace() || c == ',')
            .filter(|s| !s.is_empty())
            .map(|s| s.parse::<f32>())
            .collect();
        match v {
            Ok(v) => match net.validate_input(&v) {
                Ok(()) => match backend.predict_one(net, &v) {
                    Ok(p) => println!("[{lineno}] in={v:?} out={p:?}"),
                    Err(e) => eprintln!("[{lineno}] {e}"),
                },
                Err(e) => eprintln!("[{lineno}] {e}"),
            },
            Err(e) => eprintln!("[{lineno}] 解析失败: {e}"),
        }
    }
    Ok(())
}

fn resolve_stored_path(ckpt: &Path, stored: &str) -> PathBuf {
    let p = PathBuf::from(stored);
    if p.is_file() {
        return p;
    }
    if let Some(parent) = ckpt.parent() {
        let alt = parent.join(&p);
        if alt.is_file() {
            return alt;
        }
    }
    p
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
