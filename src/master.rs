//! Master / coordinator.
//!
//! The master is the only node that owns the dataset and the optimizer state.
//! It listens on TCP, hands each worker a shard of packed samples plus the full
//! (small) weight vector, waits up to `--timeout-ms`, aggregates the returned
//! gradient sums and takes one SGD step per round.
//!
//! Robustness model:
//! * every frame is length-checked + CRC-checked;
//! * a worker is bound to one in-flight `work_id`; late/duplicate gradients are
//!   ignored by id;
//! * if a worker disappears or misses the deadline, its shard is recomputed
//!   locally (`--retry-local`, default on) so a round never loses samples;
//! * three consecutive misses evict the worker (its socket is shut down);
//! * workers may reconnect at any time and are re-admitted with a new key;
//! * a checkpoint is written at every epoch boundary (subject to
//!   `--save-every`), atomically, so a master crash loses at most one epoch.
//!
//! The master also computes: with zero workers it is a single-server trainer,
//! with N workers it becomes an N+`lanes` data-parallel cluster.

use std::collections::HashMap;
use std::net::{Shutdown, TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use crate::backend::{Backend, Device};
use crate::checkpoint::Checkpoint;
use crate::dataset::Dataset;
use crate::error::{Error, Result};
use crate::mlp::{compute_shard, Mlp};
use crate::protocol::{dequantize_grads, write_frame, FrameReader, Msg, MAX_PAYLOAD, PROTO_VERSION};
use crate::rng::Rng;
use crate::trainer::save_checkpoint;

#[derive(Clone, Debug)]
pub struct ServeOptions {
    pub data: PathBuf,
    pub ckpt: PathBuf,
    pub hidden: Vec<usize>,
    pub epochs: u64,
    pub lr: f32,
    pub momentum: f32,
    pub weight_decay: f32,
    pub round_samples: usize,
    pub lanes: usize,
    pub bind: String,
    pub token: String,
    pub timeout_ms: u64,
    pub worker_ttl_ms: u64,
    pub retry_local: bool,
    pub save_every: u64,
    pub seed: u64,
    pub resume: bool,
    pub log_every: u64,
    /// Wait for this many workers before the first round (0 = start now).
    pub wait_workers: usize,
    /// Maximum time to wait for `wait_workers`.
    pub wait_secs: u64,
    pub device: Device,
    /// Hard cap on simultaneously connected workers (default 16384).
    pub max_workers: usize,
    /// Send dataset indices instead of packed samples (workers need local --data).
    pub index_work: bool,
}

impl ServeOptions {
    fn validate(&self) -> Result<()> {
        if !self.data.is_file() {
            return Err(Error::msg(format!("数据集 {} 不存在", self.data.display())));
        }
        if self.lr <= 0.0 || !self.lr.is_finite() {
            return Err(Error::msg("学习率必须为正的有限数"));
        }
        if !(0.0..1.0).contains(&self.momentum) {
            return Err(Error::msg("momentum 必须在 [0, 1) 内"));
        }
        if self.round_samples == 0 {
            return Err(Error::msg("round-samples 必须大于 0"));
        }
        if self.lanes == 0 {
            return Err(Error::msg("lanes 必须大于 0（master 也需要本地计算通道）"));
        }
        if self.save_every == 0 {
            return Err(Error::msg("save-every 必须大于 0"));
        }
        if self.timeout_ms == 0 {
            return Err(Error::msg("timeout-ms 必须大于 0"));
        }
        if self.worker_ttl_ms < self.timeout_ms {
            return Err(Error::msg("worker-ttl 不能小于 timeout"));
        }
        if self.wait_workers > 0 && self.wait_secs == 0 {
            return Err(Error::msg("wait-workers 启用时 wait-secs 必须大于 0"));
        }
        if self.max_workers == 0 || self.max_workers > 16_384 {
            return Err(Error::msg("max-workers 必须在 1..=16384"));
        }
        Ok(())
    }
}

struct Worker {
    key: u64,
    name: String,
    tx: Sender<Msg>,
    kick: TcpStream,
    last_seen: Instant,
    misses: u32,
    busy: bool,
}

struct Shared {
    workers: Mutex<HashMap<u64, Worker>>,
    events: Sender<Event>,
    token: Option<String>,
    next_key: AtomicU64,
    max_workers: usize,
}

enum Event {
    Joined {
        key: u64,
        name: String,
        lanes: u16,
    },
    Grad {
        key: u64,
        round: u64,
        work_id: u64,
        weights_version: u32,
        count: u32,
        loss_sum: f64,
        grads: Vec<f32>,
    },
    Pong {
        key: u64,
    },
    Gone {
        key: u64,
        reason: String,
    },
}

struct Pending {
    worker_key: Option<u64>,
    worker_name: String,
    indices: Vec<usize>,
    done: bool,
}

struct Acc {
    grad: Vec<f32>,
    loss: f64,
    count: usize,
}

impl Acc {
    fn new(nparams: usize) -> Self {
        Acc {
            grad: vec![0.0; nparams],
            loss: 0.0,
            count: 0,
        }
    }
    fn add(&mut self, g: &[f32], loss: f64, count: usize) -> Result<()> {
        if g.len() != self.grad.len() {
            return Err(Error::msg(format!(
                "梯度长度 {} != 参数数 {}",
                g.len(),
                self.grad.len()
            )));
        }
        for (a, b) in self.grad.iter_mut().zip(g.iter()) {
            *a += *b;
        }
        self.loss += loss;
        self.count += count;
        Ok(())
    }
}

pub fn serve(opts: &ServeOptions) -> Result<()> {
    opts.validate()?;
    let ds = Dataset::load(&opts.data)?;
    let stride = ds.feature_dim + ds.target_dim;
    let max_samples = (MAX_PAYLOAD - 1024 * 1024) / (stride * 4).max(1);
    if opts.round_samples > max_samples {
        return Err(Error::msg(format!(
            "round-samples {} 过大：单帧最多约 {} 个样本（维度 {}），请调小",
            opts.round_samples, max_samples, stride
        )));
    }

    let mut rng = Rng::new(opts.seed);
    let mut start_epoch = 0u64;
    let mut step = 0u64;
    let mut best_loss = f32::INFINITY;
    let mut net = if opts.resume {
        if !opts.ckpt.is_file() {
            return Err(Error::msg(format!(
                "检查点 {} 不存在，无法续训",
                opts.ckpt.display()
            )));
        }
        let ck = Checkpoint::load(&opts.ckpt)?;
        ck.check_dataset(&ds, false)?;
        let net = ck.to_mlp()?;
        rng = Rng::from_state(ck.rng_state);
        start_epoch = ck.epoch;
        step = ck.step;
        best_loss = ck.best_loss;
        println!(
            "master 续训: {} (epoch {}, step {})",
            opts.ckpt.display(),
            ck.epoch,
            ck.step
        );
        net
    } else {
        let mut sizes = Vec::with_capacity(opts.hidden.len() + 2);
        sizes.push(ds.feature_dim);
        sizes.extend_from_slice(&opts.hidden);
        sizes.push(ds.target_dim);
        let net = Mlp::new(&sizes, &mut rng)?;
        println!("master 新建模型: {:?} 参数 {}", sizes, net.param_count());
        net
    };

    println!("数据集: {}", opts.data.display());
    print!("{}", ds.summary());
    println!(
        "master 本地通道: {}, 单轮样本: {}, 超时: {}ms, 掉线本地重算: {}",
        opts.lanes, opts.round_samples, opts.timeout_ms, opts.retry_local
    );

    let mut backend = Backend::new(opts.device, opts.lanes)?;
    println!("master 计算设备: {}", backend.describe());

    let listener = TcpListener::bind(&opts.bind)
        .map_err(|e| Error::msg(format!("监听 {} 失败: {e}", opts.bind)))?;
    let local_addr = listener
        .local_addr()
        .map(|a| a.to_string())
        .unwrap_or_else(|_| opts.bind.clone());
    println!("master 监听: {local_addr}  （worker: mforge worker --master {local_addr}）");
    if !opts.token.is_empty() {
        println!("集群 token: 已启用");
    }

    let (ev_tx, ev_rx) = mpsc::channel::<Event>();
    let shared = Arc::new(Shared {
        workers: Mutex::new(HashMap::new()),
        events: ev_tx.clone(),
        token: if opts.token.is_empty() {
            None
        } else {
            Some(opts.token.clone())
        },
        next_key: AtomicU64::new(1),
        max_workers: opts.max_workers,
    });
    {
        let shared = shared.clone();
        thread::spawn(move || accept_loop(listener, shared));
    }

    if opts.wait_workers > 0 {
        wait_for_workers(&shared, opts.wait_workers, opts.wait_secs);
    }

    let result = run_training(
        opts,
        &ds,
        &mut net,
        &mut rng,
        start_epoch,
        &mut step,
        &mut best_loss,
        &ev_rx,
        &shared,
        &mut backend,
    );

    // Best effort: tell every worker to exit.  A worker that misses this
    // message will reconnect and then be told again by the next master run.
    {
        let map = shared.workers.lock().unwrap();
        for w in map.values() {
            let _ = w.tx.send(Msg::Shutdown);
        }
    }
    thread::sleep(Duration::from_millis(150));
    result
}

#[allow(clippy::too_many_arguments)]
fn run_training(
    opts: &ServeOptions,
    ds: &Dataset,
    net: &mut Mlp,
    rng: &mut Rng,
    start_epoch: u64,
    step: &mut u64,
    best_loss: &mut f32,
    ev_rx: &Receiver<Event>,
    shared: &Arc<Shared>,
    backend: &mut Backend,
) -> Result<()> {
    let rpe = ds.count.div_ceil(opts.round_samples);
    let total_rounds = opts.epochs.saturating_mul(rpe as u64);
    let nparams = net.param_count();
    let mut weights_version: u32 = 1;
    let mut digest = net.digest();
    let mut order: Vec<usize> = (0..ds.count).collect();
    rng.shuffle(&mut order);
    let mut cursor = 0usize;
    let mut work_id = 1u64;
    let mut total_fallback = 0usize;

    println!(
        "开始分布式训练: +{} epoch ({} 轮/epoch, 共 {} 轮)",
        opts.epochs, rpe, total_rounds
    );

    for r in 0..total_rounds {
        // Remove dead workers / refresh Pongs between rounds, so a worker that
        // died after its last Grad is not handed a doomed shard.
        drain_control_events(ev_rx, shared);

        // ---- 1. grab this round's samples (epoch-aligned) -------------------
        if cursor >= ds.count {
            cursor = 0;
            rng.shuffle(&mut order);
        }
        let end = (cursor + opts.round_samples).min(ds.count);
        let idx: Vec<usize> = order[cursor..end].to_vec();
        cursor = end;
        if idx.is_empty() {
            return Err(Error::msg("内部错误: 空 round"));
        }

        // ---- 2. split into shards: some to workers, the rest local ----------
        let active = snapshot_workers(shared, opts.worker_ttl_ms);
        let max_parts = idx.len();
        let desired_workers = active.len().min(max_parts);
        let remaining = max_parts - desired_workers;
        let local_parts = remaining.min(opts.lanes);
        let total_parts = (desired_workers + local_parts).max(1);

        let mut chunks: Vec<Vec<usize>> = Vec::with_capacity(total_parts);
        let base = idx.len() / total_parts;
        let rem = idx.len() % total_parts;
        let mut start = 0usize;
        for p in 0..total_parts {
            let len = base + if p < rem { 1 } else { 0 };
            chunks.push(idx[start..start + len].to_vec());
            start += len;
        }

        let round_no = *step + r;
        let mut pending: HashMap<u64, Pending> = HashMap::new();
        let mut local_chunks: Vec<Vec<usize>> = Vec::new();
        let mut dispatch_failures = 0usize;

        for (i, chunk) in chunks.iter().enumerate() {
            if i < desired_workers {
                let (key, name, tx) = {
                    let (k, n, t) = &active[i];
                    (*k, n.clone(), t.clone())
                };
                let msg = if opts.index_work {
                    Msg::WorkIdx {
                        round: round_no,
                        work_id,
                        weights_version,
                        digest,
                        sizes: net.sizes.iter().map(|&s| s as u32).collect(),
                        weights: net.params.clone(),
                        scale: 0.0,
                        delta: Vec::new(),
                        indices: chunk.iter().map(|&i| i as u32).collect(),
                    }
                } else {
                    let samples = ds.pack_indices(chunk);
                    Msg::Work {
                        round: round_no,
                        work_id,
                        weights_version,
                        digest,
                        sizes: net.sizes.iter().map(|&s| s as u32).collect(),
                        weights: net.params.clone(),
                        count: chunk.len() as u32,
                        feat_dim: ds.feature_dim as u32,
                        target_dim: ds.target_dim as u32,
                        samples,
                    }
                };
                match tx.send(msg) {
                    Ok(()) => {
                        if let Some(w) = shared.workers.lock().unwrap().get_mut(&key) {
                            w.busy = true;
                        }
                        pending.insert(
                            work_id,
                            Pending {
                                worker_key: Some(key),
                                worker_name: name,
                                indices: chunk.clone(),
                                done: false,
                            },
                        );
                        work_id += 1;
                    }
                    Err(_) => {
                        dispatch_failures += 1;
                        eprintln!("[master] worker {name} 发送失败，本轮 shard 改为本地计算");
                        remove_worker(shared, key, "send failed");
                        local_chunks.push(chunk.clone());
                    }
                }
            } else {
                local_chunks.push(chunk.clone());
            }
        }

        // ---- 3. local shards (parallel over lanes) --------------------------
        let t_round = Instant::now();
        let mut acc = Acc::new(nparams);
        if !local_chunks.is_empty() {
            let parts = compute_local(net, ds, &local_chunks, opts.lanes, backend)?;
            for (g, loss, count) in parts {
                acc.add(&g, loss, count)?;
            }
        }

        // ---- 4. collect worker gradients until deadline ---------------------
        let deadline = Instant::now() + Duration::from_millis(opts.timeout_ms);
        let expected_remote = pending.len();
        let mut completed_remote = 0usize;
        while completed_remote < expected_remote {
            let now = Instant::now();
            if now >= deadline {
                break;
            }
            let wait = deadline.saturating_duration_since(now);
            match ev_rx.recv_timeout(wait) {
                Ok(ev) => {
                    handle_event(
                        ev,
                        shared,
                        &mut pending,
                        &mut acc,
                        nparams,
                        round_no,
                        weights_version,
                        &mut completed_remote,
                    )?;
                }
                Err(RecvTimeoutError::Timeout) => break,
                Err(RecvTimeoutError::Disconnected) => break,
            }
        }

        // ---- 5. stragglers: local fallback, then evict repeat offenders -----
        let missing: Vec<u64> = pending
            .iter()
            .filter(|(_, p)| !p.done)
            .map(|(id, _)| *id)
            .collect();
        let mut fallback = 0usize;
        let mut evict: Vec<(u64, String)> = Vec::new();
        for id in missing {
            let p = pending.get(&id).expect("pending");
            if opts.retry_local {
                let (g, loss, count) = backend.compute_indices(net, ds, &p.indices)?;
                acc.add(&g, loss, count)?;
                fallback += 1;
            }
            if let Some(key) = p.worker_key {
                let mut map = shared.workers.lock().unwrap();
                if let Some(w) = map.get_mut(&key) {
                    w.busy = false;
                    w.misses += 1;
                    eprintln!(
                        "[master] worker {} 第 {} 次超时/掉线（round {}）",
                        w.name, w.misses, round_no
                    );
                    if w.misses >= 3 {
                        evict.push((key, w.name.clone()));
                    }
                }
            }
        }
        for (key, name) in evict {
            eprintln!("[master] 淘汰 worker {name}（连续 3 次未完成）");
            remove_worker(shared, key, "3 misses");
        }
        total_fallback += fallback + dispatch_failures;

        if acc.count == 0 {
            return Err(Error::msg("本轮没有任何样本完成，无法更新模型"));
        }

        // ---- 6. optimizer step ---------------------------------------------
        net.load_grads(&acc.grad);
        net.step(
            opts.lr,
            opts.momentum,
            opts.weight_decay,
            1.0 / acc.count as f32,
        );
        net.zero_grads();
        *step += 1;
        weights_version = weights_version.wrapping_add(1).max(1);
        digest = net.digest();

        // Keep idle workers' last_seen fresh.  Busy workers answer later.
        {
            let map = shared.workers.lock().unwrap();
            for w in map.values() {
                if !w.busy {
                    let _ = w.tx.send(Msg::Ping { nonce: round_no });
                }
            }
        }

        let epoch = start_epoch + r / rpe as u64 + 1;
        if opts.log_every > 0 && (r + 1).is_multiple_of(opts.log_every) {
            let workers = shared.workers.lock().unwrap().len();
            println!(
                "round {:6}/{}  epoch {:4}  loss {:.6}  shards {}/{}  fallback {}  workers {}  {:.1?}",
                r + 1,
                total_rounds,
                epoch,
                (acc.loss / acc.count as f64) as f32,
                completed_remote,
                expected_remote,
                fallback + dispatch_failures,
                workers,
                t_round.elapsed()
            );
        }

        // ---- 7. epoch boundary: evaluate + checkpoint ----------------------
        if (r + 1).is_multiple_of(rpe as u64) {
            let epochs_done = (r + 1) / rpe as u64;
            let m = backend.evaluate(net, ds)?;
            if m.loss < *best_loss {
                *best_loss = m.loss;
            }
            println!(
                "epoch {:5}  loss {:.6}  acc {:6.2}%  ({} 样本, 累计本地回退 {})",
                start_epoch + epochs_done,
                m.loss,
                m.accuracy * 100.0,
                m.count,
                total_fallback
            );
            let epoch_no = start_epoch + epochs_done;
            if epoch_no.is_multiple_of(opts.save_every) || r + 1 == total_rounds {
                save_checkpoint(
                    &opts.ckpt,
                    net,
                    *step,
                    epoch_no,
                    *best_loss,
                    opts.lr,
                    opts.momentum,
                    rng,
                    ds,
                    &opts.data,
                )?;
                println!(
                    "  检查点已保存: {} (epoch {}, step {})",
                    opts.ckpt.display(),
                    epoch_no,
                    *step
                );
            }
        }
    }

    let m = backend.evaluate(net, ds)?;
    println!(
        "分布式训练完成: epoch {}  loss {:.6}  acc {:.2}%  best {:.6}",
        start_epoch + opts.epochs,
        m.loss,
        m.accuracy * 100.0,
        *best_loss
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
/// Non-blocking handling of control frames between training rounds.  Gradients
/// that arrive here belong to an already-finished round and are discarded.
fn drain_control_events(ev_rx: &Receiver<Event>, shared: &Arc<Shared>) {
    while let Ok(ev) = ev_rx.try_recv() {
        match ev {
            Event::Joined { key, name, lanes } => {
                println!("[master] worker {name} 已加入 (key {key}, lanes {lanes})");
            }
            Event::Pong { key } => {
                if let Some(w) = shared.workers.lock().unwrap().get_mut(&key) {
                    w.last_seen = Instant::now();
                }
            }
            Event::Gone { key, reason } => {
                let removed = shared.workers.lock().unwrap().remove(&key);
                if let Some(w) = removed {
                    println!("[master] worker {} 离开: {}", w.name, reason);
                }
            }
            Event::Grad { .. } => {
                // Late gradient from the previous round; its work_id is closed.
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn handle_event(
    ev: Event,
    shared: &Arc<Shared>,
    pending: &mut HashMap<u64, Pending>,
    acc: &mut Acc,
    nparams: usize,
    round_no: u64,
    weights_version: u32,
    completed_remote: &mut usize,
) -> Result<()> {
    match ev {
        Event::Joined { key, name, lanes } => {
            println!("[master] worker {name} 已加入 (key {key}, lanes {lanes})");
        }
        Event::Pong { key } => {
            if let Some(w) = shared.workers.lock().unwrap().get_mut(&key) {
                w.last_seen = Instant::now();
            }
        }
        Event::Gone { key, reason } => {
            let mut map = shared.workers.lock().unwrap();
            if let Some(w) = map.remove(&key) {
                println!("[master] worker {} 离开: {}", w.name, reason);
            }
        }
        Event::Grad {
            key,
            round,
            work_id,
            weights_version: version,
            count,
            loss_sum,
            grads,
        } => {
            let valid = pending.get(&work_id).map(|p| {
                !p.done
                    && p.worker_key == Some(key)
                    && round == round_no
                    && version == weights_version
            });
            if valid == Some(true) {
                let p = pending.get(&work_id).unwrap();
                if count as usize != p.indices.len() {
                    eprintln!(
                        "[master] worker {} 返回样本数 {} 不符（期望 {}），丢弃",
                        p.worker_name,
                        count,
                        p.indices.len()
                    );
                } else if grads.len() != nparams {
                    eprintln!(
                        "[master] worker {} 梯度长度 {} 不符（期望 {}），丢弃",
                        p.worker_name,
                        grads.len(),
                        nparams
                    );
                } else {
                    acc.add(&grads, loss_sum, count as usize)?;
                    *completed_remote += 1;
                    pending.get_mut(&work_id).unwrap().done = true;
                    if let Some(w) = shared.workers.lock().unwrap().get_mut(&key) {
                        w.busy = false;
                        w.misses = 0;
                        w.last_seen = Instant::now();
                    }
                }
            }
            // A stale gradient (late from an earlier round) is silently dropped.
        }
    }
    Ok(())
}

fn snapshot_workers(shared: &Arc<Shared>, ttl_ms: u64) -> Vec<(u64, String, Sender<Msg>)> {
    let ttl = Duration::from_millis(ttl_ms);
    let map = shared.workers.lock().unwrap();
    let mut out = Vec::new();
    for w in map.values() {
        if !w.busy && w.misses < 3 && w.last_seen.elapsed() <= ttl {
            out.push((w.key, w.name.clone(), w.tx.clone()));
        }
    }
    out.sort_by_key(|x| x.0);
    out
}

fn remove_worker(shared: &Arc<Shared>, key: u64, reason: &str) {
    let removed = {
        let mut map = shared.workers.lock().unwrap();
        map.remove(&key)
    };
    if let Some(w) = removed {
        let _ = w.tx.send(Msg::Bye {
            reason: reason.to_string(),
        });
        let _ = w.kick.shutdown(Shutdown::Both);
        let _ = shared.events.send(Event::Gone {
            key,
            reason: reason.to_string(),
        });
    }
}

fn compute_local(
    net: &Mlp,
    ds: &Dataset,
    chunks: &[Vec<usize>],
    lanes: usize,
    backend: &mut Backend,
) -> Result<Vec<(Vec<f32>, f64, usize)>> {
    if chunks.is_empty() {
        return Ok(Vec::new());
    }
    if backend.is_gpu() {
        // One thread owns the GPU context; run local shards sequentially on
        // the device.  Cluster parallelism comes from workers, each on its own GPU.
        let mut out = Vec::with_capacity(chunks.len());
        for idxs in chunks {
            let (g, loss, count) = backend.compute_indices(net, ds, idxs)?;
            out.push((g, loss, count));
            if count != idxs.len() {
                return Err(Error::msg("内部错误: GPU shard 样本数不匹配"));
            }
        }
        return Ok(out);
    }
    let par = lanes.min(chunks.len()).max(1);
    let nparams = net.params.len();
    let mut out: Vec<(Vec<f32>, f64, usize)> = Vec::new();
    std::thread::scope(|scope| -> Result<()> {
        let mut handles = Vec::with_capacity(par);
        for t in 0..par {
            let lo = t * chunks.len() / par;
            let hi = (t + 1) * chunks.len() / par;
            let group = &chunks[lo..hi];
            if group.is_empty() {
                continue;
            }
            handles.push(
                std::thread::Builder::new()
                    .name("mf-local".into())
                    .stack_size(256 * 1024)
                    .spawn_scoped(scope, move || -> Result<(Vec<f32>, f64, usize)> {
                        let mut g = vec![0.0f32; nparams];
                        let mut loss = 0.0f64;
                        let mut count = 0usize;
                        for idxs in group {
                            let packed = ds.pack_indices(idxs);
                            let (gg, ll, cc) = compute_shard(
                                net,
                                &packed,
                                ds.feature_dim,
                                ds.target_dim,
                                idxs.len(),
                                1,
                            )?;
                            for (a, b) in g.iter_mut().zip(gg.iter()) {
                                *a += *b;
                            }
                            loss += ll;
                            count += cc;
                        }
                        Ok((g, loss, count))
                    })
                    .map_err(|e| Error::msg(format!("创建本地计算线程失败: {e}")))?,
            );
        }
        for h in handles {
            let r = h.join().map_err(|_| Error::msg("本地计算线程 panic"))??;
            out.push(r);
        }
        Ok(())
    })?;
    Ok(out)
}

// ---------------------------------------------------------------------------
// Networking
// ---------------------------------------------------------------------------

fn wait_for_workers(shared: &Arc<Shared>, want: usize, secs: u64) {
    println!("等待 {want} 个 worker 接入（最多 {secs}s）...");
    let deadline = Instant::now() + Duration::from_secs(secs);
    loop {
        let n = shared.workers.lock().unwrap().len();
        if n >= want {
            println!("已有 {n} 个 worker，开始训练");
            return;
        }
        if Instant::now() >= deadline {
            eprintln!("等待超时：只等到 {n}/{want} 个 worker，master 先用本地通道开始训练");
            return;
        }
        thread::sleep(Duration::from_millis(100));
    }
}

fn accept_loop(listener: TcpListener, shared: Arc<Shared>) {
    for incoming in listener.incoming() {
        match incoming {
            Ok(stream) => {
                let shared = shared.clone();
                thread::spawn(move || handle_connection(stream, shared));
            }
            Err(e) => {
                eprintln!("[master] accept 失败: {e}");
                thread::sleep(Duration::from_millis(100));
            }
        }
    }
}

fn handle_connection(stream: TcpStream, shared: Arc<Shared>) {
    let peer = stream
        .peer_addr()
        .map(|a| a.to_string())
        .unwrap_or_else(|_| "?".into());
    if let Err(e) = handle_connection_inner(stream, &shared, &peer) {
        eprintln!("[master] 连接 {peer} 结束: {e}");
    }
}

fn handle_connection_inner(stream: TcpStream, shared: &Arc<Shared>, peer: &str) -> Result<()> {
    stream.set_nodelay(true).ok();
    stream.set_read_timeout(Some(Duration::from_secs(30)))?;
    stream.set_write_timeout(Some(Duration::from_secs(30)))?;
    // Read and write use separate handles; the reader is buffered and keeps
    // partial frames across timeouts, the writer is owned by its own thread.
    let mut writer = stream
        .try_clone()
        .map_err(|e| Error::msg(format!("克隆 socket 失败: {e}")))?;
    let mut reader = FrameReader::new(stream);
    let hello = match reader.read_msg() {
        Ok(m) => m,
        Err(e) => return Err(Error::msg(format!("握手读取失败: {e}"))),
    };
    let (proto, name, lanes, token) = match hello {
        Msg::Hello {
            proto,
            worker,
            lanes,
            token,
            ..
        } => (proto, worker, lanes, token),
        other => {
            return Err(Error::msg(format!("握手期望 Hello，收到 {}", other.name())));
        }
    };
    if proto != PROTO_VERSION {
        let _ = write_frame(
            &mut writer,
            &Msg::Reject {
                code: 1,
                msg: format!("协议版本 {proto} != {PROTO_VERSION}"),
            },
        );
        return Ok(());
    }
    if let Some(want) = &shared.token {
        if !constant_time_eq(token.as_bytes(), want.as_bytes()) {
            let _ = write_frame(
                &mut writer,
                &Msg::Reject {
                    code: 2,
                    msg: "token 错误".into(),
                },
            );
            return Ok(());
        }
    }
    if lanes == 0 || lanes > 1024 {
        let _ = write_frame(
            &mut writer,
            &Msg::Reject {
                code: 3,
                msg: "lanes 非法".into(),
            },
        );
        return Ok(());
    }
    let name = if name.trim().is_empty() {
        format!("worker-{peer}")
    } else {
        name.trim().to_string()
    };
    let key = shared.next_key.fetch_add(1, Ordering::Relaxed);

    // Evict an older connection with the same logical name (worker restart).
    {
        let mut map = shared.workers.lock().unwrap();
        let old: Vec<u64> = map
            .iter()
            .filter(|(_, w)| w.name == name)
            .map(|(k, _)| *k)
            .collect();
        for k in old {
            if let Some(w) = map.remove(&k) {
                println!("[master] worker {} 重连，踢掉旧连接 key {}", w.name, k);
                let _ = w.tx.send(Msg::Bye {
                    reason: "replaced by new connection".into(),
                });
                let _ = w.kick.shutdown(Shutdown::Both);
                let _ = shared.events.send(Event::Gone {
                    key: k,
                    reason: "replaced".into(),
                });
            }
        }
    }

    let (tx, rx) = mpsc::channel::<Msg>();
    let kick = writer
        .try_clone()
        .map_err(|e| Error::msg(format!("克隆 socket 失败: {e}")))?;
    {
        let mut map = shared.workers.lock().unwrap();
        if map.len() >= shared.max_workers {
            drop(map);
            let _ = write_frame(
                &mut writer,
                &Msg::Reject {
                    code: 5,
                    msg: format!("master 已达 max-workers {}", shared.max_workers),
                },
            );
            return Ok(());
        }
        map.insert(
            key,
            Worker {
                key,
                name: name.clone(),
                tx: tx.clone(),
                kick,
                last_seen: Instant::now(),
                misses: 0,
                busy: false,
            },
        );
    }

    let welcome = Msg::Welcome {
        worker_key: key,
        master: format!("microforge-master/{PROTO_VERSION}"),
        round_samples: 0,
        peers: shared.workers.lock().unwrap().len() as u32,
    };
    if let Err(e) = write_frame(&mut writer, &welcome) {
        remove_worker(shared, key, "welcome write failed");
        return Err(Error::msg(format!("发送 Welcome 失败: {e}")));
    }

    // Dedicated writer thread: all further outbound frames go through one
    // queue, so pings/work never interleave bytes.
    thread::spawn(move || {
        let mut ws = writer;
        while let Ok(msg) = rx.recv() {
            if write_frame(&mut ws, &msg).is_err() {
                break;
            }
        }
        let _ = ws.shutdown(Shutdown::Both);
    });
    let _ = shared.events.send(Event::Joined {
        key,
        name: name.clone(),
        lanes,
    });
    println!("[master] 接受 {name} ({peer}, key {key}, lanes {lanes})");

    reader
        .get_ref()
        .set_read_timeout(Some(Duration::from_secs(300)))?;
    let end_reason: String;
    loop {
        match reader.read_msg() {
            Ok(Msg::Grad {
                round,
                work_id,
                weights_version,
                count,
                loss_sum,
                grads,
            }) => {
                let _ = shared.events.send(Event::Grad {
                    key,
                    round,
                    work_id,
                    weights_version,
                    count,
                    loss_sum,
                    grads,
                });
            }
            Ok(Msg::GradQ {
                round,
                work_id,
                weights_version,
                count,
                loss_sum,
                scale,
                grads,
            }) => {
                let _ = shared.events.send(Event::Grad {
                    key,
                    round,
                    work_id,
                    weights_version,
                    count,
                    loss_sum,
                    grads: dequantize_grads(&grads, scale),
                });
            }
            Ok(Msg::Pong { .. }) => {
                let _ = shared.events.send(Event::Pong { key });
            }
            Ok(Msg::Ping { nonce }) => {
                let _ = tx.send(Msg::Pong { nonce });
            }
            Ok(Msg::Bye { reason }) => {
                end_reason = format!("worker Bye: {reason}");
                break;
            }
            Ok(Msg::Hello { .. }) => {
                let _ = tx.send(Msg::Reject {
                    code: 4,
                    msg: "重复握手".into(),
                });
            }
            Ok(other) => {
                let _ = tx.send(Msg::Error {
                    code: 1,
                    msg: format!("master 不接受 {}", other.name()),
                });
            }
            Err(e) if e.is_timeout() => {
                // 300s idle: no frames even though we ping every round.  Keep
                // waiting; the master's round deadline handles a stalled peer.
                continue;
            }
            Err(e) => {
                end_reason = format!("{e}");
                break;
            }
        }
    }

    let still_registered = shared.workers.lock().unwrap().contains_key(&key);
    if still_registered {
        println!("[master] worker {name} 连接关闭: {end_reason}");
    }
    remove_worker(shared, key, &end_reason);
    Ok(())
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for i in 0..a.len() {
        diff |= a[i] ^ b[i];
    }
    diff == 0
}
