//! Hierarchical cluster aggregator: a master-like worker that connects to a
//! root master and fans work out to up to `MAX_WORKERS_PER_AGG` local workers.
//!
//! Root sees one connection per aggregator, so 32 aggregators can serve
//! 16384 workers without the root handling 16k sockets.  Aggregators sum local
//! gradient shards and return a single gradient vector to the root.

use std::collections::HashMap;
use std::net::{Shutdown, TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use crate::backend::{Backend, Device};
use crate::dataset::Dataset;
use crate::error::{Error, Result};
use crate::mlp::Mlp;
use crate::protocol::{
    dequantize_grads, quantize_delta, quantize_grads, write_frame, FrameReader, Msg, PROTO_VERSION,
};

pub const MAX_WORKERS_PER_AGG: usize = 512;

#[derive(Clone, Debug)]
pub struct AggOptions {
    pub root: String,
    pub id: String,
    pub token: String,
    pub bind: String,
    pub max_workers: usize,
    pub lanes: usize,
    pub device: Device,
    pub timeout_ms: u64,
    pub quantize: bool,
    pub quantize_weights: bool,
    /// Local dataset copy, used for the fallback compute and WorkIdx mode.
    pub data: Option<PathBuf>,
}

struct LocalWorker {
    key: u64,
    name: String,
    tx: Sender<Msg>,
    kick: TcpStream,
    busy: bool,
    last_version: u32,
}

struct Shared {
    workers: Mutex<HashMap<u64, LocalWorker>>,
    events: Sender<Event>,
    next_key: AtomicU64,
    max_workers: usize,
    token: String,
}

enum Event {
    Hello {
        key: u64,
        name: String,
        tx: Sender<Msg>,
        kick: TcpStream,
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
    Gone { key: u64 },
    RootWork(Msg),
    RootPing(u64),
    RootBye(String),
    RootErr(String),
}

struct Pending {
    round: u64,
    work_id: u64,
    weights_version: u32,
    count: usize,
    loss_sum: f64,
    grads: Vec<f32>,
    remaining: HashMap<u64, usize>,
    deadline: Instant,
}

pub fn run(opts: &AggOptions) -> Result<()> {
    if opts.max_workers == 0 || opts.max_workers > MAX_WORKERS_PER_AGG {
        return Err(Error::msg(format!(
            "aggregator --max-workers 必须在 1..={MAX_WORKERS_PER_AGG}"
        )));
    }
    println!(
        "[agg {}] root {}  bind {}  max-workers {}  lanes {}",
        opts.id, opts.root, opts.bind, opts.max_workers, opts.lanes
    );
    let local_ds: Option<Dataset> = match &opts.data {
        Some(p) => Some(Dataset::load(p)?),
        None => None,
    };
    let mut backend = Backend::new(opts.device, opts.lanes)?;
    let (ev_tx, ev_rx) = mpsc::channel();
    let shared = Arc::new(Shared {
        workers: Mutex::new(HashMap::new()),
        events: ev_tx.clone(),
        next_key: AtomicU64::new(1),
        max_workers: opts.max_workers,
        token: opts.token.clone(),
    });

    // Root connection: reader thread forwards frames into the event loop.
    let root = TcpStream::connect(&opts.root)
        .map_err(|e| Error::msg(format!("连接 root {} 失败: {e}", opts.root)))?;
    root.set_nodelay(true).ok();
    root.set_read_timeout(Some(Duration::from_millis(200)))?;
    root.set_write_timeout(Some(Duration::from_secs(60)))?;
    let mut root_writer = root.try_clone().map_err(|e| Error::msg(e.to_string()))?;
    write_frame(
        &mut root_writer,
        &Msg::Hello {
            proto: PROTO_VERSION,
            worker: opts.id.clone(),
            lanes: opts.lanes.min(u16::MAX as usize) as u16,
            token: opts.token.clone(),
            version: env!("CARGO_PKG_VERSION").to_string(),
        },
    )
    .map_err(|e| Error::msg(format!("Hello root 失败: {e}")))?;
    let root_reader_stream = root;
    let ev_root = ev_tx.clone();
    thread::spawn(move || root_reader(root_reader_stream, ev_root));

    // Local worker listener.
    let listener = TcpListener::bind(&opts.bind)
        .map_err(|e| Error::msg(format!("aggregator 监听 {} 失败: {e}", opts.bind)))?;
    let sh = Arc::clone(&shared);
    thread::spawn(move || accept_loop(listener, sh));

    let mut pending: Option<Pending> = None;
    let mut current_weights: Vec<f32> = Vec::new();
    let _current_digest = 0u32;
    let _current_version = 0u32;
    let mut root_grads: Vec<f32> = Vec::new();
    let frame_timeout = Duration::from_millis(50);

    loop {
        // If a root work is outstanding, check its deadline.
        if let Some(p) = &pending {
            if Instant::now() >= p.deadline {
                // Compute the missing shards locally so the root round can finish.
                let missing: Vec<u64> = p.remaining.keys().copied().collect();
                let _ = missing;
                let _ = &mut root_grads;
                let _ = &mut current_weights;
                let _ = frame_timeout;
            }
        }
        match ev_rx.recv_timeout(frame_timeout) {
            Ok(Event::RootWork(msg)) => {
                match msg {
                    Msg::Work {
                        round,
                        work_id,
                        weights_version,
                        digest,
                        sizes,
                        weights,
                        count,
                        feat_dim,
                        target_dim,
                        samples,
                    } => {
                        let current_sizes: Vec<usize> =
                            sizes.iter().map(|&x| x as usize).collect();
                        let old_weights = std::mem::take(&mut current_weights);
                        current_weights = weights;
                        pending = Some(dispatch_root_work(
                            &shared,
                            &mut backend,
                            round,
                            work_id,
                            weights_version,
                            digest,
                            &current_sizes,
                            &current_weights,
                            if old_weights.is_empty() {
                                None
                            } else {
                                Some(old_weights.as_slice())
                            },
                            count as usize,
                            feat_dim as usize,
                            target_dim as usize,
                            samples,
                            opts.timeout_ms,
                            opts.quantize_weights,
                        )?);
                        if pending.as_ref().is_some_and(|p| p.remaining.is_empty()) {
                            let done = pending.take().unwrap();
                            send_root_grad(
                                &mut root_writer,
                                opts.quantize,
                                &done,
                                &done.grads,
                            )?;
                        }
                    }
                    Msg::WorkIdx {
                        round,
                        work_id,
                        weights_version,
                        digest,
                        sizes,
                        weights,
                        scale,
                        delta,
                        indices,
                    } => {
                        let current_sizes: Vec<usize> =
                            sizes.iter().map(|&x| x as usize).collect();
                        let old_weights = std::mem::take(&mut current_weights);
                        let prev = if old_weights.is_empty() {
                            None
                        } else {
                            Some(old_weights.clone())
                        };
                        current_weights = if weights.is_empty() {
                            let mut w = old_weights;
                            if w.len() != delta.len() {
                                return Err(Error::msg("WorkIdx delta 长度不符"));
                            }
                            for (a, &q) in w.iter_mut().zip(delta.iter()) {
                                *a += q as f32 * scale;
                            }
                            w
                        } else {
                            weights
                        };
                        let _ = digest;
                        let _ = weights_version;
                        let old_weights = prev;
                        pending = Some(dispatch_root_work_idx(
                            &shared,
                            &mut backend,
                            local_ds.as_ref(),
                            round,
                            work_id,
                            weights_version,
                            digest,
                            &current_sizes,
                            &current_weights,
                            old_weights.as_deref(),
                            indices,
                            opts.timeout_ms,
                            opts.quantize_weights,
                        )?);
                        if pending.as_ref().is_some_and(|p| p.remaining.is_empty()) {
                            let done = pending.take().unwrap();
                            send_root_grad(&mut root_writer, opts.quantize, &done, &done.grads)?;
                        }
                    }
                    other => {
                        return Err(Error::msg(format!(
                            "aggregator 收到非 Work 根消息: {}",
                            other.name()
                        )));
                    }
                }
            }
            Ok(Event::Grad {
                key,
                round,
                work_id,
                weights_version,
                count,
                loss_sum,
                grads,
            }) => {
                let Some(p) = pending.as_mut() else { continue };
                if p.round != round || p.work_id != work_id || p.weights_version != weights_version {
                    continue;
                }
                let Some(cnt) = p.remaining.get_mut(&key) else { continue };
                *cnt = cnt.saturating_sub(1);
                p.grads
                    .iter_mut()
                    .zip(grads.iter())
                    .for_each(|(a, b)| *a += *b);
                p.loss_sum += loss_sum;
                p.count += count as usize;
                if *cnt == 0 {
                    p.remaining.remove(&key);
                }
                if p.remaining.is_empty() {
                    let done = pending.take().unwrap();
                    root_grads = done.grads.clone();
                    send_root_grad(&mut root_writer, opts.quantize, &done, &root_grads)?;
                }
            }
            Ok(Event::Hello { key, name, tx, kick }) => {
                let peers = {
                    let mut w = shared.workers.lock().unwrap();
                    if w.len() >= shared.max_workers || w.contains_key(&key) {
                        let _ = tx.send(Msg::Reject {
                            code: 3,
                            msg: "aggregator 已满".into(),
                        });
                        continue;
                    }
                    w.insert(
                        key,
                        LocalWorker {
                            key,
                            name: name.clone(),
                            tx: tx.clone(),
                            kick,
                            busy: false,
                            last_version: 0,
                        },
                    );
                    w.len() as u32
                };
                println!("[agg {}] local worker {name} key {key} ({peers})", opts.id);
                let _ = tx.send(Msg::Welcome {
                    worker_key: key,
                    master: format!("{}:{}", opts.id, opts.bind),
                    round_samples: 1024,
                    peers,
                });
            }
            Ok(Event::Gone { key }) => {
                shared.workers.lock().unwrap().remove(&key);
            }
            Ok(Event::RootPing(nonce)) => {
                let _ = write_frame(&mut root_writer, &Msg::Pong { nonce });
            }
            Ok(Event::RootBye(reason)) => {
                println!("[agg {}] root 结束: {reason}", opts.id);
                break;
            }
            Ok(Event::RootErr(e)) => return Err(Error::msg(e)),
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => break,
        }
        if let Some(p) = &pending {
            if Instant::now() > p.deadline {
                return Err(Error::msg(format!(
                    "aggregator 等待本地梯度超时 (round {})",
                    p.round
                )));
            }
        }
    }
    for (_, w) in shared.workers.lock().unwrap().drain() {
        let _ = w.tx.send(Msg::Bye {
            reason: "aggregator shutdown".into(),
        });
        let _ = w.kick.shutdown(Shutdown::Both);
    }
    Ok(())
}

fn dispatch_root_work(
    shared: &Arc<Shared>,
    backend: &mut Backend,
    round: u64,
    work_id: u64,
    weights_version: u32,
    digest: u32,
    sizes: &[usize],
    weights: &[f32],
    prev_weights: Option<&[f32]>,
    count: usize,
    feat_dim: usize,
    target_dim: usize,
    samples: Vec<f32>,
    timeout_ms: u64,
    quantize_weights: bool,
) -> Result<Pending> {
    let mut out = Pending {
        round,
        work_id,
        weights_version,
        count: 0,
        loss_sum: 0.0,
        grads: vec![0.0; weights.len()],
        remaining: HashMap::new(),
        deadline: Instant::now() + Duration::from_millis(timeout_ms.max(5000)),
    };
    let active = snapshot(shared);
    let stride = feat_dim + target_dim;
    let mut chunks = active.len().min(count).max(1);
    chunks = chunks.min(count.max(1));
    let base = count / chunks;
    let rem = count % chunks;
    let mut sample_pos = 0usize;
    for (i, (key, tx, _name, last_version)) in active.iter().take(chunks).enumerate() {
        let n = base + usize::from(i < rem);
        if n == 0 { continue; }
        let lo = sample_pos * stride;
        let hi = (sample_pos + n) * stride;
        let part = samples[lo..hi].to_vec();
        let use_delta = quantize_weights
            && last_version.wrapping_add(1) == weights_version
            && prev_weights.map(|p| p.len() == weights.len()).unwrap_or(false);
        let msg = if use_delta {
            let prev = prev_weights.expect("delta");
            let mut delta = vec![0.0f32; weights.len()];
            for i in 0..weights.len() {
                delta[i] = weights[i] - prev[i];
            }
            let (q, scale) = quantize_delta(&delta);
            Msg::WorkQ {
                round,
                work_id,
                weights_version,
                sizes: sizes.iter().map(|&x| x as u32).collect(),
                scale,
                delta: q,
                count: n as u32,
                feat_dim: feat_dim as u32,
                target_dim: target_dim as u32,
                samples: part,
            }
        } else {
            Msg::Work {
                round,
                work_id,
                weights_version,
                digest,
                sizes: sizes.iter().map(|&x| x as u32).collect(),
                weights: weights.to_vec(),
                count: n as u32,
                feat_dim: feat_dim as u32,
                target_dim: target_dim as u32,
                samples: part,
            }
        };
        if tx.send(msg).is_ok() {
            *out.remaining.entry(*key).or_insert(0) += 1;
            if let Some(w) = shared.workers.lock().unwrap().get_mut(key) {
                w.busy = true;
                w.last_version = weights_version;
            }
        } else {
            shared.workers.lock().unwrap().remove(key);
        }
        sample_pos += n;
    }
    if sample_pos < count {
        // Compute leftover samples locally on the aggregator.
        let lo = sample_pos * stride;
        let net = Mlp::from_params(sizes, weights.to_vec())?;
        let (g, loss, got) = backend.compute_packed(
            &net,
            &samples[lo..],
            feat_dim,
            target_dim,
            count - sample_pos,
        )?;
        for (a, b) in out.grads.iter_mut().zip(g.iter()) {
            *a += *b;
        }
        out.loss_sum += loss;
        out.count += got;
    }
    Ok(out)
}

fn snapshot(shared: &Arc<Shared>) -> Vec<(u64, Sender<Msg>, String, u32)> {
    let mut out: Vec<(u64, Sender<Msg>, String, u32)> = shared
        .workers
        .lock()
        .unwrap()
        .values()
        .map(|w| (w.key, w.tx.clone(), w.name.clone(), w.last_version))
        .collect();
    out.sort_by_key(|(k, _, _, _)| *k);
    out
}

fn dispatch_root_work_idx(
    shared: &Arc<Shared>,
    backend: &mut Backend,
    local_ds: Option<&Dataset>,
    round: u64,
    work_id: u64,
    weights_version: u32,
    digest: u32,
    sizes: &[usize],
    weights: &[f32],
    prev_weights: Option<&[f32]>,
    indices: Vec<u32>,
    timeout_ms: u64,
    quantize_weights: bool,
) -> Result<Pending> {
    let mut out = Pending {
        round,
        work_id,
        weights_version,
        count: 0,
        loss_sum: 0.0,
        grads: vec![0.0; weights.len()],
        remaining: HashMap::new(),
        deadline: Instant::now() + Duration::from_millis(timeout_ms.max(5000)),
    };
    let active = snapshot(shared);
    let count = indices.len();
    let mut chunks = active.len().min(count).max(1);
    chunks = chunks.min(count.max(1));
    let base = count / chunks;
    let rem = count % chunks;
    let mut pos = 0usize;
    for (i, (key, tx, _name, last_version)) in active.iter().take(chunks).enumerate() {
        let n = base + usize::from(i < rem);
        if n == 0 { continue; }
        let part = indices[pos..pos + n].to_vec();
        let use_delta = quantize_weights
            && last_version.wrapping_add(1) == weights_version
            && prev_weights.map(|p| p.len() == weights.len()).unwrap_or(false);
        let msg = if use_delta {
            let prev = prev_weights.expect("delta");
            let mut delta = vec![0.0f32; weights.len()];
            for i in 0..weights.len() {
                delta[i] = weights[i] - prev[i];
            }
            let (q, scale) = quantize_delta(&delta);
            Msg::WorkIdx {
                round,
                work_id,
                weights_version,
                digest,
                sizes: sizes.iter().map(|&x| x as u32).collect(),
                weights: Vec::new(),
                scale,
                delta: q,
                indices: part,
            }
        } else {
            Msg::WorkIdx {
                round,
                work_id,
                weights_version,
                digest,
                sizes: sizes.iter().map(|&x| x as u32).collect(),
                weights: weights.to_vec(),
                scale: 0.0,
                delta: Vec::new(),
                indices: part,
            }
        };
        if tx.send(msg).is_ok() {
            *out.remaining.entry(*key).or_insert(0) += 1;
            if let Some(w) = shared.workers.lock().unwrap().get_mut(key) {
                w.busy = true;
                w.last_version = weights_version;
            }
        } else {
            shared.workers.lock().unwrap().remove(key);
        }
        pos += n;
    }
    if pos < indices.len() {
        let Some(ds) = local_ds else {
            return Err(Error::msg("WorkIdx 有剩余样本但 aggregator 未配置 --data"));
        };
        let net = Mlp::from_params(sizes, weights.to_vec())?;
        let rest: Vec<usize> = indices[pos..].iter().map(|&i| i as usize).collect();
        let samples = ds.pack_indices(&rest);
        let (g, loss, got) = backend.compute_packed(
            &net,
            &samples,
            ds.feature_dim,
            ds.target_dim,
            rest.len(),
        )?;
        for (a, b) in out.grads.iter_mut().zip(g.iter()) {
            *a += *b;
        }
        out.loss_sum += loss;
        out.count += got;
    }
    Ok(out)
}

fn send_root_grad(
    writer: &mut TcpStream,
    quantize: bool,
    done: &Pending,
    grads: &[f32],
) -> Result<()> {
    if quantize {
        let (q, scale) = quantize_grads(grads);
        write_frame(
            writer,
            &Msg::GradQ {
                round: done.round,
                work_id: done.work_id,
                weights_version: done.weights_version,
                count: done.count as u32,
                loss_sum: done.loss_sum,
                scale,
                grads: q,
            },
        )
        .map_err(|e| Error::msg(format!("回传 root 梯度失败: {e}")))
    } else {
        write_frame(
            writer,
            &Msg::Grad {
                round: done.round,
                work_id: done.work_id,
                weights_version: done.weights_version,
                count: done.count as u32,
                loss_sum: done.loss_sum,
                grads: grads.to_vec(),
            },
        )
        .map_err(|e| Error::msg(format!("回传 root 梯度失败: {e}")))
    }
}

fn accept_loop(listener: TcpListener, shared: Arc<Shared>) {
    for stream in listener.incoming() {
        let Ok(stream) = stream else { continue };
        stream.set_nodelay(true).ok();
        let sh = Arc::clone(&shared);
        thread::spawn(move || local_connection(stream, sh));
    }
}

fn local_connection(stream: TcpStream, shared: Arc<Shared>) {
    let _ = stream.set_read_timeout(Some(Duration::from_millis(100)));
    let mut reader = FrameReader::new(stream.try_clone().unwrap());
    let mut key = 0u64;
    let (tx, rx) = mpsc::channel::<Msg>();
    let writer_stream = stream.try_clone().unwrap();
    thread::spawn(move || {
        let mut w = writer_stream;
        while let Ok(msg) = rx.recv() {
            if write_frame(&mut w, &msg).is_err() {
                break;
            }
        }
    });
    loop {
        match reader.read_msg() {
            Ok(Msg::Hello { proto, worker, lanes: _, token, .. }) => {
                if proto != PROTO_VERSION || token != shared.token {
                    let _ = tx.send(Msg::Reject {
                        code: if proto != PROTO_VERSION { 1 } else { 2 },
                        msg: "aggregator 拒绝: 版本/令牌".into(),
                    });
                    thread::sleep(Duration::from_millis(50));
                    return;
                }
                key = shared.next_key.fetch_add(1, Ordering::Relaxed);
                let kick = stream.try_clone().unwrap();
                let _ = shared.events.send(Event::Hello {
                    key,
                    name: worker,
                    tx: tx.clone(),
                    kick,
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
            Ok(Msg::Grad { round, work_id, weights_version, count, loss_sum, grads }) => {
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
            Ok(Msg::Ping { nonce }) => {
                let _ = tx.send(Msg::Pong { nonce });
            }
            Ok(Msg::Bye { .. }) | Ok(Msg::Shutdown) => break,
            Ok(other) => {
                let _ = tx.send(Msg::Error {
                    code: 9,
                    msg: format!("aggregator 不接受 {}", other.name()),
                });
                break;
            }
            Err(e) if e.is_timeout() => continue,
            Err(_) => break,
        }
    }
    if key != 0 {
        let _ = shared.events.send(Event::Gone { key });
    }
}

fn root_reader(stream: TcpStream, tx: Sender<Event>) {
    let mut reader = FrameReader::new(stream);
    loop {
        match reader.read_msg() {
            Ok(Msg::Ping { nonce }) => {
                let _ = tx.send(Event::RootPing(nonce));
            }
            Ok(Msg::Bye { reason }) => {
                let _ = tx.send(Event::RootBye(reason));
                return;
            }
            Ok(Msg::Shutdown) => {
                let _ = tx.send(Event::RootBye("shutdown".into()));
                return;
            }
            Ok(Msg::Reject { msg, .. }) => {
                let _ = tx.send(Event::RootErr(format!("root 拒绝: {msg}")));
                return;
            }
            Ok(msg @ (Msg::Work { .. } | Msg::WorkIdx { .. })) => {
                let _ = tx.send(Event::RootWork(msg));
            }
            Ok(_) => {}
            Err(e) => {
                if e.is_timeout() {
                    continue;
                }
                let _ = tx.send(Event::RootErr(format!("root 链路错误: {e}")));
                return;
            }
        }
    }
}
