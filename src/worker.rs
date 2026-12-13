//! Worker agent: connects to a master, receives sample shards, returns
//! gradient sums, and reconnects with backoff if the link drops.
//!
//! Workers are stateless with respect to training: they never own the dataset
//! or the optimizer.  The only cached state is the last weight vector, keyed by
//! its CRC digest, so back-to-back work does not rebuild the net.

use std::net::TcpStream;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use crate::backend::{Backend, Device};
use crate::dataset::Dataset;
use crate::error::{Error, Result};
use crate::mlp::Mlp;
use crate::protocol::{quantize_grads, weights_digest, write_frame, FrameReader, Msg, PROTO_VERSION};

#[derive(Clone, Debug)]
pub struct WorkerOptions {
    pub master: String,
    pub id: String,
    pub lanes: usize,
    pub token: String,
    /// 0 = retry forever, otherwise give up after this many consecutive failures.
    pub max_retries: u32,
    pub device: Device,
    pub quantize: bool,
    /// Local copy of the shared dataset (enables WorkIdx / index-only rounds).
    pub data: Option<PathBuf>,
}

enum End {
    Shutdown,
    Bye,
    Rejected(String),
}

pub fn run(opts: &WorkerOptions) -> Result<()> {
    if opts.lanes == 0 {
        return Err(Error::msg("lanes 必须大于 0"));
    }
    println!(
        "[worker {}] master {}  lanes {}  pid {}",
        opts.id,
        opts.master,
        opts.lanes,
        std::process::id()
    );
    let local_ds: Option<Dataset> = match &opts.data {
        Some(p) => {
            let ds = Dataset::load(p)?;
            println!(
                "[worker {}] 本地数据集 {}: {} 样本",
                opts.id,
                p.display(),
                ds.count
            );
            Some(ds)
        }
        None => None,
    };
    let mut backend = Backend::new(opts.device, opts.lanes)?;
    println!("[worker {}] 计算设备: {}", opts.id, backend.describe());
    let mut attempts = 0u32;
    loop {
        let started = Instant::now();
        match session(opts, &mut backend, &local_ds) {
            Ok(End::Shutdown) => {
                println!("[worker {}] master 已结束训练，退出", opts.id);
                return Ok(());
            }
            Ok(End::Bye) => {
                println!("[worker {}] master 要求退出", opts.id);
                return Ok(());
            }
            Ok(End::Rejected(msg)) => {
                return Err(Error::msg(format!("master 拒绝连接: {msg}")));
            }
            Err(e) => {
                eprintln!("[worker {}] 连接中断: {e}", opts.id);
                if started.elapsed() > Duration::from_secs(60) {
                    attempts = 0; // a stable session resets the retry budget
                }
                attempts += 1;
                if opts.max_retries > 0 && attempts >= opts.max_retries {
                    return Err(Error::msg(format!(
                        "连续 {attempts} 次连接失败，放弃（--max-retries {}）",
                        opts.max_retries
                    )));
                }
                let shift = attempts.min(4);
                let backoff = Duration::from_millis((500u64 << shift).min(8000));
                eprintln!(
                    "[worker {}] {:?} 后重连（第 {} 次）",
                    opts.id, backoff, attempts
                );
                std::thread::sleep(backoff);
            }
        }
    }
}

fn session(opts: &WorkerOptions, backend: &mut Backend, local_ds: &Option<Dataset>) -> Result<End> {
    let stream = TcpStream::connect(&opts.master)
        .map_err(|e| Error::msg(format!("连接 {} 失败: {e}", opts.master)))?;
    stream.set_nodelay(true).ok();
    stream.set_nodelay(true).ok();
    stream.set_read_timeout(Some(Duration::from_secs(300)))?;
    stream.set_write_timeout(Some(Duration::from_secs(60)))?;
    let mut writer = stream
        .try_clone()
        .map_err(|e| Error::msg(format!("克隆 socket 失败: {e}")))?;
    let mut reader = FrameReader::new(stream);

    write_frame(
        &mut writer,
        &Msg::Hello {
            proto: PROTO_VERSION,
            worker: opts.id.clone(),
            lanes: opts.lanes.min(u16::MAX as usize) as u16,
            token: opts.token.clone(),
            version: env!("CARGO_PKG_VERSION").to_string(),
        },
    )
    .map_err(|e| Error::msg(format!("发送 Hello 失败: {e}")))?;

    let reply = reader
        .read_msg()
        .map_err(|e| Error::msg(format!("等待 Welcome 失败: {e}")))?;
    match reply {
        Msg::Welcome {
            worker_key, peers, ..
        } => {
            println!(
                "[worker {}] 已接入 key {}（当前 {} 个 worker），lanes {}",
                opts.id, worker_key, peers, opts.lanes
            );
        }
        Msg::Reject { code, msg } => {
            return Ok(End::Rejected(format!("code {code}: {msg}")));
        }
        other => {
            return Err(Error::msg(format!(
                "握手期望 Welcome，收到 {}",
                other.name()
            )));
        }
    }

    let mut cache: Option<(u32, Mlp)> = None;
    let mut cached_weights: Option<(u32, Vec<f32>)> = None;
    let mut works = 0u64;
    loop {
        match reader.read_msg() {
            Ok(Msg::Work {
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
            }) => {
                let t0 = Instant::now();
                let sizes: Vec<usize> = sizes.iter().map(|&s| s as usize).collect();
                if sizes.len() < 2
                    || feat_dim == 0
                    || target_dim == 0
                    || feat_dim as usize != sizes[0]
                    || target_dim as usize != sizes[sizes.len() - 1]
                {
                    let _ = write_frame(
                        &mut writer,
                        &Msg::Error {
                            code: 2,
                            msg: "work 的网络结构与数据维度不一致".into(),
                        },
                    );
                    return Err(Error::msg("收到非法 work（维度不一致）"));
                }
                let stride = feat_dim as usize + target_dim as usize;
                if count == 0 || samples.len() != count as usize * stride {
                    let _ = write_frame(
                        &mut writer,
                        &Msg::Error {
                            code: 3,
                            msg: "work 样本缓冲区长度不符".into(),
                        },
                    );
                    return Err(Error::msg("收到非法 work（样本长度不符）"));
                }
                if weights_digest(&weights) != digest {
                    let _ = write_frame(
                        &mut writer,
                        &Msg::Error {
                            code: 4,
                            msg: "权重摘要不匹配".into(),
                        },
                    );
                    return Err(Error::msg("权重摘要不匹配，断开重连"));
                }
                cached_weights = Some((weights_version, weights.clone()));
                if cache.as_ref().map(|(d, _)| *d) != Some(digest) {
                    let net = Mlp::from_params(&sizes, weights)?;
                    cache = Some((digest, net));
                }
                let net = &cache.as_ref().expect("cache").1;
                let (grads, loss_sum, got) = backend.compute_packed(
                    net,
                    &samples,
                    feat_dim as usize,
                    target_dim as usize,
                    count as usize,
                )?;
                let reply = if opts.quantize {
                    let (q, scale) = quantize_grads(&grads);
                    Msg::GradQ {
                        round,
                        work_id,
                        weights_version,
                        count: got as u32,
                        loss_sum,
                        scale,
                        grads: q,
                    }
                } else {
                    Msg::Grad {
                        round,
                        work_id,
                        weights_version,
                        count: got as u32,
                        loss_sum,
                        grads,
                    }
                };
                write_frame(&mut writer, &reply)
                    .map_err(|e| Error::msg(format!("回传梯度失败: {e}")))?;
                works += 1;
                if works <= 3 || works.is_multiple_of(10) {
                    println!(
                        "[worker {}] round {} work {}: {} 样本, loss {:.6}, {:.1?}",
                        opts.id,
                        round,
                        work_id,
                        got,
                        (loss_sum / got as f64) as f32,
                        t0.elapsed()
                    );
                }
            }
            Ok(Msg::WorkQ {
                round,
                work_id,
                weights_version,
                sizes,
                scale,
                delta,
                count,
                feat_dim,
                target_dim,
                samples,
            }) => {
                let t0 = Instant::now();
                let sizes: Vec<usize> = sizes.iter().map(|&s| s as usize).collect();
                let Some((ver, wref)) = cached_weights.as_mut() else {
                    let _ = write_frame(
                        &mut writer,
                        &Msg::Error {
                            code: 5,
                            msg: "WorkQ 前没有完整权重".into(),
                        },
                    );
                    return Err(Error::msg("WorkQ 前没有完整权重，断开重连"));
                };
                if *ver + 1 != weights_version || wref.len() != delta.len() {
                    let _ = write_frame(
                        &mut writer,
                        &Msg::Error {
                            code: 6,
                            msg: "WorkQ 版本不连续".into(),
                        },
                    );
                    return Err(Error::msg("WorkQ 版本不连续，断开重连"));
                }
                for (w, &q) in wref.iter_mut().zip(delta.iter()) {
                    *w += q as f32 * scale;
                }
                *ver = weights_version;
                let weights = wref.clone();
                let digest = weights_digest(&weights);
                if sizes.len() < 2
                    || feat_dim == 0
                    || target_dim == 0
                    || feat_dim as usize != sizes[0]
                    || target_dim as usize != sizes[sizes.len() - 1]
                {
                    return Err(Error::msg("WorkQ 维度不一致"));
                }
                let stride = feat_dim as usize + target_dim as usize;
                if count == 0 || samples.len() != count as usize * stride {
                    return Err(Error::msg("WorkQ 样本长度不符"));
                }
                if cache.as_ref().map(|(d, _)| *d) != Some(digest) {
                    let net = Mlp::from_params(&sizes, weights)?;
                    cache = Some((digest, net));
                }
                let net = &cache.as_ref().expect("cache").1;
                let (grads, loss_sum, got) = backend.compute_packed(
                    net,
                    &samples,
                    feat_dim as usize,
                    target_dim as usize,
                    count as usize,
                )?;
                let reply = if opts.quantize {
                    let (q, scale) = quantize_grads(&grads);
                    Msg::GradQ {
                        round,
                        work_id,
                        weights_version,
                        count: got as u32,
                        loss_sum,
                        scale,
                        grads: q,
                    }
                } else {
                    Msg::Grad {
                        round,
                        work_id,
                        weights_version,
                        count: got as u32,
                        loss_sum,
                        grads,
                    }
                };
                write_frame(&mut writer, &reply)
                    .map_err(|e| Error::msg(format!("回传梯度失败: {e}")))?;
                works += 1;
                if works <= 3 || works.is_multiple_of(10) {
                    println!(
                        "[worker {}] round {} work {} (delta): {} 样本, loss {:.6}, {:.1?}",
                        opts.id,
                        round,
                        work_id,
                        got,
                        (loss_sum / got as f64) as f32,
                        t0.elapsed()
                    );
                }
            }
            Ok(Msg::WorkIdx {
                round,
                work_id,
                weights_version,
                digest,
                sizes,
                weights,
                scale,
                delta,
                indices,
            }) => {
                let t0 = Instant::now();
                let Some(ds) = local_ds.as_ref() else {
                    let _ = write_frame(
                        &mut writer,
                        &Msg::Error {
                            code: 7,
                            msg: "收到 WorkIdx 但 worker 未配置 --data".into(),
                        },
                    );
                    return Err(Error::msg("WorkIdx 需要 worker --data"));
                };
                let sizes: Vec<usize> = sizes.iter().map(|&s| s as usize).collect();
                if sizes.len() < 2
                    || sizes[0] != ds.feature_dim
                    || sizes[sizes.len() - 1] != ds.target_dim
                {
                    return Err(Error::msg("WorkIdx 网络结构与本地数据集维度不一致"));
                }
                if indices.iter().any(|&i| i as usize >= ds.count) {
                    return Err(Error::msg("WorkIdx 索引越界"));
                }
                let weights = if !weights.is_empty() {
                    if weights_digest(&weights) != digest {
                        return Err(Error::msg("WorkIdx 权重摘要不匹配"));
                    }
                    cached_weights = Some((weights_version, weights.clone()));
                    weights
                } else {
                    let Some((ver, wref)) = cached_weights.as_mut() else {
                        return Err(Error::msg("WorkIdx delta 前没有完整权重"));
                    };
                    if *ver + 1 != weights_version || wref.len() != delta.len() {
                        return Err(Error::msg("WorkIdx delta 版本不连续"));
                    }
                    for (w, &q) in wref.iter_mut().zip(delta.iter()) {
                        *w += q as f32 * scale;
                    }
                    *ver = weights_version;
                    wref.clone()
                };
                let samples = ds.pack_indices(&indices.iter().map(|&i| i as usize).collect::<Vec<_>>());
                let count = indices.len();
                let net = Mlp::from_params(&sizes, weights)?;
                let (grads, loss_sum, got) = backend.compute_packed(
                    &net,
                    &samples,
                    ds.feature_dim,
                    ds.target_dim,
                    count,
                )?;
                let reply = if opts.quantize {
                    let (q, scale) = quantize_grads(&grads);
                    Msg::GradQ {
                        round,
                        work_id,
                        weights_version,
                        count: got as u32,
                        loss_sum,
                        scale,
                        grads: q,
                    }
                } else {
                    Msg::Grad {
                        round,
                        work_id,
                        weights_version,
                        count: got as u32,
                        loss_sum,
                        grads,
                    }
                };
                write_frame(&mut writer, &reply)
                    .map_err(|e| Error::msg(format!("回传梯度失败: {e}")))?;
                works += 1;
                if works <= 3 || works.is_multiple_of(10) {
                    println!(
                        "[worker {}] round {} work {} (idx): {} 样本, loss {:.6}, {:.1?}",
                        opts.id,
                        round,
                        work_id,
                        got,
                        (loss_sum / got as f64) as f32,
                        t0.elapsed()
                    );
                }
            }
            Ok(Msg::Ping { nonce }) => {
                write_frame(&mut writer, &Msg::Pong { nonce })
                    .map_err(|e| Error::msg(format!("回 Pong 失败: {e}")))?;
            }
            Ok(Msg::Shutdown) => return Ok(End::Shutdown),
            Ok(Msg::Bye { reason }) => {
                println!("[worker {}] 收到 Bye: {}", opts.id, reason);
                if reason.contains("replaced") {
                    // A newer connection with the same id took over; do not
                    // fight it by reconnecting.
                    return Ok(End::Bye);
                }
                // Eviction / stale connection: reconnect with backoff and
                // rejoin.  The master keys workers by connection, so this is
                // always safe.
                return Err(Error::msg(format!("master 要求断开: {reason}")));
            }
            Ok(Msg::Error { code, msg }) => {
                eprintln!("[worker {}] master error {code}: {msg}", opts.id);
            }
            Ok(other) => {
                eprintln!("[worker {}] 忽略 master 消息 {}", opts.id, other.name());
            }
            Err(e) if e.is_timeout() => {
                // No work for 5 minutes: verify the link, then keep waiting.
                let nonce = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_nanos() as u64)
                    .unwrap_or(0);
                if let Err(e) = write_frame(&mut writer, &Msg::Ping { nonce }) {
                    return Err(Error::msg(format!("空闲心跳失败: {e}")));
                }
            }
            Err(e) => {
                return Err(Error::msg(format!("读取失败: {e}")));
            }
        }
    }
}
