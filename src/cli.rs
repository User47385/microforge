//! Command-line parsing + subcommand dispatch.  No clap: a tiny `--key value`
//! parser is enough for the handful of flags this project needs.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;

use crate::autograd;
use crate::backend::{Backend, Device};
use crate::dataset::{convert_text, ConvertOptions, Delim, HeaderMode, TargetSpec};
use crate::error::{Error, Result};
use crate::master::{serve, ServeOptions};
use crate::trainer::{run_model, train, TrainOptions};
use crate::worker::{run as worker_run, WorkerOptions};

#[derive(Debug, Default)]
pub struct ArgMap {
    vals: HashMap<String, String>,
    flags: HashSet<String>,
}

impl ArgMap {
    pub fn parse(args: &[String]) -> Result<Self> {
        let mut vals = HashMap::new();
        let mut flags = HashSet::new();
        let mut i = 0usize;
        while i < args.len() {
            let a = &args[i];
            let rest = match a.strip_prefix("--") {
                Some(r) => r,
                None => {
                    return Err(Error::msg(format!(
                        "无法识别的参数 `{a}`（只支持 --key value / --flag）"
                    )));
                }
            };
            if let Some((k, v)) = rest.split_once('=') {
                if k.is_empty() {
                    return Err(Error::msg("空参数名"));
                }
                vals.insert(k.to_string(), v.to_string());
                i += 1;
                continue;
            }
            if i + 1 < args.len() && !args[i + 1].starts_with("--") {
                vals.insert(rest.to_string(), args[i + 1].clone());
                i += 2;
            } else {
                flags.insert(rest.to_string());
                i += 1;
            }
        }
        Ok(ArgMap { vals, flags })
    }

    pub fn get(&self, key: &str) -> Option<&str> {
        self.vals.get(key).map(|s| s.as_str())
    }

    pub fn req(&self, key: &str) -> Result<&str> {
        self.get(key)
            .ok_or_else(|| Error::msg(format!("缺少参数 --{key}")))
    }

    pub fn str_or(&self, key: &str, default: &str) -> String {
        self.get(key).unwrap_or(default).to_string()
    }

    pub fn flag(&self, key: &str) -> bool {
        self.flags.contains(key)
            || self
                .vals
                .get(key)
                .map(|v| parse_bool(v).unwrap_or(false))
                .unwrap_or(false)
    }

    pub fn bool_or(&self, key: &str, default: bool) -> Result<bool> {
        match self.get(key) {
            Some(v) => parse_bool(v),
            None => Ok(self.flags.contains(key) || default),
        }
    }

    pub fn u64_or(&self, key: &str, default: u64) -> Result<u64> {
        match self.get(key) {
            Some(v) => Ok(v.parse()?),
            None => Ok(default),
        }
    }

    pub fn usize_or(&self, key: &str, default: usize) -> Result<usize> {
        match self.get(key) {
            Some(v) => Ok(v.parse()?),
            None => Ok(default),
        }
    }

    pub fn usize_opt(&self, key: &str) -> Result<Option<usize>> {
        match self.get(key) {
            Some(v) if !v.trim().is_empty() => Ok(Some(v.parse()?)),
            _ => Ok(None),
        }
    }

    pub fn f32_or(&self, key: &str, default: f32) -> Result<f32> {
        match self.get(key) {
            Some(v) => Ok(v.parse()?),
            None => Ok(default),
        }
    }
}

fn parse_bool(v: &str) -> Result<bool> {
    Ok(match v.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "y" | "on" => true,
        "0" | "false" | "no" | "n" | "off" => false,
        other => return Err(Error::msg(format!("无法解析布尔值 `{other}`"))),
    })
}

pub fn parse_usize_list(s: &str, allow_empty: bool) -> Result<Vec<usize>> {
    let mut out = Vec::new();
    for part in s.split(',') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        out.push(part.parse::<usize>()?);
    }
    if out.is_empty() && !allow_empty {
        return Err(Error::msg("列表为空"));
    }
    Ok(out)
}

pub fn parse_f32_list(s: &str) -> Result<Vec<f32>> {
    let mut out = Vec::new();
    for part in s.split(|c: char| c.is_whitespace() || c == ',') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        let v: f32 = part.parse()?;
        if !v.is_finite() {
            return Err(Error::msg("向量中包含非有限数值"));
        }
        out.push(v);
    }
    if out.is_empty() {
        return Err(Error::msg("向量为空"));
    }
    Ok(out)
}

pub fn default_lanes() -> usize {
    1
}

fn parse_device(a: &ArgMap) -> Result<Device> {
    let mut device = match a.get("device") {
        Some(s) => Device::parse(s)?,
        None => Device::Auto,
    };
    if let Some(gpu) = a.usize_opt("gpu")? {
        device = Device::Gpu(gpu);
    }
    Ok(device)
}

pub fn dispatch(cmd: &str, args: &[String]) -> Result<()> {
    match cmd {
        "help" | "--help" | "-h" => {
            print_help();
            Ok(())
        }
        "version" | "--version" | "-V" => {
            println!("microforge {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        "menu" => crate::menu::run(),
        "convert" => cmd_convert(args),
        "train" => cmd_train(args),
        "run" | "infer" => cmd_run(args),
        "inspect" => cmd_inspect(args),
        "info" => cmd_info(args),
        "bpe-train" => crate::llm_cli::bpe_train(args),
        "tokenize" => crate::llm_cli::tokenize(args),
        "corpus-info" => crate::llm_cli::corpus_info(args),
        "dedup" => crate::llm_cli::dedup(args),
        "lm-train" => cmd_lm_train(args),
        "lm-plan" | "plan" => cmd_lm_plan(args),
        "gpu-check" => gpu_check(args),
        "hip-check" | "rocm-check" => hip_check(args),
        "cuda-check" | "nvidia-check" => cuda_check(args),
        "musa-check" | "mthreads-check" => musa_check(args),
        "resident-check" => resident_check(args),
        "lazy" => cmd_lazy(args),
        "chat" => cmd_chat(args),
        "gguf" => cmd_gguf(args),
        "lm-generate" => cmd_lm_generate(args),
        "train-txt" | "text-train" | "txt" => cmd_train_txt(args),
        "serve" | "master" => cmd_serve(args),
        "aggregator" | "agg" => cmd_aggregator(args),
        "worker" => cmd_worker(args),
        "demo" | "autograd" => {
            autograd::demo();
            Ok(())
        }
        other => Err(Error::msg(format!(
            "未知命令 `{other}`。运行 `mforge help` 查看帮助。"
        ))),
    }
}

fn cmd_convert(args: &[String]) -> Result<()> {
    let a = ArgMap::parse(args)?;
    let inputs_raw = a.get("in").or_else(|| a.get("input")).ok_or_else(|| {
        Error::msg("缺少 --in 输入文件（多个文件用逗号分隔，或重复写 --in 不支持，请用逗号）")
    })?;
    let inputs: Vec<PathBuf> = inputs_raw
        .split(',')
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .collect();
    if inputs.is_empty() {
        return Err(Error::msg("--in 为空"));
    }
    let output = PathBuf::from(a.req("out")?);
    let targets = TargetSpec::parse(a.get("targets").unwrap_or("last:1"))?;
    let label_col = a.usize_opt("label-col")?;
    let header = HeaderMode::parse(a.get("header").unwrap_or("auto"))?;
    let delim = Delim::parse(a.get("delim").unwrap_or("auto"))?;
    let opts = ConvertOptions {
        inputs,
        output: output.clone(),
        targets,
        label_col,
        header,
        delim,
    };
    let s = convert_text(&opts)?;
    println!("已写入: {}", output.display());
    println!(
        "样本 {}  特征 {}  目标 {}  文件 {} 字节",
        s.count, s.feature_dim, s.target_dim, s.bytes
    );
    if !s.labels.is_empty() {
        println!("类别: {:?}", s.labels);
    }
    Ok(())
}

fn cmd_train(args: &[String]) -> Result<()> {
    let a = ArgMap::parse(args)?;
    let resume = a.flag("resume");
    let finetune = a.flag("finetune");
    let data = a.get("data").map(PathBuf::from);
    if !resume && !finetune && data.is_none() {
        return Err(Error::msg("新训练需要 --data"));
    }
    let ckpt = PathBuf::from(a.req("ckpt")?);
    let hidden = parse_usize_list(a.get("hidden").unwrap_or("16"), false)?;
    let lr_default = if finetune { 0.01 } else { 0.05 };
    let opts = TrainOptions {
        data,
        ckpt,
        hidden,
        epochs: a.u64_or("epochs", if resume { 100 } else { 300 })?,
        lr: a.f32_or("lr", lr_default)?,
        momentum: a.f32_or("momentum", 0.9)?,
        weight_decay: a.f32_or("weight-decay", 0.0)?,
        round_samples: a.usize_or("round-samples", 32)?,
        seed: a.u64_or("seed", 42)?,
        lanes: a.usize_or("lanes", default_lanes())?,
        resume,
        finetune,
        reset_momentum: a.bool_or("reset-momentum", finetune)?,
        save_every: a.u64_or("save-every", 25)?,
        log_every: a.u64_or("log-every", 10)?,
        device: parse_device(&a)?,
    };
    train(&opts)
}

fn cmd_run(args: &[String]) -> Result<()> {
    let a = ArgMap::parse(args)?;
    let ckpt = PathBuf::from(a.req("ckpt")?);
    let data = a.get("data").map(PathBuf::from);
    let vector = match a.get("vector") {
        Some(s) => Some(parse_f32_list(s)?),
        None => None,
    };
    run_model(&ckpt, data.as_deref(), vector.as_deref(), parse_device(&a)?)
}

fn cmd_info(args: &[String]) -> Result<()> {
    let a = ArgMap::parse(args)?;
    let device = parse_device(&a)?;
    let build = if cfg!(feature = "gpu") {
        "gpu (纯 std FFI：NVIDIA libcuda / MUSA libmusa)"
    } else {
        "cpu-only（GPU 需动态构建：scripts/build-gpu.sh）"
    };
    println!("microforge {}  构建: {}", env!("CARGO_PKG_VERSION"), build);
    println!("优先级: {}", crate::priority::describe());
    println!("请求设备: {}", device.label());
    match Backend::new(device, 1) {
        Ok(b) => println!("可用设备: {}", b.describe()),
        Err(e) => println!("设备不可用: {e}"),
    }
    Ok(())
}

fn cmd_inspect(args: &[String]) -> Result<()> {
    let a = ArgMap::parse(args)?;
    let path = PathBuf::from(a.req("data")?);
    let ds = crate::dataset::Dataset::load(&path)?;
    println!("数据集: {}", path.display());
    print!("{}", ds.describe());
    Ok(())
}

fn cmd_aggregator(args: &[String]) -> Result<()> {
    let a = ArgMap::parse(args)?;
    let opts = crate::aggregator::AggOptions {
        root: a.req("root")?.to_string(),
        id: a.str_or("id", "agg-1"),
        token: a.str_or("token", ""),
        bind: a.str_or("bind", "0.0.0.0:0"),
        max_workers: a.usize_or("max-workers", 512)?,
        lanes: a.usize_or("lanes", default_lanes())?,
        device: parse_device(&a)?,
        timeout_ms: a.u64_or("timeout-ms", 30_000)?,
        quantize: a.flag("quantize"),
        quantize_weights: !a.flag("no-weight-delta"),
        data: a.get("data").map(PathBuf::from),
    };
    crate::aggregator::run(&opts)
}

fn cmd_serve(args: &[String]) -> Result<()> {
    let a = ArgMap::parse(args)?;
    let data = PathBuf::from(a.req("data")?);
    let ckpt = PathBuf::from(a.req("ckpt")?);
    let hidden = parse_usize_list(a.get("hidden").unwrap_or("16"), false)?;
    let timeout_ms = a.u64_or("timeout-ms", 5000)?;
    let ttl_default = (timeout_ms.saturating_mul(4)).max(60_000);
    let retry_local = if a.flag("no-retry-local") {
        false
    } else {
        a.bool_or("retry-local", true)?
    };
    let opts = ServeOptions {
        data,
        ckpt,
        hidden,
        epochs: a.u64_or("epochs", 300)?,
        lr: a.f32_or("lr", 0.05)?,
        momentum: a.f32_or("momentum", 0.9)?,
        weight_decay: a.f32_or("weight-decay", 0.0)?,
        round_samples: a.usize_or("round-samples", 32)?,
        lanes: a.usize_or("lanes", default_lanes())?,
        bind: a.str_or("bind", "0.0.0.0:7878"),
        token: a.str_or("token", ""),
        timeout_ms,
        worker_ttl_ms: a.u64_or("worker-ttl-ms", ttl_default)?,
        retry_local,
        save_every: a.u64_or("save-every", 25)?,
        seed: a.u64_or("seed", 42)?,
        resume: a.flag("resume"),
        log_every: a.u64_or("log-every", 10)?,
        wait_workers: a.usize_or("wait-workers", 0)?,
        wait_secs: a.u64_or("wait-secs", 30)?,
        device: parse_device(&a)?,
        max_workers: a.usize_or("max-workers", 16_384)?,
        index_work: a.flag("index-work"),
    };
    serve(&opts)
}

fn cmd_worker(args: &[String]) -> Result<()> {
    let a = ArgMap::parse(args)?;
    let master = a.req("master")?.to_string();
    let opts = WorkerOptions {
        master,
        id: a.str_or("id", &format!("worker-{}", std::process::id() % 100000)),
        lanes: a.usize_or("lanes", default_lanes())?,
        token: a.str_or("token", ""),
        max_retries: a.u64_or("max-retries", 0)? as u32,
        device: parse_device(&a)?,
        quantize: a.flag("quantize"),
        data: a.get("data").map(PathBuf::from),
    };
    worker_run(&opts)
}

fn cmd_lazy(args: &[String]) -> Result<()> {
    let a = crate::cli::ArgMap::parse(args)?;
    let opts = crate::lazy::LazyOptions {
        input: std::path::PathBuf::from(a.req("in")?),
        out_dir: std::path::PathBuf::from(a.get("out").unwrap_or("runs/lazy")),
        vocab: a.usize_or("vocab", 32768)?,
        threads: a.usize_or("threads", crate::kernels::par_threads().max(1))?,
        clean: !a.flag("keep"),
        unpack: a.flag("unpack"),
    };
    crate::lazy::run(&opts)
}

fn resident_check(_args: &[String]) -> Result<()> {
    let report = match crate::gpu::backend::vendor() {
        crate::gpu::backend::Vendor::Cuda => {
            crate::gpu::cuda_resident::resident_train_check().map_err(crate::error::Error::msg)?
        }
        crate::gpu::backend::Vendor::Musa => {
            crate::gpu::musa_resident::resident_train_check().map_err(crate::error::Error::msg)?
        }
        _ => crate::gpu::hip::resident_train_check().map_err(crate::error::Error::msg)?,
    };
    println!("{report}");
    Ok(())
}

fn cuda_check(_args: &[String]) -> Result<()> {
    let report = crate::gpu::cuda_resident::gpu_check().map_err(crate::error::Error::msg)?;
    println!("{report}");
    Ok(())
}

fn musa_check(_args: &[String]) -> Result<()> {
    let report = crate::gpu::musa_resident::gpu_check().map_err(crate::error::Error::msg)?;
    println!("{report}");
    Ok(())
}

fn hip_check(_args: &[String]) -> Result<()> {
    let report = crate::gpu::hip::gpu_check().map_err(crate::error::Error::msg)?;
    let path = crate::gpu::hip::resident_path_check().map_err(crate::error::Error::msg)?;
    println!("{report}{path}");
    Ok(())
}

fn gpu_check(_args: &[String]) -> Result<()> {
    #[cfg(feature = "gpu")]
    {
        match crate::gpu::gemm::run_selfcheck() {
            Ok(report) => {
                println!("{report}");
                Ok(())
            }
            Err(e) => Err(Error::msg(e)),
        }
    }
    #[cfg(not(feature = "gpu"))]
    {
        Err(Error::msg("该构建未启用 GPU（需要 --features gpu）"))
    }
}

pub(crate) fn setup_gpu_only() -> Result<()> {
    if std::env::var_os("RUSTICL_ENABLE").is_none() {
        std::env::set_var("RUSTICL_ENABLE", "radeonsi,iris");
    }
    std::env::set_var("MFO_GPU_TRANSFORMER", "1");
    std::env::set_var("MFO_GPU_ONLY", "1");
    // Attention kernels use atomics and are not stable on every driver; keep
    // them opt-in even in pure-GPU mode.  Set MFO_GPU_ATTN=1 to enable.
    if std::env::var_os("MFO_GPU_ATTN").is_none() {
        std::env::set_var("MFO_GPU_ATTN", "0");
    }
    if std::env::var_os("MFO_GPU_SPLIT").is_none() {
        std::env::set_var("MFO_GPU_SPLIT", "1.0");
    }
    if !crate::gpu::gemm::enabled() {
        return Err(crate::error::Error::msg(
            "纯 GPU 模式需要可用的 GPU：AMD 先跑 `hip-check`，NVIDIA 先跑 `cuda-check`；后端默认自动检测，多卡用 MFO_GPU_DEVICE=<序号>。",
        ));
    }
    eprintln!(
        "纯 GPU 模式：{} 后端 GEMM 加速（设备序号 {}，MFO_GPU_SPLIT={}）",
        format!("{:?}", crate::gpu::backend::vendor()).to_lowercase(),
        crate::gpu::gemm::gpu_ordinal(),
        std::env::var("MFO_GPU_SPLIT").unwrap_or_default()
    );
    Ok(())
}

pub(crate) fn cmd_lm_plan(args: &[String]) -> Result<()> {
    let a = ArgMap::parse(args)?;
    let opts = crate::large_model::PlanOptions {
        target: crate::text_train::parse_size(a.req("params")?)?,
        vocab: a.usize_or("vocab", 32000)?,
        world: a.usize_or("world-size", 1)?,
        tp: a.usize_or("tp", 1)?,
        pp: a.usize_or("pp", 1)?,
        zero: a.usize_or("zero", 0)? as u8,
        batch: a.usize_or("batch", 1)?,
        seq: a.usize_or("seq", 2048)?,
        gpu_mem_gb: a.f32_or("gpu-mem-gb", 48.0)? as f64,
    };
    print!("{}", crate::large_model::format_plan(&opts)?);
    Ok(())
}

pub(crate) fn cmd_lm_train(args: &[String]) -> Result<()> {
    let a = ArgMap::parse(args)?;
    let bpe = PathBuf::from(a.req("bpe")?);
    // `--params` is an ergonomic alternative to d-model/heads/layers/d-ff;
    // it uses the BPE vocabulary to derive a matching Transformer shape.
    let (d_model, n_heads, n_layers, d_ff) = if let Some(size_s) = a.get("params") {
        let target = crate::text_train::parse_size(size_s)?;
        let vocab = crate::bpe::Bpe::load(&bpe)?.vocab_size() as usize;
        let (d, h, l, f, actual) = crate::text_train::derive_config(vocab, target);
        eprintln!(
            "模型参数量 --params {size_s}（目标 {target}，vocab {vocab}）→ 实际约 {actual}: d_model={d} / heads={h} / layers={l} / d_ff={f}"
        );
        (d, h, l, f)
    } else {
        (
            a.usize_or("d-model", 128)?,
            a.usize_or("heads", 4)?,
            a.usize_or("layers", 2)?,
            a.usize_or("d-ff", 512)?,
        )
    };
    let opts = crate::llm_train::LmTrainOptions {
        bpe,
        data: PathBuf::from(a.req("data")?),
        ckpt: PathBuf::from(a.req("ckpt")?),
        d_model,
        n_heads,
        n_layers,
        d_ff,
        seq_len: a.usize_or("seq", 64)?,
        max_seq: a.usize_or("max-seq", 512)?,
        batch_size: a.usize_or("batch", 8)?,
        grad_accum: a.usize_or("grad-accum", 1)?,
        workers: a.usize_or("workers", crate::kernels::loader_workers())?,
        steps: a.u64_or("steps", 1000)?,
        lr: a.f32_or("lr", 3e-4)?,
        weight_decay: a.f32_or("weight-decay", 0.1)?,
        grad_clip: a.f32_or("grad-clip", 1.0)?,
        warmup: a.u64_or("warmup", 50)?,
        log_every: a.u64_or("log-every", 10)?,
        save_every: a.u64_or("save-every", 200)?,
        seed: a.u64_or("seed", 42)?,
        rope_theta: a.f32_or("rope-theta", 10000.0)?,
        tie_embeddings: a.flag("tie-embeddings"),
        resume: a.flag("resume"),
        accept_no_autosave: a.flag("IAcceptNoAutoSave"),
    };
    crate::llm_train::train(&opts)
}

pub(crate) fn cmd_lm_generate(args: &[String]) -> Result<()> {
    let a = ArgMap::parse(args)?;
    let prompt_tokens = match a.get("prompt-tokens") {
        Some(s) => Some(
            parse_usize_list(s, false)?
                .into_iter()
                .map(|x| x as u32)
                .collect(),
        ),
        None => None,
    };
    let opts = crate::llm_train::GenerateOptions {
        ckpt: PathBuf::from(a.req("ckpt")?),
        bpe: PathBuf::from(a.req("bpe")?),
        prompt_text: a.get("text").map(|s| s.to_string()),
        prompt_tokens,
        max_new: a.usize_or("max-new", 64)?,
        temperature: a.f32_or("temperature", 0.8)?,
        top_k: a.usize_or("top-k", 40)?,
        seed: a.u64_or("seed", 42)?,
        tokens_only: a.flag("tokens-only"),
    };
    crate::llm_train::generate(&opts)
}

pub(crate) fn cmd_chat(args: &[String]) -> Result<()> {
    let a = ArgMap::parse(args)?;
    let opts = crate::llm_train::ChatOptions {
        ckpt: PathBuf::from(a.req("ckpt")?),
        bpe: PathBuf::from(a.req("bpe")?),
        max_new: a.usize_or("max-new", 128)?,
        temperature: a.f32_or("temperature", 0.8)?,
        top_k: a.usize_or("top-k", 40)?,
        seed: a.u64_or("seed", 42)?,
        ctx: a.usize_or("ctx", 512)?,
    };
    crate::llm_train::chat(&opts)
}

pub(crate) fn cmd_gguf(args: &[String]) -> Result<()> {
    let a = ArgMap::parse(args)?;
    let quant = if let Some(q) = a.get("quant").or_else(|| a.get("quantization")) {
        let u = q.trim().to_ascii_uppercase();
        if u == "IQ2_X" {
            eprintln!("提示: llama.cpp 没有 IQ2_X 类型，按 IQ2_XS 导出");
        }
        crate::gguf_quant::QuantType::parse(q)?
    } else if a.flag("bf16") {
        crate::gguf_quant::QuantType::BF16
    } else if a.flag("half") || a.flag("f16") {
        crate::gguf_quant::QuantType::F16
    } else {
        crate::gguf_quant::QuantType::F32
    };
    let opts = crate::gguf::GgufOptions {
        ckpt: PathBuf::from(a.req("ckpt")?),
        bpe: PathBuf::from(a.req("bpe")?),
        out: PathBuf::from(a.req("out")?),
        quant,
        name: a.get("name").map(|s| s.to_string()),
    };
    crate::gguf::convert(&opts)
}

fn cmd_train_txt(args: &[String]) -> Result<()> {
    let a = ArgMap::parse(args)?;
    let opts = crate::text_train::TextTrainOptions {
        txt: PathBuf::from(a.req("txt")?),
        params: crate::text_train::parse_size(a.req("params")?)?,
        context: crate::text_train::parse_size(a.req("context")?)?,
        ckpt: a.get("ckpt").map(PathBuf::from),
        steps: a.u64_or("steps", 500)?,
        lr: a.f32_or("lr", 3e-4)?,
        batch_size: a.usize_or("batch", 8)?,
        workers: a.usize_or("workers", crate::kernels::loader_workers())?,
        save_every: a.u64_or("save-every", 100)?,
        log_every: a.u64_or("log-every", 10)?,
        seed: a.u64_or("seed", 42)?,
        retrain_bpe: a.flag("retrain-bpe"),
        bpe_bytes: a.usize_or("bpe-bytes", 16_000_000)?,
        accept_no_autosave: a.flag("IAcceptNoAutoSave"),
    };
    crate::text_train::run(&opts)
}

pub fn print_help() {
    println!(
        r#"microforge {version} — 自动微分 + MLP + 自研协议分布式训练（CPU / GPU）

用法:
  mforge <command> [--key value ...]
  mforge                 # 管理员启动；无参数进入交互式菜单
  mforge --no-admin      # 跳过管理员要求，直接进入菜单（优先级可能无法提升）

数据:
  convert   --in a.txt,b.txt --out data.bin [--targets last:1 | idx:2,3]
            [--label-col N] [--header auto|yes|no]
            [--delim auto|comma|tab|space|semicolon|pipe]
  inspect   --data data.bin
  info      [--device cpu|gpu|gpu:N|cuda:N|musa:N|ascend:N|opencl:N|auto]   # 查看构建与设备可用性
  gpu-check                                                                # OpenCL GEMM/融合 kernel 自检（真机验证）
  hip-check                                                                # AMD HIP/ROCm GEMM 自检
  cuda-check                                                               # NVIDIA CUDA resident 自检
  musa-check                                                               # 摩尔线程 MUSA resident 自检
  resident-check                                                           # 显存常驻训练 vs 非常驻 HIP 路径的 loss/梯度/参数一致性
  lazy --in <文件夹> [--out runs/lazy] [--vocab 32768] [--threads N]       # 懒人模式：自动提取文本 -> BPE -> 分词
  --opt：优化2.0 = CPU 优化 + 自动 GPU（GEMM offload；真机 AMD 验证通过）。
    GPU attention 默认关（老驱动可能 GPU reset），可用 MFO_GPU_ATTN=1 开启。
    也可显式 --gpu-transformer；自检失败/错误自动回退 CPU。
    f16(AMP)、融合 SiLU/softmax、融合 attention 前/反向 kernel 已实现并在 gpu-check 中验证；
    attention 已接入训练（cap≤2048、pos_start=0 的训练路径；生成仍走 CPU）。

LLM 数据管线:
  bpe-train --in corpus.txt --out runs/corpus.bpe [--vocab 8192] [--max-unique 100000]
            [--max-bytes 16000000]   # 大语料流式采样训练词表（内存有界，多核计数）
  dedup     --in corpus.txt --out runs/clean.txt [--threshold 0.8] [--ngram 5]
            [--hashes 128] [--bands 16] [--per-line]
  tokenize  --model runs/corpus.bpe --in runs/clean.txt --out runs/corpus.bin
            [--dtype u16|u32] [--per-line]
  corpus-info --data runs/corpus.bin [--verify]

Transformer LM（P1，CPU 参考实现）:
  lm-train  --bpe runs/corpus.bpe --data runs/corpus.bin --ckpt runs/lm.mflm
            [--params 1M]   # 也可用 K/M/B 指定目标参数量（1K=1000，1M=1e6，1B=1e9）
            [--d-model 128] [--heads 4] [--layers 2] [--d-ff 512]
            [--seq 64] [--max-seq 512] [--batch 8] [--grad-accum 1] [--workers 自动=核心数]
            [--steps 1000] [--lr 3e-4] [--weight-decay 0.1] [--grad-clip 1.0]
            [--warmup 50] [--save-every 200] [--tie-embeddings] [--resume]
            [--IAcceptNoAutoSave]   # Ctrl+C 自动保存进度；此开关关闭自动保存
  lm-plan   --params 500B [--vocab 32000] [--world-size 1] [--tp 1] [--pp 1]
            [--zero 0..3] [--batch 1] [--seq 2048] [--gpu-mem-gb 48]
            # 大模型显存/卡数核算；500B 单机 48GB 必然放不下
  lm-generate --ckpt runs/lm.mflm --bpe runs/corpus.bpe --text "..." 
            [--max-new 64] [--temperature 0.8] [--top-k 40] [--tokens-only]
  chat      --ckpt runs/lm.mflm --bpe runs/corpus.bpe
            [--max-new 128] [--temperature 0.8] [--top-k 40] [--ctx 512]
            # 流式对话：显示“模型: ...” → “>>> ”输入 → “AI:”逐 token 输出
  gguf      --ckpt runs/lm.mflm --bpe runs/corpus.bpe --out runs/model.gguf
            [--quant F32|F16|BF16|Q4_0|Q4_1|Q5_0|Q5_1|Q8_0|Q2_K|Q3_K_S|Q3_K_M|Q3_K_L|Q4_K_S|Q4_K_M|Q5_K_S|Q5_K_M|Q6_K|IQ1_S|IQ1_M|IQ2_XXS|IQ2_XS|IQ2_X|IQ3_XXS|IQ3_S|IQ4_XS|IQ4_NL]
            [--half|--f16] [--bf16] [--name 模型名]   # 导出 llama 架构 GGUF

纯文本快速训练（txt 自动转 bin，一句话/一段话即可）:
  train-txt --txt corpus.txt --params 1M --context 512 [--ckpt runs/model.mflm]
            [--steps 500] [--lr 3e-4] [--batch 8] [--workers 自动=核心数] [--bpe-bytes 16000000] [--retrain-bpe]
            [--IAcceptNoAutoSave]   # Ctrl+C 自动保存进度；此开关关闭自动保存

训练 / 推理:
  train     --data data.bin --ckpt runs/xor.ckpt [--hidden 16,16] [--epochs 300]
            [--lr 0.05] [--momentum 0.9] [--round-samples 32] [--lanes 1]
            [--seed 42] [--save-every 25] [--log-every 10]
            [--device cpu|gpu|gpu:N|cuda:N|musa:N|ascend:N|opencl:N|auto]
  train     --ckpt runs/xor.ckpt --resume [--epochs 100] [--data other.bin]
  train     --ckpt runs/xor.ckpt --finetune [--epochs 50] [--lr 0.01] [--data data.bin]
  run       --ckpt runs/xor.ckpt [--data data.bin | --vector "0 1"]
            [--device cpu|gpu|gpu:N|cuda:N|musa:N|ascend:N|opencl:N|auto]

分布式（master 独占数据集）:
  serve     --data data.bin --ckpt runs/dist.ckpt --bind 0.0.0.0:7878
            [--lanes 2] [--round-samples 64] [--epochs 300] [--timeout-ms 5000]
            [--token secret] [--resume] [--save-every 25]
            [--wait-workers N --wait-secs 30]
            [--device cpu|gpu|gpu:N|cuda:N|musa:N|ascend:N|opencl:N|auto]
  worker    --master 192.168.1.10:7878 [--id node-a] [--lanes 4] [--token secret]
            [--max-retries 0] [--device cpu|gpu|gpu:N|cuda:N|musa:N|ascend:N|opencl:N|auto]

其他:
  demo      运行 Rc<RefCell<Node>> 动态图自动微分 XOR 演示
  menu      交互式中文菜单
  help      本帮助

示例（XOR）:
  mforge convert --in data/xor.txt --out data/xor.bin
  mforge train --data data/xor.bin --ckpt runs/xor.ckpt --hidden 8 --epochs 400
  mforge run --ckpt runs/xor.ckpt --vector "0 1"
"#,
        version = env!("CARGO_PKG_VERSION")
    );
}
