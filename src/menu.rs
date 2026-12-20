//! Interactive Chinese menu.  Line based (no raw terminal mode), so it also
//! works over SSH, tmux, scripts fed by stdin and Windows terminals.

use std::collections::HashMap;
use std::fs;
use std::io::{self, Read, Write};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use crate::autograd;
use crate::backend::Device;
use crate::checkpoint::Checkpoint;
use crate::cli::{parse_f32_list, parse_usize_list};
use crate::dataset::{convert_text, ConvertOptions, Dataset, Delim, HeaderMode, TargetSpec};
use crate::error::{Error, Result};
use crate::master::{serve, ServeOptions};
use crate::trainer::{run_model, train, TrainOptions};
use crate::worker::{run as worker_run, WorkerOptions};

const CFG_PATH: &str = "runs/menu.conf";

struct Cfg {
    map: HashMap<String, String>,
}

impl Cfg {
    fn load() -> Self {
        let mut map = HashMap::new();
        if let Ok(text) = fs::read_to_string(CFG_PATH) {
            for line in text.lines() {
                let line = line.trim();
                if line.is_empty() || line.starts_with('#') {
                    continue;
                }
                if let Some((k, v)) = line.split_once('=') {
                    map.insert(k.trim().to_string(), v.trim().to_string());
                }
            }
        }
        for (k, v) in [
            ("data", "data/xor.bin"),
            ("bpe", "runs/corpus.bpe"),
            ("clean_text", "runs/clean.txt"),
            ("token_data", "runs/corpus.bin"),
            ("lm_ckpt", "runs/lm.mflm"),
            ("ckpt", "runs/xor.ckpt"),
            ("text_inputs", "data/xor.txt"),
            ("txt", "data/corpus.txt"),
            ("params", "1M"),
            ("context", "512"),
            ("targets", "last:1"),
            ("header", "auto"),
            ("delim", "auto"),
            ("hidden", "16"),
            ("epochs", "300"),
            ("lr", "0.05"),
            ("momentum", "0.9"),
            ("round_samples", "32"),
            ("lanes", "2"),
            ("seed", "42"),
            ("save_every", "25"),
            ("bind", "0.0.0.0:7878"),
            ("master", "127.0.0.1:7878"),
            ("timeout_ms", "5000"),
            ("device", "cpu"),
        ] {
            map.entry(k.to_string()).or_insert_with(|| v.to_string());
        }
        Cfg { map }
    }

    fn get(&self, key: &str, default: &str) -> String {
        self.map
            .get(key)
            .cloned()
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| default.to_string())
    }

    fn set(&mut self, key: &str, value: impl Into<String>) {
        self.map.insert(key.to_string(), value.into());
    }

    fn save(&self) -> Result<()> {
        if let Some(parent) = PathBuf::from(CFG_PATH).parent() {
            fs::create_dir_all(parent)?;
        }
        let mut keys: Vec<&String> = self.map.keys().collect();
        keys.sort();
        let mut out = String::from("# microforge menu defaults\n");
        for k in keys {
            out.push_str(k);
            out.push('=');
            out.push_str(&self.map[k]);
            out.push('\n');
        }
        fs::write(CFG_PATH, out)?;
        Ok(())
    }
}

fn prompt(label: &str, default: &str) -> Result<String> {
    if default.is_empty() {
        print!("{label}: ");
    } else {
        print!("{label} [{default}]: ");
    }
    io::stdout().flush()?;
    let mut line = String::new();
    let n = io::stdin().read_line(&mut line)?;
    if n == 0 {
        return Err(Error::msg("输入结束"));
    }
    let t = line.trim();
    Ok(if t.is_empty() {
        default.to_string()
    } else {
        t.to_string()
    })
}

fn prompt_usize(label: &str, default: usize) -> Result<usize> {
    let s = prompt(label, &default.to_string())?;
    s.parse::<usize>()
        .map_err(|_| Error::msg(format!("`{s}` 不是非负整数")))
}

fn prompt_u64(label: &str, default: u64) -> Result<u64> {
    let s = prompt(label, &default.to_string())?;
    s.parse::<u64>()
        .map_err(|_| Error::msg(format!("`{s}` 不是非负整数")))
}

fn prompt_f32(label: &str, default: f32) -> Result<f32> {
    let s = prompt(label, &format!("{default}"))?;
    let v: f32 = s
        .parse()
        .map_err(|_| Error::msg(format!("`{s}` 不是浮点数")))?;
    if !v.is_finite() {
        return Err(Error::msg("必须是有限浮点数"));
    }
    Ok(v)
}

fn prompt_bool(label: &str, default: bool) -> Result<bool> {
    let s = prompt(label, if default { "y" } else { "n" })?;
    Ok(match s.trim().to_ascii_lowercase().as_str() {
        "y" | "yes" | "1" | "true" => true,
        "n" | "no" | "0" | "false" => false,
        other => return Err(Error::msg(format!("无法理解 `{other}`，请输入 y/n"))),
    })
}

fn pause() {
    print!("\n按回车继续...");
    let _ = io::stdout().flush();
    let mut s = String::new();
    let _ = io::stdin().read_line(&mut s);
}


fn cpu_summary() -> String {
    let cores = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    #[cfg(target_arch = "x86_64")]
    {
        let mut s = String::from("x86_64");
        if std::arch::is_x86_feature_detected!("avx2") {
            s.push_str(" AVX2");
            if std::arch::is_x86_feature_detected!("fma") {
                s.push_str("+FMA");
            }
        }
        return format!("{s} · {cores} 线程");
    }
    #[cfg(target_arch = "aarch64")]
    {
        let mut s = String::from("aarch64");
        if std::arch::is_aarch64_feature_detected!("neon") {
            s.push_str(" NEON");
        }
        return format!("{s} · {cores} 线程");
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        format!("{} · {cores} 线程", std::env::consts::ARCH)
    }
}

/// Probe the GPU in a child process.  A vendor OpenCL/driver bug can raise
/// SIGFPE/SIGSEGV inside `enumerate_devices` on some hosts; a menu must never
/// die because a status line could not be collected.  The child is the same
/// binary with `MFO_GPU_PROBE=1`; see `main.rs`.
#[cfg(feature = "gpu")]
fn probe_gpu_isolated() -> Option<Vec<String>> {
    let exe = std::env::current_exe().ok()?;
    let mut child = Command::new(exe)
        .arg("--no-admin")
        .env("MFO_GPU_PROBE", "1")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    let deadline = Instant::now() + Duration::from_secs(3);
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                if !status.success() {
                    return None;
                }
                break;
            }
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return None;
                }
                std::thread::sleep(Duration::from_millis(20));
            }
            Err(_) => return None,
        }
    }
    let mut stdout = child.stdout.take()?;
    let mut buf = Vec::new();
    stdout.read_to_end(&mut buf).ok()?;
    let lines: Vec<String> = String::from_utf8_lossy(&buf)
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .map(str::to_string)
        .collect();
    if lines.is_empty() { None } else { Some(lines) }
}

fn device_lines() -> Vec<String> {
    let mut out = Vec::new();
    #[cfg(feature = "gpu")]
    {
        static ONCE: OnceLock<Option<Vec<String>>> = OnceLock::new();
        let gpus = ONCE.get_or_init(probe_gpu_isolated);
        match gpus {
            Some(lines) => {
                for g in lines {
                    out.push(format!("GPU: {g}"));
                }
            }
            None => out.push(
                "GPU: 探测失败（设备枚举子进程异常/超时）；本次使用 CPU，不影响训练参数配置"
                    .to_string(),
            ),
        }
    }
    #[cfg(not(feature = "gpu"))]
    {
        out.push("GPU: 本构建未启用 GPU 后端（--features gpu）".to_string());
    }
    out.push(format!("CPU: {}", cpu_summary()));
    out
}

pub fn run() -> Result<()> {
    let mut cfg = Cfg::load();
    loop {
        println!();
        println!("============================================================");
        println!("  microforge  ·  纯 std 自动微分 / MLP / 自研协议集群");
        println!("============================================================");
        for line in device_lines() {
            println!("  {line}");
        }
        println!(
            "  数据: {}    检查点: {}",
            cfg.get("data", "data/xor.bin"),
            cfg.get("ckpt", "runs/xor.ckpt")
        );
        println!("------------------------------------------------------------");
        println!("   1) 文本 -> bin（数据集，MLP 用）");
        println!("   2) BPE 训练（文本 -> 词表）");
        println!("   3) 分词 -> token 语料（u16/u32）");
        println!("   4) MinHash 去重");
        println!("   5) 查看数据 / 语料信息");
        println!("   6) 训练模型");
        println!("   7) 运行模型");
        println!("   8) 启动 master（分布式）");
        println!("   9) 以 worker 加入集群");
        println!("  10) 自动微分 demo（Rc<RefCell<Node>>）");
        println!("  11) 当前默认配置");
        println!("  12) 导出 GGUF（llama 架构）");
        println!("  13) 懒人模式（文件夹 -> 自动提取 -> BPE -> 分词）");
        println!("  14) 启动 aggregator（分层集群，32 master 用）");
        println!("   0) 退出");
        let choice = match prompt("请选择", "0") {
            Ok(v) => v,
            Err(_) => {
                let _ = cfg.save();
                return Ok(());
            }
        };
        let res: Result<()> = match choice.as_str() {
            "1" => menu_convert(&mut cfg),
            "2" => menu_bpe(&mut cfg),
            "3" => menu_tokenize(&mut cfg),
            "4" => menu_dedup(&mut cfg),
            "5" => {
                println!("  查看内容:");
                println!("    1) 数据集信息（.bin / 标签 / 样本数）");
                println!("    2) token 语料信息（词表大小 / token 数）");
                let sub = prompt("请选择", "1")?;
                match sub.trim() {
                    "1" => menu_inspect(&mut cfg),
                    "2" => menu_corpus_info(&mut cfg),
                    other => Err(Error::msg(format!("无效选项 `{other}`"))),
                }
            }
            "6" => {
                println!("  训练方式:");
                println!("    1) 新模型（MLP）");
                println!("    2) 断点续训");
                println!("    3) 微调（载入权重 + 低学习率）");
                println!("    4) Transformer LM 训练（CPU/GPU 手动权重）");
                println!("    5) 纯 GPU 训练（AMD/OpenCL 云卡，需 gpu-check 通过）");
                let sub = prompt("请选择", "1")?;
                match sub.trim() {
                    "1" => menu_train(&mut cfg, false),
                    "2" => menu_train(&mut cfg, true),
                    "3" => menu_finetune(&mut cfg),
                    "4" => menu_lm_train(&mut cfg, false),
                    "5" => menu_lm_train(&mut cfg, true),
                    other => Err(Error::msg(format!("无效选项 `{other}`"))),
                }
            }
            "7" => {
                println!("  运行方式:");
                println!("    1) MLP 推理 / 数据集评估");
                println!("    2) Transformer 文本生成");
                println!("    3) 流式对话（逐 token 输出）");
                let sub = prompt("请选择", "1")?;
                match sub.trim() {
                    "1" => menu_run(&mut cfg),
                    "2" => menu_lm_generate(&mut cfg),
                    "3" => menu_chat(&mut cfg),
                    other => Err(Error::msg(format!("无效选项 `{other}`"))),
                }
            }
            "8" => menu_serve(&mut cfg),
            "9" => menu_worker(&mut cfg),
            "10" => {
                autograd::demo();
                Ok(())
            }
            "11" => {
                println!("\n配置文件: {CFG_PATH}");
                let mut keys: Vec<&String> = cfg.map.keys().collect();
                keys.sort();
                for k in keys {
                    println!("  {k}={}", cfg.map[k]);
                }
                Ok(())
            }
            "12" => menu_gguf(&mut cfg),
            "13" => menu_lazy(&mut cfg),
            "14" => menu_aggregator(&mut cfg),
            "0" => {
                cfg.save()?;
                println!("已保存配置到 {CFG_PATH}，再见。");
                return Ok(());
            }
            other => Err(Error::msg(format!("无效选项 `{other}`"))),
        };
        if let Err(e) = res {
            eprintln!("\n错误: {e}");
        }
        let _ = cfg.save();
        pause();
    }
}

fn menu_lazy(cfg: &mut Cfg) -> Result<()> {
    println!("\n-- 懒人模式：文件夹 -> 文本 -> BPE -> token 语料 --");
    println!("支持: txt csv tsv json jsonl parquet arrow WARC WAT WET");
    println!("      自动处理 .gz / .zst / zip / tar，多线程提取");
    let input = prompt("数据集文件夹", &cfg.get("lazy_input", "runs/dataset"))?;
    let out_dir = prompt("输出目录", &cfg.get("lazy_out", "runs/lazy"))?;
    let vocab = prompt_usize("BPE 词表大小（256-65535）", 32768)?;
    let threads = prompt_usize("提取线程", crate::kernels::par_threads().max(1))?;
    let clean = prompt_bool("分词后删除中间文本（省磁盘）", true)?;
    let unpack = prompt_bool("自动解压 zip/tar（有压缩炸弹风险，默认否）", false)?;
    let opts = crate::lazy::LazyOptions {
        input: std::path::PathBuf::from(&input),
        out_dir: std::path::PathBuf::from(&out_dir),
        vocab,
        threads,
        clean,
        unpack,
    };
    crate::lazy::run(&opts)?;
    cfg.set("lazy_input", input);
    cfg.set("bpe", format!("{out_dir}/corpus.bpe"));
    cfg.set("token_data", format!("{out_dir}/corpus.bin"));
    cfg.set("lazy_out", out_dir);
    Ok(())
}

fn menu_convert(cfg: &mut Cfg) -> Result<()> {
    println!("\n-- 文本 -> bin --");
    let inputs_raw = prompt(
        "输入文本文件（多个用逗号分隔）",
        &cfg.get("text_inputs", "data/xor.txt"),
    )?;
    let inputs: Vec<PathBuf> = inputs_raw
        .split(',')
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .collect();
    if inputs.is_empty() {
        return Err(Error::msg("没有输入文件"));
    }
    let output = PathBuf::from(prompt("输出 bin", &cfg.get("data", "data/xor.bin"))?);
    let targets_s = prompt("目标列 [last:1 / idx:2,3]", &cfg.get("targets", "last:1"))?;
    let label_s = prompt(
        "标签列（分类任务列号，留空=回归）",
        &cfg.get("label_col", ""),
    )?;
    let header_s = prompt("表头 [auto/yes/no]", &cfg.get("header", "auto"))?;
    let delim_s = prompt("分隔符 [auto/,/tab/space/;]", &cfg.get("delim", "auto"))?;

    let targets = TargetSpec::parse(&targets_s)?;
    let label_col = if label_s.trim().is_empty() {
        None
    } else {
        Some(label_s.trim().parse::<usize>()?)
    };
    let opts = ConvertOptions {
        inputs,
        output: output.clone(),
        targets,
        label_col,
        header: HeaderMode::parse(&header_s)?,
        delim: Delim::parse(&delim_s)?,
    };
    let s = convert_text(&opts)?;
    println!(
        "\n完成: {}  样本 {}  特征 {}  目标 {}  字节 {}",
        output.display(),
        s.count,
        s.feature_dim,
        s.target_dim,
        s.bytes
    );
    if !s.labels.is_empty() {
        println!("类别: {:?}", s.labels);
    }
    cfg.set("text_inputs", inputs_raw);
    cfg.set("data", output.to_string_lossy().to_string());
    cfg.set("targets", targets_s);
    cfg.set("label_col", label_s);
    cfg.set("header", header_s);
    cfg.set("delim", delim_s);
    Ok(())
}

fn menu_train(cfg: &mut Cfg, resume: bool) -> Result<()> {
    if resume {
        println!("\n-- 断点续训 --");
        let ckpt = PathBuf::from(prompt("检查点", &cfg.get("ckpt", "runs/xor.ckpt"))?);
        let ck = Checkpoint::load(&ckpt)?;
        println!(
            "当前: epoch {}  step {}  lr {}  数据 {}",
            ck.epoch, ck.step, ck.lr, ck.data_path
        );
        let data_s = prompt("新数据集（留空=沿用检查点）", "")?;
        let data = if data_s.trim().is_empty() {
            None
        } else {
            Some(PathBuf::from(data_s))
        };
        let epochs = prompt_u64("追加 epoch 数", 100)?;
        let lr = prompt_f32("学习率", ck.lr)?;
        let device_s = prompt("计算设备 [cpu/gpu:0/musa:0/auto]", &cfg.get("device", "cpu"))?;
        let device = Device::parse(&device_s)?;
        let opts = TrainOptions {
            data,
            ckpt: ckpt.clone(),
            hidden: vec![],
            epochs,
            lr,
            momentum: ck.momentum_coef,
            weight_decay: 0.0,
            round_samples: prompt_usize("每批样本数", 32)?,
            seed: 42,
            lanes: prompt_usize("本地计算线程（lanes）", 2)?,
            resume: true,
            finetune: false,
            reset_momentum: false,
            save_every: prompt_u64("每多少 epoch 保存", 25)?,
            log_every: 10,
            device,
        };
        cfg.set("ckpt", ckpt.to_string_lossy().to_string());
        cfg.set("device", device_s);
        train(&opts)
    } else {
        println!("\n-- 重新训练 --");
        let data = PathBuf::from(prompt("数据集 bin", &cfg.get("data", "data/xor.bin"))?);
        let ckpt = PathBuf::from(prompt("检查点输出", &cfg.get("ckpt", "runs/xor.ckpt"))?);
        let hidden_s = prompt("隐藏层（逗号分隔，空=线性）", &cfg.get("hidden", "16"))?;
        let hidden = parse_usize_list(&hidden_s, true)?;
        let epochs = prompt_u64("epoch 数", 300)?;
        let lr = prompt_f32("学习率", 0.05)?;
        let momentum = prompt_f32("momentum", 0.9)?;
        let round_samples = prompt_usize("每批样本数", 32)?;
        let lanes = prompt_usize("本地计算线程（lanes）", 2)?;
        let seed = prompt_u64("随机种子", 42)?;
        let save_every = prompt_u64("每多少 epoch 保存", 25)?;
        let device_s = prompt("计算设备 [cpu/gpu:0/musa:0/auto]", &cfg.get("device", "cpu"))?;
        let device = Device::parse(&device_s)?;
        let opts = TrainOptions {
            data: Some(data.clone()),
            ckpt: ckpt.clone(),
            hidden,
            epochs,
            lr,
            momentum,
            weight_decay: 0.0,
            round_samples,
            seed,
            lanes,
            resume: false,
            finetune: false,
            reset_momentum: true,
            save_every,
            log_every: 10,
            device,
        };
        cfg.set("data", data.to_string_lossy().to_string());
        cfg.set("device", device_s);
        cfg.set("ckpt", ckpt.to_string_lossy().to_string());
        cfg.set("hidden", hidden_s);
        cfg.set("epochs", epochs.to_string());
        cfg.set("lr", lr.to_string());
        cfg.set("momentum", momentum.to_string());
        cfg.set("round_samples", round_samples.to_string());
        cfg.set("lanes", lanes.to_string());
        cfg.set("seed", seed.to_string());
        cfg.set("save_every", save_every.to_string());
        train(&opts)
    }
}

fn menu_finetune(cfg: &mut Cfg) -> Result<()> {
    println!("\n-- 微调 --");
    let ckpt = PathBuf::from(prompt("检查点", &cfg.get("ckpt", "runs/xor.ckpt"))?);
    let ck = Checkpoint::load(&ckpt)?;
    println!(
        "当前: epoch {}  step {}  数据 {}",
        ck.epoch, ck.step, ck.data_path
    );
    let data = PathBuf::from(prompt("微调数据集", &ck.data_path)?);
    let epochs = prompt_u64("epoch 数", 50)?;
    let lr = prompt_f32("学习率", 0.01)?;
    let reset = prompt_bool("重置动量", true)?;
    let device_s = prompt("计算设备 [cpu/gpu:0/musa:0/auto]", &cfg.get("device", "cpu"))?;
    let device = Device::parse(&device_s)?;
    let opts = TrainOptions {
        data: Some(data.clone()),
        ckpt: ckpt.clone(),
        hidden: vec![],
        epochs,
        lr,
        momentum: prompt_f32("momentum", 0.9)?,
        weight_decay: 0.0,
        round_samples: prompt_usize("每批样本数", 32)?,
        seed: 42,
        lanes: prompt_usize("本地计算线程（lanes）", 2)?,
        resume: false,
        finetune: true,
        reset_momentum: reset,
        save_every: prompt_u64("每多少 epoch 保存", 25)?,
        log_every: 10,
        device,
    };
    cfg.set("ckpt", ckpt.to_string_lossy().to_string());
    cfg.set("data", data.to_string_lossy().to_string());
    cfg.set("device", device_s);
    train(&opts)
}

fn menu_run(cfg: &mut Cfg) -> Result<()> {
    println!("\n-- 运行模型 --");
    let ckpt = PathBuf::from(prompt("检查点", &cfg.get("ckpt", "runs/xor.ckpt"))?);
    let device_s = prompt("计算设备 [cpu/gpu:0/musa:0/auto]", &cfg.get("device", "cpu"))?;
    let device = Device::parse(&device_s)?;
    let mode = prompt("模式 1=输入向量 2=评估数据集", "2")?;
    match mode.as_str() {
        "1" => {
            let s = prompt("特征（空格/逗号分隔）", "0 1")?;
            let v = parse_f32_list(&s)?;
            cfg.set("device", device_s);
            run_model(&ckpt, None, Some(&v), device)
        }
        "2" => {
            let data = PathBuf::from(prompt("数据集 bin", &cfg.get("data", "data/xor.bin"))?);
            cfg.set("device", device_s);
            run_model(&ckpt, Some(&data), None, device)
        }
        other => Err(Error::msg(format!("无效模式 `{other}`"))),
    }
}

fn menu_serve(cfg: &mut Cfg) -> Result<()> {
    println!("\n-- 启动 master（分布式 / 单机） --");
    let data = PathBuf::from(prompt("数据集 bin", &cfg.get("data", "data/xor.bin"))?);
    let ckpt = PathBuf::from(prompt("检查点", &cfg.get("ckpt", "runs/dist.ckpt"))?);
    let resume = prompt_bool("从该检查点续训", false)?;
    let hidden_s = prompt("隐藏层（新模型时使用）", &cfg.get("hidden", "16"))?;
    let hidden = parse_usize_list(&hidden_s, true)?;
    let epochs = prompt_u64("追加/总 epoch 数", 300)?;
    let lr = prompt_f32("学习率", 0.05)?;
    let round_samples = prompt_usize("每轮总样本数", 64)?;
    let lanes = prompt_usize("master 本地计算线程", 2)?;
    let bind = prompt("监听地址", &cfg.get("bind", "0.0.0.0:7878"))?;
    let token = prompt("集群 token（留空=不校验）", &cfg.get("token", ""))?;
    let timeout_ms = prompt_u64("worker 超时(ms)", 5000)?;
    let save_every = prompt_u64("每多少 epoch 保存", 25)?;
    let wait_workers = prompt_usize("开始前等待 worker 数（0=立即开始）", 0)?;
    let wait_secs = if wait_workers > 0 {
        prompt_u64("最长等待秒数", 30)?
    } else {
        1
    };
    let device_s = prompt("计算设备 [cpu/gpu:0/musa:0/auto]", &cfg.get("device", "cpu"))?;
    let device = Device::parse(&device_s)?;
    let opts = ServeOptions {
        data: data.clone(),
        ckpt: ckpt.clone(),
        hidden,
        epochs,
        lr,
        momentum: 0.9,
        weight_decay: 0.0,
        round_samples,
        lanes,
        bind: bind.clone(),
        token: token.clone(),
        timeout_ms,
        worker_ttl_ms: (timeout_ms * 4).max(60_000),
        retry_local: true,
        save_every,
        seed: 42,
        resume,
        log_every: 10,
        wait_workers,
        wait_secs,
        device,
        max_workers: 16_384,
        index_work: false,
    };
    cfg.set("data", data.to_string_lossy().to_string());
    cfg.set("device", device_s);
    cfg.set("ckpt", ckpt.to_string_lossy().to_string());
    cfg.set("hidden", hidden_s);
    cfg.set("epochs", epochs.to_string());
    cfg.set("lr", lr.to_string());
    cfg.set("round_samples", round_samples.to_string());
    cfg.set("lanes", lanes.to_string());
    cfg.set("bind", bind);
    serve(&opts)
}

fn menu_aggregator(_cfg: &mut Cfg) -> Result<()> {
    println!("\n-- 分层集群 aggregator（root master 的下级聚合节点） --");
    println!("每台 aggregator 可接最多 512 个 worker；32 台即可承载 16384 workers");
    let root = prompt("root master 地址", "127.0.0.1:7878")?;
    let bind = prompt("本机监听地址", "0.0.0.0:8878")?;
    let id = prompt("aggregator 名称", "agg-1")?;
    let max_workers = prompt_usize("本机最多 worker 数", 512)?;
    let lanes = prompt_usize("本地计算线程", 2)?;
    let token = prompt("集群 token", "")?;
    let data_s = prompt("本地数据集路径（留空=不启用 index 兜底）", "")?;
    let device_s = prompt("计算设备 [cpu/gpu:0/auto]", "cpu")?;
    let opts = crate::aggregator::AggOptions {
        root,
        id,
        token,
        bind,
        max_workers,
        lanes,
        device: Device::parse(&device_s)?,
        timeout_ms: 30_000,
        quantize: true,
        quantize_weights: true,
        data: if data_s.trim().is_empty() { None } else { Some(std::path::PathBuf::from(data_s)) },
    };
    crate::aggregator::run(&opts)
}

fn menu_worker(cfg: &mut Cfg) -> Result<()> {
    println!("\n-- 加入集群 --");
    let master = prompt("master 地址", &cfg.get("master", "127.0.0.1:7878"))?;
    let id = prompt(
        "worker 名称",
        &format!("worker-{}", std::process::id() % 100000),
    )?;
    let lanes = prompt_usize("本机计算线程（lanes）", 4)?;
    let token = prompt("集群 token（留空=不校验）", &cfg.get("token", ""))?;
    let data_s = prompt("本地数据集路径（留空=不启用 index 模式）", &cfg.get("data", ""))?;
    let device_s = prompt("计算设备 [cpu/gpu:0/musa:0/auto]", &cfg.get("device", "cpu"))?;
    let device = Device::parse(&device_s)?;
    cfg.set("master", master.clone());
    cfg.set("device", device_s);
    worker_run(&WorkerOptions {
        master,
        id,
        lanes,
        token,
        max_retries: 0,
        device,
        quantize: false,
        data: if data_s.trim().is_empty() { None } else { Some(std::path::PathBuf::from(data_s)) },
    })
}

fn menu_bpe(cfg: &mut Cfg) -> Result<()> {
    println!("\n-- BPE 训练 --");
    let inputs = prompt(
        "训练文本（逗号分隔）",
        &cfg.get("text_inputs", "data/corpus.txt"),
    )?;
    let out = prompt("BPE 模型输出", &cfg.get("bpe", "runs/corpus.bpe"))?;
    let vocab = prompt_usize("词表大小（256-65535）", 8192)?;
    let max_unique = prompt_usize("最多保留的唯一 chunk 数", 100_000)?;
    let args = vec![
        "--in".into(),
        inputs.clone(),
        "--out".into(),
        out.clone(),
        "--vocab".into(),
        vocab.to_string(),
        "--max-unique".into(),
        max_unique.to_string(),
    ];
    crate::llm_cli::bpe_train(&args)?;
    cfg.set("text_inputs", inputs);
    cfg.set("bpe", out);
    cfg.set("vocab", vocab.to_string());
    Ok(())
}

fn menu_dedup(cfg: &mut Cfg) -> Result<()> {
    println!("\n-- MinHash 去重 --");
    let inputs = prompt(
        "输入文本（逗号分隔）",
        &cfg.get("text_inputs", "data/corpus.txt"),
    )?;
    let out = prompt("输出去重文本", &cfg.get("clean_text", "runs/clean.txt"))?;
    let threshold = prompt_f32("Jaccard 阈值", 0.8)?;
    let ngram = prompt_usize("word n-gram", 5)?;
    let hashes = prompt_usize("MinHash 数量", 128)?;
    let bands = prompt_usize("LSH band 数", 16)?;
    let per_line = prompt_bool("按行当作文档", true)?;
    let mut args = vec![
        "--in".into(),
        inputs.clone(),
        "--out".into(),
        out.clone(),
        "--threshold".into(),
        threshold.to_string(),
        "--ngram".into(),
        ngram.to_string(),
        "--hashes".into(),
        hashes.to_string(),
        "--bands".into(),
        bands.to_string(),
    ];
    if per_line {
        args.push("--per-line".into());
    }
    crate::llm_cli::dedup(&args)?;
    cfg.set("text_inputs", inputs);
    cfg.set("clean_text", out);
    Ok(())
}

fn menu_tokenize(cfg: &mut Cfg) -> Result<()> {
    println!("\n-- 分词 -> token 语料 --");
    let bpe = prompt("BPE 模型", &cfg.get("bpe", "runs/corpus.bpe"))?;
    let inputs = prompt(
        "文本输入（逗号分隔）",
        &cfg.get("clean_text", "runs/clean.txt"),
    )?;
    let out = prompt("语料输出", &cfg.get("token_data", "runs/corpus.bin"))?;
    let dtype = prompt("dtype [u16/u32]", "u16")?;
    let per_line = prompt_bool("按行当作文档", true)?;
    let mut args = vec![
        "--model".into(),
        bpe.clone(),
        "--in".into(),
        inputs,
        "--out".into(),
        out.clone(),
        "--dtype".into(),
        dtype,
    ];
    if per_line {
        args.push("--per-line".into());
    }
    crate::llm_cli::tokenize(&args)?;
    cfg.set("bpe", bpe);
    cfg.set("token_data", out);
    Ok(())
}

fn menu_corpus_info(cfg: &mut Cfg) -> Result<()> {
    println!("\n-- token 语料信息 --");
    let data = prompt("语料文件", &cfg.get("token_data", "runs/corpus.bin"))?;
    let verify = prompt_bool("校验 CRC", true)?;
    let mut args = vec!["--data".into(), data.clone()];
    if verify {
        args.push("--verify".into());
    }
    crate::llm_cli::corpus_info(&args)?;
    cfg.set("token_data", data);
    Ok(())
}

fn menu_lm_train(cfg: &mut Cfg, gpu_only: bool) -> Result<()> {
    if gpu_only {
        println!("\n-- Transformer LM · 纯 GPU 训练（ROCm/CUDA，全部权重在 GPU） --");
    } else {
        println!("\n-- Transformer LM 训练（CPU/GPU 混合，手动权重） --");
    }
    let bpe = prompt("BPE 模型", &cfg.get("bpe", "runs/corpus.bpe"))?;
    let data = prompt("token 语料", &cfg.get("token_data", "runs/corpus.bin"))?;
    let ckpt = prompt("检查点输出", &cfg.get("lm_ckpt", "runs/lm.mflm"))?;
    let resume = prompt_bool("从该检查点续训", false)?;
    let params_s = prompt(
        "模型参数量 [K/M/B，如 1M / 50M / 1B；回车=手动填 d_model/heads/layers/d_ff]",
        &cfg.get("model_params", ""),
    )?;
    let (d_model, heads, layers, d_ff) = if !params_s.trim().is_empty() {
        let target = crate::text_train::parse_size(&params_s)?;
        let vocab = crate::bpe::Bpe::load(std::path::Path::new(&bpe))?.vocab_size() as usize;
        let (d, h, l, f, actual) = crate::text_train::derive_config(vocab, target);
        println!(
            "模型参数量 {}（目标 {}）→ 实际约 {}：d_model={} / heads={} / layers={} / d_ff={}",
            params_s, target, actual, d, h, l, f
        );
        (d, h, l, f)
    } else {
        (
            prompt_usize("d_model", 128)?,
            prompt_usize("heads", 4)?,
            prompt_usize("layers", 2)?,
            prompt_usize("d_ff", 512)?,
        )
    };
    if !params_s.trim().is_empty() {
        cfg.set("model_params", params_s.trim().to_string());
    }
    let seq = prompt_usize("训练 seq", 64)?;
    let max_seq = prompt_usize("最大 seq", seq.max(512))?;
    let batch = prompt_usize("batch", 8)?;
    let workers = prompt_usize("预取线程", 2)?;
    let steps = prompt_u64("训练 step", 1000)?;
    let lr = prompt_f32("lr", 0.0003)?;
    let warmup = prompt_u64("warmup step", 50)?;
    let clip_default = cfg
        .get("lm_clip", "1.0")
        .parse::<f32>()
        .unwrap_or(1.0);
    let clip = prompt_f32("梯度裁剪 clip（0=关闭）", clip_default)?;
    let save_every = prompt_u64("每多少 step 保存", 200)?;
    if !gpu_only {
        let cpu_pct = prompt("CPU 权重 %（0-100，回车=自动；例 5 = CPU5%/GPU95%）", "auto")?;
        if cpu_pct != "auto" {
            let pct: i32 = cpu_pct.parse().unwrap_or(-1);
            if !(0..=100).contains(&pct) {
                return Err(crate::error::Error::msg("CPU 权重必须是 0-100 的整数"));
            }
            if pct >= 100 {
                std::env::remove_var("MFO_GPU_TRANSFORMER");
                std::env::set_var("MFO_GPU_SPLIT", "0");
                println!("权重: CPU 100% / GPU 0%（纯 CPU）");
            } else {
                std::env::set_var("MFO_GPU_TRANSFORMER", "1");
                let gpu = ((100 - pct) as f32) / 100.0;
                std::env::set_var("MFO_GPU_SPLIT", format!("{gpu:.4}"));
                println!("权重: CPU {pct}% / GPU {:.0}%", 100.0 - pct as f32);
            }
        }
    }
    if !gpu_only {
        let resident = prompt_bool("显存常驻训练（HIP，params/grads/Adam 放显存；建议 CPU 0%）", false)?;
        if resident {
            std::env::set_var("MFO_GPU_TRANSFORMER", "1");
            std::env::set_var("MFO_GPU_SPLIT", "1.0");
            std::env::set_var("MFO_GPU_RESIDENT", "1");
            println!("权重: CPU 0% / GPU 100%（显存常驻）");
        }
    }
    let mut args = vec![
        "--bpe".into(),
        bpe.clone(),
        "--data".into(),
        data.clone(),
        "--ckpt".into(),
        ckpt.clone(),
        "--d-model".into(),
        d_model.to_string(),
        "--heads".into(),
        heads.to_string(),
        "--layers".into(),
        layers.to_string(),
        "--d-ff".into(),
        d_ff.to_string(),
        "--seq".into(),
        seq.to_string(),
        "--max-seq".into(),
        max_seq.to_string(),
        "--batch".into(),
        batch.to_string(),
        "--workers".into(),
        workers.to_string(),
        "--steps".into(),
        steps.to_string(),
        "--lr".into(),
        lr.to_string(),
        "--warmup".into(),
        warmup.to_string(),
        "--grad-clip".into(),
        clip.to_string(),
        "--save-every".into(),
        save_every.to_string(),
    ];
    if resume {
        args.push("--resume".into());
    }
    if gpu_only {
        let dev = prompt_usize("GPU 设备序号（MFO_GPU_DEVICE）", 0)?;
        std::env::set_var("MFO_GPU_DEVICE", dev.to_string());
        let resident = prompt_bool("显存常驻训练（HIP：params/grads/Adam 放显存）", true)?;
        if resident {
            std::env::set_var("MFO_GPU_RESIDENT", "1");
        } else {
            std::env::remove_var("MFO_GPU_RESIDENT");
        }
        crate::cli::setup_gpu_only()?;
    }
    crate::cli::cmd_lm_train(&args)?;
    cfg.set("bpe", bpe);
    cfg.set("token_data", data);
    cfg.set("lm_ckpt", ckpt);
    cfg.set("lm_clip", clip.to_string());
    Ok(())
}

fn menu_chat(_cfg: &mut Cfg) -> Result<()> {
    println!("\n-- 流式对话 --");
    let ckpt = prompt("检查点", "runs/model.mflm")?;
    let bpe = prompt("BPE 模型", "runs/model.bpe")?;
    let max_new = prompt_usize("最大新 token 数", 128)?;
    let temperature = prompt_f32("temperature", 0.8)?;
    let top_k = prompt_usize("top-k", 40)?;
    let ctx = prompt_usize("上下文长度", 512)?;
    let seed = prompt_u64("seed", 42)?;
    let args = vec![
        "--ckpt".into(),
        ckpt,
        "--bpe".into(),
        bpe,
        "--max-new".into(),
        max_new.to_string(),
        "--temperature".into(),
        temperature.to_string(),
        "--top-k".into(),
        top_k.to_string(),
        "--ctx".into(),
        ctx.to_string(),
        "--seed".into(),
        seed.to_string(),
    ];
    crate::cli::cmd_chat(&args)
}

fn menu_gguf(_cfg: &mut Cfg) -> Result<()> {
    println!("\n-- 导出 GGUF --");
    let ckpt = prompt("检查点", "runs/model.mflm")?;
    let bpe = prompt("BPE 模型", "runs/model.bpe")?;
    let out = prompt("输出 GGUF 路径", "runs/model.gguf")?;
    let half = prompt_bool("使用 f16", true)?;
    let mut args = vec![
        "--ckpt".into(),
        ckpt,
        "--bpe".into(),
        bpe,
        "--out".into(),
        out,
    ];
    if half {
        args.push("--f16".into());
    }
    crate::cli::cmd_gguf(&args)
}


fn menu_lm_generate(cfg: &mut Cfg) -> Result<()> {
    println!("\n-- Transformer 文本生成 --");
    let ckpt = prompt("检查点", &cfg.get("lm_ckpt", "runs/lm.mflm"))?;
    let bpe = prompt("BPE 模型", &cfg.get("bpe", "runs/corpus.bpe"))?;
    let text = prompt("prompt 文本", "the small model")?;
    let max_new = prompt_usize("生成 token 数", 32)?;
    let temperature = prompt_f32("temperature", 0.8)?;
    let top_k = prompt_usize("top-k", 40)?;
    let seed = prompt_u64("seed", 42)?;
    let args = vec![
        "--ckpt".into(),
        ckpt.clone(),
        "--bpe".into(),
        bpe.clone(),
        "--text".into(),
        text,
        "--max-new".into(),
        max_new.to_string(),
        "--temperature".into(),
        temperature.to_string(),
        "--top-k".into(),
        top_k.to_string(),
        "--seed".into(),
        seed.to_string(),
    ];
    crate::cli::cmd_lm_generate(&args)?;
    cfg.set("lm_ckpt", ckpt);
    cfg.set("bpe", bpe);
    Ok(())
}

fn menu_inspect(cfg: &mut Cfg) -> Result<()> {
    println!("\n-- 数据集信息 --");
    let data = PathBuf::from(prompt("数据集 bin", &cfg.get("data", "data/xor.bin"))?);
    let ds = Dataset::load(&data)?;
    println!("\n{}", data.display());
    print!("{}", ds.describe());
    cfg.set("data", data.to_string_lossy().to_string());
    Ok(())
}

