//! microforge — pure-std autograd + flat MLP + Transformer LM + distributed training.
//!
//! Module map:
//! * `autograd` — micrograd-style dynamic graph (`Rc<RefCell<Node>>`), demo + tests
//! * `kernels`  — NEON/SIMD f32 primitives (dot/softmax/rmsnorm/rope/…)
//!   and deterministic parallel chunking used by the Transformer and MLP paths
//! * `mlp`      — flat f32 MLP with hand-written backprop (training hot path)
//! * `transformer` — decoder-only LM: RMSNorm/causal MHA/RoPE/SwiGLU forward+
//!   backward, batched, multi-threaded, KV-cache generation
//! * `dataset`  — `MFD1` binary format + text-to-bin converter
//! * `checkpoint` — `MFCK` atomic checkpoints
//! * `protocol` — `MFCP/1` framed, CRC-checked wire protocol
//! * `master` / `worker` — data-parallel training with dropout tolerance
//! * `trainer`, `cli`, `menu` — local training, CLI and interactive UI

mod autograd;
mod backend;
mod bpe;
mod checkpoint;
mod cli;
mod corpus;
mod crc;
#[cfg(feature = "gpu")]
mod gpu;
mod dataset;
mod dedup;
mod error;
mod gguf;
mod gguf_quant;
mod gguf_tables;
mod interrupt;
mod kernels;
mod lazy;
mod llm_checkpoint;
mod llm_cli;
mod llm_train;
mod master;
mod menu;
mod mlp;
mod optim;
mod platform;
mod asm_kernels;
mod large_model;
mod stream_encode;
mod priority;
mod protocol;
mod aggregator;
mod rng;
mod text_train;
mod trainer;
mod transformer;
mod worker;

#[cfg(unix)]
fn maybe_inhibit() {
    if std::env::var_os("MFO_INHIBITED").is_some() {
        return;
    }
    let first = std::env::args().nth(1).unwrap_or_default();
    if matches!(first.as_str(), "version" | "help" | "--help" | "-h" | "gpu-check" | "hip-check" | "cuda-check" | "musa-check" | "resident-check") {
        return;
    }
    // Only wrap when logind inhibitors are actually available (root/servers
    // without a session may not be able to create them).
    let probe = std::process::Command::new("systemd-inhibit")
        .args(["--what=sleep:idle", "--mode=block", "true"])
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status();
    if !matches!(probe, Ok(s) if s.success()) {
        return;
    }
    // Rebuild the exact original command line from /proc/self/cmdline: when
    // started through the bundled `ld-linux` loader, `current_exe()` is the
    // loader itself and naively re-execing it would drop the program path.
    let Ok(raw) = std::fs::read("/proc/self/cmdline") else {
        return;
    };
    let mut parts: Vec<std::ffi::OsString> = raw
        .split(|b| *b == 0)
        .filter(|b| !b.is_empty())
        .map(|b| unsafe { std::ffi::OsString::from_encoded_bytes_unchecked(b.to_vec()) })
        .collect();
    if parts.is_empty() {
        return;
    }
    let program = parts.remove(0);
    let mut cmd = std::process::Command::new("systemd-inhibit");
    cmd.args([
        "--what=sleep:idle",
        "--mode=block",
        "--who=microforge",
        "--why=training",
    ]);
    cmd.arg(program);
    cmd.args(parts);
    cmd.env("MFO_INHIBITED", "1");
    if let Ok(status) = cmd.status() {
        std::process::exit(status.code().unwrap_or(0));
    }
}

fn main() {
    // Internal helper: enumerate GPU devices in a disposable child process so
    // a vendor driver/OpenCL SIGFPE/SIGSEGV cannot take down the interactive menu.
    if std::env::var_os("MFO_GPU_PROBE").is_some() {
        #[cfg(feature = "gpu")]
        {
            for line in crate::gpu::enumerate_devices() {
                println!("{line}");
            }
        }
        return;
    }
    #[cfg(unix)]
    maybe_inhibit();
    priority::keep_awake();
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let no_admin = args.iter().any(|a| a == "--no-admin");
    // `--opt` = CPU 优化 + 自动 GPU（GEMM-only，经真机验证；attention 仍 opt-in）。
    // 段错误根因（OpenCL 库句柄被提前释放）已修复。
    if args.iter().any(|a| a == "--gpu-transformer" || a == "--opt") {
        std::env::set_var("MFO_GPU_TRANSFORMER", "1");
    }
    if args.iter().any(|a| a == "--opt") {
        std::env::set_var("MFO_OPT", "1");
    }
    args.retain(|a| a != "--no-admin" && a != "--gpu-transformer" && a != "--opt");
    #[cfg(windows)]
    let info_cmd = matches!(
        args.first().map(String::as_str),
        Some("version" | "help" | "--help" | "-h" | "gpu-check" | "hip-check" | "cuda-check" | "musa-check" | "resident-check")
    );
    #[cfg(windows)]
    if !no_admin && !info_cmd && !priority::is_elevated() {
        if std::env::var_os("MFO_ELEVATED").is_some() {
            eprintln!("错误: 自动提权未成功（UAC 被取消或不可用）。");
            eprintln!("可用 --no-admin 跳过提权并直接进入菜单。");
            std::process::exit(1);
        }
        if priority::relaunch_elevated() {
            // The elevated child continues; this process is done.
            std::process::exit(0);
        }
        eprintln!("错误: 自动提权被取消或不可用。");
        eprintln!("可用 --no-admin 跳过提权并直接进入菜单。");
        std::process::exit(1);
    }
    #[cfg(not(windows))]
    if !no_admin && !priority::is_elevated() {
        eprintln!("错误: 需要管理员权限来把训练优先级提升到最高。");
        eprintln!("请用 sudo 运行；或用 --no-admin 跳过并直接进入菜单。");
        std::process::exit(1);
    }
    priority::raise();
    // `mforge run ... | head` closes stdout early.  Rust's print macros panic
    // on EPIPE; turn that specific panic into a silent, successful exit.
    let default_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let msg = info.to_string();
        if msg.contains("Broken pipe") || msg.contains("os error 32") {
            std::process::exit(0);
        }
        default_hook(info);
    }));

    let result = if args.is_empty() {
        menu::run()
    } else {
        cli::dispatch(&args[0], &args[1..])
    };
    if let Err(e) = result {
        eprintln!("错误: {e}");
        std::process::exit(1);
    }
}
