# microforge

**纯 Rust 标准库实现的训练框架 · 自动微分 · MLP · Transformer · 全平台 GPU 后端 · 自研分布式协议**

[![Rust](https://img.shields.io/badge/rust-std--only-orange)](https://www.rust-lang.org/)
[![License](https://img.shields.io/badge/license-MIT-blue)](./LICENSE)
[![Platform](https://img.shields.io/badge/platform-Linux%20%7C%20Windows-lightgrey)]()
[![Version](https://img.shields.io/badge/version-2.0.1-blue)]()
[![Dependencies](https://img.shields.io/badge/dependencies-zero-brightgreen)]()

`microforge` 是一个**零第三方 crate** 的深度学习训练框架：自动微分、MLP、Transformer LM、
字节级 BPE 语料管线、GGUF 导出、自研 TCP 分布式训练，以及厂商中立的 GPU 后端。

它的设计目标只有一句话：

> **在最差的硬件上，跑出尽可能好的成绩；同时对所有硬件保持诚实与通用。**

全部算子、线程池、SIMD kernel、GPU 动态加载 FFI、分布式协议均手写实现，不依赖任何第三方库。
支持 Linux x86-64 与 Windows x86-64，GPU 覆盖 AMD / NVIDIA / Intel / 摩尔线程 / 昇腾（按后端能力分层）。

> **English abstract.** `microforge` is a dependency-free deep-learning trainer written in pure Rust
> (`std`-only, no third-party crates; vendor GPU libraries are loaded at runtime). It ships hand-written autograd, MLP and Transformer LM
> training, a byte-level BPE data pipeline, GGUF export, a custom TCP distributed trainer, and a
> vendor-neutral GPU backend: legacy OpenCL for AMD/NVIDIA/Intel, native resident CUDA / HIP /
> MUSA Transformer training with hand-written driver/FFI, and Ascend MLP/OpenCL fallbacks. It is
> built for the worst hardware first: runtime SIMD dispatch, fused kernels, zero-copy-ish workspace
> reuse, and a strict accuracy contract.

---

## 目录

- [新闻](#新闻)
- [为什么是 microforge](#为什么是-microforge)
- [功能总览](#功能总览)
- [快速开始](#快速开始)
- [训练一个语言模型](#训练一个语言模型)
- [GPU 加速](#gpu-加速)
- [性能](#性能)
- [CLI 参考](#cli-参考)
- [环境变量](#环境变量)
- [架构](#架构)
- [构建与发布](#构建与发布)
- [项目结构](#项目结构)
- [状态与局限](#状态与局限)
- [路线图](#路线图)
- [贡献指南](#贡献指南)
- [引用](#引用)
- [许可证](#许可证)

---

## 新闻

- **[2026.12] v2.0.1**（[GitHub Release](https://github.com/User47385/microforge/releases/tag/v2.0.1)）：
  **梯度累积 + 手写 x86-64 汇编 + 500B 资源规划**。`--grad-accum N` 让 batch16 的有效 batch 变为
  `16×N`（N=4 时 W7900D 稳态约 **4550 tok/s**，单步 4290）；手写 AVX2+FMA/AVX-512F 汇编已接入
  `dot`/`sumsq_f64`/`scaled_add`/`mul_assign`（10/10 测试通过）；`lm-plan` 可估算 500B 形状与显存。
  ZeRO/TP/PP 与 MoE 尚在 WIP，不包含在本版本。
- **[2026.12] v2.0.0**（[GitHub Release](https://github.com/User47385/microforge/releases/tag/v2.0.0)）：
  **ROCm/HIP 原生 resident 训练与 BF16 优化**——Radeon PRO W7900D 48GB（ROCm 7.2.4 / gfx1100）上
  1.7B（d2048/32层/ff5632，batch8×seq256）batch8 三步累计 **2731 tok/s**（稳态约 3840），
  batch16 两步累计 **3214 tok/s**（稳态约 4335，显存 94.4%），同机 FP32 3 步累计 1591。
  HIP 现默认 BF16：BF16→BF16 输出 + F32 转换、前向权重转置 NN、BF16 packed attention、
  8 行/block softmax/ds、norm gamma 一次上传、向量化 pack/unpack、C=BF16 的 AdamW wb 写回。
- **[2026.12] v1.0.1 patch**（[GitHub Release](https://github.com/User47385/microforge/releases/tag/v1.0.1)）：
  交互菜单 GPU 探测改为隔离子进程，厂商 OpenCL/驱动 SIGFPE/SIGSEGV 不再拖垮菜单；
  `lm-train --params <K|M|B>` 与交互菜单“模型参数量”自动推导 Transformer 形状；
  README 后端/限制/路线图已与 CUDA/HIP/MUSA resident 实现对齐。
- **[2026.12] v1.0.0 Pre-release**（[GitHub Release](https://github.com/User47385/microforge/releases/tag/v1.0.0)）：
  Transformer LM 训练 / 流式对话 / GGUF 导出；Linux x86-64（GPU / 静态 glibc / musl CPU）与
  Windows x86-64 构建产物；CPU 线程池、寄存器外积反向、AVX2/AVX-512 运行时调度。
- **[2026.12] MUSA S4000 实测**：1.7B（d2048/32层/ff5632，batch8×seq256）**2100 tok/s**（5 步平均，
  同卡基线 988）；设备前/反向、BF16 线性/attention、BF16 激活缓存、向量化 AdamW、sumsq cap。
- **[2026.12] CUDA 实测**：RTX 3080 Ti 12GB 上 `cuda-check` / `resident-check` / 小模型
  `MFO_DEV_LAYERS=0/1` 对比通过；HIP/ROCm 第一批量已编译，尚未在 AMD 实卡验证。
- **[2026.12] GPU 真机验证**：AMD Radeon（Rusticl）`gpu-check` 全部 PASS；
  纯 GPU 训练 loss 与 CPU 一致。
- **[2026.12] 开源**：仓库迁移至 GitHub，MIT License。

> 本项目仍在快速迭代中，接口与数值实现可能变化；生产使用请固定 commit / release。

---

## 为什么是 microforge

大多数训练框架默认你有 A100/H100、有 CUDA、有完整 Python 生态。
microforge 反其道而行：

| 设计原则 | 具体做法 |
|---|---|
| **零依赖** | 只用 `std`：无 BLAS、无 OpenCL crate、无 autograd 库；GPU 驱动用 `dlopen`/`LoadLibrary` 手写 FFI |
| **最差硬件优先** | 老旧 CPU、核显、无 AVX-512 的机器也能训练；所有 SIMD 路径运行时探测并自动回退 |
| **全卡通用** | OpenCL 覆盖 AMD / NVIDIA / Intel；CUDA / HIP / MUSA 走原生 resident Transformer 训练；Ascend 仍为 MLP/OpenCL 回退 |
| **精度优先** | f32 master 与逐位回归测试；MUSA ≥100M 参数默认 BF16 线性/attention（`MFO_MUSA_BF16=0` 回退）；HIP 默认 BF16（C=BF16 输出 + F32 转换，`MFO_HIP_BF16=0` 回退）；CUDA 仍为 FP32 |
| **可部署** | 单文件 / 便携目录 / 自带 glibc 的 Linux 包，Windows 不需要 VC++ 运行库 |
| **可理解** | 扁平的 `Vec<f32>` 参数 + 手写反向，没有魔法；一份代码同时是教学材料与训练器 |

---

## 功能总览

| 模块 | 能力 |
|---|---|
| 自动微分 | `Rc<RefCell<Node>>` 动态图、拓扑排序、反向链式法则、有限差分梯度校验 |
| MLP | 多层全连接、MSE/交叉熵、SGD/Momentum、断点续训、微调、分布式数据并行 |
| Transformer LM | RMSNorm + RoPE + Causal MHA + SwiGLU、KV Cache、f32 手写反向、tie embeddings、checkpoint resume |
| 数据管线 | 字节级 BPE（流式采样训练）、MFTC u16/u32 分片、MinHash/LSH 去重、多线程预取、mmap 读取 |
| GPU | OpenCL 旧路径（GEMM/SiLU/softmax/attention）；CUDA/HIP/MUSA 原生 resident Transformer（MUSA/HIP 含 BF16；CUDA 为 FP32 设备层；CUDA/HIP 均已上卡验证）；Ascend 为 MLP/OpenCL 回退 |
| 推理 | 单条/批量推理、数据集评估、逐 token 流式对话 |
| 导出 | llama 架构 GGUF（F32/F16、GPT-2 BPE tokenizer） |
| 分布式 | 自研 TCP 协议、master 独占数据集、worker 训练、断点续训 |
| 工程化 | 单文件/便携包、Linux 自带 glibc、Windows 静态 CRT、自动提权、防休眠、极限编译 |
| 交互 | 12 项中文菜单（数据/训练/运行/集群/GPU/导出） |

---

## 懒人模式（数据集文件夹一键处理）

菜单 **13**，或：

```bash
./mforge --no-admin lazy --in ~/.cache/huggingface/hub --out runs/lazy --vocab 32768
```

自动扫描 `txt / csv / tsv / json / jsonl / parquet / arrow / WARC / WAT / WET`，
处理 `.gz/.zst`；**多线程提取**（zip/tar 需 `--unpack` 显式启用，防压缩炸弹），然后自动 BPE + 分词，
输出 `runs/lazy/corpus.bpe` 与 `runs/lazy/corpus.bin`。
Parquet/Arrow 需要本机 `python3` + `pyarrow`（云上通常已装）；没有时跳过并提示。

## 快速开始

### 环境要求

- Rust stable（2021 edition；推荐 1.85+）
- Linux x86-64 或 Windows x86-64
- GPU 加速（可选）：显卡厂商提供的 OpenCL 运行时（AMD/NVIDIA/Intel 驱动自带；Linux 也可用
  `mesa-opencl-icd` + Rusticl）

### 从源码构建

```bash
git clone https://github.com/User47385/microforge.git
cd microforge

# CPU 构建（默认也包含 GPU 后端代码，零第三方依赖）
cargo build --release

# 运行
./target/release/mforge --no-admin
```

Linux 默认会尝试提升实时优先级，因此普通用户启动需要 `--no-admin` 跳过提权；Windows 会自动弹出 UAC。

### 30 秒体验：文本 → BPE → token → 训练

```bash
# 1) 训练 BPE 词表（大语料流式采样，内存有界）
./target/release/mforge --no-admin bpe-train \
  --in data/corpus.txt --out runs/corpus.bpe --vocab 8192 --max-bytes 16000000

# 2) 分词为 u16 语料
./target/release/mforge --no-admin tokenize \
  --model runs/corpus.bpe --in data/corpus.txt --out runs/corpus.bin --dtype u16

# 3) 训练 Transformer LM
./target/release/mforge --no-admin lm-train \
  --bpe runs/corpus.bpe --data runs/corpus.bin --ckpt runs/lm.mflm \
  --d-model 128 --heads 4 --layers 2 --d-ff 512 \
  --seq 64 --max-seq 512 --batch 8 --steps 1000 --log-every 10

# 4) 流式对话
./target/release/mforge --no-admin chat --ckpt runs/lm.mflm --bpe runs/corpus.bpe

# 5) 导出 GGUF（llama 架构）
./target/release/mforge --no-admin gguf \
  --ckpt runs/lm.mflm --bpe runs/corpus.bpe --out runs/model.gguf
```

### 交互式菜单

```bash
./target/release/mforge --no-admin
```

```
   1) 文本 -> bin（数据集，MLP 用）        7) 运行模型
   2) BPE 训练（文本 -> 词表）             8) 启动 master（分布式）
   3) 分词 -> token 语料（u16/u32）        9) 以 worker 加入集群
   4) MinHash 去重                        10) 自动微分 demo
   5) 查看数据 / 语料信息                 11) 当前默认配置
   6) 训练模型                            12) 导出 GGUF
   0) 退出
```

训练模型子菜单：新模型 / 断点续训 / 微调 / Transformer LM / **纯 GPU 训练（AMD/云卡）**。

---

## 训练一个语言模型

### 数据管线

```bash
# 大语料流式训练 BPE（默认最多采样 16MB，可调）
mforge --no-admin bpe-train --in corpus.txt --out corpus.bpe --vocab 16384 --max-bytes 16000000

# 可选：MinHash 去重
mforge --no-admin dedup --in corpus.txt --out clean.txt --threshold 0.8

# tokenize（u16 适合 vocab ≤ 65535；支持按行切分文档）
mforge --no-admin tokenize --model corpus.bpe --in clean.txt --out corpus.bin --dtype u16 --per-line

# 检查语料
mforge --no-admin corpus-info --data corpus.bin --verify
```

### 训练配置（9M 参数示例）

```bash
mforge --no-admin lm-train \
  --bpe corpus.bpe --data corpus.bin --ckpt runs/lm-9m.mflm \
  --d-model 320 --heads 5 --layers 4 --d-ff 1280 \
  --seq 128 --max-seq 256 --batch 16 \
  --steps 2000 --lr 3e-4 --warmup 50 --grad-clip 1.0 \
  --save-every 200 --log-every 10
```

也可以只给目标参数量，由 BPE 词表自动推导 `d_model/heads/layers/d_ff`：

```bash
mforge --no-admin lm-train --bpe corpus.bpe --data corpus.bin --ckpt runs/lm.mflm \
  --params 50M --seq 128 --max-seq 256 --batch 16 --steps 2000
```

`--params` 支持 `K`/`M`/`B` 单位（十进制：`1K=1000`、`1M=1e6`、`1B=1e9`，也支持小数如 `1.5M`）。
该参数会覆盖 `--d-model` / `--heads` / `--layers` / `--d-ff`；启动时会打印目标参数量与推导出的
实际形状。交互式菜单（训练 Transformer LM）也会询问“模型参数量”，直接回车表示手动填写各维度。
`train-txt --params` 同样支持这些单位。大模型推导范围已扩展到 `d_model` 最高 24576、`layers` 最高 256；
例如 500B 目标（vocab 32000）会推导为约 `d_model=16384 / heads=256 / layers=116 / d_ff=65536`。

### 梯度累积（--grad-accum）

`--grad-accum N` 让一个优化器 step 消费 N 个 micro-batch：第 0 个 micro-batch 覆盖梯度，后续
micro-batch 累加；裁剪使用平均 gnorm，更新使用 `1/(batch*N)`，学习率/step 语义不变。有效 batch =
`batch × N`，显存不变。HIP resident 的 dW 与 output-head 路径已接入；非 resident/CPU 走
`fresh_grads` 逻辑。CUDA/MUSA resident 的 dW 覆盖路径尚未接入梯度累积。

```bash
# 有效 batch 32；W7900D 上 batch16+accum2 稳态约 4460 tok/s，accum4 约 4550 tok/s
mforge --no-admin lm-train ... --batch 16 --grad-accum 4
```

### 500B 级模型资源规划（lm-plan）

500B 参数在单张 48GB W7900D（甚至单机 8 卡）上物理放不下：仅训练状态（BF16 权重 + F32 master +
F32 梯度 + BF16 Adam m/v）约 **14 bytes/param ≈ 7TB**，还没算激活。用 `lm-plan` 可以按
TP/PP/ZeRO 与 batch×seq 估算每卡状态、激活和所需卡数：

```bash
# 500B, 1 micro-batch, seq 4096, 1024 卡（tp8×pp8×dp16）ZeRO-3 估算
mforge --no-admin lm-plan --params 500B --vocab 32000   --world-size 1024 --tp 8 --pp 8 --zero 3 --batch 1 --seq 4096 --gpu-mem-gb 48
```

估算输出（激活按 1.7B 实机 168KiB/token/layer 校准，未启用 activation checkpointing）：

- 每卡训练状态约 6.8GB、激活约 10.3GB，合计约 17.1GB，可放入 48GB；
- 但需要 **约 1024 卡**；即使只按状态 7TB 算，也至少需要约 150 张 48GB 卡；
- 8 卡单机（384GB）或当前 1TB 内存单机无法承载 500B 训练；实际需要多机多卡 + ZeRO-3/TP/PP +
  activation checkpointing。
- 当前 1.7B/48GB 单卡实测：batch8 稳态约 3780 tok/s，batch16 稳态约 4290 tok/s，batch16+accum4
  稳态约 4550 tok/s。`500B` 是框架能力目标/规划，不是本机实测结果。

`lm-plan` 的激活是工程近似；真实 500B 训练还需要多节点通信与显存 profiling。

| 参数 | 说明 | 默认 |
|---|---|---|
| `--params` | 目标参数量（K/M/B），自动推导模型形状 | 不启用 |
| `--d-model` | 隐藏维度 | 128 |
| `--heads` | 注意力头数 | 4 |
| `--layers` | 层数 | 2 |
| `--d-ff` | FFN 中间维度 | 512 |
| `--seq` / `--max-seq` | 训练序列长度 / KV 上限 | 64 / 512 |
| `--batch` | 每个 micro-batch 的序列数 | 8 |
| `--grad-accum` | 梯度累积 micro-batch 数（有效 batch = batch × N；HIP/CPU 路径） | 1 |
| `--workers` | 数据预取线程 | 自动 |
| `--tie-embeddings` | 输出投影与 embedding 共享权重 | 关 |
| `--resume` | 从 checkpoint 续训 | 关 |

### 训练监控

`MFO_TIME=1` 会打印每步的 forward / backward / optimizer 以及每层
`qkv / rope_kv / attn / wo / ffn` 耗时，便于定位瓶颈：

```bash
MFO_TIME=1 mforge --no-admin lm-train ...
```

---

## 梯度累积、手写汇编与 500B 规划（v2.0.1）

- **梯度累积**：`--grad-accum N` 已接入 `lm-train`；有效 batch = `batch × N`。W7900D batch16+accum4
  实测稳态约 **4550 tok/s**（单步 4290），loss/gnorm 正常、显存不增加。当前对 HIP resident 与
  CPU/host 路径生效；CUDA/MUSA resident 的 dW 覆盖路径尚未接入。
- **手写 x86-64 汇编**（`src/asm_kernels.rs`，已接入 `src/kernels.rs` 的 `dot`/`sumsq_f64`/
  `scaled_add`/`mul_assign` x86_64 分支）：AVX2+FMA 与可选 AVX-512F；运行期特性检测 + 标量回退，
  aarch64 仍走 NEON。本机（AMD E2-9010，2 vCPU，无 AVX-512F）实际走 `avx2+fma`，10/10 asm 测试通过；
  16K f32 dot 约 4.8µs（标量 82µs）。GPU 主路径仍用 HIP kernel；汇编只加速 CPU 回退/数据管线。
- **500B 规划**：`lm-plan` 支持 500B 形状推导（例如 d=16384/layers=116/ff=65536）和
  ZeRO/TP/PP 显存核算（仅规划，不含训练实现）。500B 训练状态约 7TB，需要多机多卡；当前 1 张 48GB
  W7900D 和 1TB 内存单机不可能训练 500B。
- **未包含在 v2.0.1 的 WIP**：MoE 架构、ZeRO-1 优化器、TP/PP 主路径集成。这些代码保留在开发分支/
  备份中，尚未达到发布标准。

---

## GPU 加速

### 后端矩阵

| 设备 | 后端 | 状态 |
|---|---|---|
| AMD / NVIDIA / Intel（核显与独显） | OpenCL（手写 FFI，运行时选平台/设备） | 旧通用路径；Transformer 训练可用 |
| NVIDIA | CUDA Driver API + NVRTC + cuBLAS（`MFO_GPU_BACKEND=cuda`） | **原生 resident Transformer**；设备前/反向已移植并在 RTX 3080 Ti 小模型验证；线性/attention 仍 FP32，BF16 待移植 |
| 摩尔线程 MUSA | MUSA Driver API + MTRTC + muBLAS（`MFO_GPU_BACKEND=musa`） | **原生 resident Transformer**；BF16 线性/attention；S4000 1.7B 实测 2100 tok/s |
| AMD ROCm/HIP | HIP + hipBLAS（`MFO_GPU_BACKEND=hip`） | **原生 resident Transformer + BF16**；Radeon PRO W7900D 48GB 实测 batch8 稳态约 3840 tok/s、batch16 稳态约 4290 tok/s、batch16+accum4 约 4550 tok/s；`MFO_HIP_BF16=0` 回退 FP32 |
| 昇腾 Ascend | `libascendcl.so` + 预编译算子 | MLP/OpenCL 回退；尚无原生 resident Transformer 验证 |
| CPU | AVX2/FMA，AVX-512（自校验后启用），NEON | 全功能，默认回退路径 |

### 先自检

```bash
mforge --no-admin gpu-check
# 设备: AMD Radeon ...
# gemm_nt/nn/tn 误差、multi_gemm 一致性、silu/softmax/attention 误差
# 结果: ... 成功
```

### 训练加速

```bash
# 推荐：CPU 优化 + 自动 GPU/CPU 切分（自检失败自动回退 CPU）
mforge --no-admin --opt lm-train ...

# 显式 GPU Transformer
mforge --no-admin --gpu-transformer lm-train ...

# 纯 GPU 模式（不做 CPU 回退；GPU 不可用/出错直接报错退出）
# 也可在菜单 6) 训练模型 -> 5) 纯 GPU 训练 中选择
MFO_GPU_ONLY=1 mforge --no-admin lm-train ...

# 多卡机器选择设备
MFO_GPU_DEVICE=1 mforge --no-admin gpu-check
```

### AMD 提示

- Linux 推荐 `mesa-opencl-icd`（Rusticl）：`sudo apt install mesa-opencl-icd clinfo`；
- 程序会自动设置 `RUSTICL_ENABLE=radeonsi,iris`（未设置时）；
- 较老 GCN 显卡的 attention 反向使用原子操作可能导致 GPU reset：
  设置 `MFO_GPU_ATTN=0` 让 attention 留在 CPU，GEMM 仍在 GPU；
- 新卡/云卡可尝试 `MFO_GPU_ATTN=1`。

### 关键开关

| 环境变量 | 说明 |
|---|---|
| `MFO_GPU_TRANSFORMER=1` | 启用 Transformer GPU 路径（`--opt` / `--gpu-transformer` 自动设置） |
| `MFO_GPU_ONLY=1` | 纯 GPU 模式：禁用 CPU 回退，GPU 出错即退出 |
| `MFO_GPU_DEVICE=<n>` | OpenCL 设备序号（多卡） |
| `MFO_GPU_SPLIT=<0..1>` | GPU 负责的行比例；未设置时启动自动测量 |
| `MFO_GPU_MULTI=1` | 启用多 GEMM 批量入队（默认关闭，需按卡验证） |
| `MFO_GPU_ATTN=1/0` | 开启/关闭 GPU attention（默认关） |

---

## 性能

### 基准方法

- 硬件：AMD E2-9010（2 个 CPU 核心共享 FPU）+ AMD Radeon R7 M340（老 GCN）；
- 模型：9M 参数（`d=320, heads=5, layers=4, d_ff=1280`），`seq=128, batch=8`，1024 token/step；
- 指标：`--workers 1`、固定数据、`MFO_TIME=1`，取稳定后每步耗时/吞吐。

> 该机器 CPU 双核共享浮点单元，多线程几乎不提速，属于“最差硬件”参考系；
> 现代多核 CPU 与云 GPU 上的绝对性能会显著更高。

### 本机参考数据

| 阶段 | 9M 模型单步 | 相对初版 |
|---|---|---|
| v1.0.0 初版 | ~14 s | 1.0× |
| CPU 线程池 + 融合反向 + 寄存器外积 | ~9 s | ~1.55× |
| 前向 oi 分块 + 输出投影连续重排 | **~7.7 s** | **~1.8×** |
| 8M 模型 `zero_grads_fast`（内存带宽专项） | 10 step CPU 时间 −8.8% | — |
| GPU（本机老 GCN，`gpu-check` PASS） | loss 与 CPU 一致 | 真机验证通过 |

### 主要优化技术

- **CPU**：持久化线程池、线程本地 scratch、`zero_grads_fast`（首次写入赋值）、
  `outer_acc8`（8 行寄存器外积）、行分块/oi 分块 GEMM、融合 RMSNorm 反向、dot8/dot4、
  AVX2/FMA（AVX-512 为 opt-in，默认关闭）；
- **内存**：删除中间缓冲、logits/CE 原地写回、梯度首写、激活复用；
- **GPU**：OpenCL 64×64 tile + 每线程 4×4 寄存器累加、多 GEMM 批量入队（共享激活只传一次）、
  权重显存常驻缓存（按 optimizer step 失效）、GPU/CPU 自动切分；
- **工程**：极限编译（LTO/fat、panic=abort、strip）、Linux 自带 glibc、Windows 静态 CRT。

### 目标

路线图目标：**同一硬件上相对初版 10× 吞吐**。当前进度与差距在
[路线图](#路线图) 中持续更新；不会用降低精度换数字。

---

## CLI 参考

| 命令 | 用途 |
|---|---|
| `convert` | 文本 → MLP 数据集（多文件、标签列、分隔符自动识别） |
| `train` | 训练 MLP（`--resume` 续训、`--finetune` 微调、`--device` 选设备） |
| `run` | MLP 推理 / 数据集评估 |
| `serve` / `worker` | 自研 TCP 分布式训练（master 独占数据集） |
| `demo` | 动态图自动微分 XOR 演示 |
| `menu` | 交互式中文菜单 |
| `bpe-train` | 字节级 BPE 词表（流式采样、多核计数） |
| `dedup` | MinHash/LSH 去重 |
| `tokenize` | 文本 → u16/u32 token 语料 |
| `corpus-info` | 语料信息/校验 |
| `lm-train` | Transformer LM 训练（CPU/GPU、断点续训） |
| `lm-generate` | Transformer 文本生成 |
| `chat` | 逐 token 流式对话 |
| `gguf` | 导出 llama 架构 GGUF |
| `train-txt` | 纯文本快速训练（自动 BPE + 转 bin + 训练，CLI） |
| `gpu-check` | OpenCL GEMM/融合 kernel 自检（真机验证） |
| `info` | 构建信息与设备可用性 |

完整参数：`mforge --no-admin help`。

---

## 环境变量

| 变量 | 作用 |
|---|---|
| `MFO_TIME=1` | 打印训练分段耗时 |
| `MFO_GPU_TRANSFORMER=1` | 启用 Transformer GPU 路径 |
| `MFO_GPU_ONLY=1` | 纯 GPU 模式（严格，不回退） |
| `MFO_GPU_DEVICE=<n>` | OpenCL 设备序号 |
| `MFO_GPU_SPLIT=<0..1>` | GPU 行占比（默认自动测量） |
| `MFO_GPU_MULTI=1` | 启用多 GEMM 批量入队（默认关闭，需按卡验证） |
| `MFO_GPU_ATTN=1/0` | GPU attention 开关（默认关） |
| `MFO_GPU_BACKEND=hip/cuda/ascend/cpu` | 手动指定后端；默认自动检测（AMD→HIP，NVIDIA→CUDA，昇腾→检测后回退 CPU） |
| `MFO_GPU_BACKEND=opencl` | 仅调试用：恢复旧 OpenCL GEMM 路径 |
| `MFO_HIP_LIB` / `MFO_HIPRTC_LIB` / `MFO_HIP_INCLUDE` | 手动指定 ROCm 库/头文件路径 |
| `MFO_HIP_ARCH=gfx1100` | 覆盖自动检测的 gfx 架构 |
| `MFO_AVX512=1` | 启用 AVX-512（默认关闭；自校验通过才生效） |
| `MFO_2D=1` | 启用前向 GEMM 2D（行×输出列）多核切分（默认关闭） |
| `MFO_PAR=<n>` | 强制并行块数（调试/复现用；不同 n 会改变归约顺序） |
| `MFO_GPU_FORCE=1` | 在老 GCN 上强制启用 GPU Transformer（默认自动回 CPU） |
| `MFO_GPU_SKIP_ATTN_CHECK=1` | `gpu-check` 跳过 attention 自检（驱动卡住时定位用） |
| `MFO_GPU_TRACE=1` | 逐 GPU 算子打印 start（卡死时定位最后一个算子） |
| `MFO_GPU_TIMEOUT=<s>` | GPU 单算子看门狗超时（默认 60s，超时打印算子并退出码 124） |
| `MFO_NO_POOL=1` | 回退到旧线程调度（A/B 调试） |
| `MFO_NO_PRIORITY=1` | 跳过提权/亲和设置（便于多核扩展性测试） |
| `--no-admin`（命令行参数） | 跳过管理员/提权要求 |
| `MFO_ELEVATED=1` | 自动提权子进程内部标记（勿手动设置） |

---

## 架构

### 参数与反向

- 全部参数存于一个扁平 `Vec<f32>`，按层布局（embedding → 每层 QKV/Wo/FFN → final norm → 输出投影）；
- 前向/反向手写，梯度写入另一个 `Vec<f32>`；
- Transformer 使用 RMSNorm + RoPE + Causal MHA + SwiGLU，KV Cache 支持增量生成；
- 优化器 AdamW（f64 偏差校正）+ 梯度裁剪 + 余弦学习率 + warmup。

### 核心模块

| 文件 | 职责 |
|---|---|
| `src/kernels.rs` | SIMD（AVX2/FMA、AVX-512、NEON）+ 持久化线程池 + scratch 复用 |
| `src/transformer.rs` | 模型布局、融合前向/反向、注意力、生成、GGUF 数据源 |
| `src/optim.rs` | AdamW、梯度范数、AVX2 向量化更新 |
| `src/bpe.rs` / `corpus.rs` | 字节级 BPE、语料 mmap、多线程预取 |
| `src/llm_train.rs` | 训练/恢复/保存/生成/对话 |
| `src/gpu/gemm.rs` | OpenCL 旧路径：上下文、kernel、GEMM/attention 融合、权重缓存 |
| `src/gpu/opencl.rs` | OpenCL 平台/设备发现、ICD 候选、FFI 表 |
| `src/gpu/driver.rs` | 旧版 CUDA / MUSA / Ascend 动态加载与 MLP kernel |
| `src/gpu/musa_resident.rs` | MUSA resident Transformer 训练（驱动 API + MTRTC + muBLAS，BF16） |
| `src/gpu/cuda_resident.rs` | CUDA resident Transformer 训练（Driver API + NVRTC + cuBLAS） |
| `src/gpu/hip.rs` | HIP/ROCm resident Transformer 训练 + 后端分发 |
| `src/gguf.rs` | GGUF v3 导出（llama 架构 + GPT-2 BPE） |
| `src/priority.rs` | 实时优先级、CPU 亲和、防休眠、自动提权 |
| `src/master.rs` / `worker.rs` | 自研 TCP 分布式训练 |

### GPU 设计

- 零 crate：手写 `dlopen`/`dlsym`（Unix）与 `LoadLibrary`/`GetProcAddress`（Windows）；
- OpenCL 旧路径在运行时编译 kernel，自动探测平台/设备并缓存；
- 原生 resident 路径：CUDA（NVRTC + cuBLAS）、MUSA（MTRTC + muBLAS）、HIP（hipRTC + hipBLAS）；
  设备前/反向、层间 `dcur`、`xin`/`xmid` 缓存与优化器状态都由各后端自管理；
- 所有权明确：上下文、程序对象、kernel、缓冲池、权重缓存均有生命周期管理；
- 任何 GPU 错误触发熔断，回退 CPU（纯 GPU 模式下直接报错退出）。

---

## 构建与发布

```bash
# 通用云主机构建（推荐发布/云卡：x86-64-v3，AMD EPYC / Intel Haswell+ 均兼容）
RUSTFLAGS="-C target-cpu=x86-64-v3 -C panic=abort -C relocation-model=static \
  -C link-arg=-no-pie -C strip=symbols" cargo build --release

# 日常开发（快速）：opt-level 仍是 3，但 no LTO + 16 codegen units + incremental
./scripts/build-fast.sh           # 首次全量，之后改代码通常几秒

# 接近发布的检查：opt-level 3，thin LTO + 16 codegen units + incremental
./scripts/build-quick.sh          # 首次全量，之后改代码通常 10–30 秒

# 发布：保持 fat LTO / codegen-units=1，效率参数完全不变
./scripts/build-release.sh

# 只做语法/类型检查（最快）
cargo check --profile quick

# 仅本机加速（-C target-cpu=native；会生成 XOP/TBM/FMA4 等本机指令，
# 跨机器复制可能 Illegal instruction，云主机务必用上面的 v3 构建）

# 便携目录（二进制 + 示例语料 + 启动脚本）
./scripts/build-portable.sh

# 单文件 CPU 静态二进制
./scripts/build-single.sh

# GPU 单文件
./scripts/build-gpu.sh

# 针对本机 CPU 的极限构建（-C target-cpu=native，仅本机使用，勿跨机复制）
./scripts/build-native.sh
```

Windows 交叉编译（Linux 主机，llvm-mingw）：

```bash
export CARGO_TARGET_X86_64_PC_WINDOWS_GNU_LINKER="$PWD/toolchain/bin/x86_64-w64-mingw32-gcc"
RUSTFLAGS="-C target-cpu=x86-64-v3 -C panic=abort -C target-feature=+crt-static -C strip=symbols" \
  cargo build --release --target x86_64-pc-windows-gnu
```

发布产物：

- `trainer/Linux/`：ELF x86-64，自带 glibc（`lib/`）与 `启动.sh`，不依赖系统 glibc 版本；
- `trainer/Windows/mforge.exe`：PE32+ x86-64，仅依赖系统 DLL（UCRT/kernel32/ws2_32），无需 VC++ 运行库。

---

## 项目结构

```
microforge/
├── src/
│   ├── kernels.rs        # SIMD + 线程池 + 算子融合
│   ├── transformer.rs    # Transformer 前向/反向/生成
│   ├── optim.rs          # AdamW / 梯度裁剪
│   ├── bpe.rs            # 字节级 BPE
│   ├── corpus.rs         # 语料 mmap / 预取
│   ├── llm_train.rs      # LM 训练 / 对话 / 生成
│   ├── gguf.rs           # GGUF 导出
│   ├── gpu/              # OpenCL 旧路径 + CUDA/HIP/MUSA resident 后端 + Ascend 回退
│   ├── master.rs worker.rs protocol.rs   # 分布式
│   ├── priority.rs       # 提权 / 亲和 / 防休眠
│   └── menu.rs cli.rs    # 交互菜单 / 命令行
├── scripts/              # 构建、冒烟、集群、GPU 验证脚本
├── data/                 # 示例语料
├── trainer/              # 发布产物（Linux / Windows）
└── Cargo.toml            # 零 dependencies
```

---

## 状态与局限

v2.0.1 已发布，项目仍在快速迭代；以下边界请在评估/生产使用前确认：

- **性能目标未达成**：MUSA S4000 1.7B 当前 **2100 tok/s**（5 步平均）；ROCm W7900D 当前
  **batch8 稳态约 3840 tok/s、batch16 稳态约 4335 tok/s**；两者目标 5000 均未达成。MUSA 受
  57.2T muBLAS BF16 峰值限制；ROCm 受 87T C16 GEMM 峰值和 attention/optimizer 非 GEMM 开销限制。
  详见下文 [5000 的差距](#5000-的差距与下一步) 与 ROCm 实机验证；自研 WMMA 5.77T、MUTLASS
  最好 32.48T，均未超过 muBLAS。
- **后端能力不完全对等**：MUSA 有 BF16 线性/attention；CUDA 设备前/反向已移植并在 RTX 3080 Ti
  验证，但 BF16 GEMM/attention 与 BF16 权重写回尚未移植（当前 FP32）；ROCm/HIP 已在 W7900D 上
  验证 BF16 路径（batch8 稳态约 3840、batch16 稳态约 4335 tok/s，C=BF16 输出 + F32 转换）；
  Ascend 仍是 MLP/OpenCL 回退。Windows 只验证交叉编译，GPU 未实机跑。
- **显存/扩展性**：常驻路径把参数、梯度、Adam 状态和 FFN/attention 激活缓存都留在显存；1.7B
  需约 40GB 以上，12GB 卡只能做小模型验证。没有 activation checkpointing / CPU offload / ZeRO；
  分布式是最小数据并行，不支持张量/流水并行，且未与 GPU 常驻路径组合验证。
- **数值/确定性**：MUSA 对 ≥100M 参数默认开启 BF16；HIP 默认 BF16（C=BF16 输出 + F32 转换），
  1.7B batch8 loss 与 FP32 仅差 BF16 舍入级别（约 0.005 内）；`resident-check` BF16 误差约
  dloss 7.39e-4 / dgnorm 3.82e-3，f32 路径逐值一致。`gnorm` 的 `k_sumsq` 使用原子累加，
  求和顺序不固定，clip 细节存在微小运行间差异。`MFO_FUSE_ADAM=1` 更慢且 gnorm 有差异，不推荐。
- **旧 OpenCL 路径边界**：老 GCN（如 Radeon R7/R9 一代）驱动长时间运行不稳定，程序会自动
  检测并回退 CPU（`MFO_GPU_FORCE=1` 可强制）；OpenCL attention 自检默认跳过（`MFO_GPU_ATTN=1`
  才启用）；GPU 看门狗默认 60s，卡死时退出码 124。
- **模型/功能范围**：只覆盖 Transformer LM（RMSNorm / RoPE / 因果 MHA / SwiGLU），没有 LLaMA
  变体、MoE、预训练权重发布；f16/AMP 只做自检探测，没有默认接入训练；GGUF 的 IQ 量化是简化
  最近邻搜索，`IQ2_X` 实际落到 `IQ2_XS`。
- **构建/文档**：v2.0.1 为当前发布版，无 CI；Windows 交叉编译需手动补 `.toolchain/mingw-extra`
  的 `libgcc` 路径；Linux GPU 版依赖厂商驱动，musl 单文件固定 CPU-only。aarch64 本次未重建，
  macOS 不支持。旧 CPU 基准不代表现代云硬件；本文性能数据以 S4000 / RTX 3080 Ti / Radeon
  PRO W7900D 实测为准。

## 路线图

- [x] 自动微分 / MLP / 分布式
- [x] 字节级 BPE + token 语料管线
- [x] Transformer LM（RMSNorm/RoPE/MHA/SwiGLU）
- [x] 流式对话 + GGUF 导出
- [x] OpenCL GPU 后端（AMD/NVIDIA/Intel）+ 真机自检
- [x] CPU 线程池 / 融合反向 / 寄存器外积 / 内存带宽优化
- [x] GPU 权重缓存 / 多 GEMM 批量入队 / 自动 CPU-GPU 切分
- [x] CUDA / MUSA / HIP 的 resident Transformer 原生路径（MUSA / CUDA / HIP 均已上卡验证；
      Ascend 仍走 OpenCL/MLP）
- [x] MUSA BF16 线性/attention + 设备前/反向 + 向量化 AdamW + sumsq cap
- [x] HIP/ROCm BF16 GEMM、packed attention、wb 写回、1.7B 实机验证（W7900D；batch16 稳态约 4335 tok/s）
- [ ] **同一硬件 10× 吞吐 / 5000 tok/s**（MUSA 57T、ROCm 87T GEMM 峰值 + 非 GEMM 开销限制；
      当前现实上限约 4300–4700）
- [ ] CUDA BF16 GEMM/packed attention 与 1.7B 显存内验证
- [ ] FlashAttention / 逐层 kernel 融合 / 更快的 gnorm 与 AdamW
- [ ] 自研 SQMMA/TME 或可超过 57T 的 GEMM（WMMA/MUTLASS 原型已验证，尚未超过 muBLAS）
- [ ] Ascend 原生 resident Transformer
- [ ] 统一 `--bench`：每台机器自动报告 tok/s 与瓶颈
- [ ] 更多模型结构（LLaMA 变体、MoE 实验）
- [ ] 预训练模型与数据集发布
- [ ] CI：Linux/Windows 构建 + CUDA/MUSA/ROCm 真机自检

---

## 贡献指南

- 核心原则：**不引入第三方 crate**（保持零依赖与可审计性）；
- 性能改动必须附带：正确性验证、`cargo test --release`、以及可复现的基准数据；
- 数值改动需要说明精度影响；CPU/GPU 结果不一致视为 bug；
- 提交前请运行：

```bash
cargo fmt
cargo test --release
mforge --no-admin gpu-check   # 有 GPU 时
```

- Issue 模板：环境（CPU/GPU/驱动）、命令、`gpu-check`/`MFO_TIME` 输出、预期与实际。

---

## 引用

如果本项目对你的工作有帮助，可以引用：

```bibtex
@software{microforge2026,
  title  = {microforge: dependency-free deep learning trainer in pure Rust},
  author = {User47385 and microforge contributors},
  year   = {2026},
  url    = {https://github.com/User47385/microforge}
}
```

## 许可证

本项目使用 **MIT License**，见 [LICENSE](./LICENSE)。

---

## 致谢

- 灵感来自 micrograd 的教学式自动微分、llama.cpp 的极简工程哲学；
- 感谢所有在老旧硬件上坚持训练模型的人——本项目为他们而写。

> **We build for the worst hardware, and we ship for every hardware.**

## 显存带宽相关环境变量

- `MFO_ATTN_FP32=1`：attention 反向 p/ds 矩阵改用 fp32（默认 t>=128 时用 fp16，省一半带宽）。
- `MFO_ADAM_FP32=1`：AdamW m/v 强制 fp32（默认参数量 >=100M 时用 bf16，m/v 带宽减半）。
- `MFO_GPU_TRACE=1`：打印厂商 BLAS/attention kernel 阶段，调试用，正常训练建议关闭。

## 摩尔线程 MUSA（MTT S4000 / mp_22）

同一份 Linux 二进制同时支持 HIP / CUDA / MUSA；MUSA 走 **MUSA Driver API + MTRTC 运行时编译 + muBLAS + resident 训练**。

要求（缺一不可）：
- 匹配版本的 MUSA Linux Driver（`mthreads-gmi` 能看到卡）
- MUSA Toolkit（提供 `/usr/local/musa/include`、`libmtrtc.so`、`libmublas.so`）
- S4000 使用 `mp_22`（默认；可用 `MFO_MUSA_ARCH=mp_22` 指定）
- MUSA 驱动、运行时、Toolkit 版本必须匹配；版本错配可能不报错但算错数

检查与训练：
```bash
export MFO_GPU_BACKEND=musa
./mforge --no-admin musa-check          # 设备名、muBLAS/GEMM 误差、resident 自检
./mforge --no-admin resident-check      # tiny 模型 resident vs 参考
MFO_GPU_ONLY=1 MFO_GPU_SPLIT=1.0 MFO_GPU_ATTN=1 MFO_GPU_MULTI=1 \
MFO_GPU_RESIDENT=1 MFO_TIME=1 \
timeout 180 ./mforge --no-admin lm-train ... --steps 1
```

可覆盖路径：
`MFO_MUSA_LIB`、`MFO_MUSA_LIB_DIR`、`MFO_MTRTC_LIB`、`MFO_MUBLAS_LIB`、`MFO_MUSA_INCLUDE`、`MFO_MUSA_ARCH`、`MFO_MUSA_WCACHE_MB`。

## MUSA 性能与 checkpoint（S4000）

- ≥100M 参数模型默认走 BF16 GEMM（`mublasGemmEx`，A/B=BF16、C=f32、compute=32F）；`MFO_MUSA_BF16=0`
  回退 TF32（`MUBLAS_COMPUTE_32F_FAST_TF32`，S4000 峰值 50 TFLOPS）；`MFO_MUSA_TF32=0` 再回退
  FP32 `mublasSgemm`。TF32 实测约 30.7T、BF16 约 57.2T（2048×5632×2048 微基准）。
- attention 前/反向 kernel 使用 128-thread block（hd=128 时无空转线程）；BF16 attention 走
  `pack_heads` + `mublasGemmStridedBatchedEx`，`MFO_ATTN_BF16=0` 可关闭。
- MFLM checkpoint v2：master params 仍 f32，Adam m/v 按 bf16 落盘（与 resident 显存状态一致，可无损恢复常驻训练）；旧 v1 仍可加载。`MFO_CKPT_FP32=1` 强制写 v1/f32。

## 历史：Batched attention（MUSA，1.7B S4000 冲 800 tok/s 阶段）

> 这是 808 tok/s 阶段的 f32 batched attention 方案；后续已升级为 BF16 packed attention +
> 激活转换缓存，当前 2100 tok/s 的实测见下文。保留本节说明演进过程。

- attention 前/反向改用 `mublasSgemmStridedBatched`（按 head 交错布局：`lda=D`、batch stride=HD，无需 pack/unpack）+ 轻量 `attn_softmax_k` / `attn_ds_k` kernel；P 按 f32 按层缓存。
- 去掉 attention 内部 sync，让 batched GEMM/kernel 与后续投影/FFN 在同一 stream 排队。
- `MFO_NO_CKPT=1`：只测速/不落盘（checkpoint 默认仍保存）。
- MUSA S4000，1.7B（d2048, 32层, ff5632, batch8×seq256）：10 步 **808 tok/s 平均**（25.35s，含首步 JIT；step6 起累计 805–813），稳态 fwd≈0.67s / bwd≈1.42s / opt≈0.24s；6ND 8.13 TFLOPS（TF32 峰值 50T 的 16.3%，FP32 等效 32.5%）。

## Ctrl+C 自动保存训练进度

- `lm-train` 和 `train-txt` 默认安装 SIGINT/SIGTERM 处理器：当前 step 完成后保存检查点并退出，不会丢失上一步进度。第二个信号/长时间保存时仍会继续完成保存。
- `--IAcceptNoAutoSave`：不安装处理器，Ctrl+C 保持默认的立即退出行为（不保存）。
- 终端里 Ctrl+C 会发给整个前台进程组；`MFO_NO_CKPT=1` 时即使收到信号也不写盘。

## GGUF 导出量化格式

`gguf --quant <格式>`（默认 F32；`--half/--f16`、`--bf16` 保留兼容）：

`F32 F16 BF16 Q4_0 Q4_1 Q5_0 Q5_1 Q8_0 Q2_K Q3_K_S Q3_K_M Q3_K_L Q4_K_S Q4_K_M Q5_K_S Q5_K_M Q6_K IQ1_S IQ1_M IQ2_XXS IQ2_XS IQ3_XXS IQ3_S IQ4_XS IQ4_NL`

- `Q4_K` / `Q3_K` / `Q5_K` 分别是 `Q4_K_M` / `Q3_K_M` / `Q5_K_M` 的别名。
- 预设按 llama.cpp 风格混用：`Q4_K_M` / `Q5_K_M` 对 `attn_v.weight`、`ffn_down.weight`、`output.weight` 用 Q6_K；`Q3_K_M` 用 Q4_K；`Q3_K_L` 用 Q5_K；其余权重用基础 K 类型。
- 1D 归一化权重在 K/IQ/简单量化预设下保持 F32；行宽不能被 block 整除的张量自动回退 F32（会打印警告）。
- `general.file_type` 使用 llama.cpp 的 `llama_ftype` 值；额外写入 `general.quantization_version=2`。
- IQ 系列使用 llama.cpp 的 codebook 和 block 布局，但量化器是简化的最近邻搜索（不是 llama.cpp 的优化搜索），文件可被 llama.cpp 读取，质量略低于官方量化。IQ 预设的 `token_embd.weight` / `output.weight` 固定为 Q6_K。
- 注意：llama.cpp 没有 `IQ2_X` 类型；`--quant IQ2_X` 会按 `IQ2_XS` 导出并提示。

## CUDA / ROCm 移植状态

MUSA 上的优化按后端拆分：

| 优化 | MUSA | CUDA | ROCm/HIP |
|---|---|---|---|
| 设备前向/反向（层间 `dcur`、caches、设备 RMSNorm 反向） | 已启用 | 已移植，RTX 3080 Ti 小模型验证 | 已启用，W7900D 1.7B 验证 |
| 向量化 BF16 AdamW、sumsq cap=256 | 已启用 | 已移植，`resident-check` 验证 | 已启用，W7900D 验证 |
| 宿主 embedding 并行 | 已启用 | 已共享（optim.rs） | 已共享（optim.rs） |
| BF16 GEMM | 已启用（C=f32） | 待移植（cuBLAS Ex） | 已启用（C=bf16 + F32 转换） |
| BF16 packed attention + 转换缓存 | 已启用 | 待移植 | 已启用（W7900D 验证） |

CUDA 的 BF16 GEMM/attention 还需要接 `cublasGemmEx`/`cublasGemmStridedBatchedEx`（以及新的
BF16 权重副本、AdamW 写回 wb），目前 CUDA 仍为 FP32；HIP/ROCm 已完成 BF16 GEMM、packed
attention、`wb` 与写回，并在 Radeon PRO W7900D 上验证。gfx1100 上 `hipblasGemmEx` 的
BF16→F32 输出很慢（2048³ 仅 10.6T、4096³ 约 11.2T），BF16→BF16 输出在 2048³/4096³ 分别为
约 67T/87T，所以 HIP 采用“BF16 输出 + F32 转换”，并针对 NT/TN 布局做了前向权重转置 NN。
`MFO_HIP_BF16=0` 可回退 FP32。

`MFO_DEV_LAYERS=0` 可在三个后端上强制回退旧的逐层宿主路径；`MFO_DEV_FWD=0` 只回退前向。

### CUDA 实机验证（RTX 3080 Ti 12GB，CUDA 12.2，2026-12-19）

- 实例只有 NVIDIA 驱动（535.104.05，CUDA 12.2），没有 CUDA Toolkit；用 pip 安装
  `nvidia-cuda-nvrtc-cu12==12.2.140`、`nvidia-cublas-cu12==12.2.5.6`、
  `nvidia-cuda-runtime-cu12==12.2.140`，并设置：
  `MFO_CUDA_LIB_DIR=<nvidia/cublas/lib>`、`MFO_CUDA_INCLUDE=<nvidia/cuda_runtime/include>`、
  `MFO_NVRTC_LIB=<nvidia/cuda_nvrtc/lib/libnvrtc.so.12>`、`LD_LIBRARY_PATH` 包含
  cublas/nvrtc 目录。CUDA 12.9 的 pip 库配 535 驱动会 segfault，必须 12.2。
- `cuda-check` 全部通过（GEMM/attention/CE/AdamW/weight-cache）。
- `resident-check`：`MFO_DEV_LAYERS=0` 与 `1` 都 rc=0；loss/gnorm 8.918334/6.5229，
  dparam 分别为 2.98e-8 / 3.73e-9。
- 小模型（d256, heads8, layers4, ff1024, seq128, batch8, workers=1）3 步：
  loss 序列 `9.540284 → 9.559155 → 9.436756` 在 `MFO_DEV_LAYERS=0/1` 下完全相同；
  gnorm 第 3 位小数有差（26.9161 vs 26.9708，来自 `k_sumsq` 原子累加顺序）。
  设备层路径约快 15%（230ms vs 267ms 总时间）。
- 12GB 显存无法跑 1.7B 常驻训练；下一步是在 3080 Ti 上做 BF16 GEMM/packed attention
  的 CUDA 移植与小规模验证（1.7B 需 ≥24/40GB 卡）。
### ROCm 实机验证（Radeon PRO W7900D 48GB，ROCm 7.2.4，gfx1100，2026-12-21）

- 1.7B 模型：`d_model=2048 / heads=32 / layers=32 / d_ff=5632`，实际约 1.68B 参数，225 个常驻张量，
  params+grads+Adam 约 19.83GB。
- **batch8×seq256**（3 步）：`fwd≈150ms / bwd≈308ms / opt≈75ms`（gnorm≈20ms、devopt≈53.5ms），
  step3 累计 **2731 tok/s**，稳态约 **3840 tok/s**；FP32 基线 3 步累计 1591 tok/s。
  loss 序列 `8.821630 → 8.722692 → 8.572148`（FP32 对照 `8.822468 → 8.721880 → 8.576451`，
  仅 BF16 舍入差异）。
- **batch16×seq256**（2 步）：step2 累计 **3214 tok/s**，稳态约 **4335 tok/s**；显存约 94.4%，
  是当前最快配置。
- 微基准（2048³ / 4096³）：BF16→BF16 NN **67.2T / 87.0T**，TN **52.7T**（4096³）；BF16→F32 仅
  10.6T / 11.2T；FP16→FP16 NN 68.7T / 94.1T；FP32 22.3T / 24.4T。PyTorch 4096³ BF16 为
  82.9T、FP16 为 94.1T，说明 87T 已接近该机 BF16 实际峰值，**改善 GEMM 库的空间已很小**。
- 当前**未达到 5000 tok/s**：batch16 需要 0.819s/step，实测约 0.945s；batch8 需要 0.410s/step，
  实测约 0.533s。87T GEMM 下 41.2TFLOP/step 的理论下限约 0.474s，加上 optimizer≈75ms 后，
  attention 的非 GEMM 开销需压到 <270ms；当前约 430–440ms。现实上限估计 **4300–4700 tok/s**。
- 关键适配：BF16 GEMM/attention 先写 BF16 再转 F32；前向 `gemm_nt` 先转置权重走 NN；BF16 scores
  直接进 softmax/ds 与 unpack；softmax/ds 每 block 8 行；norm gamma 每步一次上传；pack/unpack
  向量化。`MFO_ATTN_PROFILE=1` 可打印 attention 子阶段耗时；`MFO_HIP_BF16=0` 回退 FP32。

## 冲 5000 tok/s：BF16 GEMM + 融合 AdamW（S4000）

目标核算：1.7B、batch8×seq256 的 6ND 是 20.62 TFLOP/step；5000 tok/s ≈ 0.41s/step ≈ 50 TFLOPS。S4000 FP32 峰值 25T、TF32 50T，所以 **TF32 路线物理上到不了 5000**，必须上 **BF16（100T）**，并让优化器/attention 不再拖后腿。

以下优化现在默认生效（`MFO_MUSA_BF16=0` 可回退 FP32/TF32）：

- **BF16 GEMM**（默认为 ≥100M 参数的 m_bf16 模型开启）：常驻权重保留 BF16 副本；激活按需转 BF16；FFN/attention 投影走 `mublasGemmEx`（A/B=BF16、C=f32、compute=32F）；dW 的两个激活也转 BF16；AdamW 在更新权重时同步写回 BF16 副本（`k_adamw_bf16` / 多任务版）。失败自动回退 FP32/TF32。
- **设备侧反向**：层间 `dcur` 留在显存，新增设备 RMSNorm 反向/残差 kernel，FFN/attention `xmid`/`xin` 前向缓存；每层不再做 `up/down`、宿主 RMSNorm、宿主残差和 sync，最后只下载一次 dcur。`resident-check` 与参考完全一致。
- **宿主 embedding 优化**：`global_norm_skip` 与 `step_masked` 对非常驻 embedding 做多线程；宿主 AdamW 从 55ms 降到约 4.5ms。
- **梯度范数**：`MFO_SUMSQ_BLOCKS`（默认 256）控制每张量 sumsq block 数，减少原子累加竞争；1.7B 的 gnorm 从约 93ms 降到约 50ms。
- `MFO_FUSE_ADAM=1`（多任务 AdamW）保留为实验项：实测比逐张量路径慢且 gnorm 有浮点求和差异，不推荐。
- `MFO_GEMM_BENCH=1 ./mforge musa-check` 可测 GEMM 微基准：S4000 上 2048×5632×2048 **TF32 30.7 TFLOPS / BF16 57.2 TFLOPS**（峰值 50/100）。
- `MFO_LAYER_TIME=1` 打印 l0/l31 的层内上传/GEMM/同步/下载/RMSNorm 分段。

### 实测（1.7B，S4000，batch8×seq256，5 步，`MFO_NO_CKPT=1`）
默认配置（BF16 + BF16 attention + 设备前向 + 设备反向 + 并行宿主 + sumsq 256 + BF16 激活转换缓存）：**2100 tok/s 平均**（稳态约 2225），`fwd≈0.241s / bwd≈0.564s / opt≈0.114s`（gnorm≈50ms、hostopt≈4.5ms、devopt≈60ms）。对比本轮起点同机基线 988 tok/s（**+112%**）。`MFO_ATTN_BF16=0` 可关闭 BF16 attention，`MFO_DEV_FWD=0` 回退宿主前向，`MFO_MUSA_BF16=0` 回退 FP32/TF32。

### 5000 的差距与下一步
5000 tok/s 需要约 **50 TFLOPS 有效算力**（6ND），而当前 2100 tok/s 整体约 **23 TFLOPS**。实测 GEMM 峰值 BF16 **57.2T**（muBLAS）、FP16 仅快 4–5%；即使 GEMM 全程满速，20.6T/57T≈0.36s/step，目标 0.41s 只剩约 0.05s 给全部非 GEMM 工作。当前实测：
- **FWD 0.241s**：attention≈3.3ms/层、FFN≈3.8ms/层；GEMM 下限约 0.12s。
- **BWD 0.564s**：attention≈8.2ms/层、FFN≈8.15ms/层；GEMM 下限约 0.24s；剩余主要是逐层 launch/转换/softmax/batched attention。
- **OPT 0.114s**：gnorm≈50ms、设备 AdamW≈60ms、宿主≈4.5ms。
- 峰值实验（S4000 48GB）：`MUBLAS_COMPUTE_32F_FAST_16BF(75)` 与 `FAST_16F(74)` 均 status 8 不支持；`MUBLAS_GEMM_ALGO=1` 更慢；独立 `mublasLtMatmul` 基准 BF16 status 8、FP16 41.3T（比 muBLAS 更慢）。**现有 muBLAS/mublasLt 栈无法提供 5000 所需吞吐；除非自研 GEMM 或降精度（FP16 累加），5000 不可达。**
