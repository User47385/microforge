# microforge

Rust 实现的微型自动微分引擎 + 多层感知机 + 自研 TCP 协议分布式训练器。

默认构建**零第三方 crate（只用 std）**；可选 `--features gpu` 启用**厂商中立的 GPU 后端**，运行时用自写的动态加载 FFI（Unix `dlopen` / Windows `LoadLibrary`）加载 NVIDIA `libcuda.so`/`nvcuda.dll`、摩尔线程 MUSA `libmusa.so` 或昇腾 `libascendcl.so`。GPU 后端同样零第三方依赖，默认构建完全不编译它。

它包含两条互补的实现路径：

| 路径 | 实现 | 用途 |
|---|---|---|
| 动态图 | `Rc<RefCell<Node>>`，拓扑排序 + 反向链式法则 | 对应 micrograd，教学、梯度校验、`mforge demo` |
| 静态扁平图 | 一个 `Vec<f32>` 存全部参数，手写前向/反向 | 真正训练、断点续训、集群数据并行 |
| GPU | 自写 kernel + 动态加载 FFI，NVIDIA PTX / MUSA cubin / OpenCL C | 可选 GPU 前向/反向（含 Intel/AMD 核显），检查点与协议不变 |
| LLM 数据层 | 字节级 BPE（BBPE）、MFTC u16/u32 分片、mmap、多线程预取、MinHash/LSH | 文本 → token 的工业管线 |
| Transformer | RoPE + RMSNorm + causal MHA + SwiGLU + KV cache，手写 f32 反传 | 单卡/CPU 语言模型训练与生成 |

> 动态图版本不是玩具占位：它有与有限差分对比的梯度测试，也能训练 XOR。但训练主路径走扁平实现，因为 `Rc<RefCell>` 每个标量节点都要堆分配 + 运行时借用检查，不可能拿来做吞吐。

---

## 1. 快速开始

```bash
cargo build --release

# 文本 -> 二进制数据集
./target/release/mforge convert --in data/xor.txt --out data/xor.bin

# 训练（2 维输入 -> 8 隐单元 tanh -> 1 维输出，MSE）
./target/release/mforge train --data data/xor.bin --ckpt runs/xor.ckpt \
    --hidden 8 --epochs 300 --lr 0.15 --round-samples 4 --lanes 2

# 推理
./target/release/mforge run --ckpt runs/xor.ckpt --vector "0 1"

# 全数据集评估
./target/release/mforge run --ckpt runs/xor.ckpt --data data/xor.bin

# 交互式中文菜单
./target/release/mforge

# 单文件静态构建（CPU，推荐部署）
./scripts/build-single.sh
./dist/mforge info                              # 无任何 .so 依赖

# 可选 GPU 构建（单文件，自动探测 NVIDIA / MUSA，或显式指定）
./scripts/build-gpu.sh
./dist/mforge-gpu info --device gpu             # 自动探测驱动/设备
./dist/mforge-gpu info --device cuda            # 强制 NVIDIA
./dist/mforge-gpu info --device musa            # 强制 MUSA
./dist/mforge-gpu train --data data/circle.bin --ckpt runs/gpu.ckpt \
    --hidden 32,32 --epochs 20 --device gpu:0

# 数据管线 + 小 Transformer（CPU P1）
./scripts/lm_smoke.sh

# 纯文本一键训练：给 .txt、参数量、上下文即可（自动 BPE + 转 bin + 训练）
./target/release/mforge train-txt --txt data/corpus.txt --params 1M --context 512

# 便携文件夹：生成 dist/mforge-portable/，整个目录拷走即用（不要求完全单文件）
./scripts/build-portable.sh
./dist/mforge-portable/mforge            # 菜单里选 17) 纯文本一键训练
```

### 便携文件夹（最简单的运行方式）

`./scripts/build-portable.sh` 生成 `dist/mforge-portable/`：内含 `mforge` 可执行文件、示例语料 `data/corpus.txt`、`启动.sh`、`一键训练.sh`、`使用说明.txt`。把整个文件夹拷到同架构 Linux 上，直接 `./mforge`（或双击 `启动.sh`）即可运行，**不要求完全单文件**（普通动态可执行文件，依赖系统 glibc）。菜单里选 **17) 纯文本一键训练** 即可。

### Windows 版本（v1.0.0 首个 Pre-release）

发布产物（均为**单文件**）：

- `trainer/Windows/mforge.exe` —— PE32+ x86-64 单文件，仅依赖 Windows 系统 DLL（UCRT/kernel32/ws2_32），无需 VC++ 运行库/额外 DLL。
- `trainer/Linux/` —— ELF x86-64，并自带 glibc 运行库（`lib/`）与 `启动.sh`；用 `./启动.sh` 运行即使用文件夹内自带库，不依赖系统 glibc 版本。

两个平台**体验完全一致**：交互菜单、`train-txt` 纯文本一键训练、MLP/Transformer CPU 训练都相同。GPU 后端：Windows 支持 NVIDIA CUDA（运行时加载系统 `nvcuda.dll`，**不需要 CUDA Toolkit**）；Linux 支持 NVIDIA/MUSA/昇腾。均无驱动时自动回退 CPU。

在 Linux 上交叉编译 Windows 版（无需 Windows 机器）：

```bash
rustup target add x86_64-pc-windows-gnu
# 用 llvm-mingw 提供 mingw 运行库与链接器（其 libunwind.a 可补齐 Rust 需要的 libgcc_eh）
CARGO_TARGET_X86_64_PC_WINDOWS_GNU_LINKER=/path/to/llvm-mingw/bin/x86_64-w64-mingw32-gcc \
    cargo build --release --target x86_64-pc-windows-gnu
```

> 移植改动只有两处平台相关：`corpus` 在非 Unix 平台用整文件读取替代 `mmap`；检查点/语料落盘用 `platform::replace_file` 兼容 Windows 不能覆盖重命名。其余逻辑不变。

XOR 数据在 `data/xor.txt`，二维圆环二分类数据在 `data/circle.txt`（400 条，可直接跑集群演示）。
`data/*.bin` 已随仓库提供，但随时可以用 `convert` 从文本重建。`data/corpus.txt` 是用于 BPE / MinHash / Transformer 烟测的合成小语料。

---

## 2. 菜单（前端）

`mforge` 不带参数启动，或 `mforge menu`：

```
 1) 文本数据集 -> bin（单文件 / 多文件）
 2) 重新训练（新模型）
 3) 断点续训
 4) 微调（载入权重 + 低学习率）
 5) 运行模型（推理 / 数据集评估）
 6) 启动 master（分布式，占住数据集）
 7) 以 worker 加入集群
 8) 查看数据集信息
 9) 自动微分 demo（Rc<RefCell<Node>>）
10) 当前默认配置
 0) 退出
```

- 纯行式输入，不依赖 raw mode / termios，SSH、tmux、管道都能用。
- 启动时标题下会显示检测到的显卡型号（NVIDIA/MUSA/昇腾/Intel·AMD OpenCL）与 CPU 指令集/线程数。
- 默认值保存在 `runs/menu.conf`；token 不落盘。
- 菜单里的每一步都调用与 CLI 相同的库函数，不存在“菜单能跑、命令行不能跑”的分叉逻辑。

---

## 3. 数据格式：`MFD1`

小端序，全部 f32。头部 24 字节：

| 偏移 | 大小 | 字段 |
|---:|---:|---|
| 0 | 4 | magic `MFD1` |
| 4 | 2 | version = 1 |
| 6 | 2 | flags：bit0 = one-hot 分类标签 |
| 8 | 4 | feature_dim |
| 12 | 4 | target_dim |
| 16 | 4 | count |
| 20 | 4 | label_count |
| 24 | … | labels：`u16 len ++ UTF-8` × label_count |
| … | … | features：`count * feature_dim` 个 f32，按行连续 |
| … | … | targets：`count * target_dim` 个 f32，按行连续 |
| 末尾 | 4 | 前面所有字节的 CRC-32 |

设计要点：

- **特征块、目标块分开连续存放**：训练时 `features[i*fdim..]` 直接是切片，零拷贝、顺序读。
- 末尾 CRC-32 在 `load` 时流式校验；头部声明长度必须与文件长度严格相等，避免“读到一半”的静默错误。
- 多字节全部 `to_le_bytes`，x86 / ARM Linux 互通。
- 样本数、维度都有上限，越界会在分配前被拒绝。

### 文本 -> bin

单文件、CSV/TSV/空白分隔、自动表头：

```bash
mforge convert --in data/xor.txt --out data/xor.bin
```

多个文件合并（**逗号分隔路径**）：

```bash
mforge convert --in part1.txt,part2.txt --out data/all.bin
```

选项：

| 选项 | 含义 |
|---|---|
| `--targets last:1` | 最后 1 列是目标（默认） |
| `--targets last:2` | 最后 2 列是目标 |
| `--targets idx:0,2` | 指定目标列 |
| `--label-col 2` | 第 2 列是类别名，自动 one-hot，target_dim = 类别数 |
| `--header auto\|yes\|no` | 自动判断首行是否表头（每个文件独立判断） |
| `--delim auto` / `,` / `tab` / `space` / `semicolon` / `pipe` | 分隔符自动探测（Tab > 逗号 > 分号 > `|` > 空白） |

规则：

- 文件必须是 UTF-8（允许 BOM）；`#`、`//` 开头的行和空行忽略。
- 回归：特征列 = 除目标列外的所有列；目标值必须是有限 f32。
- 分类：`--label-col` 指定标签列，其余列是特征；标签按首次出现顺序建立词表。
- 不支持带引号字段的复杂 CSV；这是数值数据集转换器，不是通用 CSV 解析器。
- 文本会整体读入内存；超大语料建议先离线转成 `MFD1`。

示例：

```bash
# 3 类，2 个特征
printf '1 1 cat\n8 8 dog\n1 9 bird\n' > /tmp/x.txt
mforge convert --in /tmp/x.txt --out /tmp/x.bin --label-col 2 --header no
mforge inspect --data /tmp/x.bin
```

---

## 4. 模型与训练

### 网络

- 结构：`[feature_dim, hidden..., target_dim]`，例如 `2,16,16,1`。
- 隐层 `tanh`，输出层线性。
- Loss：MSE，先对输出维度取平均，再对样本取平均。
- 参数布局：每层 `out*in` 权重（行主序）后接 `out` 个 bias，全部塞进一个 `Vec<f32>`。
- 初始化：Glorot uniform，确定性 xorshift64* PRNG；RNG 状态写入检查点。
- 优化器：SGD + momentum（默认 0.9）+ 可选 weight decay。

### 手写反向传播

对单样本：

```
z_l = W_l a_{l-1} + b_l
a_l = tanh(z_l)            (隐层)
a_L = z_L                  (输出层)
δ_L = 2 (a_L - y) / M
∂L/∂W_l = δ_l a_{l-1}^T
∂L/∂b_l = δ_l
δ_{l-1} = (W_l^T δ_l) ⊙ (1 - a_{l-1}^2)
```

`Scratch` 复用 activation / delta 缓冲区，单样本训练循环里没有逐节点分配。批量梯度是各样本梯度的和，更新前除以样本数。

### 命令

```bash
mforge train --data data/circle.bin --ckpt runs/circle.ckpt \
    --hidden 16,16 --epochs 40 --lr 0.05 --round-samples 64 --lanes 2
```

| 选项 | 默认 | 说明 |
|---|---:|---|
| `--hidden 16,16` | `16` | 隐层宽度，逗号分隔；空串表示线性模型 |
| `--epochs` | 300 | 新训练的总 epoch；续训/微调时是**追加** epoch |
| `--lr` | 0.05 | 学习率（微调默认 0.01） |
| `--momentum` | 0.9 | 必须 `[0,1)` |
| `--weight-decay` | 0 | L2 |
| `--round-samples` | 32 | 每个 batch / 分布式每轮的总样本数 |
| `--lanes` | 1 | CPU 本地计算线程数（CUDA 下忽略） |
| `--device` | cpu | `cpu` / `cuda` / `cuda:N` / `auto` |
| `--gpu` | — | 等价于 `--device cuda:N` |
| `--seed` | 42 | 初始化 + shuffle 种子 |
| `--save-every` | 25 | 每多少个 epoch 存检查点 |
| `--log-every` | 10 | 每多少个 step 打日志 |

### 断点续训 / 微调 / 重新训练

```bash
# 续训：继续 epoch 计数、momentum、RNG 状态；--data 省略时用检查点里记录的路径
mforge train --ckpt runs/circle.ckpt --resume --epochs 20

# 微调：载入权重，默认重置 momentum，允许换同维度的新数据集
mforge train --ckpt runs/circle.ckpt --finetune --data data/circle2.bin \
    --epochs 10 --lr 0.005 --reset-momentum

# 重新训练：新的 ckpt 路径即可，不读取旧检查点
mforge train --data data/circle.bin --ckpt runs/new.ckpt --epochs 100
```

检查点 `MFCK` 保存：结构、全部参数、momentum、lr、momentum 系数、step、epoch、best loss、RNG 状态、数据集路径/CRC/维度。
写入方式是 `*.tmp` + `rename` + `sync_all`，保存过程崩溃不会破坏上一个可用检查点。
加载时先校验 CRC，再校验参数数量与结构。

> 数据集 CRC 与检查点不同只会**警告**并继续（方便换数据续训/微调）；维度不一致会直接报错。

---

## 4.5 GPU 后端（NVIDIA / MUSA / 昇腾 / Intel·AMD 核显，可选 `--features gpu`）

### 构建与运行

```bash
# 默认构建不含 GPU，仍是零第三方依赖
cargo build --release

# GPU 构建（产物：dist/mforge-gpu 和 target/release/mforge）
./scripts/build-gpu.sh
./dist/mforge-gpu info --device gpu      # 自动探测 NVIDIA/MUSA/昇腾
./dist/mforge-gpu info --device cuda     # 强制 NVIDIA
./dist/mforge-gpu info --device musa     # 强制 MUSA
./dist/mforge-gpu info --device ascend   # 强制昇腾
./dist/mforge-gpu info --device opencl   # 强制 OpenCL（Intel/AMD 核显等）

# 单卡训练 / 推理
./dist/mforge-gpu train --data data/circle.bin --ckpt runs/gpu.ckpt \
    --hidden 32,32 --epochs 20 --lr 0.05 --round-samples 128 --device gpu:0
./dist/mforge-gpu run --ckpt runs/gpu.ckpt --data data/circle.bin --device gpu:0
```

`--device auto` 会依次尝试 NVIDIA / MUSA / 昇腾 / OpenCL，失败则回退 CPU；显式 `--device cuda|musa|ascend|opencl` 在对应驱动缺失时直接报错退出（不会静默使用 CPU）。

### 运行要求

- NVIDIA：GPU + 驱动（支持 CUDA 12.4 / PTX 8.4，driver 550+）。**不需要** nvcc/CUDA Toolkit，PTX 已预编译嵌入，运行时只动态加载 `libcuda.so`。
- MUSA：摩尔线程 GPU + MUSA 驱动（`libmusa.so`）。需用 `scripts/gen_musa_cubin.sh` 生成 cubin 后嵌入。
- 昇腾：昇腾 NPU + CANN（`libascendcl.so`）。需先用 `scripts/build-ascend-op.sh` 构建并安装 `MlpShard`/`MlpPredict` 算子，详见 [`src/gpu/ascend/README.md`](src/gpu/ascend/README.md)。
- Intel / AMD 核显（以及任意支持 OpenCL 的 GPU）：只要显卡驱动自带 OpenCL 运行时，**不需要 OpenCL SDK**。程序内置 OpenCL 加载器（Linux 发布包 `lib/` 内含 `libOpenCL.so.1`），Windows 优先 `OpenCL.dll`，失败会直连 `amdocl64.dll` / `IntelOpenCL64.dll` / `igdrcl64.dll` 等厂商 ICD；内核查在启动时由设备编译器编译。
- Windows：NVIDIA 走 `nvcuda.dll`（随驱动安装），Intel/AMD 核显走 `OpenCL.dll`。
- GPU 产物是单文件，但不是静态链接（驱动必须动态加载）；完全静态只适用于 CPU。

### 实现

- Kernel 在 [`src/gpu/kernel.cu`](src/gpu/kernel.cu)：`mlp_shard`（前向 + 反向 + `atomicAdd` 梯度）和 `mlp_predict`（前向）。同一份 CUDA C 源码由 `nvcc`（NVIDIA）或 `mcc`（MUSA）编译；昇腾走 CANN 自定义算子（见上）。
- 一个 thread 处理一个样本；同一 shard 内按样本并行，跨 shard 由 master/worker 调度。
- 主机侧 `src/gpu/`：自写动态加载 FFI 按厂商加载驱动；NVIDIA 按计算能力选 `src/gpu/ptx/mlp_sm*.ptx`，MUSA 加载 cubin，昇腾走 `aclopExecuteV2`，Intel/AMD 走 OpenCL（运行时 `clBuildProgram` 编译内嵌内核，`src/gpu/opencl.rs`）；上传样本/权重、启动、下载梯度，权重按 CRC digest 缓存。
- **优化器、momentum、checkpoint 始终在主机**，参数仍是同一份扁平 f32 布局。CPU 与各 GPU 检查点完全互通，`mfcp/1` 协议不变。
- 主机侧 `src/backend.rs` 统一 `compute_shard` / `predict`：训练、master 本地回退、worker 都走同一接口。**CPU 与 GPU 同时参与**：每个 shard 一半给 GPU、一半给 CPU lanes 并发计算，随后合并梯度与 loss。
- GPU 与 CPU 不是逐位一致（atomicAdd 求和顺序不同），但 loss/accuracy 应在同一量级。

### 多卡

一个进程绑定一张卡，多卡就是“每卡一个 worker”：

```bash
# 8 卡机器，master 用 CPU（或独占另一张卡）
./mforge serve --data data/circle.bin --ckpt runs/dist.ckpt \
    --hidden 64,64 --epochs 500 --round-samples 256 --lanes 2 \
    --bind 0.0.0.0:7878 --token t --device cpu

for i in 0 1 2 3 4 5 6 7; do
  ./mforge worker --master 127.0.0.1:7878 --id gpu$i \
      --device cuda:$i --lanes 1 --token t &
done
```

也可以在单机上 `train --device cuda:0` 直接用一张卡；`serve --device cuda:0` 则让 master 自己用 GPU 计算本地 shard（此时别再让同一张卡跑 worker）。

### 验证状态（重要）

开发容器**没有 NVIDIA GPU / 驱动 / CUDA Toolkit**，因此 CUDA 内核的**实际 GPU 执行未在本机验证**。已经验证的是：

1. `cargo build --release --features gpu` 在无 CUDA Toolkit 环境下编译通过（动态加载）。
2. 用 NVRTC 12.4 把 `mlp.cu` 编译成全部 8 个 PTX 变体，并检查两个 kernel 入口（`cargo test --features gpu`）。
3. `scripts/kernel_gradcheck.sh` 把同一份 kernel 源码用 C++ shim 在 CPU 上执行，做有限差分梯度校验（误差 < 3e-4）。
4. 无驱动时 `--device cuda` 返回清晰错误、退出码 1；`--device auto` 回退 CPU。
5. GPU 机器上请跑 `BIN=./dist/mforge-gpu ./scripts/gpu_smoke.sh`（训练 20 epoch + 评估）。

---

## 4.6 LLM 数据层与 Transformer（P0 / P1）

### 字节级 BPE（BBPE，`MFBP`）

- 训练：按字节流切块（每行一块，换行留在块内，覆盖全部字节），**merge 可跨空格与标点**（真 BBPE）；统计块频率，迭代选择加权频次最高的相邻 token 对（相同按 pair 字典序，确定性），合并到 `256 + merge_index`。默认词表 4k，最多 65535（u16 token）。训练用快速哈希 + 多线程统计/合并，语料越大收益越明显，结果与单线程一致。
- 编码：对每个 chunk 用最小堆按 merge rank 合并，O(n log n)；解码拼接 token 字节并严格校验 UTF-8，另有 `decode_lossy` 供生成展示。
- 保存：`MFBP` v1，magic + vocab + merge pairs + CRC32；原子写。
- 任意 UTF-8（中文、emoji、全角空格）roundtrip 测试通过。

```bash
mforge bpe-train --in data/corpus.txt --out runs/corpus.bpe --vocab 8192
```

### Token 分片（`MFTC`）与 mmap DataLoader

`MFTC` 布局（小端）：

```
magic "MFTC" | version u16 | dtype u16 | vocab u32 | doc_count u32
token_count u64 | flags u64 | doc_offsets[doc_count] u64
tokens (u16 或 u32) | crc32
```

- 写入器流式写临时文件，只在内存保留 doc offsets，最后写 header + 拷贝 payload，原子 rename；适合几十 GB 语料。
- 读取器用 Linux `mmap(PROT_READ, MAP_PRIVATE)` 只读映射，不把语料读进堆；`open` 校验 magic/长度/offset/所有 token id，`--verify`/`open_verified` 再扫 CRC。
- `DataLoader`：预计算“长度足够”的文档索引；每个 worker 独立 RNG，随机文档 + 随机起点，input 与 target 错一位，绝不跨文档；有界 `sync_channel` 背压；Drop 时停线程、丢 receiver、join，不会死锁。

```bash
mforge dedup --in data/corpus.txt --out runs/clean.txt --threshold 0.9 --per-line
mforge tokenize --model runs/corpus.bpe --in runs/clean.txt \
    --out runs/corpus.bin --dtype u16 --per-line
mforge corpus-info --data runs/corpus.bin --verify
```

### 清洗与 MinHash / LSH 去重

- 清洗：CRLF/CR 归一、去控制字符（保留 `\n`/`\t`）、折叠空白、删空行、过滤单字符重复过多的低质量行、长度窗口过滤。
- shingle：小写字母数字词的 n-gram（FNV-1a 64）；短文本回退到 char n-gram。
- 签名：128 个确定性 MinHash；LSH 分 band 建桶取候选，再用签名 Jaccard 精确判定；重复文档不再入桶。
- 确定性（无 RandomState），阈值/band/row 参数校验，假阳性/假阴性在文档中说明。

### Transformer（P1，CPU 优化实现）

- 结构：token embedding → `L` × [RMSNorm → causal multi-head attention（RoPE）→ residual → RMSNorm → SwiGLU → residual] → final RMSNorm → untied output projection。
- 无 bias、无 learned positional table；RoPE 按绝对位置旋转；softmax 为 f32；RMSNorm eps 1e-5。
- 手写 f32 前向/反向，无 `Rc<RefCell>` 热路径。小模型全部 1576 个参数做过有限差分校验（最差相对误差 3.7e-4）。
- **优化算子**（`src/kernels.rs` + `src/transformer.rs`）：aarch64 NEON 4 路 FMA dot（≥32 元素走 8 累加器满吞吐展开）/ `vrsqrte`+Newton rsqrt / 向量 max·argmax / 多项式 `fast_exp`（f64 归约 + Cephes 多项式 + 区间减半，相对误差 ~2e-7，NaN 显式传播，比 libm `expf` 快数倍）；gemv 按 `i` 分块 + 反向 gemv 的 L1 panel 分块（`linear_bwd_w` 按 n、`linear_bwd_x/x2/x3` 按 o，panel 高度随 `i` 自适应 32KB 预算，逐元素累加顺序不变因此结果逐位一致）；行级多线程（确定性 `par_mut1/2/4` 分块，余数分摊到前几个 chunk，chunk 大小差 ≤1 行，结果与线程数无关）；`loss_and_backward_batch` 一次前反向处理整个 batch，workspace 复用、稳态零分配。
- 数值契约：缓存路径与完整前向共用同一组算子，logits 逐位一致（测试阈值 <1e-4）；batch 与逐条训练的 loss/grad 相对差 <1e-7；线程数 1 与 4 的 grad 相对差 <1e-7。
- KV Cache：prompt 只算一次，之后每步只算 1 个 token；缓存按绝对位置索引，RoPE 位置正确；缓存 logits 与完整前向在每个 prefix 上误差 <1e-4。
- 优化器：AdamW + 解耦 weight decay + 全局梯度裁剪 + warmup/cosine LR；检查点 `MFLM` 保存 config、训练 seq_len、参数、AdamW m/v/t、step、LR/WD、best loss、RNG、BPE/语料路径与 token/doc 数。
- CPU only：当前没有 Transformer CUDA 后端（MLP 的 CUDA 后端独立存在）。M/B/T 级训练需要后续 GPU 算子/库接入；本路径用于正确性、数据管线和中小模型 CPU 验证。

```bash
mforge lm-train --bpe runs/corpus.bpe --data runs/corpus.bin --ckpt runs/lm.mflm \
    --d-model 64 --heads 4 --layers 2 --d-ff 128 \
    --seq 16 --max-seq 128 --batch 8 --workers 2 \
    --steps 120 --lr 1e-3 --warmup 10 --save-every 60

mforge lm-generate --ckpt runs/lm.mflm --bpe runs/corpus.bpe \
    --text "the small model" --max-new 24 --temperature 0.7 --top-k 20
```

端到端烟测：

```bash
./scripts/p0_data_smoke.sh
./scripts/lm_smoke.sh
```

P1 是 **CPU f32 优化实现**（aarch64 NEON / x86_64 AVX2+FMA，运行时特性分派；另有多线程 batch 算子与 GEMM 循环顺序优化——权重行常驻缓存、避免按 token 重复流式读取）。本机（aarch64、4 核 Cortex-A76）实测：V=512 / d=64 / 2 层 / seq=16 / batch=8 约 8–10k token/s（优化前约 4k）；d=128 / 4 层 / d_ff=512 / seq=32 / batch=8 约 2.3k token/s。纯计算基准（`cargo test --release bench_batch_backward -- --ignored --nocapture`，d=512 / d_ff=2048 / L=4 / batch=4 / seq=32）：panel 分块后约 1.6–1.9 ms/iter，无 panel 约 1.9–2.0 ms/iter（约 10–16% 收益）。这不是 AutoDL 多卡训练性能，GPU Transformer、all-reduce/TP/PP 仍是后续阶段。

---

## 4.7 纯文本一键训练（train-txt）

一条命令完成「纯文本 → BPE → MFTC bin → Transformer 训练」。只需给出 txt、目标参数量和上下文长度；中间产物（`.bpe` / `.bin`）写到检查点旁边，下次直接复用。

```bash
# data/corpus.txt 每行一句即可，例如：AI是人工智能。 / 小明向妈妈问好
mforge train-txt --txt data/corpus.txt --params 1M --context 512
# 产物：runs/corpus.mflm（检查点）、runs/corpus.bpe、runs/corpus.bin
```

- `--params` 与 `--context` 都支持后缀：`512` / `1K` / `1.5M` / `2B`；模型宽度/头数/层数由参数量自动推导。
- 文本作为单个连续文档编码；上下文超过语料长度时自动截到「语料 token 数 − 1」并打印实际值。
- 其余超参有默认值（`--steps 500 --lr 3e-4 --batch 8 --workers 2`），可覆盖；`--retrain-bpe` 强制重建 BPE。
- 训练复用 `lm-train`（AdamW + 梯度裁剪 + warmup/cosine），当前是 **CPU** 路径；GPU 加速目前只覆盖 MLP（见 4.5）。

---

## 5. 分布式训练

### 架构

```
                    只有 master 读 dataset
                    ┌────────────────────────────┐
  data.bin ────────▶│ master                     │
                    │  · 全局权重 + momentum      │
                    │  · 每轮切 shard             │
                    │  · 汇总梯度 / 更新 / 存盘   │
                    │  · 本地 CPU lanes 或 CUDA    │
                    └───────┬─────────┬──────────┘
                            │ TCP     │ TCP        MFCP/1
                    ┌───────▼──┐  ┌───▼──────┐
                    │ worker A │  │ worker B │   ... 只收 shard，不存数据集
                    │ CUDA:0   │  │ CUDA:1   │
                    └──────────┘  └──────────┘
```

- **同步数据并行**：每轮 master 从 shuffle 后的索引流里取 `round-samples` 个样本，切成若干 shard；worker 算梯度**和**，master 汇总后做**一次** SGD step。
- worker 只拿到本轮样本（features + targets，f32 小端字节流）和完整权重；它不信任也不持久化数据集。
- master 自己默认也留一条本地计算通道，因此 `serve` 在没有 worker 时就是单机训练器；worker 加入后自动变成 N + lanes 的集群。
- master 和每个 worker 都可以独立选择 `--device cpu|cuda:N`。GPU worker 只需驱动，不需要数据集或 CUDA Toolkit。

### 启动

单机 / 单服务器（master 自己算，不开 worker 也行）：

```bash
mforge serve --data data/circle.bin --ckpt runs/dist.ckpt \
    --hidden 16,16 --epochs 100 --round-samples 128 --lanes 4 \
    --bind 0.0.0.0:7878 --device cpu
```

多服务器：

```bash
# 机器 10.0.0.10（master，持有 data.bin）
mforge serve --data data/circle.bin --ckpt runs/dist.ckpt \
    --hidden 64,64 --epochs 500 --round-samples 256 --lanes 2 \
    --bind 0.0.0.0:7878 --token 'change-me' \
    --wait-workers 2 --wait-secs 60 --device cpu

# 机器 10.0.0.11 / .12（有 GPU 则用 cuda:N）
mforge worker --master 10.0.0.10:7878 --id node-a --lanes 4 --token 'change-me' --device cuda:0
mforge worker --master 10.0.0.10:7878 --id node-b --lanes 4 --token 'change-me' --device cuda:0
```

- `--wait-workers N --wait-secs S`：先等 N 个 worker 再开始；超时则用当前节点先跑。避免小模型训练瞬间结束、worker 还没连上。
- `--timeout-ms`：单轮等待 worker 的上限，默认 5000。
- `--worker-ttl-ms`：空闲 worker 的存活判定，默认 `max(4*timeout, 60s)`。
- `--retry-local`（默认开）/ `--no-retry-local`：掉线 shard 是否由 master 本地重算。
- 集群 token 走明文 Hello，只做准入，不提供加密。**跨公网请套 SSH 隧道 / WireGuard / 内网**。
- 防火墙只需放行 master 的 TCP 端口；worker 不需要入站端口。

### 协议 `MFCP/1`

帧结构（小端）：

```
0   4   magic  "MFCP"
4   2   protocol version = 1
6   2   message type
8   4   flags (reserved, must be 0)
12  4   payload length
16  4   CRC-32 over header[0..16] ++ payload
20  N   payload
```

字符串 `u32 len ++ UTF-8`；数组 `u32 count ++ elements`；长度在分配前对照剩余 payload 校验；单帧上限 64 MiB。

| type | 方向 | 作用 |
|---:|---|---|
| 1 Hello | W→M | 协议版本、worker 名、lanes、token、客户端版本 |
| 2 Welcome | M→W | 分配 key、master 标识、peer 数 |
| 3 Reject | M→W | 版本 / token / lanes 拒绝 |
| 4 Work | M→W | `round, work_id, weights_version, digest, sizes, weights, count, dims, samples` |
| 5 Grad | W→M | 同一 `work_id` 的梯度**和**、样本数、loss 和 |
| 6/7 Ping/Pong | 双向 | 心跳；master 刷新空闲 worker 的 last_seen |
| 8 Bye | 双向 | 主动退出（淘汰 / 重连替换 / 训练结束） |
| 9 Shutdown | M→W | 训练完成，worker 退出 |
| 10 Error | 双向 | 非致命错误说明 |

`weights` 每轮都随 `Work` 下发，同时带 CRC digest；worker 按 digest 缓存，只有变化才重建网络。当前模型很小，这样做最稳；如果模型变大，可把 digest 协商成“只发增量/只在版本变化时发”。

### 一轮的生命周期

1. master 从当前 epoch 的 shuffle 索引里取 `round-samples` 个样本。
2. 可用 worker 数 + 本地 lanes 决定分片数；每片连续。
3. 给每个 worker 发 `Work`，同时本地线程计算自己的 shard。
4. 在 deadline 前收 `Grad`；校验 `round / work_id / weights_version / 样本数 / 梯度长度` 全部匹配才累加。
5. 超时或掉线的 shard：本地重算（默认），并给该 worker 记一次 miss。
6. 汇总梯度 / 样本数 → SGD step → `weights_version += 1`。
7. 每个 epoch 边界做全量评估，必要时原子写检查点；每个 round 给空闲 worker 发 Ping。

### 掉线 / 抖动 / 重连语义

| 场景 | 行为 |
|---|---|
| worker 进程被 kill（TCP FIN/RST） | master reader 收到 EOF → `Gone` → 从 worker 表移除；进行中的 shard 到 deadline 后本地重算；后续轮次照常 |
| 机器断网 / 进程 SIGSTOP（半开连接） | 该轮等满 `--timeout-ms` → 本地重算 → miss+1；连续 3 次 → `Bye` + `shutdown` 淘汰；worker 收到 Bye 后自动重连（同 id 会重新入队） |
| worker 迟到 | 晚到的 `Grad` 因 `work_id` 已关闭/轮次不符被静默丢弃，不会污染下一轮 |
| worker 重连（同名新连接） | 旧连接被踢掉，新连接分配新 key；master 继续训练 |
| 帧损坏 / 截断 / 版本不符 | 魔数、长度、CRC、版本、消息类型逐层校验；失败断开，不进入模型 |
| 读超时发生在帧中间 | `FrameReader` 保留半帧缓冲，超时后继续拼接；不会把后续字节错位解析 |
| token 错误 | `Reject{code=2}`；worker 打印错误并退出，不无限重试 |
| master 崩溃 | 每 epoch 边界检查点；重启 `serve --resume` 从最近检查点继续 |
| 训练结束 | master 广播 `Shutdown`，所有 worker 正常退出 |

worker 断线后会指数退避重连（0.5s → 8s），默认无限重试；稳定运行超过 60s 的连接会重置重试预算。`--max-retries` 可限制。

> 注意：同步 SGD 的代价是“等待最慢节点”。`--timeout-ms` 是吞吐与一致性的旋钮：调小更快、更容易触发本地重算；调大更稳、掉线时停顿更久。

### 实测

本机（4 核）用 `data/circle.bin`、`[2,128,128,1]`、2 个 worker、每轮 256 样本：

- 正常 2 worker：600 轮，每秒约 150–250 轮，loss 从 ~1.0 降到 ~0.026，acc 100%。
- `kill -STOP` 冻结 worker：master 在第 96/97/98 轮各记一次超时并本地回退，随后淘汰；剩余 worker + 本地通道继续到第 600 轮，最终 acc 100%，checkpoint 正常写入。
- `kill -9` 后以同名重启：master 接受新连接（新 key），从当前轮继续，最终正常完成；被冻结后淘汰的 worker 再次启动也会自动重连。
- 纯单机 `serve`（0 worker）：同样收敛。

（测试用的临时日志在 `runs/logs/`，可删除。）

---

## 6. 动态图 autograd

`mforge demo` 会跑一个 `2 → 8 → 1` 的 tanh 网络学 XOR，并打印 loss 曲线和最终预测。核心实现与 micrograd 一致：

- 节点：`data: f64`、`grad: f64`、`op`、`children: Vec<Rc<RefCell<Node>>>`；
- 支持 `Add / Sub / Mul / Tanh / Pow`；
- `backward()`：DFS 拓扑排序（用节点地址 `HashSet` 去重），根梯度置 1，逆序应用链式法则；
- 共享子表达式会正确累加梯度（例如 `y = x*x + x*x` → `dy/dx = 4x`）。

单元测试里用中心差分校验了 `tanh(a*b + c)` 的解析梯度，误差 < `1e-7`。

Rust 所有权说明：图节点共享必须用 `Rc<RefCell<_>>`（或 `Arc<Mutex<_>>`）。`backward` 时先把父节点的 `children` clone 成 `Vec` 再释放父 borrow，避免对同一 `RefCell` 的同时可变借用 panic。训练主路径则完全绕开这套机制。

---

## 7. 性能

当前实现遵循“先正确、再快”的顺序，但训练热路径已经做了关键几件事：

1. **扁平 f32**：参数/梯度/momentum 各一个连续 `Vec<f32>`，没有 `Vec<Node>` 和图遍历。
2. **手写反向传播**：公式展开，无动态分派；`Scratch` 复用缓冲，单样本零分配。
3. **release + LTO + codegen-units=1**：`Cargo.toml` 已配置。
4. **多线程**：CPU 路径用 `std::thread::scope` 按 lanes 切样本，线程栈限制为 256 KiB，减少多 worker 时的内存占用；master/worker 都复用。
5. **快速 tanh**：CPU 热路径用 `exp2f` 形式的 tanh，避开 musl `tanhf` 的慢路径；f32 最大绝对误差约 `1.2e-7`，训练收敛与 libm 版本一致。CUDA 仍用硬件 `tanhf`，因此 CPU/GPU 梯度不是逐位相同。
6. **CUDA**：`--features gpu` 时用 GPU kernel 做前向/反向，梯度 `atomicAdd` 回主机；同一份扁平布局，无协议改动。小模型可能受 H2D/D2H 和 kernel launch 开销影响，GPU 更适合大 batch / 大 MLP。
7. **可选 `target-cpu=native`**（仅同构机器）：

```bash
./scripts/build-native.sh
# 等价于 RUSTFLAGS="-C target-cpu=native" cargo build --release
```

注意：`target-cpu=native` 编译出的二进制不要跨不同代 CPU 的集群分发；构建机与运行机指令集要一致。

CPU 路径在当前规模下（几百到几千样本、几万参数），瓶颈主要是每轮的 TCP 往返和线程调度，不是浮点；把 `--round-samples` 调大能显著降低往返次数占比。CUDA 路径应把 `--round-samples` 调到至少几百，避免每轮传输/启动开销盖过计算。

---

### 单文件静态构建（CPU）

```bash
./scripts/build-single.sh
file dist/mforge          # ELF ... statically linked
ldd  dist/mforge          # 不是动态可执行文件
./dist/mforge info
```

产物：

- `dist/mforge`：当前主机架构的 **完全静态** musl 可执行文件，约 **1.1 MiB**（含 BPE/mmap/Transformer 代码），不依赖 glibc / libgcc / libm / 任何 `.so`；拷贝到同架构 Linux 即可运行。
- 交叉构建：`TARGET=x86_64-unknown-linux-musl ./scripts/build-single.sh`（需要先 `rustup target add`，且本机要有对应链接器；在目标架构机器上构建最省事）。跨架构产物名为 `dist/mforge-<target>`。
- 当前工作区里的 `dist/mforge` 是 **aarch64** 产物；x86_64 集群请在 x86_64 机器上执行同一脚本（或配好 x86_64 musl 链接器）。

效率：

- `release-static` 使用 `opt-level=3`、fat LTO、`codegen-units=1`、`strip=symbols`、`panic=abort`。
- 线程栈限制为 256 KiB，减少多 lane / 多 worker 的内存占用。
- CPU tanh 改为 `exp2f` 形式（f32 最大绝对误差约 `1.2e-7`），避开了 musl `tanhf` 比 glibc 慢一倍的路径。
- MLP 本机（aarch64，4 lane，`[2,128,128,1]`，400 样本，100 epoch）交替 5 次取中位数：动态 glibc ≈ 1.14 s，静态 musl ≈ 1.21 s（约 6% 差距，受机器负载影响）；追求极限 CPU 吞吐可用动态 glibc 构建，追求单文件分发用静态版。静态版约 1.1 MiB。
- Transformer 参考路径（aarch64 CPU，V=512，d=64，2 层，4 头，seq=16，batch=8）：约 4k token/s；32 维模型约 9k token/s。M/B/T 级训练需要 GPU Transformer 后端，当前尚未实现。
- 集群烟测直接用静态二进制跑过：`BIN=$PWD/dist/mforge ./scripts/cluster_smoke.sh`。

**CUDA 不能做成完全静态单文件**：`libcuda.so` 是 NVIDIA 驱动的一部分，必须用 `dlopen` 加载；而静态 musl 的 `dlopen` 返回 `Dynamic loading not supported`（已实测）。所以 CUDA 产物 `dist/mforge-gpu` 是一个可执行文件（Rust 依赖和 PTX 全部链入），但运行时需要 glibc 和 NVIDIA 驱动。`release-static` + `cuda` 会在编译期报错，避免做出“看起来静态、实际不能加载驱动”的假单文件。

---

## 8. 目录

```
src/
  autograd.rs    Rc<RefCell> 动态图 + XOR demo + 梯度测试
  backend.rs     CPU/GPU 设备选择与统一 compute/predict 接口
  mlp.rs         扁平 MLP、手写反传、compute_shard、评估
  bpe.rs         字节级 BPE 训练/编码/解码/MFBP
  corpus.rs      MFTC 分片、raw mmap、流式 writer、多线程 DataLoader
  dedup.rs       清洗、MinHash、LSH、去重
  optim.rs       AdamW + 全局梯度裁剪
  transformer.rs RoPE/RMSNorm/causal MHA/SwiGLU、手写反传、KV cache
  llm_checkpoint.rs MFLM 检查点
  llm_train.rs   Transformer 训练/生成 CLI 逻辑
  llm_cli.rs     BPE/去重/分词/语料信息命令
  gpu/           GPU 后端：dl/driver FFI、kernel.cu、ptx/、ascend/、MUSA
  dataset.rs     MFD1 读写、文本转换、inspect
  checkpoint.rs  MFCK 检查点
  protocol.rs    MFCP/1 帧/编解码/CRC
  master.rs      serve：集群、轮次、容错、检查点
  worker.rs      worker：连接、缓存、计算、重连
  trainer.rs     本地训练/续训/微调/推理
  cli.rs         子命令
  menu.rs        中文交互菜单
  rng.rs crc.rs error.rs main.rs
data/            xor/circle 文本与 bin、shapes 分类样例
scripts/         build-single.sh、build-gpu.sh、build-native.sh、build-portable.sh、
                 cluster_smoke.sh、gpu_smoke.sh、musa_smoke.sh、
                 gen_cuda_ptx.sh、gen_musa_cubin.sh、build-ascend-op.sh、
                 kernel_gradcheck.sh、p0_data_smoke.sh、lm_smoke.sh
runs/            检查点 / 菜单配置 / 测试日志（运行时生成）
dist/            build-single.sh / build-gpu.sh 产出的单文件可执行程序
```

---

## 9. 测试

```bash
cargo test                     # CPU 构建，72 个测试
cargo test --features gpu     # 额外验证 PTX 入口和 CUDA 布局，74 个测试
./scripts/kernel_gradcheck.sh  # 用 C++ shim 对 CUDA kernel 做有限差分梯度校验
```

覆盖：CRC 已知向量与增量一致性、协议所有消息往返 + 损坏 CRC/截断拒绝 + 半帧跨超时续拼、MFD1 往返 + 损坏拒绝、文本单/多文件转换、回归/分类布局、检查点往返、MLP 解析梯度 vs 有限差分、单 lane / 多 lane 梯度一致、XOR 收敛、动态图梯度校验、RNG 确定性、CUDA PTX 入口；kernel 数学另有 C++ shim 的有限差分校验。

CUDA 冒烟（需要真实 GPU）：

```bash
./scripts/build-gpu.sh
BIN=./dist/mforge-gpu ./scripts/gpu_smoke.sh   # GPU=1 ... 选择卡
```

集群冒烟脚本：

```bash
./scripts/cluster_smoke.sh          # 默认端口 17890
PORT=17900 ./scripts/cluster_smoke.sh
```

脚本会启动 master + 2 worker，训练中 kill 一个 worker，再等 master 正常结束，并检查 checkpoint 与最终日志。

---

## 10. 明确的限制（不要误解）

1. **GPU 后端是可选构建（`--features gpu`），零第三方依赖**：自写动态加载 FFI 加载厂商驱动 —— Linux `libcuda.so`（NVIDIA）/`libmusa.so`（MUSA）/`libascendcl.so`（昇腾）/`libOpenCL.so`（Intel·AMD 核显），Windows `nvcuda.dll`（NVIDIA）/`OpenCL.dll`（Intel·AMD 核显）。运行时只需**驱动**，不需要 CUDA Toolkit / MUSA SDK / CANN SDK（kernel 已预编译嵌入）。开发容器无 GPU/NPU：Windows 版在 wine 下验证了运行与 CPU 回退，真实 GPU 执行未实测。
2. **一个进程只用一张 GPU**。多卡靠“每卡一个 worker 进程”；没有 NCCL / 单进程多卡集合通信，也没有多卡内的 all-reduce。
3. **Transformer 只有 CPU f32 路径**。GPU 后端（NVIDIA/MUSA/昇腾）目前只加速 MLP；没有 Transformer GPU 算子、AMP/f16/bf16、融合 attention/FFN kernel；M/B/T 级训练不能靠当前实现。
4. **没有 ring all-reduce / TP / PP / 3D 并行**。现有分布式仅是 MLP 的集中式数据并行（master 聚合）；Transformer 训练目前是单进程。
5. **没有 TLS**。只有明文 token 准入。跨不可信网络请用 SSH 端口转发 / WireGuard。
6. **同步训练**。最慢 worker 决定单轮时长；掉线要等 `--timeout-ms`。没有异步 SGD / 梯度压缩 / 参数服务器分片。
7. **单 master**。没有 master 选举；master 崩溃后靠检查点重启恢复，epoch 边界之后的进度会丢。
8. **分类用 one-hot + MSE**，不是 softmax + cross-entropy；输出是 logits 的 argmax。
9. **文本转换器不支持带引号 CSV / 非 UTF-8**；BPE 训练会把输入文本整体读入内存（建议先用去重/采样）。
10. **f32 only**（MLP/Transformer）；无混合精度。
11. **协议单帧上限 64 MiB**，`round-samples` 过大时 master 会在启动时拒绝并提示。
12. **无信号处理**。Ctrl-C 直接结束；检查点按 epoch/step 保存。
13. **数据每轮走网络**（MLP 分布式路径）。master 独占数据库的代价是 shard 要传给 worker；大数据集下一步应做 worker 分片缓存。

---

## 11. 后续可做的扩展

- Transformer CUDA 后端（cuBLAS 矩阵乘 + attention kernel），以及 f16/bf16 master weights。
- Ring all-reduce / ZeRO 风格的参数分片，替换/补充集中式 master。
- TP/PP/3D 并行（需要目标模型、卡数、互联拓扑）。
- 分布式 Transformer 训练与 checkpoint 分片。
- 数据加载位置精确续训（当前仅保存 step/seed，随机采样从新种子继续）。
- master 高可用、双 master、共享检查点存储。
