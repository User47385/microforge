# 昇腾（Ascend）原生后端

`src/gpu/ascend.rs` 通过 CANN 的 ACL（`libascendcl.so`）在昇腾 NPU 上运行 MLP 训练。
和 NVIDIA/MUSA 一样，主机持有唯一的 f32 参数与优化器状态，每个 shard 上传样本/权重、
下载梯度，检查点与协议完全不变。

昇腾没有 CUDA 那种"加载 PTX/cubin 后 launch kernel"的接口，因此这里走 CANN 的自定义算子
路径：`aclopExecuteV2` 按算子名找到已安装的算子并执行。本目录提供算子的声明、参考 kernel
和构建脚本；**需要在装有 CANN SDK 与昇腾真机的环境里构建、安装并验证**，当前开发环境
没有 CANN/昇腾硬件，无法编译或实测。

## 主机侧调用契约

`aclopExecuteV2` 的输入张量顺序与类型（全部 1 维、ND 格式）：

| # | 名称 | 类型 | 长度 | 含义 |
|---:|---|---|---:|---|
| 0 | weights | float | P | 扁平参数（层权重行主序 + bias） |
| 1 | samples | float | count×(F+T) | 每行 F 个特征 + T 个目标 |
| 2 | meta | int32 | 5 | [F, T, layer_count, total_units, max_dim] |
| 3 | in_dims | int32 | L | 每层输入维度 |
| 4 | out_dims | int32 | L | 每层输出维度 |
| 5 | w_offs | int32 | L | 每层权重偏移 |
| 6 | b_offs | int32 | L | 每层 bias 偏移 |
| 7 | act_offs | int32 | L+1 | 激活区偏移 |
| 8 | scalars | int32 | 1 | [count] |

`MlpShard` 输出：`grads`（float，P）、`loss`（float，1）。
`MlpPredict` 输出：`preds`（float，count×T）。

主机会在调用前把 `grads` 清零；参考 kernel 采用单核标量循环，直接对 `grads` 做读改写，
因此 tiling 必须设为 `block_dim = 1`。

## 构建算子

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
./scripts/build-ascend-op.sh          # 用 msopgen 生成算子工程
# 按脚本提示在 op_host 里设 block_dim=1，进入工程 bash build.sh
# 安装生成的 .run 包（使 MlpShard / MlpPredict 注册到 op 库）
./scripts/build-gpu.sh                # 重新构建 mforge（--features gpu）
```

## 使用

```bash
dist/mforge-gpu info --device ascend:0
dist/mforge-gpu train --data data/circle.bin --ckpt runs/ascend.ckpt \
    --hidden 32,32 --epochs 20 --device ascend:0
```

没有 CANN 或算子未安装时，`--device ascend` 会返回清晰错误；`--device auto` 会依次尝试
NVIDIA → MUSA → 昇腾，最终回退 CPU。

## 状态

参考 kernel（`op_kernel/mlp_kernel.cpp`）实现前向与反向的标量版本，用于打通数据流与
数值正确性；性能远低于昇腾推荐写法（Ascend C 向量化/矩阵化 + 多核 + atomicAdd 梯度累加），
生产使用需要据此优化。算子层与主机层均未在昇腾真机上验证。
