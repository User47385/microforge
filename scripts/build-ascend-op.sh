#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

SOC="${SOC:-Ascend910B}"
OUT="${OUT:-build/ascend_op}"

if ! command -v msopgen >/dev/null 2>&1; then
  echo "msopgen not found; install the Huawei CANN toolkit and source set_env.sh first" >&2
  exit 1
fi

rm -rf "$OUT"
mkdir -p "$OUT"

msopgen gen -i src/gpu/ascend/mlp_ops.json -c ai_core-"$SOC" -lan cpp -out "$OUT"

find "$OUT" -type d -name op_kernel -print -quit >/dev/null || {
  echo "msopgen did not produce an op_kernel directory; inspect $OUT" >&2
  exit 1
}

for kd in $(find "$OUT" -type d -name op_kernel); do
  cp src/gpu/ascend/op_kernel/mlp_kernel.cpp "$kd"/
done

cat <<'EOF'
算子工程已生成。接下来需要：
  1. 在生成的 op_host 里把 TilingFunc 设为单核（block_dim = 1）；
  2. 进入工程目录执行 bash build.sh 生成 run 包；
  3. ./custom_opp_*.run --install 安装，使 aclopExecuteV2 能按算子名
     MlpShard / MlpPredict 找到算子；
  4. 重新构建 mforge：./scripts/build-gpu.sh。
详细契约见 src/gpu/ascend/README.md。
EOF
