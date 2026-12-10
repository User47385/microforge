#!/usr/bin/env bash
# Build a self-contained runnable folder: dist/mforge-portable/
# Just copy the folder to any Linux machine of the same architecture and run it.
set -euo pipefail
cd "$(dirname "$0")/.."

cargo build --release "$@"

OUT="dist/mforge-portable"
rm -rf "$OUT"
mkdir -p "$OUT/data"
install -m 755 target/release/mforge "$OUT/mforge"
if [[ -f data/corpus.txt ]]; then
  cp data/corpus.txt "$OUT/data/corpus.txt"
fi

cat > "$OUT/启动.sh" <<'EOS'
#!/usr/bin/env bash
cd "$(dirname "$0")"
exec ./mforge "$@"
EOS

cat > "$OUT/一键训练.sh" <<'EOS'
#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
TXT="${1:-data/corpus.txt}"
PARAMS="${2:-1M}"
CTX="${3:-512}"
exec ./mforge train-txt --txt "$TXT" --params "$PARAMS" --context "$CTX"
EOS

chmod +x "$OUT/启动.sh" "$OUT/一键训练.sh"

cat > "$OUT/使用说明.txt" <<'EOS'
microforge 便携版
=================
1) 直接运行 ./mforge（或双击 启动.sh）进入交互菜单。
2) 菜单里选 17) 纯文本一键训练，填 txt 路径、参数量、上下文即可。
3) 或命令行：
   ./mforge train-txt --txt data/corpus.txt --params 1M --context 512
   --params 支持 K/M/B（如 500K、1M、2B）；--context 是上下文 token 数。
产物写到 runs/：<文件名>.mflm / .bpe / .bin。
EOS

echo "已生成 $OUT/（整个文件夹拷走即可运行，不要求完全单文件）"
ls -lh "$OUT"
