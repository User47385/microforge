将 MUSA cubin（由 scripts/gen_musa_cubin.sh 用 mcc 从 kernel.cu 生成）放在本目录下，命名为 mlp.cubin。
build.rs 会检测该文件并启用 musa_cubin 编译开关。
