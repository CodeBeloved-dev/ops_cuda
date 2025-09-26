#!/bin/bash

nvcc -arch=sm_86 matmul.cu -o matmul

OUT_ROOT=temp
mkdir -p $OUT_ROOT

MKN_LIST=(
        "64 128 32"
)

for mkn in "${MKN_LIST[@]}"; do
    read M K N <<<"$mkn"
    
    TAG="M${M}_K${K}_N${N}"
    OUT_DIR="$OUT_ROOT"
    echo -e "=== Running $TAG ==="

        # 如果前一条命令失败，则继续下一个
        python3 gen_bins.py --out_dir=$OUT_DIR --M=$M --K=$K --N=$N

        ./matmul $OUT_DIR $M $K $N

        python3 compare.py --out_dir=$OUT_DIR --M=$M --K=$K --N=$N
done