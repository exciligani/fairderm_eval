#!/usr/bin/env bash
set -euo pipefail

# Fine-tune the three supervised baselines on the ISIC 2020 training split.
# Each backbone trains on a single GPU (lr 1e-4, batch 32, 30 epochs, early stopping).
MANIFEST=${1:-data/isic2020/manifest.csv}
OUT=${2:-runs/baselines}
mkdir -p "$OUT"

for backbone in resnet50 efficientnet_b4 vit_b16; do
    python -m fairderm_eval fit-baseline \
        --manifest "$MANIFEST" \
        --backbone "$backbone" \
        --lr 1e-4 --batch_size 32 --epochs 30 --image_size 224 --pretrained \
        --out "$OUT/$backbone.ckpt"
done

# Multi-GPU example with torchrun (DDP-ready trainer):
#   torchrun --nproc_per_node=4 -m fairderm_eval fit-baseline --config configs/experiment/baseline_train.gin
