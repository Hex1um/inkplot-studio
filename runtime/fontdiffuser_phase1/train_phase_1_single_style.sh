#!/usr/bin/env bash
# FontDiffuser Phase 1 单风格微调（非商业研究）。在 FontDiffuser 仓库根目录运行。
# 1) 先按 runtime/fontdiffuser_phase1/README.md 给 configs/fontdiffuser.py 与 train.py 打 --init_ckpt_dir 补丁
# 2) 先运行 scripts/build_fontdiffuser_dataset.py 生成数据集
set -e
DATA_ROOT="${DATA_ROOT:-../fontdiffuser_dataset}"
INIT_CKPT="${INIT_CKPT:-ckpt}"
OUT_DIR="${OUT_DIR:-outputs/fontdiffuser_phase1_single_style}"

accelerate launch train.py \
  --seed=123 \
  --experience_name="fontdiffuser_phase1_single_style" \
  --data_root="$DATA_ROOT" \
  --output_dir="$OUT_DIR" \
  --init_ckpt_dir="$INIT_CKPT" \
  --resolution=96 --style_image_size=96 --content_image_size=96 \
  --content_encoder_downsample_size=3 --channel_attn=True \
  --content_start_channel=64 --style_start_channel=64 \
  --train_batch_size=2 --gradient_accumulation_steps=4 \
  --max_train_steps=12000 --ckpt_interval=2000 --log_interval=50 \
  --learning_rate=1e-5 --lr_scheduler="constant" --lr_warmup_steps=500 \
  --perceptual_coefficient=0.01 --offset_coefficient=0.5 --drop_prob=0.1 \
  --mixed_precision="fp16"
