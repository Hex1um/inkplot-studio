"""把 InkPlot 的成对字数据（data/char_pairs）转换成 FontDiffuser Phase 1 单风格微调数据集。

输出结构（与 FontDiffuser/dataset/font_dataset.py 完全一致）：
    data/fontdiffuser_dataset/
      train/ContentImage/<content_key>.jpg
      train/TargetImage/<style>/<style>+<content_key>.jpg
      test/…（按“字符”切分，约 10% 的字符作为未见字验证）
      dataset_meta.json
      train_phase_1_single_style.sh   # 在 FontDiffuser 仓库根目录运行的启动脚本（需先给 train.py 加 --init_ckpt_dir，见文档）

关键点：
- 只有一个风格目录（默认 writer0 = 单写作者）。FontDiffuser 训练时会从同一 style 目录随机抽另一张字图当风格参考；
  单风格目录里有数百张字图，因此无需任何负样本，Phase 1 可直接工作（Phase 2 的 SCR 才需要多风格）。
- 内容键 content_key 用样本 id（每次出现一个独立键），ContentImage 用印刷体字形重新渲染 128×128 白底黑字；
  目标图取真实手写单字 96×96 → 128×128 RGB JPG（与官方 data_examples 的 128×128 对齐，训练时统一缩到 96）。
- 等 330 字表回收并切格后，只要写成同样的 metadata.jsonl + images/ 结构，重跑本脚本即可升级数据集。

用法：
    python scripts/build_fontdiffuser_dataset.py --pairs data/char_pairs --out data/fontdiffuser_dataset --style writer0
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
SIZE = 128


def pick_content_font(explicit: str | None) -> str:
    cands = [explicit] if explicit else []
    cands += [str(ROOT / "assets" / "fonts" / "zhimangxing.ttf"), r"C:\Windows\Fonts\simsun.ttc", r"C:\Windows\Fonts\msyh.ttc"]
    for c in cands:
        if c and Path(c).exists():
            return c
    raise SystemExit("找不到内容字形渲染字体，请用 --font 指定 TTF/TTC")


def render_content(ch: str, font_path: str) -> Image.Image | None:
    im = Image.new("RGB", (SIZE, SIZE), "white")
    d = ImageDraw.Draw(im)
    try:
        font = ImageFont.truetype(font_path, 96)
    except Exception:
        return None
    bb = font.getbbox(ch)
    if not bb or bb[2] <= bb[0] or bb[3] <= bb[1]:
        return None
    w, h = bb[2] - bb[0], bb[3] - bb[1]
    d.text(((SIZE - w) / 2 - bb[0], (SIZE - h) / 2 - bb[1]), ch, font=font, fill=(0, 0, 0))
    return im


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default=str(ROOT / "data" / "char_pairs"))
    ap.add_argument("--out", default=str(ROOT / "data" / "fontdiffuser_dataset"))
    ap.add_argument("--style", default="writer0", help="FontDiffuser TargetImage 下的风格目录名（单写作者）")
    ap.add_argument("--font", default="", help="内容字形字体；默认优先 assets/fonts/zhimangxing.ttf")
    ap.add_argument("--test-ratio", type=float, default=0.1, help="按字符切分的验证比例")
    ap.add_argument("--seed", type=int, default=20261222)
    args = ap.parse_args()

    pairs = Path(args.pairs)
    meta_path = pairs / "metadata.jsonl"
    if not meta_path.exists():
        raise SystemExit(f"{meta_path} 不存在；请先运行 scripts/build_char_dataset.py")
    items = [json.loads(l) for l in meta_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    # 去重 id
    seen = set(); uniq = []
    for it in items:
        if it["id"] in seen:
            continue
        seen.add(it["id"]); uniq.append(it)
    items = uniq
    if len(items) < 2:
        raise SystemExit("样本不足（至少需要 2 对）")
    style = args.style.strip() or "writer0"
    font_path = pick_content_font(args.font or None)

    # 按字符切分 train/test
    chars = sorted({it["char"] for it in items})
    rng = random.Random(args.seed); rng.shuffle(chars)
    n_test = max(1, int(round(len(chars) * args.test_ratio)))
    test_chars = set(chars[:n_test])
    train_items = [it for it in items if it["char"] not in test_chars]
    test_items = [it for it in items if it["char"] in test_chars]
    # 保证各 split 的 style 目录下至少有 2 张图（FontDiffuser 会 remove 自身后 random.choice）
    if len(test_items) < 2:
        moved = train_items[:2 - len(test_items)]
        test_items += moved; train_items = [it for it in train_items if it not in moved]
    if len(train_items) < 2:
        raise SystemExit("训练集为空或过小")

    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out, ignore_errors=True)
    written = {"train": 0, "test": 0, "skipped": 0}
    for split, split_items in (("train", train_items), ("test", test_items)):
        cdir = out / split / "ContentImage"; tdir = out / split / "TargetImage" / style
        cdir.mkdir(parents=True, exist_ok=True); tdir.mkdir(parents=True, exist_ok=True)
        for it in split_items:
            src = pairs / it["image"]
            if not src.exists():
                written["skipped"] += 1; continue
            cimg = render_content(it["char"], font_path)
            if cimg is None:
                written["skipped"] += 1; continue
            key = f"c{it['id']}"  # 每个样本出现一个独立内容键
            cimg.save(cdir / f"{key}.jpg", quality=95)
            tgt = Image.open(src).convert("RGB").resize((SIZE, SIZE), Image.LANCZOS)
            tgt.save(tdir / f"{style}+{key}.jpg", quality=95)
            written[split] += 1

    sh = out / "train_phase_1_single_style.sh"
    sh.write_text(f'''#!/usr/bin/env bash
# 在 FontDiffuser 仓库根目录运行（先把本数据集路径填到 --data_root；train.py 需支持 --init_ckpt_dir，见 docs/FONTDIFFUSER_STUDY.md）
set -e
DATA_ROOT="{out.as_posix()}"
INIT_CKPT="${{INIT_CKPT:-ckpt}}"       # 官方预训练权重目录：unet.pth / content_encoder.pth / style_encoder.pth
OUT_DIR="${{OUT_DIR:-outputs/fontdiffuser_phase1_single_style}}"

accelerate launch train.py \\
  --seed=123 \\
  --experience_name="fontdiffuser_phase1_single_style" \\
  --data_root="$DATA_ROOT" \\
  --output_dir="$OUT_DIR" \\
  --init_ckpt_dir="$INIT_CKPT" \\
  --resolution=96 \\
  --style_image_size=96 \\
  --content_image_size=96 \\
  --content_encoder_downsample_size=3 \\
  --channel_attn=True \\
  --content_start_channel=64 \\
  --style_start_channel=64 \\
  --train_batch_size=2 \\
  --gradient_accumulation_steps=4 \\
  --max_train_steps=12000 \\
  --ckpt_interval=2000 \\
  --log_interval=50 \\
  --learning_rate=1e-5 \\
  --lr_scheduler="constant" \\
  --lr_warmup_steps=500 \\
  --perceptual_coefficient=0.01 \\
  --offset_coefficient=0.5 \\
  --drop_prob=0.1 \\
  --mixed_precision="fp16"
''', encoding="utf-8")
    sh.chmod(0o755)
    info = {
        "source": str(pairs), "out": str(out), "style": style, "content_font": font_path,
        "total_pairs": len(items), "unique_chars": len(chars), "test_chars": sorted(test_chars),
        "train_pairs": written["train"], "test_pairs": written["test"], "skipped": written["skipped"],
        "layout": {
            "ContentImage": "128x128 白底黑字印刷体字形（印刷体渲染，非手写）",
            "TargetImage": f"{style}/{style}+<content_key>.jpg（真实手写单字 128x128）",
            "single_style": "只有一个 style 目录；FontDiffuser Phase 1 从同一目录随机取其他字图作风格参考，不需要多风格或 SCR",
        },
        "note": "FontDiffuser 仅限非商业研究；本数据集只供本地训练，不随公开仓库分发。",
    }
    (out / "dataset_meta.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: info[k] for k in ("total_pairs", "unique_chars", "train_pairs", "test_pairs", "skipped", "test_chars")}, ensure_ascii=False)[:500])
    print("saved", out)


if __name__ == "__main__":
    main()
