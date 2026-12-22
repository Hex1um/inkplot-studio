"""抽查英文/数学公式模型：content | real | generated 拼图（test 集 + 训练里的公式）。

用法：python scripts/eval_en_math.py --ckpt <abs>/outputs/inkplot_en_math/global_step_1200 --out data/en_math_eval
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "runtime"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--style", default=str(ROOT / "data" / "en_math_dataset" / "train" / "TargetImage" / "writer0" / "writer0+p5_fd.jpg"))
    ap.add_argument("--out", default=str(ROOT / "data" / "en_math_eval"))
    ap.add_argument("--steps", type=int, default=20)
    args = ap.parse_args()
    from passage_writer import Diffuser
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    ds = ROOT / "data" / "en_math_dataset"
    meta = json.loads((ds / "meta.json").read_text(encoding="utf-8"))
    # 选 test 全部 + 训练里的公式
    picks = [it for it in meta["items"] if it["split"] == "test" or it["kind"] == "formula"]
    gen = Diffuser(Path(ROOT / "research" / "FontDiffuser"), Path(args.ckpt), Path(args.style), steps=args.steps, guidance=7.5, variants=1, extra_styles=[])
    rows = []
    try:
        for it in picks:
            key = it["id"]; split = it["split"]
            content = Image.open(ds / split / "ContentImage" / f"{key}.jpg").convert("RGB")
            real = Image.open(ds / split / "TargetImage" / "writer0" / f"writer0+{key}.jpg").convert("L")
            # 用内容图直接走模型：临时借 Diffuser.pipe
            import torch
            import torchvision.transforms as T
            tf = T.Compose([T.Resize((96, 96), interpolation=T.InterpolationMode.BILINEAR), T.ToTensor(), T.Normalize([0.5] * 3, [0.5] * 3)])
            ct = tf(content)[None].to(gen.device)
            torch.manual_seed(gen.seed + sum(ord(c) for c in key))
            with torch.no_grad():
                images = gen.pipe.generate(content_images=ct, style_images=gen.style_t, batch_size=1, order=gen.ns.order,
                                           num_inference_step=args.steps, content_encoder_downsample_size=gen.ns.content_encoder_downsample_size,
                                           t_start=None, t_end=None, dm_size=(96, 96), algorithm_type=gen.ns.algorithm_type,
                                           skip_type=gen.ns.skip_type, method=gen.ns.method, correcting_x0_fn=gen.ns.correcting_x0_fn)
            gimg = images[0].resize((96, 96)).convert("RGB")
            tile = Image.new("RGB", (96 * 3 + 8, 96), "white")
            tile.paste(content.resize((96, 96)), (0, 0)); tile.paste(real.convert("RGB").resize((96, 96)), (100, 0)); tile.paste(gimg, (200, 0))
            d = ImageDraw.Draw(tile); d.text((202, 2), f"{it['kind']} {it['text'][:14]}", fill=(200, 0, 0))
            rows.append(np.array(tile)[:, :, ::-1])
    finally:
        gen.close()
    grid = [np.hstack(rows[i:i + 3]) for i in range(0, len(rows), 3)]
    wmax = max(g.shape[1] for g in grid)
    grid = [np.pad(g, ((0, 0), (0, wmax - g.shape[1]), (0, 0)), constant_values=255) for g in grid]
    cv2.imwrite(str(out / "grid.jpg"), np.vstack(grid), [int(cv2.IMWRITE_JPEG_QUALITY), 93])
    print("saved", out / "grid.jpg", "items", len(rows))


if __name__ == "__main__":
    main()
