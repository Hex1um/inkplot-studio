"""抽查 YOLO 框数据集训练的单字模型（汉字 + 英文 + 数字/符号）：test 集 content|real|generated 拼图。

用法：python scripts/eval_yolo_chars.py --ckpt <abs>/outputs/inkplot_chars_v3/global_step_1500 --out data/chars_v3_eval
"""
from __future__ import annotations

import argparse
import json
import random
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
    ap.add_argument("--dataset", default=str(ROOT / "data" / "yolo_chars_dataset"))
    ap.add_argument("--out", default=str(ROOT / "data" / "chars_v3_eval"))
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--n-cjk", type=int, default=8)
    ap.add_argument("--n-latin", type=int, default=12)
    args = ap.parse_args()
    from passage_writer import Diffuser
    import torch
    import torchvision.transforms as T
    ds = Path(args.dataset); out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((ds / "meta.json").read_text(encoding="utf-8"))
    test = [it for it in meta["items"] if it["split"] == "test"]
    cjk = [it for it in test if it["kind"] == "char_cjk"]; lat = [it for it in test if it["kind"] == "char_latin"]
    rng = random.Random(7)
    picks = rng.sample(cjk, min(args.n_cjk, len(cjk))) + rng.sample(lat, min(args.n_latin, len(lat)))
    add = sorted((ds / "test/TargetImage/writer0").glob("*.jpg"))[:1]
    style = ds / "train/TargetImage/writer0/writer0+zh_005.jpg" if (ds / "train/TargetImage/writer0/writer0+zh_005.jpg").exists() else (add[0] if add else sorted((ds / "test/TargetImage/writer0").glob("*.jpg"))[0])
    gen = Diffuser(Path(ROOT / "research/FontDiffuser"), Path(args.ckpt), style, steps=args.steps, guidance=7.5, variants=1, extra_styles=[])
    tf = T.Compose([T.Resize((96, 96), interpolation=T.InterpolationMode.BILINEAR), T.ToTensor(), T.Normalize([0.5] * 3, [0.5] * 3)])
    rows = []
    try:
        for it in picks:
            key = it["id"]
            content = Image.open(ds / "test/ContentImage" / f"{key}.jpg").convert("RGB")
            real = Image.open(ds / "test/TargetImage/writer0" / f"writer0+{key}.jpg").convert("L")
            ct = tf(content)[None].to(gen.device)
            torch.manual_seed(gen.seed + sum(ord(c) for c in key))
            with torch.no_grad():
                images = gen.pipe.generate(content_images=ct, style_images=gen.style_t, batch_size=1, order=gen.ns.order,
                                           num_inference_step=args.steps, content_encoder_downsample_size=3,
                                           t_start=None, t_end=None, dm_size=(96, 96), algorithm_type=gen.ns.algorithm_type,
                                           skip_type=gen.ns.skip_type, method=gen.ns.method, correcting_x0_fn=gen.ns.correcting_x0_fn)
            gimg = images[0].resize((96, 96)).convert("RGB")
            tile = Image.new("RGB", (96 * 3 + 8, 96), "white")
            tile.paste(content.resize((96, 96)), (0, 0)); tile.paste(real.convert("RGB").resize((96, 96)), (100, 0)); tile.paste(gimg, (200, 0))
            d = ImageDraw.Draw(tile); d.text((202, 2), it["text"], fill=(200, 0, 0))
            rows.append(np.array(tile)[:, :, ::-1])
    finally:
        gen.close()
    grid = [np.hstack(rows[i:i + 4]) for i in range(0, len(rows), 4)]
    wmax = max(g.shape[1] for g in grid)
    grid = [np.pad(g, ((0, 0), (0, wmax - g.shape[1]), (0, 0)), constant_values=255) for g in grid]
    cv2.imwrite(str(out / "grid.jpg"), np.vstack(grid), [int(cv2.IMWRITE_JPEG_QUALITY), 93])
    print("saved", out / "grid.jpg", "items", len(rows), [it["text"] for it in picks])


if __name__ == "__main__":
    main()
