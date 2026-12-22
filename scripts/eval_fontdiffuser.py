"""在按字符切分的 test 集上抽查微调后的 FontDiffuser：content | real | generated 拼图 + IoU/墨量统计。

用法：
  python scripts/eval_fontdiffuser.py --ckpt research/FontDiffuser/outputs/inkplot_fd_v1/global_step_1500 \
      --style data/char_pairs_clean/images/g0101.png --out data/fd_eval_1500 --n 12
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "runtime"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--style", required=True)
    ap.add_argument("--dataset", default=str(ROOT / "data" / "fontdiffuser_dataset"))
    ap.add_argument("--out", default=str(ROOT / "data" / "fd_eval"))
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--guidance", type=float, default=7.5)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    from passage_writer import Diffuser
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    ds = Path(args.dataset) / "test"
    tgts = sorted((ds / "TargetImage" / "writer0").glob("*.jpg"))
    # 读取 metadata 拿字符 → 用内容图文件名反查
    import re
    meta = json.loads((Path(args.dataset) / "dataset_meta.json").read_text(encoding="utf-8"))
    # 从 metadata.jsonl 里恢复 content_key→char
    char_map = {}
    for src in [ROOT / "data" / "char_pairs_clean" / "metadata.jsonl"]:
        for l in src.read_text(encoding="utf-8").splitlines():
            if l.strip():
                m = json.loads(l); char_map[f"c{m['id']}"] = m["char"]; char_map[f"cc_{m['id']}"] = m["char"]
    picks = tgts[: args.n]
    gen = Diffuser(Path(ROOT / "research" / "FontDiffuser"), Path(args.ckpt), Path(args.style), steps=args.steps, guidance=args.guidance, device=args.device)
    rows = []; stats = []
    try:
        for t in picks:
            key = t.name.replace("writer0+", "").replace(".jpg", "")
            ch = char_map.get(key, "?")
            content = Image.open(ds / "ContentImage" / f"{key}.jpg").convert("RGB")
            real = Image.open(t).convert("L")
            a = gen.glyph_alpha(ch) if ch != "?" else None
            if a is None:
                g = Image.new("RGB", (96, 96), "white")
            else:
                val = 255 - np.clip(a, 0, 1) * 225
                g = Image.fromarray(val.astype(np.uint8)).convert("RGB")
            real_r = real.convert("RGB")
            tile = Image.new("RGB", (96 * 3 + 8, 96), "white")
            tile.paste(content.resize((96, 96)), (0, 0)); tile.paste(real_r.resize((96, 96)), (100, 0)); tile.paste(g, (200, 0))
            d = ImageDraw.Draw(tile); d.text((202, 2), ch, fill=(200, 0, 0))
            rows.append(np.array(tile)[:, :, ::-1])
            # IoU（生成 vs 真实，容忍 1px 平移取最大）
            A = (np.array(g.convert("L")) < 170).astype(np.float32)
            B = (np.array(real.resize((96, 96))) < 170).astype(np.float32)
            best = 0.0
            for dy in (-2, -1, 0, 1, 2):
                for dx in (-2, -1, 0, 1, 2):
                    Bs = np.roll(np.roll(B, dy, 0), dx, 1)
                    inter = (A * Bs).sum(); uni = ((A + Bs) > 0).sum()
                    best = max(best, float(inter / max(1, uni)))
            stats.append({"char": ch, "iou": round(best, 3), "gen_ink": round(float(A.mean()), 3), "real_ink": round(float(B.mean()), 3)})
    finally:
        gen.close()
    cols = 3
    grid = [np.hstack(rows[i:i + cols]) for i in range(0, len(rows), cols)]
    wmax = max(g.shape[1] for g in grid)
    grid = [np.pad(g, ((0, 0), (0, wmax - g.shape[1]), (0, 0)), constant_values=255) for g in grid]
    cv2.imwrite(str(out / "grid.jpg"), np.vstack(grid), [int(cv2.IMWRITE_JPEG_QUALITY), 93])
    summary = {"ckpt": args.ckpt, "n": len(stats), "mean_iou": round(float(np.mean([s["iou"] for s in stats])), 4) if stats else 0, "items": stats}
    (out / "eval.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("n", "mean_iou")}, ensure_ascii=False), [s["char"] for s in stats])


if __name__ == "__main__":
    main()
