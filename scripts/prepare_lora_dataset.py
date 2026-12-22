"""把训练清单里的清洗样本切成 512×512 的 LoRA 训练集（png + 同名 txt 提示词）。

用法：
    python scripts/prepare_lora_dataset.py --model-id m_7020e67789 --out data/lora_dataset
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CAPTION = "writer handwriting, a page of handwritten Chinese notes on manuscript paper, dark blue-black ink, neat semi-cursive script, top-down view"


def center_crop_square(im: Image.Image, size: int) -> Image.Image:
    w, h = im.size
    scale = size / min(w, h)
    im2 = im.resize((max(size, int(round(w * scale))), max(size, int(round(h * scale)))), Image.LANCZOS)
    w2, h2 = im2.size
    left = (w2 - size) // 2
    top = (h2 - size) // 2
    return im2.crop((left, top, left + size, top + size))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", default="", help="data/models/<model-id>；留空则按 manifest 修改时间取最新")
    ap.add_argument("--model-dir", default="", help="也可直接给含 dataset/ 的目录")
    ap.add_argument("--out", default=str(ROOT / "data" / "lora_dataset"))
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--crops", type=int, default=3, help="每页纵向切成几张 512 图")
    args = ap.parse_args()

    if args.model_dir:
        mdir = Path(args.model_dir)
    elif args.model_id:
        mdir = ROOT / "data" / "models" / args.model_id
    else:
        cands = sorted((ROOT / "data" / "models").glob("*/dataset"), key=lambda p: p.stat().st_mtime, reverse=True)
        if not cands:
            raise SystemExit("找不到 data/models/*/dataset；请先在「笔迹样本」页训练风格模型")
        mdir = cands[0].parent
    dataset = sorted((mdir / "dataset").glob("*.png"))
    if not dataset:
        raise SystemExit(f"{mdir}/dataset 下没有 PNG 样本")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for old in list(out.glob("*.png")) + list(out.glob("*.txt")):
        old.unlink()
    idx = 0
    meta = []
    for src in dataset:
        im = Image.open(src).convert("RGB")
        w, h = im.size
        # 先把宽度缩放到 size，再沿纵向取 crops 个重叠窗口（不足则复制/居中）
        scale = args.size / w
        im2 = im.resize((args.size, max(args.size, int(round(h * scale)))), Image.LANCZOS)
        w2, h2 = im2.size
        if h2 <= args.size:
            tiles = [center_crop_square(im2, args.size)]
        else:
            tiles = []
            for k in range(args.crops):
                top = int(round((h2 - args.size) * (k / max(1, args.crops - 1))))
                tiles.append(im2.crop((0, top, args.size, top + args.size)))
        for k, tile in enumerate(tiles):
            idx += 1
            name = f"{idx:03d}"
            tile.save(out / f"{name}.png")
            caption = DEFAULT_CAPTION + (", cover page with notes" if k == 0 else ", dense notes section")
            (out / f"{name}.txt").write_text(caption, encoding="utf-8")
            meta.append({"image": f"{name}.png", "source": src.name, "crop": k})
    (out / "dataset.json").write_text(json.dumps({"source_model": mdir.name, "count": idx, "items": meta, "caption": DEFAULT_CAPTION}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"prepared {idx} crops from {len(dataset)} pages -> {out}")


if __name__ == "__main__":
    main()
