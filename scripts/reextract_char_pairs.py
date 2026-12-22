"""重新从 5 页稿纸原图裁出更干净的单字目标图（去掉格线残留）。

背景：旧版 build_char_dataset.py 的 extract_target 用 pad=2，格线常粘在字块边缘；
生成的字块里带横/竖格线，会污染 FontDiffuser 等生成模型的训练目标。

做法：复用 find_grid / local_cell_bounds 定位格子，但向内多裁 8px，并在二值掩码阶段
反复清除贴边的横/竖细线；输出保持旧版 96×96 白底深色字格式与 metadata 结构。

用法：python scripts/reextract_char_pairs.py --out data/char_pairs_clean
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import build_char_dataset as B  # noqa: E402

SIZE = 96


def wipe_edge_lines(mask: np.ndarray) -> np.ndarray:
    """去掉贴边的横/竖格线：边缘 6 行/列里墨迹占比异常高的整行/整列抹掉，并反复到稳定。"""
    m = mask.copy()
    hh, ww = m.shape
    for _ in range(3):
        changed = False
        for y in list(range(0, min(9, hh))) + list(range(max(0, hh - 11), hh)):
            if m[y].mean() > 0.28:
                m[max(0, y - 1):min(hh, y + 2), :] = 0
                changed = True
        for x in list(range(0, min(8, ww))) + list(range(max(0, ww - 8), ww)):
            if m[:, x].mean() > 0.32:
                m[:, max(0, x - 1):min(ww, x + 2)] = 0
                changed = True
        if not changed:
            break
    return m


def extract_clean(im_bgr: np.ndarray, x0: float, x1: float, y0: float, y1: float, pad: int = 8) -> Image.Image | None:
    xa, xb = int(round(x0)) + pad, int(round(x1)) - pad
    ya, yb = int(round(y0)) + pad, int(round(y1)) - pad
    if xb - xa < 14 or yb - ya < 14:
        return None
    cell_g = cv2.cvtColor(im_bgr[ya:yb, xa:xb], cv2.COLOR_BGR2GRAY).astype(np.float32)
    sig = max(5.0, min(cell_g.shape) / 7.0)
    bg = cv2.GaussianBlur(cell_g, (0, 0), sig)
    diff = bg - cell_g
    p95 = float(np.percentile(diff, 95))
    if p95 < 50:
        return None
    thr = max(28.0, min(52.0, p95 * 0.34))
    mask = (diff > thr).astype(np.uint8)
    mask[:2, :] = 0; mask[-2:, :] = 0; mask[:, :2] = 0; mask[:, -2:] = 0
    mask = wipe_edge_lines(mask)
    num, lab, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    clean = np.zeros_like(mask)
    hh, ww = mask.shape
    for i in range(1, num):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < 4:
            continue
        cx = stats[i, cv2.CC_STAT_LEFT]; cy = stats[i, cv2.CC_STAT_TOP]
        cw = stats[i, cv2.CC_STAT_WIDTH]; ch = stats[i, cv2.CC_STAT_HEIGHT]
        # 丢弃“又细又长、且贴着字块外缘”的孤立连通域（格线残片）
        near = (cy + ch / 2 < hh * 0.16) or (cy + ch / 2 > hh * 0.84) or (cx + cw / 2 < ww * 0.14) or (cx + cw / 2 > ww * 0.86)
        if near and ((cw > 0.62 * ww and ch <= 5) or (ch > 0.62 * hh and cw <= 5)):
            continue
        clean[lab == i] = 1
    clean = wipe_edge_lines(clean)
    ys, xs = np.where(clean > 0)
    if len(xs) < 18:
        return None
    bx0, bx1, by0, by1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    bw, bh = bx1 - bx0, by1 - by0
    # 字块几乎占满整格 → 可能粘了邻格/整条格线
    if bw > 0.97 * ww or bh > 0.97 * hh:
        return None
    core = diff[clean > 0]
    p90 = float(np.percentile(core, 90)) if core.size else p95
    alpha = np.clip((diff - 22.0) / max(30.0, p90 * 0.72 - 22.0), 0, 1) * cv2.dilate(clean, np.ones((3, 3), np.uint8))
    alpha = cv2.GaussianBlur(alpha.astype(np.float32), (0, 0), 0.45)
    amax = float(alpha.max()) if alpha.size else 0.0
    if amax > 0.05:
        alpha = np.clip(alpha / amax, 0, 1)
    sub = alpha[by0:by1, bx0:bx1]
    h, w = sub.shape
    scale = 68.0 / max(h, w)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    sub_r = cv2.resize(sub, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((SIZE, SIZE), dtype=np.float32)
    ox, oy = (SIZE - nw) // 2, (SIZE - nh) // 2
    canvas[oy:oy + nh, ox:ox + nw] = sub_r
    val = 255.0 - np.clip(canvas, 0, 1) * 225.0
    return Image.fromarray(np.clip(val, 0, 255).astype(np.uint8), mode="L").convert("RGB")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages-dir", default=str(ROOT / "data" / "user_staging"))
    ap.add_argument("--src", default=str(ROOT / "data" / "char_pairs"))
    ap.add_argument("--out", default=str(ROOT / "data" / "char_pairs_clean"))
    ap.add_argument("--pad", type=int, default=8)
    args = ap.parse_args()
    src = Path(args.src); out = Path(args.out)
    meta = [json.loads(l) for l in (src / "metadata.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    pages = {}
    for p in range(1, 6):
        im = cv2.imread(str(Path(args.pages_dir) / f"he_page_{p}.jpg"))
        if im is None:
            continue
        xs, ys = B.find_grid(im)
        pages[p] = (im, xs, ys)
    (out / "images").mkdir(parents=True, exist_ok=True)
    kept = []; dropped = []
    for m in meta:
        p, r, c = m["page"], m["row"], m["col"]
        if p not in pages:
            dropped.append((m["id"], m["char"], "no_page")); continue
        im, xs, ys = pages[p]
        xb0, xb1, yb0, yb1 = B.local_cell_bounds(im, xs, ys, r, c)
        img = extract_clean(im, xb0, xb1, yb0, yb1, pad=args.pad)
        if img is None:
            dropped.append((m["id"], m["char"], "empty")); continue
        img.save(out / "images" / f"{m['id']}.png")
        kept.append(m)
    with open(out / "metadata.jsonl", "w", encoding="utf-8") as f:
        for m in kept:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")
    # 预览拼图
    tiles = [cv2.imread(str(out / "images" / f"{m['id']}.png")) for m in kept[:160]]
    if tiles:
        per = 20; rows_n = (len(tiles) + per - 1) // per
        sheet = np.full((rows_n * SIZE, per * SIZE, 3), 255, np.uint8)
        for i, t in enumerate(tiles):
            rr, cc = divmod(i, per)
            sheet[rr * SIZE:(rr + 1) * SIZE, cc * SIZE:(cc + 1) * SIZE] = t
        cv2.imwrite(str(out / "preview.jpg"), sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    print(f"kept {len(kept)} / {len(meta)}, dropped {len(dropped)}: {dropped[:20]}")


if __name__ == "__main__":
    main()
