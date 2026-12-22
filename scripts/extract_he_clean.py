"""从 5 张新稿纸照片提取汉字单字（网格裁切 + 行序列标签），并按「模糊/潦草/裁错全部丢弃」严格过滤。

提取：直接用 build_char_dataset.find_grid 的全局 21×21 格线（不逐格吸附，避免吸附跳格），
      格内缩进 10px 裁出；去纸底→墨迹 alpha→bbox→缩放 68px 框到 96×96。
过滤（任一不通过丢弃）：
  - ink_frac 过小(<0.045)或过大(>0.30)；
  - bbox 宽/高 < 16px 或长宽比 > 3.2（半字/碎笔画）；
  - 连通域过多/主连通域占比过低（潦草涂改、粘到邻字）；
  - 边缘墨迹占比过高（格线/邻字残片）；
  - 清晰度不足：Laplacian 方差 < 120 或墨迹对比度过低（模糊/虚焦）；
  - 与内容印刷字形的粗略形状相关性过低（明显裁错成别的字）。

输出：data/he_chars_clean/{train,test}/... + meta.json + preview.jpg + filter_stats.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import build_char_dataset as B  # noqa: E402
from build_yolo_dataset import content_char, save_dataset  # noqa: E402

SIZE = 96
PAGES = ROOT / "data/user_staging"
CACHE = ROOT / "data/row_seq_ocr"


def extract_cell(im: np.ndarray, x0: float, x1: float, y0: float, y1: float) -> tuple[np.ndarray, dict] | None:
    pad = 10
    xa, xb = int(round(x0)) + pad, int(round(x1)) - pad
    ya, yb = int(round(y0)) + pad, int(round(y1)) - pad
    if xb - xa < 16 or yb - ya < 16:
        return None
    cell = im[max(0, ya):min(im.shape[0], yb), max(0, xa):min(im.shape[1], xb)]
    g = cv2.cvtColor(cell, cv2.COLOR_BGR2GRAY).astype(np.float32)
    sig = max(5.0, min(g.shape) / 6.0)
    bg = cv2.GaussianBlur(g, (0, 0), sig)
    diff = bg - g
    p95 = float(np.percentile(diff, 95))
    if p95 < 45:
        return None
    thr = max(30.0, min(58.0, p95 * 0.36))
    mask = (diff > thr).astype(np.uint8)
    mask[:2, :] = 0; mask[-2:, :] = 0; mask[:, :2] = 0; mask[:, -2:] = 0
    hh, ww = mask.shape
    for _ in range(2):
        for y in list(range(0, min(4, hh))) + list(range(max(0, hh - 5), hh)):
            if mask[y].mean() > 0.45:
                mask[max(0, y - 1):min(hh, y + 2), :] = 0
        for x in list(range(0, min(4, ww))) + list(range(max(0, ww - 5), ww)):
            if mask[:, x].mean() > 0.5:
                mask[:, max(0, x - 1):min(ww, x + 2)] = 0
    num, lab, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    clean = np.zeros_like(mask)
    for i in range(1, num):
        if int(stats[i, cv2.CC_STAT_AREA]) >= 4:
            clean[lab == i] = 1
    ys, xs = np.where(clean > 0)
    if len(xs) < 30:
        return None
    bx0, bx1, by0, by1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
    # 近似墨迹 alpha
    core = diff[clean > 0]
    p90 = float(np.percentile(core, 90)) if core.size else p95
    alpha = np.clip((diff - 20.0) / max(28.0, p90 * 0.72 - 20.0), 0, 1) * cv2.dilate(clean, np.ones((3, 3), np.uint8))
    alpha = cv2.GaussianBlur(alpha.astype(np.float32), (0, 0), 0.45)
    amax = float(alpha.max())
    if amax > 0.05:
        alpha = np.clip(alpha / amax, 0, 1)
    sub = alpha[by0:by1, bx0:bx1]
    h, w = sub.shape
    bbox_ok = (w >= 16 and h >= 16 and max(w, h) >= 30 and max(w / max(1, h), h / max(1, w)) <= 3.2)
    info = {"ink_frac": float((alpha > 0.30).mean()), "bw": int(w), "bh": int(h), "p95": p95}
    scale = 68.0 / max(h, w)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    sub_r = cv2.resize(sub, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((SIZE, SIZE), dtype=np.float32)
    ox, oy = (SIZE - nw) // 2, (SIZE - nh) // 2
    canvas[oy:oy + nh, ox:ox + nw] = sub_r
    val = 255.0 - np.clip(canvas, 0, 1) * 225.0
    tile = cv2.cvtColor(np.clip(val, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    info["bbox_ok"] = bbox_ok
    return tile, info


def quality_ok(tile_bgr: np.ndarray, content_bgr: np.ndarray, info: dict) -> tuple[bool, str]:
    if not info.get("bbox_ok"):
        return False, "bbox"
    if info["ink_frac"] < 0.045 or info["ink_frac"] > 0.30:
        return False, "ink_frac"
    gray = cv2.cvtColor(tile_bgr, cv2.COLOR_BGR2GRAY)
    ink = (gray < 175).astype(np.uint8)
    # 边缘留白：贴边墨迹/格线残片
    if ink[:3, :].mean() > 0.18 or ink[-3:, :].mean() > 0.18 or ink[:, :3].mean() > 0.18 or ink[:, -3:].mean() > 0.18:
        return False, "edge"
    # 连通域：潦草/涂改/粘邻字 → 碎片多或主连通域占比低
    num, lab, stats, _ = cv2.connectedComponentsWithStats(cv2.dilate(ink, np.ones((3, 3), np.uint8)), 8)
    comps = sorted([int(stats[i, cv2.CC_STAT_AREA]) for i in range(1, num) if int(stats[i, cv2.CC_STAT_AREA]) >= 6], reverse=True)
    if not comps:
        return False, "empty"
    if len(comps) > 6:
        return False, "fragmented"
    total = sum(comps)
    if comps[0] / total < 0.40:
        return False, "fragmented"
    # 清晰度：Laplacian 方差 + 墨迹对比度
    lap = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    if lap < 120:
        return False, "blurry"
    if info["p95"] < 55:
        return False, "low_contrast"
    # 与内容字形粗略形状相关性（裁错成别的字/半字 → 低）
    a = (255 - cv2.cvtColor(tile_bgr, cv2.COLOR_BGR2GRAY)).astype(np.float32) / 255.0
    b = (255 - cv2.cvtColor(content_bgr, cv2.COLOR_BGR2GRAY)).astype(np.float32) / 255.0
    a = cv2.GaussianBlur(cv2.resize(a, (24, 24), interpolation=cv2.INTER_AREA), (0, 0), 1.4)
    b = cv2.GaussianBlur(cv2.resize(b, (24, 24), interpolation=cv2.INTER_AREA), (0, 0), 1.4)
    a = a - a.mean(); b = b - b.mean()
    corr = float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-6))
    if corr < 0.18:
        return False, "shape_mismatch"
    return True, "ok"


def main() -> None:
    items = []; stats: dict[str, int] = {}
    total_cells = 0
    for p in (2, 3, 4, 5):
        im = cv2.imread(str(PAGES / f"he_page_{p}.jpg"))
        if im is None:
            print("missing", p); continue
        xs, ys = B.find_grid(im)
        for r in range(20):
            f = CACHE / f"p{p}_r{r}.txt"
            if not f.exists():
                continue
            seq = "".join(f.read_text(encoding="utf-8").split())
            if len(seq) != 20:
                continue
            for c, ch in enumerate(seq):
                if not ("\u4e00" <= ch <= "\u9fff"):
                    continue
                total_cells += 1
                res = extract_cell(im, xs[c], xs[c + 1], ys[r], ys[r + 1])
                if res is None:
                    stats["empty"] = stats.get("empty", 0) + 1; continue
                tile, info = res
                cont = content_char(ch)
                if cont is None:
                    stats["no_content"] = stats.get("no_content", 0) + 1; continue
                ok, reason = quality_ok(tile, cont, info)
                if not ok:
                    stats[reason] = stats.get(reason, 0) + 1; continue
                items.append({"id": f"h_{p}_{r:02d}_{c:02d}", "text": ch, "kind": "char_cjk", "content": cont, "target": tile, "info": {"page": p, "row": r, "col": c}})
                stats["ok"] = stats.get("ok", 0) + 1
    print("cells", total_cells, "kept", len(items), "stats", stats)
    save_dataset(ROOT / "data/he_chars_clean", items, "5 张稿纸页汉字（网格裁切 + 严格模糊/潦草过滤）", test_ratio=0.12)
    (ROOT / "data/he_chars_clean/filter_stats.json").write_text(json.dumps({"total_cells": total_cells, "kept": len(items), "reasons": stats}, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
