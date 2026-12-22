"""从新上传的 5 张稿纸页（he_new_2..5）用 YOLO 框裁出单字 + 缓存行序列标签，并过滤模糊/潦草/裁错样本。

- 网格线拟合：Sobel/形态学提取长直线后在 (起点, 间距) 上网格搜索，使 21 条等距线响应最大；
- 标签：data/row_seq_ocr/p{p}_r{r}.txt（GLM 逐行顺序转录的 20 字序列）；
- 裁剪：只用 YOLO26-Text OBB 框（bbox 外扩 4px），不用网格裁切 → 不切字；
- 过滤：ink_frac、bbox、边缘贴线、连通域/碎片、Laplacian 清晰度、对比度、与内容字形相关性。
输出：data/he_yolo_chars/{train,test}/... + meta.json + preview.jpg + filter_stats.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from build_yolo_dataset import ink_tile, content_char, save_dataset  # noqa: E402

RAW = ROOT / "data/sheet_inputs/raw"
BOX = ROOT / "data/yolo_boxes"
CACHE = ROOT / "data/row_seq_ocr"


def fit_lines(profile: np.ndarray, lo: float, hi: float, step: float, n: int = 21, search: float = 3.0) -> list[int]:
    prof = np.convolve(profile, np.ones(3) / 3.0, mode="same")
    best = (-1.0, lo, step)
    xs = np.arange(lo, hi, 0.25)
    for x0 in xs:
        for d in np.arange(step - search, step + search + 0.01, 0.25):
            idx = np.round(x0 + d * np.arange(n)).astype(int)
            if idx[0] < 0 or idx[-1] >= len(prof):
                continue
            sc = float(prof[np.clip(idx, 0, len(prof) - 1)].sum())
            if sc > best[0]:
                best = (sc, float(x0), float(d))
    return [int(round(best[1] + best[2] * k)) for k in range(n)]


def detect_grid(im: np.ndarray):
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    bw = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 31, 8)
    hor = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (45, 1)))
    ver = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 40)))
    vprof = ver[int(im.shape[0] * 0.1):int(im.shape[0] * 0.9), :].mean(axis=0) / 255.0
    hprof = hor[:, int(im.shape[1] * 0.1):int(im.shape[1] * 0.9)].mean(axis=1) / 255.0
    xs = fit_lines(vprof, 70, 140, 69.0)
    ys = fit_lines(hprof, 180, 270, 83.0)
    return xs, ys


def qc(tile_bgr: np.ndarray, content_bgr: np.ndarray) -> tuple[bool, str]:
    gray = cv2.cvtColor(tile_bgr, cv2.COLOR_BGR2GRAY)
    ink = (gray < 175).astype(np.uint8)
    frac = float(ink.mean())
    if frac < 0.045 or frac > 0.30:
        return False, "ink_frac"
    ys, xs = np.where(ink > 0)
    if len(xs) < 30:
        return False, "empty"
    bw, bh = int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)
    if bw < 16 or bh < 16 or max(bw / max(1, bh), bh / max(1, bw)) > 3.2:
        return False, "bbox"
    if ink[:3, :].mean() > 0.20 or ink[-3:, :].mean() > 0.20 or ink[:, :3].mean() > 0.20 or ink[:, -3:].mean() > 0.20:
        return False, "edge"
    num, lab, stats, _ = cv2.connectedComponentsWithStats(cv2.dilate(ink, np.ones((3, 3), np.uint8)), 8)
    comps = sorted([int(stats[i, cv2.CC_STAT_AREA]) for i in range(1, num) if int(stats[i, cv2.CC_STAT_AREA]) >= 6], reverse=True)
    if not comps or len(comps) > 6 or comps[0] / sum(comps) < 0.40:
        return False, "fragmented"
    if float(cv2.Laplacian(gray, cv2.CV_64F).var()) < 120:
        return False, "blurry"
    diff = 255 - gray.astype(np.float32)
    p95 = float(np.percentile(diff, 95))
    if p95 < 95:
        return False, "low_contrast"
    a = (255 - gray).astype(np.float32) / 255.0
    b = (255 - cv2.cvtColor(content_bgr, cv2.COLOR_BGR2GRAY)).astype(np.float32) / 255.0
    a = cv2.GaussianBlur(cv2.resize(a, (24, 24), interpolation=cv2.INTER_AREA), (0, 0), 1.4)
    b = cv2.GaussianBlur(cv2.resize(b, (24, 24), interpolation=cv2.INTER_AREA), (0, 0), 1.4)
    a = a - a.mean(); b = b - b.mean()
    corr = float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-6))
    if corr < 0.20:
        return False, "shape_mismatch"
    return True, "ok"


def main() -> None:
    items = []; stats: dict[str, int] = {}; total = 0
    for p in (2, 3, 4, 5):
        im = cv2.imread(str(RAW / f"he_new_{p}.jpg")); H, W = im.shape[:2]
        xs, ys = detect_grid(im)
        print(f"page {p}: xs {xs[0]}..{xs[-1]} ys {ys[0]}..{ys[-1]}")
        boxes = json.loads((BOX / f"he_new_{p}.json").read_text(encoding="utf-8"))
        # cache sequences
        seqs = {}
        for r in range(20):
            f = CACHE / f"p{p}_r{r}.txt"
            if f.exists():
                s = "".join(f.read_text(encoding="utf-8").split())
                if len(s) == 20:
                    seqs[r] = s
        for b in boxes:
            x0, y0, x1, y1 = b["bbox"]; cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            c = r = None
            for i in range(20):
                if xs[i] <= cx < xs[i + 1]: c = i
                if ys[i] <= cy < ys[i + 1]: r = i
            if c is None or r is None or r not in seqs:
                continue
            ch = seqs[r][c]
            if not ("\u4e00" <= ch <= "\u9fff"):
                continue
            total += 1
            crop = im[max(0, int(y0) - 4):min(H, int(y1) + 5), max(0, int(x0) - 4):min(W, int(x1) + 5)]
            tile = ink_tile(crop, "char")
            cont = content_char(ch)
            if tile is None or cont is None:
                stats["empty"] = stats.get("empty", 0) + 1; continue
            ok, reason = qc(tile, cont)
            if not ok:
                stats[reason] = stats.get(reason, 0) + 1; continue
            items.append({"id": f"hy_{p}_{b['i']:03d}", "text": ch, "kind": "char_cjk", "content": cont, "target": tile,
                          "info": {"page": p, "row": r, "col": c, "yolo_conf": b["conf"]}})
            stats["ok"] = stats.get("ok", 0) + 1
    print("candidates", total, "kept", len(items), "stats", stats)
    save_dataset(ROOT / "data/he_yolo_chars", items, "5 张稿纸页汉字（YOLO 框 + 行序列标签 + 模糊/潦草过滤）", test_ratio=0.12)
    (ROOT / "data/he_yolo_chars/filter_stats.json").write_text(json.dumps({"candidates": total, "kept": len(items), "reasons": stats}, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
