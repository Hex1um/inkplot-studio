"""从 20 列方格稿纸照片（已按 330 字表手写的回收页）切出带已知标签的单字。

适用：一张纸上每行 20 格、每格一字、前若干行已写满的方格纸照片（如 HUST 实验报告纸 20 列）。
标签顺序 = chars_330_plain.txt 的前 N 个字（本页 6 行 = 120 字：第 1 页 110 字 + 第 2 页前 10 字）。

输出：data/char_pairs_sheet/{images/<id>.png, metadata.jsonl, preview.jpg}
用法：python scripts/extract_worksheet_grid.py --image data/sheet_inputs/sheet_grid_120.jpg --rows 6 --out data/char_pairs_sheet
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.signal import find_peaks

ROOT = Path(__file__).resolve().parent.parent
SIZE = 96


def detect_vertical_lines(gray: np.ndarray, n_cols: int = 20) -> list[int]:
    """用下半部分“空白行”的竖直梯度投影找 21 条竖线（避开手写正文干扰）。"""
    h, w = gray.shape
    gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    y0, y1 = int(h * 0.72), int(h * 0.95)
    prof = gx[y0:y1].mean(axis=0)
    pk, _ = find_peaks(prof, distance=max(20, w // (n_cols * 2)), prominence=float(np.std(prof)) * 0.5)
    if len(pk) < n_cols + 1:
        raise SystemExit(f"竖线检测不足：{len(pk)} < {n_cols + 1}")
    # 选最均匀的 21 条：按等间距 n_cols 段拟合，取首尾匹配最好的连续 21 条
    pk = np.array(sorted(pk))
    best = None
    span = pk[-1] - pk[0]
    for i in range(0, len(pk) - n_cols):
        seg = pk[i:i + n_cols + 1]
        dif = np.diff(seg)
        score = float(dif.std() + abs((seg[-1] - seg[0]) / n_cols - span / n_cols) * 0.01)
        if best is None or score < best[0]:
            best = (score, seg)
    return [int(x) for x in best[1]]


def detect_horizontal_lines(gray: np.ndarray, x0: int, x1: int, n_rows: int, top_guess: int | None = None) -> list[int]:
    """均匀网格拟合：搜索 y0/dy，使 n_rows+1 条预测横线处的横向梯度响应最大（避开文字行干扰）。"""
    gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    prof = np.convolve(gy[:, x0:x1].mean(axis=1), np.ones(3) / 3.0, mode="same")
    h = gray.shape[0]
    lo_y0 = (top_guess if top_guess is not None else int(h * 0.15))
    hi_y0 = int(h * 0.42)
    best = (-1.0, float(lo_y0), float((hi_y0 - lo_y0) / max(1, n_rows)))
    for y0 in np.arange(lo_y0, hi_y0 + 0.1, 1.0):
        for dy in np.arange(h * 0.055, h * 0.095, 0.25):
            ys = y0 + dy * np.arange(n_rows + 1)
            if ys[-1] > h - 10:
                continue
            idx = np.round(ys).astype(int)
            sc = float(sum(prof[max(0, i - 2):i + 3].max() for i in idx))
            if sc > best[0]:
                best = (sc, float(y0), float(dy))
    ys = [int(round(best[1] + best[2] * k)) for k in range(n_rows + 1)]
    return ys


def extract_cell(img_bgr: np.ndarray, x0: int, x1: int, y0: int, y1: int) -> np.ndarray | None:
    """裁出格内真实手写单字，输出 96×96 白底深色字 PNG 数组（黑=墨迹）。"""
    pad = 9
    xa, xb = x0 + pad, x1 - pad
    ya, yb = y0 + pad, y1 - pad
    cell = img_bgr[ya:yb, xa:xb]
    if cell.size == 0:
        return None
    gray = cv2.cvtColor(cell, cv2.COLOR_BGR2GRAY).astype(np.float32)
    h, w = gray.shape
    # 纸张亮度：取高百分位；墨迹明显更暗
    bg = float(np.percentile(gray, 88))
    diff = bg - gray
    p95 = float(np.percentile(diff, 95))
    if p95 < 40:
        return None
    thr = max(28.0, min(58.0, p95 * 0.38))
    mask = (diff > thr).astype(np.uint8)
    mask[:2, :] = 0; mask[-2:, :] = 0; mask[:, :2] = 0; mask[:, -2:] = 0

    def wipe_lines(m):
        hh, ww = m.shape
        for _ in range(3):
            changed = False
            for y in list(range(0, min(14, hh))) + list(range(max(0, hh - 24), hh)):
                if m[y].mean() > 0.30:
                    m[max(0, y - 1):min(hh, y + 2), :] = 0
                    changed = True
            for x in list(range(0, min(11, ww))) + list(range(max(0, ww - 13), ww)):
                if m[:, x].mean() > 0.34:
                    m[:, max(0, x - 1):min(ww, x + 2)] = 0
                    changed = True
            if not changed:
                break
        return m

    mask = wipe_lines(mask)
    num, lab, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    clean = np.zeros_like(mask)
    for i in range(1, num):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < 5:
            continue
        cx = stats[i, cv2.CC_STAT_LEFT]; cy = stats[i, cv2.CC_STAT_TOP]
        cw = stats[i, cv2.CC_STAT_WIDTH]; ch = stats[i, cv2.CC_STAT_HEIGHT]
        near = (cy + ch / 2 < h * 0.16) or (cy + ch / 2 > h * 0.84) or (cx + cw / 2 < w * 0.14) or (cx + cw / 2 > w * 0.86)
        if near and ((cw > 0.62 * w and ch <= 5) or (ch > 0.62 * h and cw <= 5)):
            continue
        clean[lab == i] = 1
    clean = wipe_lines(clean)
    ys, xs = np.where(clean > 0)
    if len(xs) < 20:
        return None
    bx0, bx1, by0, by1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    core = diff[clean > 0]
    p90 = float(np.percentile(core, 90)) if core.size else p95
    alpha = np.clip((diff - 18.0) / max(28.0, p90 * 0.72 - 18.0), 0, 1) * cv2.dilate(clean, np.ones((3, 3), np.uint8))
    alpha = cv2.GaussianBlur(alpha.astype(np.float32), (0, 0), 0.5)
    amax = float(alpha.max())
    if amax > 0.05:
        alpha = np.clip(alpha / amax, 0, 1)
    sub = alpha[by0:by1, bx0:bx1]
    hh, ww = sub.shape
    scale = 68.0 / max(hh, ww)
    nw, nh = max(1, int(round(ww * scale))), max(1, int(round(hh * scale)))
    sub_r = cv2.resize(sub, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((SIZE, SIZE), dtype=np.float32)
    ox, oy = (SIZE - nw) // 2, (SIZE - nh) // 2
    canvas[oy:oy + nh, ox:ox + nw] = sub_r
    val = 255.0 - np.clip(canvas, 0, 1) * 225.0
    return cv2.cvtColor(np.clip(val, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--rows", type=int, default=6, help="已写满的行数")
    ap.add_argument("--cols", type=int, default=20)
    ap.add_argument("--labels-file", default=str(ROOT / "data" / "training_material" / "chars_330_plain.txt"))
    ap.add_argument("--labels", default="", help="直接给标签串（优先于 labels-file）")
    ap.add_argument("--out", default=str(ROOT / "data" / "char_pairs_sheet"))
    args = ap.parse_args()
    img = cv2.imread(args.image)
    if img is None:
        raise SystemExit("无法读取图片")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    labels = args.labels.strip() or Path(args.labels_file).read_text(encoding="utf-8").strip()
    labels = "".join(labels.split())
    need = args.rows * args.cols
    if len(labels) < need:
        raise SystemExit(f"标签不足：需要 {need}，只有 {len(labels)}")
    labels = labels[:need]
    xs = detect_vertical_lines(gray, args.cols)
    ys = detect_horizontal_lines(gray, xs[0], xs[-1], args.rows, top_guess=int(gray.shape[0] * 0.26))
    print("x lines:", xs)
    print("y lines:", ys)
    out = Path(args.out); (out / "images").mkdir(parents=True, exist_ok=True)
    meta = []; tiles = []
    for r in range(args.rows):
        for c in range(args.cols):
            ch = labels[r * args.cols + c]
            cell = extract_cell(img, xs[c], xs[c + 1], ys[r], ys[r + 1])
            if cell is None:
                print("skip empty", r + 1, c + 1, ch); continue
            sid = f"g{r + 1:02d}{c + 1:02d}"
            fn = f"images/{sid}.png"
            cv2.imwrite(str(out / fn), cell)
            meta.append({"id": sid, "char": ch, "page": 1, "row": r + 1, "col": c + 1, "image": fn, "source": "worksheet_grid"})
            tiles.append((ch, cell))
    with open(out / "metadata.jsonl", "w", encoding="utf-8") as f:
        for m in meta:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")
    # 预览拼图
    if tiles:
        per = 20; rows_n = (len(tiles) + per - 1) // per
        sheet = np.full((rows_n * SIZE, per * SIZE, 3), 255, np.uint8)
        for i, (ch, cell) in enumerate(tiles):
            r, c = divmod(i, per)
            sheet[r * SIZE:(r + 1) * SIZE, c * SIZE:(c + 1) * SIZE] = cell
        cv2.imwrite(str(out / "preview.jpg"), sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    print(f"saved {len(meta)} labeled cells -> {out} (labels={labels[:30]}...)")


if __name__ == "__main__":
    main()
