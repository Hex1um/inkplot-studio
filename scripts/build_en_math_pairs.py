"""用用户给的笔记页（p2 英文词汇、p5 数学公式）构建英文/数学公式扩散模型数据集。

- 英文词：p2 上人工核对过的 17 个单词框（bbox 来自 YOLO26-Text OBB），标签人工确认；
- 数学公式：p5（转正后）9 条公式行裁剪，标签为 LaTeX；
- 目标图 = 从照片裁出的手写词/公式（去纸底→墨迹 alpha→bbox 贴合→按比例letterbox 到 96×96）；
- 内容图 = 印刷体/LaTeX 渲染的同一词/公式（同样 letterbox 到 96×96），与 FontDiffuser 的「内容图→手写字形」格式一致；
- 跑 5-fold 之外的简单留出：随机 15% 作 test（固定种子）。

输出：data/en_math_dataset/{train,test}/{ContentImage,TargetImage/writer0} + meta.json + preview.jpg
用法：python scripts/build_en_math_pairs.py
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
SIZE = 96

# p2 单词：(box_i, 单词, (左扩展, 右扩展, 上扩展, 下扩展) px)
EN_WORDS = [
    (2, "liberal", (2, 2, 2, 2)), (70, "conservative", (2, 2, 2, 2)),
    (101, "grasp", (2, 2, 0, 0)), (62, "stumble", (0, 4, 0, 0)),
    (12, "impulse", (2, 2, 2, 2)), (21, "tuck", (2, 2, 2, 2)),
    (5, "casual", (2, 2, 2, 2)), (30, "serendipity", (-14, 2, 0, 0)),
    (22, "devour", (2, 2, 2, 2)), (18, "snapshot", (-10, 2, 0, 0)),
    (38, "virtually", (2, 2, 2, 2)), (46, "antidote", (2, 2, 2, 2)),
    (37, "alumni", (2, 2, 2, 2)), (71, "reunion", (2, 12, 2, 2)),
    (35, "fretful", (2, 2, 2, 2)), (79, "coincidence", (2, 2, 2, 2)),
    (29, "singular", (-8, 2, 0, 2)),
]

# p5（已转正 p5_upright.jpg）公式：id, LaTeX, 像素矩形 (x0,y0,x1,y1)
FORMULAS = [
    ("p5_prod", r"A\times B=\{(x,y)\mid x\in A,\ y\in B\}", (250, 262, 710, 334)),
    ("p5_r2", r"\mathbb{R}\times\mathbb{R}=\mathbb{R}^2", (64, 328, 262, 394)),
    ("p5_nbhd", r"\{x\mid\lvert x-a\rvert<s\}=(a-s,\ a+s)", (336, 505, 760, 586)),
    ("p5_fd", r"f(D)=\{y\mid y=f(x),\ x\in D\}", (75, 958, 445, 1020)),
]


def ink_tile_from_crop(crop_bgr: np.ndarray, box: int = 88) -> np.ndarray | None:
    """照片裁剪 → 去纸底/格线 → 墨迹 alpha → bbox → letterbox 到 96×96 白底黑字（RGB）。"""
    if crop_bgr is None or crop_bgr.size == 0 or min(crop_bgr.shape[:2]) < 8:
        return None
    g = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    sig = max(4.0, min(g.shape) / 14.0)
    bg = cv2.GaussianBlur(g, (0, 0), sig)
    diff = bg - g
    p95 = float(np.percentile(diff, 95))
    if p95 < 30:
        return None
    thr = max(24.0, min(62.0, p95 * 0.36))
    mask = (diff > thr).astype(np.uint8)
    num, lab, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    clean = np.zeros_like(mask)
    for i in range(1, num):
        if int(stats[i, cv2.CC_STAT_AREA]) >= 5:
            clean[lab == i] = 1
    clean[:2, :] = 0; clean[-2:, :] = 0; clean[:, :2] = 0; clean[:, -2:] = 0
    ys, xs = np.where(clean > 0)
    if len(xs) < 25:
        return None
    bx0, bx1, by0, by1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
    core = diff[clean > 0]
    p90 = float(np.percentile(core, 90)) if core.size else p95
    alpha = np.clip((diff - 16.0) / max(26.0, p90 * 0.74 - 16.0), 0, 1) * cv2.dilate(clean, np.ones((3, 3), np.uint8))
    alpha = cv2.GaussianBlur(alpha.astype(np.float32), (0, 0), 0.45)
    amax = float(alpha.max())
    if amax > 0.05:
        alpha = np.clip(alpha / amax, 0, 1)
    sub = alpha[by0:by1, bx0:bx1]
    h, w = sub.shape
    scale = box / max(h, w)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    sub_r = cv2.resize(sub, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((SIZE, SIZE), dtype=np.float32)
    ox, oy = (SIZE - nw) // 2, (SIZE - nh) // 2
    canvas[oy:oy + nh, ox:ox + nw] = sub_r
    val = 255.0 - np.clip(canvas, 0, 1) * 225.0
    return cv2.cvtColor(np.clip(val, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


def render_word_content(word: str, box: int = 88, font_path: str = r"C:\Windows\Fonts\cambria.ttc") -> np.ndarray:
    """印刷体单词 → 白底黑字 96×96（letterbox）。"""
    canvas = np.zeros((SIZE, SIZE), dtype=np.float32)
    font = ImageFont.truetype(font_path, 72)
    bb = font.getbbox(word); w, h = bb[2] - bb[0], bb[3] - bb[1]
    im = Image.new("L", (w + 4, h + 4), 255)
    ImageDraw.Draw(im).text((2 - bb[0], 2 - bb[1]), word, font=font, fill=0)
    arr = (255.0 - np.array(im).astype(np.float32)) / 255.0
    scale = box / max(arr.shape)
    nw, nh = max(1, int(round(arr.shape[1] * scale))), max(1, int(round(arr.shape[0] * scale)))
    sub = cv2.resize(arr, (nw, nh), interpolation=cv2.INTER_AREA)
    ox, oy = (SIZE - nw) // 2, (SIZE - nh) // 2
    canvas[oy:oy + nh, ox:ox + nw] = sub
    val = 255.0 - np.clip(canvas, 0, 1) * 225.0
    return cv2.cvtColor(np.clip(val, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


def render_latex_content(expr: str, box: int = 88) -> np.ndarray | None:
    """LaTeX → 印刷体公式图（STIX/DejaVu 字体，mathtext）→ 白底黑字 96×96（letterbox）。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib as mpl
    mpl.rcParams["mathtext.fontset"] = "stix"
    mpl.rcParams["text.usetex"] = False
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    try:
        fig = Figure(figsize=(14, 3), dpi=200, facecolor="white")
        canvas = FigureCanvasAgg(fig)
        fig.text(0.005, 0.5, f"${expr}$", fontsize=42, color="black", va="center", ha="left")
        canvas.draw()
        w, h = canvas.get_width_height()
        buf = np.frombuffer(canvas.buffer_rgba(), dtype=np.uint8).reshape(h, w, 4)[..., 0].astype(np.float32)
        alpha = np.clip((255.0 - buf) / 255.0, 0, 1)
        ys, xs = np.where(alpha > 0.06)
        if len(xs) == 0:
            return None
        crop = alpha[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        hh, ww = crop.shape
        scale = box / max(hh, ww)
        nw, nh = max(1, int(round(ww * scale))), max(1, int(round(hh * scale)))
        sub = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
        out = np.zeros((SIZE, SIZE), dtype=np.float32)
        ox, oy = (SIZE - nw) // 2, (SIZE - nh) // 2
        out[oy:oy + nh, ox:ox + nw] = sub
        val = 255.0 - np.clip(out, 0, 1) * 225.0
        return cv2.cvtColor(np.clip(val, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    except Exception as exc:  # noqa: BLE001
        print("latex render fail", expr, exc)
        return None


def main() -> None:
    out = ROOT / "data" / "en_math_dataset"
    if out.exists():
        import shutil
        shutil.rmtree(out)
    (out / "train" / "ContentImage").mkdir(parents=True)
    (out / "train" / "TargetImage" / "writer0").mkdir(parents=True)
    (out / "test" / "ContentImage").mkdir(parents=True)
    (out / "test" / "TargetImage" / "writer0").mkdir(parents=True)

    items = []
    # English words
    boxes = {x["i"]: x for x in json.loads((ROOT / "data/ocr_math/boxes/p2.json").read_text(encoding="utf-8"))}
    img2 = cv2.imread(str(ROOT / "data/sheet_inputs/raw/p2.jpg"))
    H, W = img2.shape[:2]
    for bi, word, (pl, pr, pt, pb) in EN_WORDS:
        bx = boxes[bi]
        xs = [p[0] for p in bx["poly"]]; ys = [p[1] for p in bx["poly"]]
        x0, x1 = int(min(xs)) + pl, int(max(xs)) + pr
        y0, y1 = int(min(ys)) + pt, int(max(ys)) - pb
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
        crop = img2[y0:y1, x0:x1]
        tgt = ink_tile_from_crop(crop)
        if tgt is None:
            print("skip word", word, "empty crop"); continue
        cont = render_word_content(word)
        items.append({"id": f"w_{bi:03d}", "kind": "word", "text": word, "content": cont, "target": tgt, "rect": [x0, y0, x1, y1]})
    # Math formulas
    img5 = cv2.imread(str(ROOT / "data/sheet_inputs/raw/p5_upright.jpg"))
    H5, W5 = img5.shape[:2]
    for fid, expr, (x0, y0, x1, y1) in FORMULAS:
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W5, x1), min(H5, y1)
        crop = img5[y0:y1, x0:x1]
        tgt = ink_tile_from_crop(crop)
        cont = render_latex_content(expr)
        if tgt is None or cont is None:
            print("skip formula", fid); continue
        items.append({"id": fid, "kind": "formula", "text": expr, "content": cont, "target": tgt, "rect": [x0, y0, x1, y1]})

    rng = random.Random(20261222)
    ids = [it["id"] for it in items]; rng.shuffle(ids)
    n_test = max(2, int(round(len(ids) * 0.15)))
    test_ids = set(ids[:n_test])
    meta = {"total": len(items), "test": sorted(test_ids), "items": []}
    tiles = []
    for it in items:
        split = "test" if it["id"] in test_ids else "train"
        key = it["id"]
        cv2.imwrite(str(out / split / "ContentImage" / f"{key}.jpg"), it["content"], [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        cv2.imwrite(str(out / split / "TargetImage" / "writer0" / f"writer0+{key}.jpg"), it["target"], [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        meta["items"].append({k: it[k] for k in ("id", "kind", "text", "rect")} | {"split": split})
        row = np.hstack([it["content"], np.full((SIZE, 4, 3), 200, np.uint8), it["target"]])
        tiles.append(row)
    # preview：content | target 成对排列（每行 2 对）
    per_row = 4
    rows = []
    for i in range(0, len(tiles), per_row):
        seg = tiles[i:i + per_row]
        while len(seg) < per_row:
            seg.append(np.full((SIZE, SIZE * 2 + 4, 3), 255, np.uint8))
        rows.append(np.hstack(seg))
    cv2.imwrite(str(out / "preview.jpg"), np.vstack(rows), [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({"total": len(items), "train": len(items) - len(test_ids), "test": len(test_ids), "test_ids": sorted(test_ids)}, ensure_ascii=False))
    print("saved", out)


if __name__ == "__main__":
    main()
