"""只用 YOLO26-Text 给出的方框裁剪，重建「汉字 + 英文 + 数字/符号」单字数据集与公式/词数据集。

数据源（均为本机原始照片，方框来自 data/yolo_boxes/*.json）：
  p1.jpg        330 字表页（6×20 已写）：标签=字表前 120 字顺序，按 YOLO 框中心映射格子取标签，裁剪用 YOLO 框本身
  new_1.jpg     20×20 字母/数字/符号/公式页：YOLO 框中心映射格子 → 人工核对标签（ROWS / r12_single）
  new_2.jpg     横线本 7 行英文/公式：按行把该行 YOLO 框求并集裁剪，标签=人工核对文本/LaTeX
  new_1 第 12 行跨格公式：把落在该区间的 YOLO 框求并集裁剪，标签=LaTeX

输出：
  data/yolo_chars_dataset/{train,test}/{ContentImage,TargetImage/writer0}
  data/yolo_formula_dataset/{train,test}/...
  + 各自 meta.json / preview.jpg
"""
from __future__ import annotations

import json
import random
import shutil
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
SIZE = 96
RAW = ROOT / "data/sheet_inputs/raw"
BOX = ROOT / "data/yolo_boxes"

XS1 = [112, 181, 249, 318, 387, 457, 526, 596, 665, 734, 804, 873, 941, 1010, 1077, 1145, 1212, 1280, 1346, 1413, 1479]
YS1 = [248, 325, 404, 484, 564, 645, 727, 810, 894, 978, 1057, 1142, 1227, 1307, 1393, 1480, 1566, 1650, 1734, 1817, 1899]
P1_XS = [86, 178, 271, 367, 462, 560, 659, 754, 853, 954, 1052, 1147, 1244, 1340, 1436, 1534, 1626, 1721, 1815, 1908, 2000]
P1_YS = [450, 571, 692, 814, 935, 1056, 1178]

ROWS = [
    "AAABBBCCCDDDEEEFFF++",
    "GGGHHHIIIJJJKKKLLL--",
    "MMMNNNOOOPPPQQQRRR××",
    "SSSTTTUUUVVVWWWXXX··",
    "YYY?ZZZ÷÷==//≠≠≈≈≈**",
    "aaabbbcccdddeeefff00",
    "ggghhhiiijjjkkklll11",
    "mmmnnnooopppqqqrrr22",
    "ssstttuuuvvvwwwxxx33",
    "yyyzzz445566778899..",
    "≤≤≥≥≠≠??''∞∈∉∑∏∫δC>∪",
]
R12_SINGLE = {0: "∩", 1: "μ", 2: "π", 3: "Δ", 4: "Ω", 5: "°", 6: "′", 7: "″", 8: "E", 9: "=", 12: "+", 14: "=", 16: "∫"}
CELL_FORMULAS = {  # (row_idx, c0, c1) -> latex
    (11, 10, 10): "mc^2", (11, 11, 11): "a^2", (11, 13, 13): "b^2", (11, 15, 15): "c^2",
    (11, 17, 17): "f(x)", (11, 18, 18): "dx", (11, 19, 19): r"\frac{dx}{dt}",
    (12, 0, 0): r"\sum a",
}
SPAN_FORMULAS = {
    (11, 8, 10): r"E = mc^2",
    (11, 11, 15): r"a^2 + b^2 = c^2",
    (11, 16, 18): r"\int f(x)\,dx",
}
IMG2_LINES = [  # (ya, yb) 行带 → (kind, text)
    ((200, 320), "word", "Hello, world!"),
    ((300, 445), "word", "Inkplot 2026"),
    ((548, 645), "latex", r"f(x) = \sin x"),
    ((840, 1030), "matrix", "M"),
    ((1055, 1210), "latex", r"y = kx + b"),
]
CJK_RANGE = [(0x3400, 0x4dbf), (0x4e00, 0x9fff)]


def is_cjk(ch: str) -> bool:
    o = ord(ch)
    return any(a <= o <= b for a, b in CJK_RANGE)


def load_boxes(name: str) -> list[dict]:
    return json.loads((BOX / f"{name}.json").read_text(encoding="utf-8"))


def cell_of(cx: float, cy: float, xs: list[int], ys: list[int]) -> tuple[int, int] | None:
    c = r = None
    for i in range(len(xs) - 1):
        if xs[i] <= cx < xs[i + 1]:
            c = i; break
    for j in range(len(ys) - 1):
        if ys[j] <= cy < ys[j + 1]:
            r = j; break
    return None if (c is None or r is None) else (r, c)


def union_bbox(boxes: list[dict], pad: int = 2) -> tuple[int, int, int, int] | None:
    if not boxes:
        return None
    x0 = min(b["bbox"][0] for b in boxes); y0 = min(b["bbox"][1] for b in boxes)
    x1 = max(b["bbox"][2] for b in boxes); y1 = max(b["bbox"][3] for b in boxes)
    return int(round(x0)) - pad, int(round(y0)) - pad, int(round(x1)) + pad, int(round(y1)) + pad


def ink_tile(crop: np.ndarray, mode: str) -> np.ndarray | None:
    """YOLO 框裁剪 → 去纸底 → 墨迹 alpha → bbox → 归一化到 96×96 白底深色字。"""
    if crop is None or crop.size == 0 or min(crop.shape[:2]) < 6:
        return None
    # 先按颜色过滤蓝色/青色方框格线：蓝通道明显高于红通道且非中性黑墨 → 用 inpaint 还原成纸面
    cf = crop.astype(np.float32)
    b, gg, r = cf[..., 0], cf[..., 1], cf[..., 2]
    mx = np.maximum(np.maximum(b, gg), r); mn = np.minimum(np.minimum(b, gg), r)
    bluish = ((b - r) > 10) & (b > 45)
    neutral_dark = (mx < 125) & ((mx - mn) < 38)
    mask_line = (bluish & (~neutral_dark)).astype(np.uint8)
    g8 = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    if mask_line.any():
        m8 = cv2.dilate(mask_line * 255, np.ones((3, 3), np.uint8), iterations=1)
        g8 = cv2.inpaint(g8, m8, 4, cv2.INPAINT_TELEA)
    g = g8.astype(np.float32)
    sig = max(3.5, min(g.shape) / 14.0)
    bg = cv2.GaussianBlur(g, (0, 0), sig)
    diff = bg - g
    p95 = float(np.percentile(diff, 95))
    if p95 < 24:
        return None
    thr = max(20.0, min(58.0, p95 * 0.36))
    mask = (diff > thr).astype(np.uint8)
    num, lab, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    clean = np.zeros_like(mask)
    for i in range(1, num):
        if int(stats[i, cv2.CC_STAT_AREA]) >= 3:
            clean[lab == i] = 1
    # 去除贴边的横向/竖向方框线（格线在照片里与墨迹同为深灰，只能按几何形态过滤）
    hh, ww = clean.shape
    for _ in range(3):
        changed = False
        for y in list(range(0, min(3, hh))) + list(range(max(0, hh - 4), hh)):
            if clean[y].mean() > 0.45:
                clean[max(0, y - 1):min(hh, y + 2), :] = 0; changed = True
        for x in list(range(0, min(3, ww))) + list(range(max(0, ww - 4), ww)):
            if clean[:, x].mean() > 0.45:
                clean[:, max(0, x - 1):min(ww, x + 2)] = 0; changed = True
        if not changed:
            break
    # 去除贴边的横向/竖向方框线（格线在照片里与墨迹同为深灰，只能按几何形态过滤）
    hh, ww = clean.shape
    for _ in range(3):
        changed = False
        for y in list(range(0, min(3, hh))) + list(range(max(0, hh - 4), hh)):
            if clean[y].mean() > 0.45:
                clean[max(0, y - 1):min(hh, y + 2), :] = 0; changed = True
        for x in list(range(0, min(3, ww))) + list(range(max(0, ww - 4), ww)):
            if clean[:, x].mean() > 0.45:
                clean[:, max(0, x - 1):min(ww, x + 2)] = 0; changed = True
        if not changed:
            break
    ys, xs = np.where(clean > 0)
    if len(xs) < 12:
        return None
    bx0, bx1, by0, by1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
    core = diff[clean > 0]
    p90 = float(np.percentile(core, 90)) if core.size else p95
    alpha = np.clip((diff - 14.0) / max(22.0, p90 * 0.74 - 14.0), 0, 1) * cv2.dilate(clean, np.ones((3, 3), np.uint8))
    alpha = cv2.GaussianBlur(alpha.astype(np.float32), (0, 0), 0.45)
    amax = float(alpha.max())
    if amax > 0.05:
        alpha = np.clip(alpha / amax, 0, 1)
    sub = alpha[by0:by1, bx0:bx1]
    h, w = sub.shape
    box = 68 if mode == "char" else 88
    scale = box / max(h, w)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    sub_r = cv2.resize(sub, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((SIZE, SIZE), dtype=np.float32)
    ox, oy = (SIZE - nw) // 2, (SIZE - nh) // 2
    canvas[oy:oy + nh, ox:ox + nw] = sub_r
    val = 255.0 - np.clip(canvas, 0, 1) * 225.0
    return cv2.cvtColor(np.clip(val, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


def content_char(ch: str) -> np.ndarray | None:
    cands = [r"C:\Windows\Fonts\simsun.ttc"] if is_cjk(ch) else [r"C:\Windows\Fonts\cambria.ttc", r"C:\Windows\Fonts\seguisym.ttf", r"C:\Windows\Fonts\simsun.ttc"]
    for fp in cands:
        try:
            font = ImageFont.truetype(fp, 96)
            bb = font.getbbox(ch)
            if not bb or bb[2] <= bb[0] or bb[3] <= bb[1]:
                continue
            im = Image.new("RGB", (128, 128), "white"); d = ImageDraw.Draw(im)
            w, h = bb[2] - bb[0], bb[3] - bb[1]
            scale = min(1.0, 96.0 / max(w, h))
            if scale < 0.999:
                font = ImageFont.truetype(fp, max(8, int(96 * scale)))
                bb = font.getbbox(ch); w, h = bb[2] - bb[0], bb[3] - bb[1]
            d.text(((128 - w) / 2 - bb[0], (128 - h) / 2 - bb[1]), ch, font=font, fill=(0, 0, 0))
            return cv2.resize(cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR), (SIZE, SIZE), interpolation=cv2.INTER_AREA)
        except Exception:  # noqa: BLE001
            continue
    return None


def _letterbox96_from_alpha(sub: np.ndarray, box: int = 88) -> np.ndarray:
    h, w = sub.shape
    scale = box / max(h, w)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    sub_r = cv2.resize(sub, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((SIZE, SIZE), dtype=np.float32)
    ox, oy = (SIZE - nw) // 2, (SIZE - nh) // 2
    canvas[oy:oy + nh, ox:ox + nw] = sub_r
    val = 255.0 - np.clip(canvas, 0, 1) * 225.0
    return cv2.cvtColor(np.clip(val, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


def content_text(kind: str, text: str) -> np.ndarray | None:
    if kind == "word":
        font = ImageFont.truetype(r"C:\Windows\Fonts\cambria.ttc", 64)
        bb = font.getbbox(text); w, h = bb[2] - bb[0], bb[3] - bb[1]
        im = Image.new("L", (w + 6, h + 6), 255)
        ImageDraw.Draw(im).text((3 - bb[0], 3 - bb[1]), text, font=font, fill=0)
        sub = (255.0 - np.array(im).astype(np.float32)) / 255.0
        return _letterbox96_from_alpha(sub, 88)
    if kind == "matrix":
        im = Image.new("L", (900, 300), 255); d = ImageDraw.Draw(im)
        fn = ImageFont.truetype(r"C:\Windows\Fonts\cambria.ttc", 64)
        def bracket(x):
            d.line([(x + 22, 70), (x, 70), (x, 250), (x + 22, 250)], fill=0, width=7)
            d.line([(x + 21, 74), (x + 21, 96)], fill=0, width=5); d.line([(x + 21, 224), (x + 21, 246)], fill=0, width=5)
        bracket(20); d.text((70, 90), "1", font=fn, fill=0); d.text((190, 90), "0", font=fn, fill=0)
        d.text((70, 170), "0", font=fn, fill=0); d.text((190, 170), "1", font=fn, fill=0); bracket(270)
        d.text((306, 66), "T", font=ImageFont.truetype(r"C:\Windows\Fonts\cambria.ttc", 44), fill=0)
        d.text((385, 120), "=", font=fn, fill=0)
        bracket(490); d.text((540, 90), "1", font=fn, fill=0); d.text((660, 90), "0", font=fn, fill=0)
        d.text((540, 170), "0", font=fn, fill=0); d.text((660, 170), "1", font=fn, fill=0); bracket(740)
        g = np.array(im).astype(np.float32); ys, xs = np.where(g < 200)
        sub = np.clip((255.0 - g[ys.min():ys.max() + 1, xs.min():xs.max() + 1]) / 255.0, 0, 1)
        return _letterbox96_from_alpha(sub, 88)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib as mpl
    mpl.rcParams["mathtext.fontset"] = "stix"
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    try:
        fig = Figure(figsize=(14, 3), dpi=200, facecolor="white"); canvas = FigureCanvasAgg(fig)
        fig.text(0.005, 0.5, f"${text}$", fontsize=42, color="black", va="center", ha="left"); canvas.draw()
        w, h = canvas.get_width_height()
        buf = np.frombuffer(canvas.buffer_rgba(), dtype=np.uint8).reshape(h, w, 4)[..., 0].astype(np.float32)
        alpha = np.clip((255.0 - buf) / 255.0, 0, 1)
        ys, xs = np.where(alpha > 0.06)
        if len(xs) == 0:
            return None
        return _letterbox96_from_alpha(alpha[ys.min():ys.max() + 1, xs.min():xs.max() + 1], 88)
    except Exception as exc:  # noqa: BLE001
        print("content_text fail", text, exc); return None


def save_dataset(out: Path, items: list[dict], title: str, test_ratio: float = 0.12, seed: int = 20261222) -> None:
    if out.exists():
        shutil.rmtree(out)
    for s in ("train", "test"):
        (out / s / "ContentImage").mkdir(parents=True)
        (out / s / "TargetImage" / "writer0").mkdir(parents=True)
    rng = random.Random(seed)
    ids = [it["id"] for it in items]; rng.shuffle(ids)
    test_ids = set(ids[: max(2, int(round(len(ids) * test_ratio)))])
    meta = {"title": title, "total": len(items), "test": sorted(test_ids), "items": []}
    tiles = []
    for it in items:
        split = "test" if it["id"] in test_ids else "train"
        key = it["id"]
        cv2.imwrite(str(out / split / "ContentImage" / f"{key}.jpg"), it["content"], [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        cv2.imwrite(str(out / split / "TargetImage/writer0" / f"writer0+{key}.jpg"), it["target"], [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        meta["items"].append({"id": key, "text": it["text"], "kind": it.get("kind", "char"), "split": split, **it.get("info", {})})
        tiles.append(np.hstack([it["content"], np.full((SIZE, 4, 3), 210, np.uint8), it["target"]]))
    per = 4; rows = []
    for i in range(0, len(tiles), per):
        seg = tiles[i:i + per]
        while len(seg) < per:
            seg.append(np.full((SIZE, SIZE * 2 + 4, 3), 255, np.uint8))
        rows.append(np.hstack(seg))
    cv2.imwrite(str(out / "preview.jpg"), np.vstack(rows), [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{out.name}: total={len(items)} train={len(items)-len(test_ids)} test={len(test_ids)}")


def main() -> None:
    # ---------- 1) 单字数据集（汉字 + 英文 + 数字 + 符号）----------
    chars: list[dict] = []
    # p1：字表页，YOLO 框中心映射到 6×20 格子，标签取字表顺序
    p1 = cv2.imread(str(RAW / "p1.jpg"))
    labels_text = (ROOT / "data/training_material/chars_330_plain.txt").read_text(encoding="utf-8")
    labels = "".join(labels_text.split())[:120]
    by_cell: dict[tuple[int, int], list[dict]] = {}
    for b in load_boxes("p1"):
        xs = [p[0] for p in b["poly"]]; ys = [p[1] for p in b["poly"]]
        cx, cy = sum(xs) / len(xs), sum(ys) / len(ys)
        rc = cell_of(cx, cy, P1_XS, P1_YS)
        if rc is None:
            continue
        r, c = rc
        if 0 <= r < 6 and 0 <= c < 20:
            by_cell.setdefault((r, c), []).append(b)
    n = 0
    for (r, c), bs in sorted(by_cell.items()):
        ch = labels[r * 20 + c]
        if not is_cjk(ch):
            continue
        x0, y0, x1, y1 = union_bbox(bs, pad=4)
        crop = p1[max(0, y0):y1, max(0, x0):x1]
        tgt = ink_tile(crop, "char"); cont = content_char(ch)
        if tgt is None or cont is None:
            continue
        n += 1
        chars.append({"id": f"zh_{n:03d}", "text": ch, "kind": "char_cjk", "content": cont, "target": tgt, "info": {"page": "p1", "row": r + 1, "col": c + 1}})
    zh_count = n
    # new_1：英文/数字/符号页
    n1 = cv2.imread(str(RAW / "new_1.jpg"))
    by_cell = {}
    for b in load_boxes("new_1"):
        xs = [p[0] for p in b["poly"]]; ys = [p[1] for p in b["poly"]]
        cx, cy = sum(xs) / len(xs), sum(ys) / len(ys)
        rc = cell_of(cx, cy, XS1, YS1)
        if rc is None:
            continue
        by_cell.setdefault(rc, []).append(b)
    n = 0
    for (r, c), bs in sorted(by_cell.items()):
        if r < 11:
            ch = ROWS[r][c]
            if ch == "?":
                continue
        elif r == 11:
            if c not in R12_SINGLE:
                continue
            ch = R12_SINGLE[c]
        elif r == 12:
            if c != 0:
                continue
            ch = ""  # 第 13 行是公式 ∑a，不进单字
        else:
            continue
        if not ch:
            continue
        x0, y0, x1, y1 = union_bbox(bs, pad=2)
        crop = n1[max(0, y0):y1, max(0, x0):x1]
        tgt = ink_tile(crop, "char"); cont = content_char(ch)
        if tgt is None or cont is None:
            print("skip cell", r + 1, c + 1, ch); continue
        n += 1
        chars.append({"id": f"en_{n:03d}", "text": ch, "kind": "char_latin", "content": cont, "target": tgt, "info": {"page": "new_1", "row": r + 1, "col": c + 1}})
    en_count = n
    save_dataset(ROOT / "data/yolo_chars_dataset", chars, "单字（汉字+英文+数字+符号，YOLO 框裁剪）")
    print(f"chars breakdown: zh(p1)={zh_count} en(new_1)={en_count}")

    # ---------- 2) 公式/词数据集 ----------
    formulas: list[dict] = []
    nb = load_boxes("new_1")
    def boxes_in_cells(boxes, r, c0, c1):
        out = []
        for b in boxes:
            xs = [p[0] for p in b["poly"]]; ys = [p[1] for p in b["poly"]]
            cx, cy = sum(xs) / len(xs), sum(ys) / len(ys)
            rc = cell_of(cx, cy, XS1, YS1)
            if rc is not None and rc[0] == r and c0 <= rc[1] <= c1:
                out.append(b)
        return out
    k = 0
    for (r, c0, c1), latex in {**CELL_FORMULAS, **SPAN_FORMULAS}.items():
        bs = boxes_in_cells(nb, r, c0, c1)
        if not bs:
            print("formula skip (no yolo box)", latex); continue
        x0, y0, x1, y1 = union_bbox(bs, pad=4)
        crop = n1[max(0, y0):y1, max(0, x0):x1]
        tgt = ink_tile(crop, "formula"); cont = content_text("latex", latex)
        if tgt is None or cont is None:
            continue
        k += 1
        formulas.append({"id": f"fm_{k:02d}", "text": latex, "kind": "formula", "content": cont, "target": tgt, "info": {"page": "new_1", "row": r + 1, "col": c0 + 1}})
    # new_2：按行把 YOLO 框求并集
    n2 = cv2.imread(str(RAW / "new_2.jpg"))
    b2 = load_boxes("new_2")
    for idx, ((ya, yb), kind, txt) in enumerate(IMG2_LINES, 1):
        sel = []
        for b in b2:
            xs = [p[0] for p in b["poly"]]; ys = [p[1] for p in b["poly"]]
            cy = sum(ys) / len(ys); cx = sum(xs) / len(xs)
            if ya <= cy <= yb and cx < 880:   # 排除右侧“4cm”竖线区域
                sel.append(b)
        if not sel:
            print("line skip (no yolo box)", txt); continue
        x0, y0, x1, y1 = union_bbox(sel, pad=8)
        crop = n2[max(0, y0):y1, max(0, x0):x1]
        tgt = ink_tile(crop, "formula"); cont = content_text(kind, txt)
        if tgt is None or cont is None:
            print("line skip (empty crop)", txt); continue
        k += 1
        formulas.append({"id": f"fm_{k:02d}", "text": txt, "kind": kind, "content": cont, "target": tgt, "info": {"page": "new_2", "line": idx}})
    save_dataset(ROOT / "data/yolo_formula_dataset", formulas, "公式/英文词（YOLO 框并集裁剪）", test_ratio=0.15)
    print("formula items:", [(it["id"], it["text"][:20]) for it in formulas])


if __name__ == "__main__":
    main()
