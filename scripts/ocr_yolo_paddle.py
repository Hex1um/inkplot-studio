"""YOLO26-Text 检测方框 + PaddleOCR 识别 → 直接裁出带标签单字（中/英/数字/数学符号）。

相比网格拟合：
  - 不依赖稿纸格线位置，方框由 YOLO26-Text（yolo26m-text.pt）直接给出（可处理旋转/任意版面）；
  - 方框内文字由 PaddleOCR（PP-OCRv6 rec）识别，标签与裁剪来自同一个框，不会出现「标签和格子错位」；
  - 只保留单字符且置信度 >= 阈值的框；多字框（词组/英文单词）单独保存为 word 数据，不进单字训练集。

输出：data/ocr_pairs/{images/<id>.png, metadata.jsonl, words.jsonl, preview.jpg, boxes/<page>.json}
用法：python scripts/ocr_yolo_paddle.py --images data/sheet_inputs/raw/p1.jpg ...
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from curate_pairs import check_image  # noqa: E402

MODEL = ROOT / "data" / "ocr_models" / "yolo26m-text.pt"
SIZE = 96
CJK = r"\u3400-\u4dbf\u4e00-\u9fff"
ALLOW_RE = re.compile(rf"^[{CJK}A-Za-z0-9α-ωΑ-Ω∞∑∏∫∂∇√±×÷≠≈≤≥∈∉⊂⊃∪∩→←↑↓↔⇒⇔°′″·]$")


def order_poly(poly: np.ndarray) -> np.ndarray:
    """四点多边形 → 左上/右上/右下/左下 顺序。"""
    pts = poly.reshape(-1, 2).astype(np.float32)
    s = pts.sum(1); d = pts[:, 0] - pts[:, 1]
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]], dtype=np.float32)


def warp_crop(img: np.ndarray, poly: np.ndarray, inset: float = 0.06) -> np.ndarray:
    """按 OBB 四点做透视拉正；向内收 inset 比例，避开相邻字/框边。"""
    q = order_poly(poly)
    w = max(np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[2] - q[3]))
    h = max(np.linalg.norm(q[3] - q[0]), np.linalg.norm(q[2] - q[1]))
    # 若框是竖长条（旋转 90° 的文本），交换宽高并旋转 90°
    rot90 = h > w * 1.25
    if rot90:
        w, h = h, w
        q = np.roll(q, -1, axis=0)  # 顺时针旋转 90 度后的四角顺序
    # 向内收
    cx, cy = q.mean(0)
    q2 = np.empty_like(q)
    for i in range(4):
        q2[i] = q[i] + (np.array([cx, cy]) if i in (0, 3) else np.array([cx, cy])) * 0  # placeholder
    # 简单对各边向内收：沿两轴分别缩放
    xs = q[:, 0]; ys = q[:, 1]
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    mx, my = (x1 - x0) * inset, (y1 - y0) * inset
    # 用仿射近似：直接以 minAreaRect 方式裁
    rect = cv2.minAreaRect(poly.astype(np.float32))
    box = cv2.boxPoints(rect)
    # 调整四角起点
    q = order_poly(box)
    if rot90:
        w, h = h, w
        q = np.roll(q, -1, axis=0)
    W, H = max(8, int(round(w * (1 - 2 * inset)))), max(8, int(round(h * (1 - 2 * inset))))
    q3 = order_poly(q)
    # 目标矩形
    dst = np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], dtype=np.float32)
    # 先扩大到外框再收
    full_w, full_h = max(8, int(round(w))), max(8, int(round(h)))
    dst_full = np.array([[0, 0], [full_w - 1, 0], [full_w - 1, full_h - 1], [0, full_h - 1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(q3, dst_full)
    full = cv2.warpPerspective(img, M, (full_w, full_h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    ox, oy = int(round(full_w * inset)), int(round(full_h * inset))
    crop = full[oy:full_h - oy, ox:full_w - ox]
    if rot90:
        crop = cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE)
    return crop if crop.size else full


def ink_tile(crop_bgr: np.ndarray) -> np.ndarray | None:
    """把方框裁剪图归一化成 96×96 白底深色字（去掉纸色/格线/噪点）。"""
    if crop_bgr is None or crop_bgr.size == 0:
        return None
    g = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    if min(g.shape) < 8:
        return None
    sig = max(4.0, min(g.shape) / 7.0)
    bg = cv2.GaussianBlur(g, (0, 0), sig)
    diff = bg - g
    p95 = float(np.percentile(diff, 95))
    if p95 < 38:
        return None
    thr = max(30.0, min(70.0, p95 * 0.42))
    mask = (diff > thr).astype(np.uint8)
    # 去掉框边的细线（格线/框线残影）
    hh, ww = mask.shape
    mask[:2, :] = 0; mask[-2:, :] = 0; mask[:, :2] = 0; mask[:, -2:] = 0
    for _ in range(2):
        for y in list(range(0, min(4, hh))) + list(range(max(0, hh - 4), hh)):
            if mask[y].mean() > 0.45:
                mask[max(0, y - 1):min(hh, y + 2), :] = 0
        for x in list(range(0, min(4, ww))) + list(range(max(0, ww - 4), ww)):
            if mask[:, x].mean() > 0.5:
                mask[:, max(0, x - 1):min(ww, x + 2)] = 0
    num, lab, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    clean = np.zeros_like(mask)
    total_area = 0
    for i in range(1, num):
        a = int(stats[i, cv2.CC_STAT_AREA])
        if a < 4:
            continue
        clean[lab == i] = 1; total_area += a
    if total_area < 25:
        return None
    ys, xs = np.where(clean > 0)
    bx0, bx1, by0, by1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    if bx0 <= 1 or by0 <= 1 or bx1 >= ww - 1 or by1 >= hh - 1:
        # 触碰裁剪框边缘 → 可能裁切到笔画，丢弃
        return None
    core = diff[clean > 0]
    p90 = float(np.percentile(core, 90)) if core.size else p95
    alpha = np.clip((diff - 20.0) / max(28.0, p90 * 0.72 - 20.0), 0, 1) * cv2.dilate(clean, np.ones((3, 3), np.uint8))
    alpha = cv2.GaussianBlur(alpha.astype(np.float32), (0, 0), 0.5)
    amax = float(alpha.max())
    if amax > 0.05:
        alpha = np.clip(alpha / amax, 0, 1)
    sub = alpha[by0:by1, bx0:bx1]
    h, w = sub.shape
    if not (len(xs) and h >= 8 and w >= 6):
        return None
    scale = 68.0 / max(h, w)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    sub_r = cv2.resize(sub, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((SIZE, SIZE), dtype=np.float32)
    ox, oy = (SIZE - nw) // 2, (SIZE - nh) // 2
    canvas[oy:oy + nh, ox:ox + nw] = sub_r
    val = 255.0 - np.clip(canvas, 0, 1) * 225.0
    return cv2.cvtColor(np.clip(val, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", nargs="+", required=True)
    ap.add_argument("--out", default=str(ROOT / "data" / "ocr_pairs"))
    ap.add_argument("--min-score", type=float, default=0.86)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=1600)
    args = ap.parse_args()
    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "words").mkdir(parents=True, exist_ok=True)
    (out / "boxes").mkdir(parents=True, exist_ok=True)

    from ultralytics import YOLO
    det = YOLO(str(MODEL))
    from paddleocr import TextRecognition
    rec = TextRecognition(model_name="PP-OCRv6_medium_rec", enable_mkldnn=False, device="cpu")

    meta = []; words = []; tiles = []
    for page_i, src in enumerate(args.images, 1):
        src = Path(src)
        img = cv2.imread(str(src))
        if img is None:
            print("skip unreadable", src); continue
        t0 = time.time()
        res = det.predict(source=str(src), imgsz=args.imgsz, conf=args.conf, iou=0.4, save=False,
                          verbose=False, device=0, max_det=1500)
        r = res[0]
        if r.obb is None or len(r.obb) == 0:
            print(src.name, "no boxes"); continue
        polys = r.obb.xyxyxyxy.cpu().numpy()
        confs = r.obb.conf.cpu().numpy()
        page_tag = src.stem
        boxes = []
        for bi, (poly, cf) in enumerate(zip(polys, confs)):
            crop = warp_crop(img, poly, inset=0.05)
            if crop is None or crop.size == 0:
                continue
            try:
                rr = rec.predict(input=crop)
                txt = str(rr[0].get("rec_text", "")).strip()
                sc = float(rr[0].get("rec_score", 0.0))
            except Exception:  # noqa: BLE001
                txt, sc = "", 0.0
            txt_n = re.sub(r"\s+", "", txt)
            bbox = [round(float(v), 1) for v in [poly[:, 0].min(), poly[:, 1].min(), poly[:, 0].max(), poly[:, 1].max()]]
            boxes.append({"i": bi, "poly": poly.reshape(-1, 2).tolist(), "det_conf": float(cf),
                          "text": txt, "score": sc, "crop_wh": [int(crop.shape[1]), int(crop.shape[0])], "bbox_xyxy": bbox})
            if not txt_n:
                continue
            if len(txt_n) == 1 and ALLOW_RE.match(txt_n) and sc >= args.min_score:
                tile = ink_tile(crop)
                if tile is None:
                    continue
                sid = f"{page_tag}_{bi:03d}"
                cv2.imwrite(str(out / "images" / f"{sid}.png"), tile)
                ok, reason, info = check_image(out / "images" / f"{sid}.png")
                if not ok:
                    (out / "images" / f"{sid}.png").unlink(missing_ok=True)
                    continue
                meta.append({"id": sid, "char": txt_n, "page": page_tag, "box_index": bi,
                             "text": txt_n, "score": round(sc, 4), "det_conf": round(float(cf), 4),
                             "bbox_xyxy": bbox,
                             "image": f"images/{sid}.png", "source": "yolo26_text+paddleocr"})
                tiles.append((sid, txt_n, tile))
            elif len(txt_n) >= 2 and sc >= args.min_score:
                # 多字框（英文单词/词组）：保留原词裁剪与文字，供英文整词/词组数据使用
                ok, reason, info = _word_ok(crop)
                if ok:
                    wid = f"{page_tag}_{bi:03d}"
                    cv2.imwrite(str(out / "words" / f"{wid}.jpg"), crop)
                    words.append({"id": wid, "text": txt, "score": round(sc, 4), "page": page_tag,
                                  "bbox_xyxy": bbox, "crop_wh": boxes[-1]["crop_wh"], "image": f"words/{wid}.jpg"})
        (out / "boxes" / f"{page_tag}.json").write_text(json.dumps(boxes, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"{src.name}: boxes={len(boxes)} singles_kept={len(meta)} words={len(words)} elapsed={time.time()-t0:.1f}s", flush=True)
    with open(out / "metadata.jsonl", "w", encoding="utf-8") as f:
        for m in meta:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")
    with open(out / "words.jsonl", "w", encoding="utf-8") as f:
        for w in words:
            f.write(json.dumps(w, ensure_ascii=False) + "\n")
    # 预览拼图
    if tiles:
        per = 16; rows_n = (len(tiles) + per - 1) // per
        sheet = np.full((rows_n * (SIZE + 16), per * SIZE, 3), 255, np.uint8)
        from PIL import ImageDraw, ImageFont
        font = ImageFont.truetype(r"C:\Windows\Fonts\simhei.ttf", 12)
        for i, (sid, ch, tile) in enumerate(tiles):
            r, c = divmod(i, per)
            y0 = r * (SIZE + 16)
            sheet[y0:y0 + SIZE, c * SIZE:(c + 1) * SIZE] = tile
            pil = Image.fromarray(sheet[y0:y0 + 16, c * SIZE:(c + 1) * SIZE][:, :, ::-1])
            ImageDraw.Draw(pil).text((1, 0), ch, font=font, fill=(180, 0, 0))
            sheet[y0:y0 + 16, c * SIZE:(c + 1) * SIZE] = np.array(pil)[:, :, ::-1]
        cv2.imwrite(str(out / "preview.jpg"), sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    print(f"singles={len(meta)} unique={len({m['char'] for m in meta})} words={len(words)}")


def _word_ok(crop: np.ndarray) -> tuple[bool, str, dict]:
    if crop is None or crop.size == 0 or crop.shape[0] < 16 or crop.shape[1] < 20:
        return False, "small", {}
    return True, "ok", {}


if __name__ == "__main__":
    main()
