"""对成对单字数据做严格质检，丢弃「看不清 / 裁剪错误 / 带格线残片」的样本。

检查项（任一不通过即丢弃，并记录原因）：
  - empty_or_tiny / too_ink：墨迹占比过小或过大；
  - clipped：墨迹贴到 96×96 画布边缘（裁切错位/被切字）；
  - size：字块包围盒过小、过大或极端细长；
  - grid_residue：存在与外缘平行的细长孤立连通域（格线残片）；
  - fragmented：连通域过多 / 主连通域占比过低（碎笔画、邻字混入）；
  - line_touch：包围盒底/顶边有贯穿整行的细直线且与主体分离（格线）；
  - thickness：笔画中位粗细异常。

输出：<out>/{images,metadata.jsonl} + <out>/curation_report.json + <out>/rejected_preview.jpg
用法：python scripts/curate_pairs.py --src data/char_pairs_rows data/char_pairs_sheet --out data/char_pairs_curated
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
SIZE = 96


def check_image(path: Path) -> tuple[bool, str, dict]:
    img = cv2.imread(str(path))
    if img is None:
        return False, "unreadable", {}
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ink = (g < 175).astype(np.uint8)
    area = int(ink.sum())
    frac = area / float(SIZE * SIZE)
    if area < 60 or frac < 0.012:
        return False, "empty_or_tiny", {"ink_frac": frac}
    if frac > 0.36:
        return False, "too_ink", {"ink_frac": frac}
    ys, xs = np.where(ink > 0)
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
    bw, bh = x1 - x0 + 1, y1 - y0 + 1
    if x0 <= 1 or y0 <= 1 or x1 >= SIZE - 2 or y1 >= SIZE - 2:
        return False, "clipped", {"bbox": [x0, y0, x1, y1]}
    if bw < 14 or bh < 14 or bw > 88 or bh > 88:
        return False, "size", {"bbox": [x0, y0, x1, y1]}
    if max(bw / bh, bh / bw) > 4.5:
        return False, "size", {"bbox": [x0, y0, x1, y1]}

    # 连通域（轻微膨胀把断笔接上再数）
    k = np.ones((3, 3), np.uint8)
    dil = cv2.dilate(ink, k)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(dil, 8)
    comps = []
    for i in range(1, n):
        cx, cy = stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP]
        cw, ch = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
        ca = int(stats[i, cv2.CC_STAT_AREA])
        if ca < 8:
            continue
        comps.append((ca, cx, cy, cw, ch))
    comps.sort(reverse=True)
    if len(comps) > 7:
        return False, "fragmented", {"comps": len(comps)}
    total = sum(c[0] for c in comps) or 1
    if comps[0][0] / total < 0.42:
        return False, "fragmented", {"main_ratio": comps[0][0] / total, "comps": len(comps)}

    # 格线残片：细长（长边>52、短边<=5）的连通域，且位于字块外缘或与主体分离
    for ca, cx, cy, cw, ch in comps:
        longish = (cw >= 52 and ch <= 6) or (ch >= 52 and cw <= 6)
        if longish:
            # 孤立细长直线：主体之外单独一条 → 极可能是格线
            if ca < 0.55 * comps[0][0]:
                return False, "grid_residue", {"cw": cw, "ch": ch, "ca": ca}
            # 即使它是主体，也只允许像「一」那样居中且短边适度（<=7）的笔画
            if ca == comps[0][0] and min(cw, ch) > 8:
                return False, "grid_residue", {"cw": cw, "ch": ch, "ca": ca}

    # 边缘细直线：在 bbox 外缘 6px 内存在长度 > 0.8*bw 的连续墨迹行（贯穿底部/顶部）
    # 注意「一/二/三」等横画居中的字不受影响，因为检查的是 bbox 最外侧 3 行。
    for yy in (y0, y0 + 1, y1 - 1, y1):
        row = ink[yy, x0:x1 + 1]
        if row.mean() > 0.82 and bw > 45 and row.sum() > 0.75 * area:
            # 该行覆盖了绝大部分墨迹 → 整字就是一条线（一），保留
            continue
        if row.mean() > 0.80 and bw > 46:
            # 底部/顶部整行连续、而主体墨迹明显更多 → 疑似格线连着字底
            if area - int(row.sum()) > 0.35 * area:
                return False, "line_touch", {"row": yy, "row_mean": float(row.mean())}

    # 笔画粗细（距离变换）
    dist = cv2.distanceTransform(ink, cv2.DIST_L2, 5)
    med = float(np.median(dist[dist > 0])) if area else 0.0
    if med > 5.5 or med < 0.6:
        return False, "thickness", {"med": med}
    return True, "ok", {"ink_frac": frac, "bbox": [x0, y0, x1, y1], "comps": len(comps), "med": med}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-copy", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    kept = []; rejected = []; stats = {}
    font = ImageFont.truetype(r"C:\Windows\Fonts\simhei.ttf", 13)
    tiles = []
    for sd in args.src:
        sd = Path(sd)
        meta = [json.loads(l) for l in (sd / "metadata.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        for m in meta:
            img_path = sd / m["image"]
            ok, reason, info = check_image(img_path)
            if ok:
                nid = f"{sd.name[:1]}_{m['id']}" if len(args.src) > 1 else m["id"]
                if not args.no_copy:
                    shutil.copy(img_path, out / "images" / f"{nid}.png")
                m2 = dict(m); m2["id"] = nid; m2["image"] = f"images/{nid}.png"; m2["source_dir"] = sd.name
                kept.append(m2)
            else:
                rejected.append({"id": m["id"], "char": m.get("char"), "src": sd.name, "reason": reason, "info": info})
                stats[reason] = stats.get(reason, 0) + 1
                im = Image.open(img_path).convert("RGB") if img_path.exists() else Image.new("RGB", (96, 96), "gray")
                c = Image.new("RGB", (100, 116), "white"); c.paste(im, (2, 18)); d = ImageDraw.Draw(c)
                d.text((2, 1), f"{m.get('char','?')} {reason[:9]}", font=font, fill=(200, 0, 0))
                tiles.append(np.array(c)[:, :, ::-1])
    with open(out / "metadata.jsonl", "w", encoding="utf-8") as f:
        for m in kept:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")
    if tiles:
        cols = 10
        rows = (len(tiles) + cols - 1) // cols
        sheet = np.full((rows * 116, cols * 100, 3), 255, np.uint8)
        for i, t in enumerate(tiles[:rows * cols]):
            r, c = divmod(i, cols)
            sheet[r * 116:(r + 1) * 116, c * 100:(c + 1) * 100] = t
        cv2.imwrite(str(out / "rejected_preview.jpg"), sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    report = {"sources": [str(x) for x in args.src], "kept": len(kept), "rejected": len(rejected), "by_reason": stats,
              "rejected_items": rejected}
    (out / "curation_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")
    print(json.dumps({"kept": len(kept), "rejected": len(rejected), "by_reason": stats}, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


if __name__ == "__main__":
    main()
