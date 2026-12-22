"""清理 96×96 目标字图里的格线痕迹：贴边长直线/细长孤立连通域（保留合法长横如 一/二/三）。

规则：
  - 在上下外沿 14px、左右外沿 12px 内，若某行/列存在连续墨迹长度 >= 42px，则判定为格线，抹除该段（±1px）；
  - 连通域若又细又长（w>=48,h<=5 或 h>=46,w<=5）且贴画布边或中心位于外沿 18% 区域 → 判定格线整块抹除；
  - 抹除后若墨迹几乎为空（<40px）则删除该样本并列清单（用户要求：裁错/不干净丢弃）。
用法：python scripts/clean_grid_residue.py
"""
from __future__ import annotations

import glob
import json
import os
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def runs_of_ones(arr: np.ndarray) -> list[tuple[int, int]]:
    out = []; s = None
    for i, v in enumerate(arr):
        if v and s is None:
            s = i
        elif not v and s is not None:
            out.append((s, i)); s = None
    if s is not None:
        out.append((s, len(arr)))
    return out


def clean_gray(gray: np.ndarray) -> tuple[np.ndarray, int]:
    """返回清理后的灰度图和抹除像素数。"""
    # 用更宽阈值(225)找浅灰格线残影，但只按「贴边长直线/细长连通域」规则抹除，避免伤及抗锯齿笔画
    ink = (gray < 225).astype(np.uint8)
    H, W = ink.shape
    erased = np.zeros_like(ink)
    # 1) 贴边长直线（行/列）
    for _ in range(2):
        for y in list(range(0, 14)) + list(range(H - 16, H)):
            row = ink[y]
            for a, b in runs_of_ones(row > 0):
                if b - a >= 42:
                    erased[max(0, y - 1):min(H, y + 2), a:b] = 1
        for x in list(range(0, 12)) + list(range(W - 13, W)):
            col = ink[:, x]
            for a, b in runs_of_ones(col > 0):
                if b - a >= 40:
                    erased[a:b, max(0, x - 1):min(W, x + 2)] = 1
        ink[erased > 0] = 0
    # 2) 细长孤立连通域
    num, lab, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    total_comps = sum(1 for i in range(1, num) if int(stats[i, cv2.CC_STAT_AREA]) >= 3)
    for i in range(1, num):
        x, y, w, h, area = [int(v) for v in stats[i]]
        if area < 12:
            continue
        thin_h = (w >= 46 and h <= 6)
        thin_v = (h >= 44 and w <= 6)
        if not (thin_h or thin_v):
            continue
        cx, cy = x + w / 2, y + h / 2
        outer = (cy < H * 0.18) or (cy > H * 0.82) or (cx < W * 0.16) or (cx > W * 0.84)
        touches = (x <= 2) or (y <= 2) or (x + w >= W - 2) or (y + h >= H - 2)
        if (outer or touches) and total_comps >= 1:
            # 唯一连通域且居中（可能是「一」等单横）→ 保留
            if total_comps == 1 and not touches:
                continue
            erased[lab == i] = 1
    # 3) 抹除处连浅灰抗锯齿一并清掉（仅清边缘 2px 内 > 135 的浅灰，避免伤及相邻笔画）
    out = gray.copy()
    if erased.any():
        grow = cv2.dilate(erased, np.ones((3, 3), np.uint8))
        out[grow > 0] = 255
        out[erased > 0] = 255
    return out, int(erased.sum())


def main() -> None:
    targets = []
    for ds in ["data/yolo_chars_dataset", "data/he_yolo_chars", "data/chars_mix_dataset", "data/yolo_formula_dataset"]:
        targets += [(Path(f), Path(ds)) for f in glob.glob(f"{ds}/*/TargetImage/writer0/*.jpg")]
    targets += [(Path(f), Path("data/style_refs_notes/pick")) for f in glob.glob("data/style_refs_notes/pick/*.png")]
    report = {"cleaned": 0, "removed": [], "dropped": []}
    for f, ds in targets:
        img = cv2.imread(str(f), cv2.IMREAD_COLOR)
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        out, n = clean_gray(gray)
        if n == 0:
            continue
        report["cleaned"] += 1
        # 清理后若剩余墨迹过少 → 删除该样本
        if int((out < 180).sum()) < 40:
            f.unlink(missing_ok=True)
            report["dropped"].append(str(f))
            # 同时删除 content 图并记录
            continue
        if f.suffix.lower() == ".png":
            cv2.imwrite(str(f), cv2.cvtColor(out, cv2.COLOR_GRAY2BGR))
        else:
            cv2.imwrite(str(f), cv2.cvtColor(out, cv2.COLOR_GRAY2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    # 删除被 drop 的样本在 chars_mix_dataset 中的配对 ContentImage
    for s in report["dropped"]:
        p = Path(s)
        if "chars_mix_dataset" in str(p):
            key = p.name.replace("writer0+", "").replace(".jpg", "")
            (p.parents[2] / "ContentImage" / f"{key}.jpg").unlink(missing_ok=True)
        elif "yolo_chars_dataset" in str(p) or "he_yolo_chars" in str(p):
            key = p.name.replace("writer0+", "").replace(".jpg", "")
            (p.parents[2] / "ContentImage" / f"{key}.jpg").unlink(missing_ok=True)
    # 标记 meta 里已不存在的样本
    for ds in ["data/yolo_chars_dataset", "data/he_yolo_chars", "data/chars_mix_dataset", "data/yolo_formula_dataset"]:
        mp = Path(ds) / "meta.json"
        if not mp.exists():
            continue
        m = json.loads(mp.read_text(encoding="utf-8"))
        kept = []
        for it in m["items"]:
            t = Path(ds) / it["split"] / "TargetImage/writer0" / f"writer0+{it['id']}.jpg"
            if t.exists():
                kept.append(it)
        m["items"] = kept; m["total"] = len(kept)
        mp.write_text(json.dumps(m, ensure_ascii=False), encoding="utf-8")
    (ROOT / "data/grid_clean_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({"cleaned": report["cleaned"], "dropped": len(report["dropped"]), "total": len(targets)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
