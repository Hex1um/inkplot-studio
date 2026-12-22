"""笔上激光光点检测（设计图右半部分：camera → YOLO+光点 → GPU → MCU → 闭环步进）。

用途：
1. 相机识别纸上笔尖投出的红色激光点，与期望落笔点在热床坐标中的偏差；
2. 偏差通过 MCU 指令闭环修正步进电机（相对位置实时修正）；本模块只做视觉测量，
   串口/网络下发由 runtime 的 MCU 适配器完成（见 docs/HARDWARE_LOOP.md）。
"""
from __future__ import annotations

import cv2
import numpy as np


def detect_laser_spot(image_bgr: np.ndarray, min_area: int = 3) -> dict:
    """在图像中找最亮的红色激光光斑；返回亚像素中心、半径与强度。"""
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError("空图像")
    b, g, r = cv2.split(image_bgr.astype(np.float32))
    # 红色占优：R 明显高于 G/B，且足够亮
    redness = r - np.maximum(g, b)
    score = redness * np.clip((r - 120.0) / 100.0, 0, 1)
    mask = ((redness > 55) & (r > 150)).astype(np.uint8)
    if int(mask.sum()) < min_area:
        return {"found": False, "reason": "no red laser spot", "x": None, "y": None, "radius_px": 0.0, "strength": 0.0}
    num, labels, stats, cents = cv2.connectedComponentsWithStats(mask, 8)
    best = None
    for i in range(1, num):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        m = labels == i
        w = np.clip(score, 0, None) * m
        total = float(w.sum())
        if total <= 0:
            continue
        ys, xs = np.nonzero(m)
        cx = float((xs * w[m]).sum() / total); cy = float((ys * w[m]).sum() / total)
        if best is None or total > best[0]:
            best = (total, cx, cy, area)
    if best is None:
        return {"found": False, "reason": "no valid blob", "x": None, "y": None, "radius_px": 0.0, "strength": 0.0}
    total, cx, cy, area = best
    return {"found": True, "x": round(cx, 2), "y": round(cy, 2), "radius_px": round(float(np.sqrt(area / np.pi)), 2),
            "strength": round(float(total), 1), "area_px": int(area)}


def draw_synthetic_laser(image_bgr: np.ndarray, x: float, y: float, radius: float = 5.0, brightness: int = 255) -> np.ndarray:
    """在测试图上叠加一个红色高斯激光点（用于单元测试/合成相机闭环演示）。"""
    out = image_bgr.copy()
    h, w = out.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    d2 = (xx - x) ** 2 + (yy - y) ** 2
    halo = np.exp(-d2 / (2 * (radius * 3.0) ** 2)) * 0.55 + np.exp(-d2 / (2 * radius ** 2))
    halo = np.clip(halo, 0, 1.6)
    out[..., 2] = np.clip(out[..., 2].astype(np.float32) + halo * brightness, 0, 255).astype(np.uint8)
    out[..., 1] = np.clip(out[..., 1].astype(np.float32) + halo * brightness * 0.22, 0, 255).astype(np.uint8)
    out[..., 0] = np.clip(out[..., 0].astype(np.float32) + halo * brightness * 0.18, 0, 255).astype(np.uint8)
    return out


def laser_offset_mm(spot_px: tuple[float, float], target_px: tuple[float, float], H_img_to_bed) -> dict:
    """把光点与期望点的像素坐标映射到热床毫米，返回需修正的偏差（mm）与闭环建议方向。"""
    H = np.asarray(H_img_to_bed, dtype=np.float64)
    pts = np.array([[[spot_px[0], spot_px[1]]], [[target_px[0], target_px[1]]]], dtype=np.float64)
    proj = cv2.perspectiveTransform(pts, H).reshape(2, 2)
    dx, dy = float(proj[0, 0] - proj[1, 0]), float(proj[0, 1] - proj[1, 1])
    dist = float(np.hypot(dx, dy))
    return {"spot_bed_mm": [round(float(proj[0, 0]), 2), round(float(proj[0, 1]), 2)],
            "target_bed_mm": [round(float(proj[1, 0]), 2), round(float(proj[1, 1]), 2)],
            "error_mm": [round(dx, 3), round(dy, 3)], "distance_mm": round(dist, 3),
            "suggest_move_mm": [round(-dx, 3), round(-dy, 3)], "within_tolerance": bool(dist <= 0.35)}
