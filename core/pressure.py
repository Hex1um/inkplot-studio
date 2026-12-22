"""落笔深浅（压力）着色：浅=红 → 深=紫，字迹宽窄完全保留原始墨迹宽度。

思路：
  - 对墨迹 alpha 做二值化 + 距离变换，笔画越粗 → 落笔越深（压力越大）；
  - 用墨迹内部距离变换的分位数归一化到 0..1，得到逐像素压力图；
  - 压力 0→1 映射到 红(#E53935) → 品红(#AB47BC) → 紫(#5E1B8C) 渐变色；
  - PNG：按 alpha 合成到纸色；SVG：按墨迹轮廓填充（非等宽描边），因此字迹宽窄与生成图/真实笔迹一致。
"""
from __future__ import annotations

import base64
import io
from pathlib import Path

import cv2
import numpy as np

# 浅(轻按) → 深(重按)：红色 → 紫色
PRESSURE_STOPS = [
    (0.00, (229, 57, 53)),    # 红 #E53935
    (0.35, (216, 27, 96)),    # 玫红 #D81B60
    (0.65, (156, 39, 176)),   # 品红紫 #9C27B0
    (1.00, (74, 20, 140)),    # 深紫 #4A148C
]


def ramp(p: np.ndarray | float) -> np.ndarray:
    """压力 0..1 → RGB 颜色（uint8）。"""
    p = np.clip(np.asarray(p, dtype=np.float32), 0.0, 1.0)
    xs = np.array([s[0] for s in PRESSURE_STOPS], dtype=np.float32)
    cols = np.array([s[1] for s in PRESSURE_STOPS], dtype=np.float32)
    out = np.stack([np.interp(p, xs, cols[:, c]) for c in range(3)], axis=-1)
    return np.clip(out, 0, 255).astype(np.uint8)


def estimate_pressure(alpha: np.ndarray, ink_thr: float = 0.45, smooth: float = 1.2) -> np.ndarray:
    """由墨迹 alpha(0..1, HxW) 估计逐像素落笔深浅 0..1（粗=深）。"""
    a = np.clip(alpha.astype(np.float32), 0.0, 1.0)
    mask = (a > ink_thr).astype(np.uint8)
    if mask.sum() < 4:
        return np.zeros_like(a)
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    vals = dist[mask > 0]
    lo = float(np.percentile(vals, 12))
    hi = float(np.percentile(vals, 92))
    if hi - lo < 0.8:
        hi = lo + 0.8
    p = np.clip((dist - lo) / (hi - lo), 0.0, 1.0)
    # 只保留笔画内部，边缘用邻域平滑
    p = p * cv2.dilate(mask, np.ones((3, 3), np.uint8)).astype(np.float32)
    if smooth > 0:
        p = cv2.GaussianBlur(p, (0, 0), smooth)
    # 非墨迹区域压力无意义，按最近笔画填充（避免色带噪声）
    p = np.clip(p, 0.0, 1.0)
    return p


def colorize(alpha: np.ndarray, pressure: np.ndarray | None = None,
             paper_bg: tuple[int, int, int] = (255, 253, 248)) -> tuple[np.ndarray, np.ndarray]:
    """返回 (rgb, pressure)。rgb：纸色底 + 红→紫压力色墨迹；alpha 决定字迹形状与宽窄（含抗锯齿）。"""
    a = np.clip(alpha.astype(np.float32), 0.0, 1.0)
    p = estimate_pressure(a) if pressure is None else np.clip(pressure.astype(np.float32), 0.0, 1.0)
    ink = ramp(p).astype(np.float32)
    bg = np.array(paper_bg, dtype=np.float32).reshape(1, 1, 3)
    rgb = np.clip(bg * (1 - a[..., None]) + ink * a[..., None], 0, 255).astype(np.uint8)
    return rgb, p


def legend_image(width: int = 520, height: int = 64, bg: tuple[int, int, int] = (255, 253, 248)) -> np.ndarray:
    """生成红→紫压力色标图（含中文标注）。"""
    from PIL import Image, ImageDraw, ImageFont

    img = Image.new("RGB", (width, height), bg)
    d = ImageDraw.Draw(img)
    bar_x0, bar_x1, bar_y0, bar_y1 = 86, width - 150, 18, 40
    grad = ramp(np.linspace(0, 1, bar_x1 - bar_x0)[None, :].repeat(bar_y1 - bar_y0, axis=0))
    img.paste(Image.fromarray(grad), (bar_x0, bar_y0))
    d.rectangle([bar_x0, bar_y0, bar_x1 - 1, bar_y1 - 1], outline=(120, 120, 120))
    try:
        font = ImageFont.truetype(r"C:\Windows\Fonts\simhei.ttf", 17)
    except Exception:  # noqa: BLE001
        font = ImageFont.load_default()
    d.text((8, bar_y0 - 8), "浅 (轻)", font=font, fill=(190, 60, 55))
    d.text((bar_x1 + 6, bar_y0 - 8), "深 (重)", font=font, fill=(90, 28, 150))
    d.text((bar_x0, bar_y1 + 2), "落笔深浅：红 → 紫（字宽=真实笔迹宽窄）", font=font, fill=(70, 70, 70))
    return np.array(img)[:, :, ::-1]


def to_svg(alpha: np.ndarray, pressure: np.ndarray, paper_w_mm: float, paper_h_mm: float) -> str:
    """把压力着色结果写成 SVG：墨迹轮廓填充（保留真实粗细），每个闭合区域按平均压力着色。"""
    h, w = alpha.shape[:2]
    mask = (alpha > 0.5).astype(np.uint8)
    # 略微外扩 0.3px 避免细笔画断裂（不改变宽度量级）
    contours, hier = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hier is None:
        return '<svg xmlns="http://www.w3.org/2000/svg"/>'
    sx, sy = paper_w_mm / w, paper_h_mm / h
    paths = []
    for i, cnt in enumerate(contours):
        if len(cnt) < 4:
            continue
        area = cv2.contourArea(cnt)
        if area < 1.5:
            continue
        cnt = cv2.approxPolyDP(cnt, 0.35, True).reshape(-1, 2)
        if len(cnt) < 3:
            continue
        # 用轮廓内的压力均值着色；内孔（hier[0][i][3]!=-1）用白色覆盖
        m = np.zeros_like(mask)
        cv2.drawContours(m, [cnt.reshape(-1, 1, 2)], -1, 1, -1)
        # 对窄描边轮廓取腐蚀后的中心压力，避免边界低压力拉低颜色
        er = cv2.erode(m, np.ones((3, 3), np.uint8))
        sel = (er > 0) if er.sum() > 0 else (m > 0)
        pv = float(pressure[sel].mean()) if sel.any() else 0.5
        rgb = ramp(pv)
        col = f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"
        d = "M" + " L".join(f"{x * sx:.2f} {y * sy:.2f}" for x, y in cnt) + " Z"
        if hier[0][i][3] != -1:
            paths.append(f'<path d="{d}" fill="#fffdf8"/>')
        else:
            paths.append(f'<path d="{d}" fill="{col}"/>')
    return (
        f'<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{paper_w_mm}mm" height="{paper_h_mm}mm" '
        f'viewBox="0 0 {paper_w_mm} {paper_h_mm}">\n'
        f'  <title>InkPlot pressure handwriting (red=light to purple=deep)</title>\n'
        f'  <rect x="0" y="0" width="{paper_w_mm}" height="{paper_h_mm}" fill="#fffdf8"/>\n  '
        + "\n  ".join(paths) + "\n</svg>\n"
    )


def alpha_to_png_bytes(alpha: np.ndarray) -> bytes:
    """墨迹 alpha → 白底黑字 PNG 字节（供矢量/刀路/G-code 使用）。"""
    val = 255 - np.clip(alpha, 0, 1) * 225
    buf = io.BytesIO()
    cv2.imencode(".png", np.clip(val, 0, 255).astype(np.uint8))[1].tofile(buf) if False else None
    from PIL import Image
    Image.fromarray(np.clip(val, 0, 255).astype(np.uint8)).save(buf, format="PNG")
    return buf.getvalue()
