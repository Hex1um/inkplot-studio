"""手写风格分析 + 文本渲染。

本模块包含两件事：
1. analyze_sample / aggregate_style：从上传的笔迹照片提取风格参数（倾斜角、笔画粗细、墨色、抖动幅度等）；
2. render_handwriting：按风格参数把文本渲染成手写体图像。

说明：当没有可用的扩散模型运行时，上位机使用这里的「本地风格模拟」引擎生成预览与打样稿；
它的输出会真实受样本风格参数影响，但它不是扩散模型。扩散后端（DiffBrush / One-DM 等）
的接入方式见 docs/MODELS.md 与 runtime/README.md。
"""
from __future__ import annotations

import hashlib
import math
import random
import re
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from .config import CJK_FONT_PATH, LATIN_FONT_PATH

CJK_RANGES = (
    (0x2E80, 0x9FFF),
    (0xF900, 0xFAFF),
    (0xFE30, 0xFE4F),
    (0xFF00, 0xFFEF),
    (0x3000, 0x303F),
)
CJK_PUNCT_CANNOT_START = set("，。、；：？！）》」』】…—·,.!?;:%)]}”’")
CJK_PUNCT_CANNOT_END = set("（《「『【([{“‘")


def is_cjk(ch: str) -> bool:
    o = ord(ch)
    return any(a <= o <= b for a, b in CJK_RANGES)


@lru_cache(maxsize=128)
def _font(path: str, px: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path, px)


def _seed_int(seed) -> int:
    if isinstance(seed, str):
        return int(hashlib.sha256(seed.encode("utf-8")).hexdigest()[:12], 16)
    return int(seed)


def _seed_rng(seed) -> random.Random:
    return random.Random(_seed_int(seed))


def _pick_font_path(kind: str) -> str:
    path = CJK_FONT_PATH if kind == "cjk" else LATIN_FONT_PATH
    if not path:
        # 理论上不会发生：Windows 自带宋体/微软雅黑。做最后兜底，避免崩溃。
        path = CJK_FONT_PATH or LATIN_FONT_PATH
    if not path:
        raise RuntimeError("未找到可用的中文字体，请安装宋体/微软雅黑后重试")
    return path


def _tokenize(paragraph: str) -> list[tuple[str, str]]:
    """把段落拆成 (kind, text)：中文按字，拉丁按词，空白单独处理。"""
    tokens: list[tuple[str, str]] = []
    buf = ""
    for ch in paragraph:
        if ch.isspace():
            if buf:
                tokens.append(("word", buf))
                buf = ""
            tokens.append(("space", " "))
        elif is_cjk(ch):
            if buf:
                tokens.append(("word", buf))
                buf = ""
            tokens.append(("cjk", ch))
        else:
            buf += ch
            # 拉丁标点后断词，避免长串标点粘连
            if ch in ",.;:!?)]}" and len(buf) > 1:
                tokens.append(("word", buf))
                buf = ""
    if buf:
        tokens.append(("word", buf))
    return tokens


def _measure(tok_kind: str, tok: str, font_px: float, tracking: float) -> float:
    if tok_kind == "space":
        return font_px * 0.32 * tracking
    kind = "cjk" if tok_kind == "cjk" else "latin"
    size = int(round(font_px * (1.0 if kind == "cjk" else 1.02)))
    font = _font(_pick_font_path(kind), max(8, size))
    if kind == "cjk":
        w = font_px  # 中文按全角步进，排版更稳定
    else:
        w = float(font.getlength(tok))
    return w * tracking


def _glyph_tile(tok: str, kind: str, font_px: float, slant_deg: float, rot_deg: float,
                scale: float, weight: float) -> tuple[np.ndarray, float, float]:
    """渲染一个 token 并施加倾斜/旋转/缩放，返回 (alpha mask float32, anchor_x, anchor_y)。

    anchor 是基线左端点在 tile 内的位置，用于把字精确贴到书写基线上。
    """
    path = _pick_font_path(kind)
    size = int(round(font_px * (1.0 if kind == "cjk" else 1.02)))
    font = _font(path, max(8, size))
    stroke = 0
    if weight >= 1.55:
        stroke = min(2, int(round((weight - 1.0) * 2.2)))
    bbox = font.getbbox(tok, anchor="ls", stroke_width=stroke)
    if bbox is None:
        return np.zeros((1, 1), np.float32), 0.0, 0.0
    pad = int(font_px * 0.22) + 8
    w = max(2, bbox[2] - bbox[0] + 2 * pad)
    h = max(2, bbox[3] - bbox[1] + 2 * pad)
    img = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(img)
    ax, ay = pad - bbox[0], pad - bbox[1]
    draw.text((ax, ay), tok, font=font, fill=255, anchor="ls", stroke_width=stroke, stroke_fill=255)
    mask = np.asarray(img, dtype=np.float32) / 255.0

    # 1) 剪切（向右倾斜）
    tan = math.tan(math.radians(slant_deg))
    min_x = min(0.0, -(h - ay) * tan)
    max_x = max(float(w), w + ay * tan)
    shift_x = -min_x + 4.0
    new_w = int(math.ceil(max_x - min_x + 8))
    m = np.array([[1.0, -tan, ay * tan + shift_x], [0.0, 1.0, 0.0]], dtype=np.float32)
    mask = cv2.warpAffine(mask, m, (new_w, h), flags=cv2.INTER_LINEAR, borderValue=0)
    anchor = np.array([ax + shift_x, float(ay)], dtype=np.float32)

    # 2) 绕中心旋转 + 缩放，并自动扩边避免裁切
    ch, cw = mask.shape
    cx, cy = cw / 2.0, ch / 2.0
    rm = cv2.getRotationMatrix2D((cx, cy), rot_deg, scale)
    corners = np.array([[0, 0, 1], [cw, 0, 1], [cw, ch, 1], [0, ch, 1]], dtype=np.float32)
    tc = corners @ rm.T
    minx, miny = tc[:, 0].min(), tc[:, 1].min()
    maxx, maxy = tc[:, 0].max(), tc[:, 1].max()
    nw, nh = int(math.ceil(maxx - minx)) + 2, int(math.ceil(maxy - miny)) + 2
    rm[0, 2] += 1 - minx
    rm[1, 2] += 1 - miny
    mask = cv2.warpAffine(mask, rm, (nw, nh), flags=cv2.INTER_LINEAR, borderValue=0)
    anchor = rm @ np.array([anchor[0], anchor[1], 1.0], dtype=np.float32)
    return mask, float(anchor[0]), float(anchor[1])


def _blend_alpha(page: np.ndarray, tile: np.ndarray, x: int, y: int, opacity: float = 1.0) -> None:
    h, w = page.shape
    th, tw = tile.shape
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(w, x + tw), min(h, y + th)
    if x1 <= x0 or y1 <= y0:
        return
    sub = tile[y0 - y:y1 - y, x0 - x:x1 - x] * opacity
    dst = page[y0:y1, x0:x1]
    np.maximum(dst, sub, out=dst)


DEFAULT_LAYOUT = {
    "margin_mm": 14.0,
    "font_size_mm": 7.0,
    "line_spacing": 1.65,
    "align": "left",  # left | center
    "paragraph_gap": 0.25,  # 额外段距（倍字号）
}


def render_handwriting(text: str, style: dict, paper_w_mm: float, paper_h_mm: float,
                       layout: dict | None = None, seed=1, dpi: int = 200,
                       paper_bg: tuple[int, int, int] = (255, 253, 248)) -> dict:
    """按风格参数渲染文本，返回 RGB 预览图、透明墨迹图和排版统计。"""
    if not text or not text.strip():
        raise ValueError("文本内容不能为空")
    lay = dict(DEFAULT_LAYOUT)
    if layout:
        lay.update({k: v for k, v in layout.items() if v is not None})
    margin_mm = float(lay["margin_mm"])
    font_mm = float(lay["font_size_mm"])
    line_spacing = float(lay["line_spacing"])
    align = lay.get("align", "left")
    paragraph_gap = float(lay.get("paragraph_gap", 0.25))

    if margin_mm < 2 or font_mm < 1.5:
        raise ValueError("页边距或字号过小")
    if 2 * margin_mm >= paper_w_mm - 4 or 2 * margin_mm >= paper_h_mm - 4:
        raise ValueError("页边距超过纸张尺寸")

    px_per_mm = dpi / 25.4
    W = int(round(paper_w_mm * px_per_mm))
    H = int(round(paper_h_mm * px_per_mm))
    margin = margin_mm * px_per_mm
    font_px = font_mm * px_per_mm
    line_h = font_px * line_spacing
    max_w = W - 2 * margin
    start_y = margin + font_px * 0.86

    slant = float(style.get("slant_deg", 0.0))
    weight = float(style.get("weight", 1.0))
    jitter = float(style.get("jitter", 1.0))
    tracking = float(style.get("tracking", 1.0))
    ink = style.get("ink_rgb") or [28, 34, 52]
    ink_rgb = tuple(int(max(0, min(255, c))) for c in ink[:3])
    rng = _seed_rng(seed)

    # 先做断行：逐段、逐 token
    paragraphs = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    lines: list[dict] = []
    for pi, para in enumerate(paragraphs):
        para = para.strip("\t ")
        if not para:
            # 空行：占半行
            lines.append({"tokens": [], "w": 0.0, "is_blank": True, "para": pi})
            continue
        tokens = _tokenize(para)
        cur: list[tuple[str, str]] = []
        cur_w = 0.0
        for tk, tv in tokens:
            if tk == "space" and not cur:
                continue
            tw = _measure(tk, tv, font_px, tracking)
            if tk != "space" and cur and cur_w + tw > max_w + 0.5:
                # 行首禁则：避免标点出现在行首（挂到上一行末尾）
                if tk in ("cjk", "word") and tv and tv[0] in CJK_PUNCT_CANNOT_START:
                    cur.append((tk, tv))
                    cur_w += tw
                    lines.append({"tokens": cur, "w": cur_w, "is_blank": False, "para": pi})
                    cur, cur_w = [], 0.0
                    continue
                # 行尾禁则：开引号/括号不留在行尾
                while cur and len(cur[-1][1]) == 1 and cur[-1][1] in CJK_PUNCT_CANNOT_END:
                    moved = cur.pop()
                    cur_w -= _measure(*moved, font_px, tracking)
                    if not cur:
                        cur = [moved]
                        cur_w = _measure(*moved, font_px, tracking)
                        break
                lines.append({"tokens": cur, "w": cur_w, "is_blank": False, "para": pi})
                cur, cur_w = [], 0.0
                if tk == "space":
                    continue
            if tk == "space":
                # 行中空格保留一个，行尾空格丢弃
                if cur:
                    cur.append((tk, tv))
                    cur_w += tw
                continue
            cur.append((tk, tv))
            cur_w += tw
        while cur and cur[-1][0] == "space":
            cur_w -= _measure(*cur.pop(), font_px, tracking)
        lines.append({"tokens": cur, "w": cur_w, "is_blank": False, "para": pi})

    total_h = start_y + len(lines) * line_h + margin - font_px * 0.3
    if total_h > H:
        capacity = max(1, int((H - margin - start_y) // line_h))
        raise ValueError(
            f"文本超出纸张范围：需要约 {len(lines)} 行，当前排版最多容纳 {capacity} 行。"
            f"请缩短文本、减小字号/行距，或换更大的纸张。"
        )

    alpha = np.zeros((H, W), dtype=np.float32)
    drawn_chars = 0
    y_cursor = start_y
    prev_para = None
    for li, line in enumerate(lines):
        if prev_para is not None and line["para"] != prev_para:
            y_cursor += font_px * paragraph_gap
        prev_para = line["para"]
        if line["is_blank"]:
            y_cursor += line_h * 0.55
            continue
        base_y = y_cursor
        line_x0 = margin
        if align == "center":
            line_x0 = margin + max(0.0, (max_w - line["w"]) / 2.0)
        # 整行缓慢起伏 + 轻微斜度
        slope = max(-0.006, min(0.006, rng.gauss(0, 0.0026) * jitter))
        phase = rng.uniform(0, math.tau)
        cursor = 0.0
        for tk, tv in line["tokens"]:
            if tk == "space":
                cursor += _measure(tk, tv, font_px, tracking)
                continue
            kind = "cjk" if tk == "cjk" else "latin"
            # 字/词级随机扰动
            s_jit = rng.gauss(0, 0.9 * jitter)
            slant_here = slant * (0.88 if kind == "cjk" else 0.38) + s_jit
            slant_here = max(-24.0, min(24.0, slant_here))
            rot = rng.gauss(0, 1.15 * jitter) + (-slant * 0.10 if kind == "cjk" else 0.0)
            scale = 1.0 + rng.gauss(0, 0.028 * jitter)
            if kind == "cjk":
                # 中文方块字大小有自然的起伏
                scale += rng.gauss(0, 0.018 * jitter)
            tile, ax, ay = _glyph_tile(tv, kind, font_px, slant_here, rot, max(0.8, min(1.25, scale)), weight)

            x_mm = (line_x0 - margin + cursor) / px_per_mm
            wobble = (font_px * 0.022 * jitter) * math.sin(x_mm / 6.5 + phase) + slope * (cursor + font_px * 2)
            base_y_here = base_y + wobble + rng.gauss(0, font_px * 0.016 * jitter)
            # 中文标点略微下沉，更像手写
            if kind == "cjk" and tv in "，。、；：":
                base_y_here += font_px * 0.03
            tx = int(round(line_x0 + cursor - ax))
            ty = int(round(base_y_here - ay))
            _blend_alpha(alpha, tile, tx, ty, opacity=1.0)

            adv = _measure(tk, tv, font_px, tracking)
            if kind == "cjk":
                adv += rng.gauss(0, font_px * 0.026 * jitter)
            else:
                adv += font_px * 0.01
            cursor += max(adv, font_px * 0.28)
            drawn_chars += len(tv) if kind != "cjk" else 1
        y_cursor += line_h

    # 弹性形变：让笔画不再「像印刷体那样直」
    if jitter > 0.01:
        amp = 1.25 * jitter * (0.7 + font_px / 55.0 * 0.35)
        cell = 46
        gw, gh = max(3, W // cell + 2), max(3, H // cell + 2)
        gx = np.random.default_rng(_seed_int(str(seed) + "x")).uniform(-1, 1, (gh, gw)).astype(np.float32)
        gy = np.random.default_rng(_seed_int(str(seed) + "y")).uniform(-1, 1, (gh, gw)).astype(np.float32)
        dx = cv2.resize(gx, (W, H), interpolation=cv2.INTER_CUBIC) * amp
        dy = cv2.resize(gy, (W, H), interpolation=cv2.INTER_CUBIC) * amp
        grid_x, grid_y = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
        alpha = cv2.remap(alpha, grid_x + dx, grid_y + dy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    # 笔画粗细微调 + 边缘柔化
    alpha = np.clip(alpha, 0, 1)
    if weight >= 1.55:
        alpha = cv2.dilate(alpha, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2)))
    elif weight <= 0.72:
        alpha = cv2.erode(alpha, np.ones((2, 2), np.uint8))
    alpha = cv2.GaussianBlur(alpha, (0, 0), 0.42)

    # 墨迹浓淡颗粒
    gran = np.random.default_rng(_seed_int(str(seed) + "grain")).normal(1.0, 0.035, (H, W)).astype(np.float32)
    gran = cv2.GaussianBlur(gran, (0, 0), 1.1)
    alpha = np.clip(alpha * gran, 0, 1)

    ink_color = np.array(ink_rgb, dtype=np.float32).reshape(1, 1, 3)
    bg = np.array(paper_bg, dtype=np.float32).reshape(1, 1, 3)
    rgb = bg * (1 - alpha[..., None]) + ink_color * alpha[..., None]
    rgb_img = np.clip(rgb, 0, 255).astype(np.uint8)
    rgba = np.zeros((H, W, 4), dtype=np.uint8)
    rgba[..., :3] = ink_color.astype(np.uint8)
    rgba[..., 3] = np.clip(alpha * 255, 0, 255).astype(np.uint8)

    return {
        "rgb": rgb_img,
        "rgba": rgba,
        "px_per_mm": px_per_mm,
        "width_px": W,
        "height_px": H,
        "line_count": sum(1 for l in lines if not l["is_blank"]),
        "char_count": drawn_chars,
        "capacity_lines": max(1, int((H - margin - start_y) // line_h)),
        "margin_px": margin,
        "font_px": font_px,
        "line_h": line_h,
        "start_y": start_y,
    }


def compose_substrate(rgba: np.ndarray, layout_px: dict, paper_style: str = "plain",
                      paper_bg: tuple[int, int, int] = (255, 253, 248)) -> np.ndarray:
    """把透明墨迹层合成到「底纸」上，返回预览 RGB（Panache 式墨迹/底纸分离）。

    墨迹层本身不受底纹影响，矢量化始终读取不含格线的墨迹图；
    方格/横线只出现在预览与最终展示图里，模拟稿纸/信纸的书写场景。
    """
    H, W = rgba.shape[:2]
    bg = Image.new("RGB", (W, H), paper_bg)
    style = (paper_style or "plain").lower()
    if style in ("grid", "ruled") and layout_px:
        d = ImageDraw.Draw(bg)
        margin = layout_px["margin_px"]
        font_px = layout_px["font_px"]
        line_h = layout_px["line_h"]
        start_y = layout_px["start_y"]
        line_w = max(1, int(round(font_px / 36.0)))
        if style == "grid":
            cell = font_px
            col = (176, 194, 214)
            x0, y0 = margin, margin * 0.72
            x1 = W - margin
            n_rows = int((H - y0 - margin * 0.5) // cell) + 1
            n_cols = int((x1 - x0) // cell) + 1
            for c in range(n_cols + 1):
                x = x0 + c * cell
                d.line([(x, y0), (x, y0 + n_rows * cell)], fill=col, width=line_w)
            for r_ in range(n_rows + 1):
                y = y0 + r_ * cell
                d.line([(x0, y), (x0 + n_cols * cell, y)], fill=col, width=line_w)
        else:
            col = (178, 192, 208)
            y = start_y + font_px * 0.17
            k = 0
            while y < H - margin * 0.55:
                d.line([(margin, int(round(y))), (W - margin, int(round(y)))], fill=col, width=line_w)
                y = start_y + font_px * 0.17 + (k + 1) * line_h
                k += 1
    bg_arr = np.asarray(bg, dtype=np.float32)
    alpha = rgba[..., 3:4].astype(np.float32) / 255.0
    ink = rgba[..., :3].astype(np.float32)
    out = bg_arr * (1.0 - alpha) + ink * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------------------
# 样本预处理与风格分析
# --------------------------------------------------------------------------------------

def _order_corners_xy(pts: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]], dtype=pts.dtype)


def _estimate_slant(gray: np.ndarray, mask: np.ndarray) -> float:
    """由近竖直笔画的法向梯度方向估计整体右倾角（度）。

    中文楷书/行书里竖画占主导：竖画右倾 s 时，笔画边缘的梯度方向也旋转 s。
    因此只统计法向落在 [-32°, 32°] 的强梯度像素，做加权圆周平均作为倾斜角。
    相比列投影方差法，对以方块字为主、连笔较少的中文更稳定。
    """
    work = np.zeros(gray.shape, dtype=np.float32)
    if mask is not None and mask.shape == gray.shape:
        # 只用墨迹附近的像素，避免纸纹/表格线干扰
        dil = cv2.dilate(mask.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    else:
        dil = np.ones(gray.shape, dtype=bool)
    inv = (255.0 - gray.astype(np.float32)) * dil
    inv = cv2.GaussianBlur(inv, (0, 0), 1.15)
    gx = cv2.Sobel(inv, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(inv, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    if mag.size == 0:
        return 0.0
    thr = float(np.percentile(mag, 88))
    sel = mag > max(thr, 1e-3)
    if int(sel.sum()) < 60:
        return 0.0
    ang = np.degrees(np.arctan2(gy[sel], gx[sel]))
    ang = (ang + 90.0) % 180.0 - 90.0
    near_vertical = np.abs(ang) <= 32.0
    if int(near_vertical.sum()) < 40:
        return 0.0
    a = np.radians(ang[near_vertical])
    w = mag[sel][near_vertical]
    mean = math.degrees(math.atan2(float(np.sum(w * np.sin(a))), float(np.sum(w * np.cos(a)))))
    return float(max(-16.0, min(16.0, mean)))


def _extract_foreground(im_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool, int]:
    """从手写图里提取墨迹 mask，兼容三种输入：

    1. 干净扫描/生成稿：近白底 + 深色字；
    2. 手机平拍的稿纸/横线纸：光照不均、底纸偏灰、带蓝色格线；
    3. 深色底板（少量场景）。

    做法：局部背景估计 → 滞后阈值（强墨迹为核心，弱墨迹只在核心附近保留）→ 对
    照片类输入再做直线检测，抹掉水平/垂直的长格线，最后清掉孤立噪点。
    返回 (gray, mask, photo_like, removed_grid_lines)。
    """
    h, w = im_bgr.shape[:2]
    gray = cv2.cvtColor(im_bgr, cv2.COLOR_BGR2GRAY)
    border = np.concatenate([gray[:8, :].ravel(), gray[-8:, :].ravel(), gray[:, :8].ravel(), gray[:, -8:].ravel()])
    if float(np.median(border)) < 95:
        gray = 255 - gray
    sigma = max(10.0, min(h, w) / 42.0)
    bg = cv2.GaussianBlur(gray, (0, 0), sigma).astype(np.float32)
    diff = bg - gray.astype(np.float32)
    p96 = float(np.percentile(diff, 96))
    hi = float(np.clip(p96, 68.0, 105.0))
    lo = float(np.clip(hi * 0.68, 38.0, 60.0))
    core = (diff > hi).astype(np.uint8)
    if int(core.sum()) < 25:
        # 低对比度图片兜底
        hi = max(24.0, float(np.percentile(diff, 95)) * 0.55)
        lo = max(14.0, hi * 0.62)
        core = (diff > hi).astype(np.uint8)
    allow = cv2.dilate(core, np.ones((3, 3), np.uint8))
    mask = ((diff > lo) & (allow > 0)).astype(np.uint8)
    # 低对比度兜底时如果滞后阈值仍然太少像素，直接用低阈值
    if int(mask.sum()) < 40:
        mask = (diff > max(12.0, lo * 0.7)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8))

    # 照片类输入：底纸整体偏灰 + 存在规则格线/横线 → 用 Hough 找近水平/近竖直线并抹掉
    photo_like = float(np.percentile(gray, 90)) < 234.0
    removed_lines = 0
    if photo_like:
        try:
            lines = cv2.HoughLinesP(mask * 255, 1, np.pi / 360.0, threshold=40,
                                    minLineLength=max(70, int(0.06 * min(h, w))), maxLineGap=5)
        except Exception:
            lines = None
        if lines is not None:
            lm = np.zeros_like(mask)
            for l in np.asarray(lines).reshape(-1, 4):
                x1, y1, x2, y2 = map(int, l)
                ang = abs(math.degrees(math.atan2(y2 - y1, x2 - x1)))
                if ang <= 22.0 or ang >= 68.0:
                    cv2.line(lm, (x1, y1), (x2, y2), 1, 5)
                    removed_lines += 1
            if removed_lines >= 4:
                mask = mask & (1 - lm)
                mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
            else:
                removed_lines = 0

    min_area = max(7, int(w * h * 0.000006))
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    clean = np.zeros_like(mask)
    for i in range(1, num):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            clean[labels == i] = 1
    return gray, clean, photo_like, removed_lines


def analyze_sample(image_bytes: bytes) -> dict:
    """清洗笔迹样本并提取指标。返回处理后的图像字节与 metrics。"""
    arr = np.frombuffer(image_bytes, np.uint8)
    im = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if im is None:
        raise ValueError("无法解析图片，请上传 JPG / PNG / WEBP")
    h0, w0 = im.shape[:2]
    max_side = 2200
    if max(h0, w0) > max_side:
        k = max_side / max(h0, w0)
        im = cv2.resize(im, (int(w0 * k), int(h0 * k)), interpolation=cv2.INTER_AREA)
    h, w = im.shape[:2]
    if min(h, w) < 48:
        raise ValueError("图片分辨率过低")

    gray, clean, photo_like, removed_lines = _extract_foreground(im)
    ys, xs = np.where(clean > 0)
    if len(xs) < 40:
        raise ValueError("未检测到足够的笔迹像素，请确认纸张背景干净、字迹清晰")
    pad = 22
    x0, x1 = max(0, int(xs.min()) - pad), min(w, int(xs.max()) + pad + 1)
    y0, y1 = max(0, int(ys.min()) - pad), min(h, int(ys.max()) + pad + 1)
    crop_rgb = cv2.cvtColor(im[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)
    mask_c = clean[y0:y1, x0:x1]
    gray_c = gray[y0:y1, x0:x1]

    # 墨色：取墨迹像素中较深的 45%，照片输入再按底纸亮度做白平衡，避免暖光把蓝黑墨拍成棕色
    ink_pixels_rgb = crop_rgb[mask_c > 0]
    ink_gray = gray_c[mask_c > 0]
    ink_rgb = [28, 32, 44]
    if len(ink_pixels_rgb) > 0 and len(ink_pixels_rgb) == len(ink_gray):
        k = max(1, int(len(ink_gray) * 0.45))
        idx = np.argsort(ink_gray)[:k]
        raw_med = np.median(ink_pixels_rgb[idx], axis=0).astype(np.float32)
        if photo_like:
            paper_p90 = np.percentile(crop_rgb.reshape(-1, 3), 90, axis=0).astype(np.float32)
            gain = np.clip(np.array([246.0, 244.0, 238.0], dtype=np.float32) / np.maximum(paper_p90, 60.0), 1.0, 1.45)
            raw_med = np.clip(raw_med * gain, 0, 235)
        ink_rgb = [int(max(0, min(225, round(float(v))))) for v in raw_med]
    ink_rgb = [max(8, v) for v in ink_rgb]

    # 笔画宽度（距离变换 × 2）
    dist = cv2.distanceTransform(mask_c, cv2.DIST_L2, 3)
    try:
        from skimage.morphology import skeletonize
        skel = skeletonize(mask_c > 0)
        sk_vals = dist[skel]
        stroke_px = float(np.median(sk_vals) * 2.0) if sk_vals.size else float(np.median(dist[dist > 0]))
    except Exception:
        stroke_px = float(np.median(dist[dist > 0]) * 1.4)

    # 行高估计：逐行墨迹占比 → 平滑找连续行带
    ch_crop, cw_crop = mask_c.shape
    row_cov = mask_c.sum(axis=1).astype(np.float32) / max(1.0, cw_crop)
    row_has = (row_cov > 0.004).astype(np.uint8).reshape(-1, 1)
    row_has = cv2.morphologyEx(row_has, cv2.MORPH_CLOSE, np.ones((11, 1), np.uint8)).ravel()
    line_bands = []
    st = None
    min_band = max(10, int(ch_crop * 0.012))
    for i, v in enumerate(row_has):
        if v and st is None:
            st = i
        elif not v and st is not None:
            if i - st >= min_band:
                line_bands.append((st, i))
            st = None
    if st is not None and len(row_has) - st >= min_band:
        line_bands.append((st, len(row_has)))
    heights = [b - a for a, b in line_bands if (b - a) < ch_crop * 0.45]
    char_h = float(np.median(heights)) if heights else float(ch_crop * 0.35)
    char_h = max(14.0, char_h)
    stroke_ratio = stroke_px / char_h
    weight = float(max(0.62, min(2.1, stroke_ratio / 0.060)))
    slant = float(_estimate_slant(gray_c, mask_c))
    coverage = float(clean.mean())

    lap = cv2.Laplacian(gray_c, cv2.CV_32F)
    sharp = float(np.clip(np.log1p(lap.var()) / 7.5, 0.0, 1.0))
    diff_crop = cv2.GaussianBlur(gray_c, (0, 0), max(10.0, min(ch_crop, cw_crop) / 42.0)).astype(np.float32) - gray_c.astype(np.float32)
    p95 = float(np.percentile(diff_crop, 95))
    contrast = float(np.clip((p95 + 1) / 150.0, 0.0, 1.0))
    res_score = float(np.clip(min(w0, h0) / 720.0, 0.0, 1.0))
    cov_score = float(np.clip(1.0 - abs(coverage - 0.08) / 0.28, 0.2, 1.0))
    quality = int(round(100 * (0.30 * res_score + 0.25 * contrast + 0.25 * sharp + 0.20 * cov_score)))
    quality = int(max(20, min(99, quality)))
    grade = "优" if quality >= 82 else "良" if quality >= 68 else "可用" if quality >= 52 else "偏低"

    metrics = {
        "slant_deg": round(slant, 2),
        "stroke_px": round(stroke_px, 2),
        "stroke_ratio": round(stroke_ratio, 4),
        "weight": round(weight, 3),
        "char_height_px": round(char_h, 1),
        "line_count": len(line_bands),
        "ink_rgb": ink_rgb,
        "ink_hex": "#%02x%02x%02x" % tuple(ink_rgb),
        "coverage": round(coverage, 4),
        "sharpness": round(sharp, 3),
        "quality": quality,
        "grade": grade,
        "crop_size": [int(x1 - x0), int(y1 - y0)],
        "source_size": [int(w0), int(h0)],
        "photo_like": bool(photo_like),
        "removed_grid_lines": int(removed_lines),
    }

    # 输出「净化稿」：白底、保留原始抗锯齿边缘（表格线/格线已尽量去除）
    clean_rgb = np.where(mask_c[..., None] > 0, crop_rgb, 255).astype(np.uint8)
    clean_bgr = cv2.cvtColor(clean_rgb, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", clean_bgr)
    processed_bytes = buf.tobytes() if ok else b""
    thumb = Image.fromarray(clean_rgb)
    thumb.thumbnail((720, 720), Image.LANCZOS)
    import io
    tb = io.BytesIO()
    thumb.save(tb, format="PNG")
    return {"processed_bytes": processed_bytes, "thumb_bytes": tb.getvalue(), "metrics": metrics,
            "width": int(x1 - x0), "height": int(y1 - y0)}


def aggregate_style(samples: list[dict], base: dict | None = None) -> dict:
    """由多个样本的 metrics 聚合出风格向量。samples 为带 metrics 字段的 dict 列表。"""
    ms = [s.get("metrics") or {} for s in samples if s.get("metrics")]
    ms = [m for m in ms if "slant_deg" in m]
    if not ms:
        raise ValueError("没有可用于聚类的有效样本")
    # 质量加权
    weights = np.array([max(0.2, (m.get("quality", 60) / 100.0) ** 2) for m in ms], dtype=np.float64)
    weights /= weights.sum()
    slants = np.array([m["slant_deg"] for m in ms], dtype=np.float64)
    weights_ = np.array([m.get("weight", 1.0) for m in ms], dtype=np.float64)
    inks = np.array([m["ink_rgb"] for m in ms], dtype=np.float64)
    sharp = np.array([m.get("sharpness", 0.6) for m in ms], dtype=np.float64)
    quality = np.array([m.get("quality", 60) for m in ms], dtype=np.float64)

    slant_avg = float(np.sum(slants * weights))
    slant_std = float(np.sqrt(np.sum(weights * (slants - slant_avg) ** 2)))
    weight_avg = float(np.sum(weights_ * weights))
    ink_avg = np.sum(inks * weights[:, None], axis=0)
    q_avg = float(quality.mean())
    # 笔迹越不稳定 → 抖动越大；样本多时略收敛
    jitter = 0.75 + min(0.7, slant_std / 6.0) + min(0.3, (1.0 - float(sharp.mean())) * 0.5)
    style = {
        "slant_deg": round(max(-16.0, min(16.0, slant_avg)), 2),
        "slant_std": round(slant_std, 2),
        "weight": round(max(0.65, min(2.0, weight_avg)), 3),
        "jitter": round(max(0.45, min(1.8, jitter)), 3),
        "tracking": 1.0,
        "ink_rgb": [int(round(v)) for v in ink_avg],
        "ink_hex": "#%02x%02x%02x" % tuple(int(max(0, min(255, round(v)))) for v in ink_avg),
        "sample_count": len(ms),
        "quality_avg": round(q_avg, 1),
        "source": "analyzed",
    }
    if base:
        for k, v in base.items():
            if k not in style and v is not None:
                style[k] = v
    return style


def demo_writer_style(**overrides) -> dict:
    style = {
        "slant_deg": 6.5,
        "slant_std": 1.2,
        "weight": 1.28,
        "jitter": 1.05,
        "tracking": 1.0,
        "ink_rgb": [26, 38, 78],
        "ink_hex": "#1a264e",
        "sample_count": 0,
        "quality_avg": 0.0,
        "source": "preset",
    }
    style.update(overrides)
    return style


def make_sample_sheet(text: str, paper_w_mm: float = 130, paper_h_mm: float = 96,
                      style: dict | None = None, seed=1, dpi: int = 200,
                      layout: dict | None = None) -> dict:
    """合成一张供演示/自测使用的「手写样本」预览图（RGB）。"""
    st = dict(style or demo_writer_style())
    lay = {"margin_mm": 9.0, "font_size_mm": 7.6, "line_spacing": 1.7, "align": "left", "paragraph_gap": 0.1}
    if layout:
        lay.update(layout)
    res = render_handwriting(text, st, paper_w_mm, paper_h_mm, lay, seed=seed, dpi=dpi, paper_bg=(252, 249, 241))
    return res
