"""字形条件图生图生成后端（Glyph2Hand）。

链路（对应设计图左半部分）：
    文本 → 逐字用「最像写作者的手写 TTF」渲染矢量字形并统一到 96×96
         → Glyph2Hand（U-Net 图生图，TTF 字形 → 个人手写单字）
         → 按纸张版式逐字排回页面 → 底纸合成/矢量化

与旧「本地风格模拟」不同：每个汉字由模型从字形图像翻译成写作者的字形，
而不是把楷体做整体倾斜/抖动。标点、英文、数字及模型未覆盖的字符直接使用该 TTF。
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import re
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

from . import style_engine
from .config import DATA_DIR, ROOT

MODEL_DIR = DATA_DIR / "glyph_model"
PAIRS_DIR = DATA_DIR / "char_pairs"
MODEL_FILE = MODEL_DIR / "glyph2hand.pt"
SIZE = 96
CJK_RE = re.compile(r"^[\u3400-\u4dbf\u4e00-\u9fff]$")


# ------------------------------------------------------------------ architecture (must match training)
class _Down(nn.Module):
    def __init__(self, ci, co, norm=True):
        super().__init__()
        layers = [nn.Conv2d(ci, co, 4, 2, 1, bias=not norm), nn.LeakyReLU(0.2, inplace=True)]
        if norm:
            layers.insert(1, nn.InstanceNorm2d(co, affine=True))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class _Up(nn.Module):
    def __init__(self, ci, skip, co):
        super().__init__()
        self.up = nn.ConvTranspose2d(ci, co, 4, 2, 1)
        self.conv = nn.Sequential(
            nn.Conv2d(co + skip, co, 3, 1, 1, bias=False), nn.InstanceNorm2d(co, affine=True), nn.ReLU(inplace=True),
            nn.Conv2d(co, co, 3, 1, 1, bias=False), nn.InstanceNorm2d(co, affine=True), nn.ReLU(inplace=True),
        )

    def forward(self, x, skip):
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], dim=1))


class GlyphGenerator(nn.Module):
    def __init__(self, base=64):
        super().__init__()
        self.e1 = _Down(1, base, norm=False)
        self.e2 = _Down(base, base * 2)
        self.e3 = _Down(base * 2, base * 4)
        self.b = nn.Sequential(
            nn.Conv2d(base * 4, base * 4, 3, 1, 1, bias=False), nn.InstanceNorm2d(base * 4, affine=True), nn.ReLU(inplace=True),
            nn.Conv2d(base * 4, base * 4, 3, 1, 1, bias=False), nn.InstanceNorm2d(base * 4, affine=True), nn.ReLU(inplace=True),
        )
        self.d3 = _Up(base * 4, base * 2, base * 2)
        self.d2 = _Up(base * 2, base, base)
        self.up1 = nn.ConvTranspose2d(base, base, 4, 2, 1)
        self.c1 = nn.Sequential(
            nn.Conv2d(base + 1, base, 3, 1, 1, bias=False), nn.InstanceNorm2d(base, affine=True), nn.ReLU(inplace=True),
            nn.Conv2d(base, base, 3, 1, 1, bias=False), nn.InstanceNorm2d(base, affine=True), nn.ReLU(inplace=True),
        )
        self.out = nn.Sequential(nn.Conv2d(base, 1, 3, 1, 1))
        nn.init.zeros_(self.out[0].weight); nn.init.zeros_(self.out[0].bias)

    def forward(self, x):
        e1 = self.e1(x); e2 = self.e2(e1); e3 = self.e3(e2)
        b = self.b(e3)
        d = self.d3(b, e2); d = self.d2(d, e1)
        d = self.up1(d)
        if d.shape[-2:] != x.shape[-2:]:
            d = F.interpolate(d, size=x.shape[-2:], mode="bilinear", align_corners=False)
        d = self.c1(torch.cat([d, x], dim=1))
        x_cl = x.clamp(-0.95, 0.95)
        base = 0.5 * torch.log((1.0 + x_cl) / (1.0 - x_cl))
        return torch.tanh(base + self.out(d))


# ------------------------------------------------------------------ state / info
_STATE: dict = {"model": None, "font_path": None, "base": 64, "cache": {}, "device": "cpu"}


def _read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def font_selection() -> dict:
    """返回两套字体：模型输入字形字体（训练时用的志莽行书）与“最像本人”的直出字体（李国夫手写体）。"""
    fr = _read_json(PAIRS_DIR / "font_ranking.json")
    rank_name = fr.get("selected") or ""
    rank_path = ""
    for row in fr.get("ranking", []):
        if row.get("font") == rank_name:
            rank_path = row.get("path", "")
            break
    model_local = ROOT / "assets" / "fonts" / "zhimangxing.ttf"
    model_path = str(model_local) if model_local.exists() else rank_path
    # 直出字体：视觉上最接近本人“细笔、工整略连笔”的楷行书；字形相似度评分也位列前二
    direct_local = ROOT / "assets" / "fonts" / "liguofu.ttf"
    direct_name = "李国夫手写体" if direct_local.exists() else rank_name
    direct_path = str(direct_local) if direct_local.exists() else model_path
    return {"name": direct_name, "path": direct_path, "model_name": "志莽行书", "model_path": model_path,
            "ranking": fr.get("ranking", [])}


def status() -> dict:
    font = font_selection()
    hist = _read_json(MODEL_DIR / "history.json")
    summary = _read_json(PAIRS_DIR / "summary.json")
    ml = _read_json(MODEL_DIR / "metrics.json")
    ready = bool(MODEL_FILE.exists() and font["model_path"] and Path(font["model_path"]).exists())
    direct_ready = bool(font["path"] and Path(font["path"]).exists())
    return {
        "ready": ready, "direct_ready": direct_ready, "model": "Glyph2Hand", "kind": "glyph_to_hand_img2img",
        "recommended": "glyph_ttf", "note_experimental": "Glyph2Hand 图生图仍处实验阶段（验证集 IoU 偏低），默认优先用最像本人的手写 TTF 直出字形",
        "model_file": str(MODEL_FILE.relative_to(ROOT)) if MODEL_FILE.exists() else "",
        "font_name": font["name"], "font_path": font["path"],
        "model_font_name": font["model_name"], "model_font_path": font["model_path"],
        "pairs": summary.get("pairs", hist.get("pairs", 0)),
        "unique_chars": summary.get("unique_chars", hist.get("unique_chars", 0)),
        "val_l1": hist.get("val_l1"), "val_iou": hist.get("val_iou"), "steps": hist.get("steps"),
        "train_seconds": hist.get("train_seconds"),
        "ocr_test": ml.get("ocr", {}),
        "trained_at": hist.get("trained_at", ""),
        "note": "Glyph2Hand：手写 TTF 字形图 → 个人手写单字（成对 U-Net 图生图，非扩散；L1+LSGAN）",
    }


def _load():
    if _STATE["model"] is not None:
        return _STATE
    if not MODEL_FILE.exists():
        raise RuntimeError("尚未训练 Glyph2Hand 模型：请先运行 scripts/build_char_dataset.py 与 scripts/train_glyph_img2img.py")
    font = font_selection()
    if not font["model_path"] or not Path(font["model_path"]).exists():
        raise RuntimeError("缺少模型输入字形字体（assets/fonts/zhimangxing.ttf）")
    ckpt = torch.load(str(MODEL_FILE), map_location="cpu", weights_only=False)
    base = int(ckpt.get("base", 64))
    model = GlyphGenerator(base)
    model.load_state_dict(ckpt["state_dict"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()
    _STATE.update({"model": model, "font_path": font["model_path"], "base": base, "cache": {}, "device": device})
    return _STATE


def render_glyph_array(ch: str, font_path: str | None = None) -> np.ndarray | None:
    """按训练时的归一化方式，把单个字符渲染为 96×96 灰度（白底黑字，墨迹框 68px 居中）。"""
    fp = font_path or _load()["font_path"]
    try:
        big_font = ImageFont.truetype(fp, 110)
        small_font = ImageFont.truetype(fp, 78)
        if not big_font.getbbox(ch):
            return None
    except Exception:
        return None
    big = Image.new("L", (256, 256), 255)
    ImageDraw.Draw(big).text((90, 60), ch, font=big_font, fill=0)
    arr = 255 - np.array(big)
    ys, xs = np.where(arr > 40)
    if len(xs) < 10:
        return None
    sub = arr[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.float32) / 255.0
    h, w = sub.shape
    scale = 68.0 / max(h, w)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    sub_r = cv2.resize(sub, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((SIZE, SIZE), dtype=np.float32)
    ox, oy = (SIZE - nw) // 2, (SIZE - nh) // 2
    canvas[oy:oy + nh, ox:ox + nw] = sub_r
    out = 255 - np.clip(canvas, 0, 1) * 235
    return out.astype(np.uint8)


def predict_char(ch: str, allow_fallback: bool = True) -> np.ndarray | None:
    """Glyph2Hand：字形图 → 个人手写单字 96×96 灰度（白底黑字）。"""
    st = _load()
    if ch in st["cache"]:
        return st["cache"][ch]
    glyph = render_glyph_array(ch, st["font_path"])
    if glyph is None:
        return None
    # 训练约定：白底 = +1，墨迹 = 负值（输入是“反相后的灰度”归一化）
    x = torch.from_numpy(2.0 * glyph.astype(np.float32) / 255.0 - 1.0)[None, None].to(st["device"])
    with torch.no_grad():
        y = st["model"](x)[0, 0].detach().cpu().numpy()
    pred = np.clip((y + 1.0) * 0.5 * 255.0, 0, 255).astype(np.uint8)
    # 轻微对比度拉伸，去掉模型输出的灰雾；随后二值化由矢量化阶段完成
    pf = pred.astype(np.float32) / 255.0
    pf = np.clip((pf - 0.16) / 0.66, 0, 1)
    out = (pf * 255).astype(np.uint8)
    st["cache"][ch] = out
    return out


# ------------------------------------------------------------------ page layout & render
def _wrap_lines(text: str, font_px: float, max_w: float, font_path: str) -> list[dict]:
    font = ImageFont.truetype(font_path, max(8, int(round(font_px))))
    lines: list[dict] = []
    for pi, para in enumerate(text.replace("\r\n", "\n").replace("\r", "\n").split("\n")):
        para = para.strip("\t ")
        if not para:
            lines.append({"tokens": [], "w": 0.0, "blank": True, "para": pi}); continue
        cur: list[tuple[str, str]] = []; cur_w = 0.0
        for tk, tv in style_engine._tokenize(para):
            if tk == "space":
                if not cur:
                    continue
                tw = font_px * (0.36 if tv == " " else 0.5)
                if cur_w + tw > max_w:
                    lines.append({"tokens": cur, "w": cur_w, "blank": False, "para": pi}); cur, cur_w = [], 0.0; continue
                cur.append((tk, tv)); cur_w += tw; continue
            if len(tv) == 1 and CJK_RE.match(tv):
                tw = font_px * 1.0
            else:
                tw = float(font.getlength(tv))
            if cur and cur_w + tw > max_w + 0.5:
                if len(tv) == 1 and tv in style_engine.CJK_PUNCT_CANNOT_START:
                    cur.append((tk, tv)); cur_w += tw
                    lines.append({"tokens": cur, "w": cur_w, "blank": False, "para": pi}); cur, cur_w = [], 0.0; continue
                while cur and len(cur[-1][1]) == 1 and cur[-1][1] in style_engine.CJK_PUNCT_CANNOT_END:
                    moved = cur.pop(); cur_w -= font_px if CJK_RE.match(moved[1]) else float(font.getlength(moved[1]))
                    if not cur:
                        cur = [moved]; cur_w = (font_px if CJK_RE.match(moved[1]) else float(font.getlength(moved[1]))); break
                lines.append({"tokens": cur, "w": cur_w, "blank": False, "para": pi}); cur, cur_w = [], 0.0
            cur.append((tk, tv)); cur_w += tw
        lines.append({"tokens": cur, "w": cur_w, "blank": False, "para": pi})
    return lines


def _paste_max(page: np.ndarray, tile: np.ndarray, x: int, y: int, opacity: float = 1.0) -> None:
    h, w = page.shape; th, tw = tile.shape
    x0, y0 = max(0, x), max(0, y); x1, y1 = min(w, x + tw), min(h, y + th)
    if x1 <= x0 or y1 <= y0:
        return
    sub = tile[y0 - y:y1 - y, x0 - x:x1 - x] * opacity
    dst = page[y0:y1, x0:x1]
    np.maximum(dst, sub, out=dst)


def _ttf_alpha(tok: str, font_path: str, font_px: float, rot_deg: float = 0.0) -> tuple[np.ndarray, float, float]:
    """直接栅格化 TTF（标点/英文/数字/回退字），返回 (alpha tile, 基线左端 anchor)。"""
    font = ImageFont.truetype(font_path, max(8, int(round(font_px))))
    bbox = font.getbbox(tok, anchor="ls")
    if bbox is None:
        return np.zeros((1, 1), np.float32), 0.0, 0.0
    pad = int(font_px * 0.25) + 6
    w = max(2, bbox[2] - bbox[0] + 2 * pad); h = max(2, bbox[3] - bbox[1] + 2 * pad)
    img = Image.new("L", (w, h), 0)
    ax, ay = pad - bbox[0], pad - bbox[1]
    ImageDraw.Draw(img).text((ax, ay), tok, font=font, fill=255, anchor="ls")
    mask = np.asarray(img, dtype=np.float32) / 255.0
    if abs(rot_deg) > 0.05:
        c = (w / 2.0, h / 2.0); R = cv2.getRotationMatrix2D(c, rot_deg, 1.0)
        cs = np.array([[0, 0, 1], [w, 0, 1], [w, h, 1], [0, h, 1]], np.float32) @ R.T
        nw, nh = int(cs[:, 0].max() - cs[:, 0].min()) + 3, int(cs[:, 1].max() - cs[:, 1].min()) + 3
        R[0, 2] += 1 - cs[:, 0].min(); R[1, 2] += 1 - cs[:, 1].min()
        mask = cv2.warpAffine(mask, R, (nw, nh), flags=cv2.INTER_LINEAR, borderValue=0)
        p = R @ np.array([ax, ay, 1.0], np.float32); ax, ay = float(p[0]), float(p[1])
    return mask, float(ax), float(ay)


def generate_page_glyph2hand(text: str, paper_w_mm: float, paper_h_mm: float, layout: dict | None = None,
                             ink_rgb: list[int] | None = None, seed=1, dpi: int = 200, paper_style: str = "plain",
                             paper_bg: tuple[int, int, int] = (255, 253, 248), use_model: bool = True) -> dict:
    """按「字形 → 手写单字 → 整页」生成手写稿。

    use_model=True ：每个汉字经 Glyph2Hand 图生图模型（TTF 字形图 → 个人手写单字）；
    use_model=False：直接用视觉上最像本人的手写 TTF（李国夫手写体）逐字栅格化，保留逐字轻微抖动。
    返回结构与 style_engine.render_handwriting 一致。
    """
    if not text or not text.strip():
        raise ValueError("文本内容不能为空")
    fs = font_selection()
    if use_model:
        st = _load()
        font_path = st["font_path"]
        if not Path(font_path).exists():
            raise RuntimeError("缺少模型输入字形字体")
    else:
        font_path = fs["path"]
        if not font_path or not Path(font_path).exists():
            raise RuntimeError("缺少直出字形字体 assets/fonts/liguofu.ttf")
    lay = dict(style_engine.DEFAULT_LAYOUT)
    if layout:
        lay.update({k: v for k, v in layout.items() if v is not None})
    margin_mm = float(lay["margin_mm"]); font_mm = float(lay["font_size_mm"]); line_spacing = float(lay["line_spacing"])
    align = lay.get("align", "left"); paragraph_gap = float(lay.get("paragraph_gap", 0.25))
    if margin_mm < 2 or font_mm < 1.5:
        raise ValueError("页边距或字号过小")
    if 2 * margin_mm >= paper_w_mm - 4 or 2 * margin_mm >= paper_h_mm - 4:
        raise ValueError("页边距超过纸张尺寸")
    px_per_mm = dpi / 25.4
    W = int(round(paper_w_mm * px_per_mm)); H = int(round(paper_h_mm * px_per_mm))
    margin = margin_mm * px_per_mm; font_px = font_mm * px_per_mm; line_h = font_px * line_spacing
    max_w = W - 2 * margin; start_y = margin + font_px * 0.88
    ink = ink_rgb or [32, 36, 48]
    ink = [int(max(0, min(255, c))) for c in ink[:3]]
    rng = random.Random(int(hashlib.sha256(str(seed).encode()).hexdigest()[:10], 16))

    lines = _wrap_lines(text, font_px, max_w, font_path)
    total_h = start_y + sum((line_h * 0.55 if l["blank"] else line_h) for l in lines) + font_px * paragraph_gap * 4 + margin - font_px * 0.3
    if total_h > H:
        cap = max(1, int((H - margin - start_y) // line_h))
        raise ValueError(f"文本超出纸张范围：需要约 {len(lines)} 行，当前排版最多容纳 {cap} 行。请缩短文本、减小字号/行距，或换更大的纸张。")

    font = ImageFont.truetype(font_path, max(8, int(round(font_px))))
    alpha = np.zeros((H, W), dtype=np.float32)
    drawn = 0; y_cursor = start_y; prev_para = None
    for line in lines:
        if prev_para is not None and line["para"] != prev_para:
            y_cursor += font_px * paragraph_gap
        prev_para = line["para"]
        if line["blank"]:
            y_cursor += line_h * 0.55; continue
        line_x0 = margin + (max(0.0, (max_w - line["w"]) / 2.0) if align == "center" else 0.0)
        slope = max(-0.004, min(0.004, rng.gauss(0, 0.0018)))
        phase = rng.uniform(0, math.tau)
        cursor = 0.0
        for tk, tv in line["tokens"]:
            if tk == "space":
                cursor += font_px * 0.36; continue
            x_mm = (line_x0 - margin + cursor) / px_per_mm
            wobble = font_px * 0.014 * math.sin(x_mm / 5.5 + phase) + slope * (cursor + font_px * 2)
            base_y = y_cursor + wobble + rng.gauss(0, font_px * 0.012)
            if len(tv) == 1 and CJK_RE.match(tv):
                pred = predict_char(tv) if use_model else render_glyph_array(tv, font_path)  # 96×96 白底黑字
                if pred is not None:
                    a = np.clip((255.0 - pred.astype(np.float32)) / 225.0, 0, 1)
                    # 轻微旋转抖动（±1.1°）
                    rot = rng.gauss(0, 1.0)
                    target = int(round(font_px * 1.10))
                    # 旋转后缩放，保证 96 像素源图足够清晰
                    R = cv2.getRotationMatrix2D((SIZE / 2.0, SIZE / 2.0), rot, 1.0)
                    a = cv2.warpAffine(a, R, (SIZE, SIZE), flags=cv2.INTER_LINEAR, borderValue=0)
                    a = cv2.resize(a, (target, target), interpolation=cv2.INTER_AREA)
                    # 放在格子中间，基线略低于字心
                    tx = int(round(line_x0 + cursor - (target - font_px) / 2.0))
                    ty = int(round(base_y - target * 0.86 - font_px * 0.02))
                    _paste_max(alpha, a, tx, ty, opacity=1.0)
                    cursor += font_px * (0.985 + rng.gauss(0, 0.022)); drawn += 1
                    continue
            # 回退：直接使用 TTF（标点、英文、数字、字体缺字）
            glyph = render_glyph_array(tv, font_path) if len(tv) == 1 else None
            if glyph is not None and CJK_RE.match(tv):
                a = np.clip((255.0 - glyph.astype(np.float32)) / 225.0, 0, 1)
                a = cv2.resize(a, (int(font_px * 1.1), int(font_px * 1.1)), interpolation=cv2.INTER_AREA)
                _paste_max(alpha, a, int(round(line_x0 + cursor - font_px * 0.05)), int(round(base_y - font_px * 0.98)))
            else:
                tile, ax, ay = _ttf_alpha(tv, font_path, font_px, rot_deg=rng.gauss(0, 0.6))
                _paste_max(alpha, tile, int(round(line_x0 + cursor - ax)), int(round(base_y - ay)))
            adv = font_px if (len(tv) == 1 and tv in "，。、；：？！") else float(font.getlength(tv))
            cursor += adv + (font_px * 0.01 if len(tv) > 1 else 0)
            drawn += len(tv)
        y_cursor += line_h

    # 纸面级微小起伏（幅度比旧模拟小，保留逐字模型输出的笔形）
    amp = 0.55 + font_px / 80.0 * 0.25
    cell = 52
    gw, gh = max(3, W // cell + 2), max(3, H // cell + 2)
    r = np.random.default_rng(int(hashlib.sha256((str(seed) + "e").encode()).hexdigest()[:10], 16))
    dx = cv2.resize(r.uniform(-1, 1, (gh, gw)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC) * amp
    dy = cv2.resize(r.uniform(-1, 1, (gh, gw)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC) * amp
    gx, gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    alpha = cv2.remap(np.clip(alpha, 0, 1), gx + dx, gy + dy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    alpha = cv2.GaussianBlur(np.clip(alpha, 0, 1), (0, 0), 0.25)
    r2 = np.random.default_rng(int(hashlib.sha256((str(seed) + "g").encode()).hexdigest()[:10], 16))
    gran = cv2.GaussianBlur(r2.normal(1.0, 0.025, (H, W)).astype(np.float32), (0, 0), 1.0)
    alpha = np.clip(alpha * gran, 0, 1)

    bg = np.array(paper_bg, dtype=np.float32).reshape(1, 1, 3); inkc = np.array(ink, dtype=np.float32).reshape(1, 1, 3)
    rgb = np.clip(bg * (1 - alpha[..., None]) + inkc * alpha[..., None], 0, 255).astype(np.uint8)
    rgba = np.zeros((H, W, 4), dtype=np.uint8); rgba[..., :3] = np.array(ink, dtype=np.uint8); rgba[..., 3] = np.clip(alpha * 255, 0, 255).astype(np.uint8)
    return {"rgb": rgb, "rgba": rgba, "px_per_mm": px_per_mm, "width_px": W, "height_px": H,
            "line_count": sum(1 for l in lines if not l["blank"]), "char_count": drawn,
            "capacity_lines": max(1, int((H - margin - start_y) // line_h)),
            "margin_px": margin, "font_px": font_px, "line_h": line_h, "start_y": start_y}
