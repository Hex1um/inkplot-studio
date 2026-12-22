"""用微调后的 FontDiffuser 写一段中英/公式混排文段，并用「红→紫」表示落笔深浅。

v2 改进（2026-12-22）：
  - 汉字继续走微调 FontDiffuser；英文/数字/CJK 标点仍用回退手写字体；
  - 数学公式用 LaTeX 行内语法 `$...$`（matplotlib mathtext 渲染为墨迹掩码），支持分数、上下标、积分、求和、希腊字母等；
  - 防重复：同一个字多次出现时轮流使用不同「风格参考字」（多参考风格）+ 不同扩散种子 + 更强的旋转/错切/缩放/基线抖动；
  - 细笔画保护：墨迹 alpha 用 gamma 提亮、阈值降到 0.03，避免细横被阈值切掉出现断笔/空缺。

用法：
  python runtime/passage_writer.py --ckpt <...>/global_step_XXXX --style data/char_pairs_clean/images/g0101.png \
      --variants 3 --font-mm 7.0 --paper-w 200 --paper-h 128 \
      --text "见字如面……\n公式：$E = mc^2$，$\int x^2\,dx = \frac{1}{3}$" --out data/passage_demo
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from core import pressure as P  # noqa: E402

SIZE = 96
CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
MATH_GLYPH_RE = re.compile(r"[A-Za-z0-9α-ωΑ-Ω∞∑∏∫∂∇√±×÷≠≈≤≥∈∉⊂⊃∪∩→←↑↓↔⇒⇔°′″·^_+\-=()\[\]{}<>/|]")
CONTENT_FONTS_MATH = [
    r"C:\Windows\Fonts\cambria.ttc",
    r"C:\Windows\Fonts\seguisym.ttf",
    r"C:\Windows\Fonts\arial.ttf",
    r"C:\Windows\Fonts\simsun.ttc",
]
FALLBACK_HAND_FONT = str(ROOT / "assets" / "fonts" / "liguofu.ttf")
FALLBACK_LATIN_FONT = r"C:\Windows\Fonts\comic.ttf"
PUNCT = "，。、；：？！“”‘’（）【】《》—…·,.;:?!'\"()[]"
DEFAULT_EXTRA_STYLES = ["g0101", "g0103", "g0106", "g0110", "g0117", "g0120"]


def ttf_supports(font_path: str, ch: str) -> bool:
    try:
        f = ImageFont.truetype(font_path, 64)
        bb = f.getbbox(ch)
        if not bb or bb[2] <= bb[0] or bb[3] <= bb[1]:
            return False
        m = np.array(f.getmask(ch)); m2 = np.array(f.getmask("\ufffe"))
        if m.shape == m2.shape and m.size > 0 and np.array_equal(m, m2):
            return False
        return True
    except Exception:  # noqa: BLE001
        return False


def pick_content_font(ch: str) -> tuple[str, float] | None:
    cands = [r"C:\Windows\Fonts\simsun.ttc"] if CJK_RE.match(ch) else CONTENT_FONTS_MATH
    for f in cands:
        if not Path(f).exists():
            continue
        try:
            font = ImageFont.truetype(f, 96)
            bb = font.getbbox(ch)
            if bb and bb[2] > bb[0] and bb[3] > bb[1]:
                return f, 96.0
        except Exception:  # noqa: BLE001
            continue
    return None


def render_content(ch: str) -> np.ndarray | None:
    """把字符渲染成 128×128 白底黑字内容图（与 FontDiffuser 训练内容图一致）。"""
    picked = pick_content_font(ch)
    if picked is None:
        return None
    fpath, _ = picked
    font = ImageFont.truetype(fpath, 96)
    im = Image.new("RGB", (128, 128), "white")
    d = ImageDraw.Draw(im)
    bb = font.getbbox(ch)
    w, h = bb[2] - bb[0], bb[3] - bb[1]
    if w <= 0 or h <= 0:
        return None
    if not CJK_RE.match(ch):
        scale = min(1.0, 92.0 / max(w, h))
        if scale < 0.999:
            font = ImageFont.truetype(fpath, max(8, int(96 * scale)))
            bb = font.getbbox(ch); w, h = bb[2] - bb[0], bb[3] - bb[1]
    d.text(((128 - w) / 2 - bb[0], (128 - h) / 2 - bb[1]), ch, font=font, fill=(0, 0, 0))
    return np.array(im)


def render_word_content(word: str, box: int = 88, font_path: str = r"C:\Windows\Fonts\cambria.ttc") -> np.ndarray:
    """英文单词 → 印刷体白底黑字 96×96 内容图（与 data/en_math_dataset 的训练内容图一致）。"""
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


def render_latex_content_96(expr: str, box: int = 88) -> np.ndarray | None:
    """LaTeX 公式 → 印刷体(STIX)白底黑字 96×96 内容图（与 en_math_dataset_v2 训练内容图一致），供公式扩散模型使用。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib as mpl
    mpl.rcParams["mathtext.fontset"] = "stix"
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
        sub = alpha[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        hh, ww = sub.shape
        scale = box / max(hh, ww)
        nw, nh = max(1, int(round(ww * scale))), max(1, int(round(hh * scale)))
        sub_r = cv2.resize(sub, (nw, nh), interpolation=cv2.INTER_AREA)
        out = np.zeros((SIZE, SIZE), dtype=np.float32)
        ox, oy = (SIZE - nw) // 2, (SIZE - nh) // 2
        out[oy:oy + nh, ox:ox + nw] = sub_r
        val = 255.0 - np.clip(out, 0, 1) * 225.0
        return cv2.cvtColor(np.clip(val, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    except Exception as exc:  # noqa: BLE001
        print("[latex-content] fail", expr, exc)
        return None


# ---------------- LaTeX (matplotlib mathtext) ----------------
_MPL_READY = False


def _init_mpl() -> None:
    global _MPL_READY
    if _MPL_READY:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib as mpl
    mpl.rcParams["mathtext.fontset"] = "custom"
    mpl.rcParams["mathtext.rm"] = "Comic Sans MS"
    mpl.rcParams["mathtext.sf"] = "Comic Sans MS"
    mpl.rcParams["mathtext.it"] = "Cambria:italic"
    mpl.rcParams["mathtext.bf"] = "Comic Sans MS:bold"
    mpl.rcParams["mathtext.cal"] = "Cambria:italic"
    mpl.rcParams["mathtext.fallback"] = "stixsans"
    mpl.rcParams["text.usetex"] = False
    _MPL_READY = True


_LATEX_CACHE: dict[tuple[str, int], np.ndarray | None] = {}


def latex_alpha(expr: str, target_h_px: int) -> np.ndarray | None:
    """把 LaTeX 公式渲染成墨迹 alpha(0..1) 数组（已裁掉空白），失败返回 None。"""
    key = (expr, int(target_h_px))
    if key in _LATEX_CACHE:
        return _LATEX_CACHE[key]
    _init_mpl()
    try:
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        dpi = 200
        fig = Figure(figsize=(14, 3), dpi=dpi, facecolor="white")
        canvas = FigureCanvasAgg(fig)
        fig.text(0.005, 0.5, f"${expr}$", fontsize=48, color="black", va="center", ha="left")
        canvas.draw()
        w, h = canvas.get_width_height()
        buf = np.frombuffer(canvas.buffer_rgba(), dtype=np.uint8).reshape(h, w, 4)[..., 0].astype(np.float32)
        alpha = np.clip((255.0 - buf) / 235.0, 0.0, 1.0)
        alpha[alpha < 0.04] = 0.0
        ys, xs = np.where(alpha > 0.05)
        if len(xs) == 0:
            _LATEX_CACHE[key] = None; return None
        crop = alpha[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        ch, cw = crop.shape
        scale = target_h_px / max(1, ch)
        nw, nh = max(1, int(round(cw * scale))), max(1, int(round(ch * scale)))
        out = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
        out = np.clip(out * 1.25, 0.0, 1.0)
        _LATEX_CACHE[key] = out
        return out
    except Exception as exc:  # noqa: BLE001
        print(f"[latex] render failed for {expr!r}: {exc}")
        _LATEX_CACHE[key] = None
        return None


def _shape_vec(img: np.ndarray) -> np.ndarray:
    """把字形图缩到 24×24、模糊、减均值并归一化，用于候选字形与内容字形的形状相关性评分。"""
    x = cv2.resize(img.astype(np.float32), (24, 24), interpolation=cv2.INTER_AREA)
    x = cv2.GaussianBlur(x, (0, 0), 1.5)
    x = x - x.mean()
    n = float(np.linalg.norm(x)) + 1e-6
    return (x / n).reshape(-1)


class Diffuser:
    def __init__(self, repo: Path, ckpt: Path, style_path: Path | list[Path], device: str = "cuda:0",
                 steps: int = 20, guidance: float = 7.5, seed: int = 2026, variants: int = 3,
                 extra_styles: list[Path] | None = None, en_style_paths: list[Path] | None = None):
        import torch
        import torchvision.transforms as T
        self.torch = torch
        self.device = device
        self.steps = steps
        self.guidance = guidance
        self.seed = seed
        self.variants = max(1, int(variants))
        sys.path.insert(0, str(repo))
        self.old_cwd = os.getcwd()
        os.chdir(repo)
        from sample import load_fontdiffuer_pipeline
        sys.path.insert(0, str(ROOT / "runtime"))
        from fontdiffuser_runner import make_args as _mk
        self.ns = _mk(ckpt, steps, guidance, device)
        self.pipe = load_fontdiffuer_pipeline(self.ns)
        self.tf = T.Compose([T.Resize((96, 96), interpolation=T.InterpolationMode.BILINEAR),
                             T.ToTensor(), T.Normalize([0.5] * 3, [0.5] * 3)])
        styles = (style_path if isinstance(style_path, list) else [style_path]) + list(extra_styles or [])
        self.style_paths = []
        self.style_tensors = []
        for sp in styles:
            if Path(sp).exists() and Path(sp) not in self.style_paths:
                self.style_paths.append(Path(sp))
                self.style_tensors.append(self.tf(Image.open(sp).convert("RGB"))[None].to(device))
        if not self.style_tensors:
            raise SystemExit("没有可用的风格参考图")
        self.style_t = self.style_tensors[0]
        self.best_of = 1
        self.en_style_tensors = []
        for sp in (en_style_paths or []):
            if Path(sp).exists():
                self.en_style_tensors.append(self.tf(Image.open(sp).convert("RGB"))[None].to(device))
        self.cache: dict[tuple, np.ndarray | None] = {}
        self.logs: dict[str, dict] = {}

    def close(self):
        os.chdir(self.old_cwd)

    def glyph_alpha(self, ch: str, variant: int = 0, pool: str = "cjk") -> np.ndarray | None:
        """生成单字 96×96 墨迹 alpha；variant 轮换风格参考字 + 扩散种子；pool='en' 用英文词/字母风格参考。"""
        variant = int(variant) % self.variants
        use_en = (pool == "en" and len(self.en_style_tensors) > 0)
        key = (ch, variant, "en" if use_en else "cjk")
        if key in self.cache:
            return self.cache[key]
        content = render_content(ch)
        if content is None:
            self.cache[key] = None
            return None
        torch = self.torch
        ct = self.tf(Image.fromarray(content))[None].to(self.device)
        pool_t = self.en_style_tensors if use_en else self.style_tensors
        style_t = pool_t[variant % len(pool_t)]
        # 内容字形参考（印刷体 96×96 灰度），用于 best-of 候选挑选：选与目标字形最接近、最不易断笔/写错的候选
        cg = cv2.cvtColor(cv2.resize(content, (SIZE, SIZE), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
        cvec = _shape_vec(255.0 - cg.astype(np.float32))
        t0 = time.time(); best = None; best_sc = -1e9; n_gen = max(1, int(getattr(self, "best_of", 1)))
        for k in range(n_gen):
            torch.manual_seed(self.seed + (ord(ch) % 9973) + variant * 7919 + k * 104729)
            with torch.no_grad():
                images = self.pipe.generate(content_images=ct, style_images=style_t, batch_size=1, order=self.ns.order,
                                            num_inference_step=self.steps,
                                            content_encoder_downsample_size=self.ns.content_encoder_downsample_size,
                                            t_start=self.ns.t_start, t_end=self.ns.t_end, dm_size=self.ns.content_image_size,
                                            algorithm_type=self.ns.algorithm_type, skip_type=self.ns.skip_type, method=self.ns.method,
                                            correcting_x0_fn=self.ns.correcting_x0_fn)
            img = images[0].resize((SIZE, SIZE))
            arr = np.array(img.convert("L")).astype(np.float32)
            alpha = np.clip((255.0 - arr) / 205.0, 0.0, 1.0) ** 0.80
            alpha[alpha < 0.03] = 0.0
            frac = float((alpha > 0.3).mean())
            if frac < 0.004:
                continue
            sc = float(np.dot(_shape_vec(alpha * 255.0), cvec))
            if sc > best_sc:
                best_sc, best = sc, alpha
        self.logs[f"{ch}#{variant}"] = {"seconds": round(time.time() - t0, 2), "best_of": n_gen, "score": round(best_sc, 3),
                                        "engine": "fontdiffuser_v7"}
        if best is None:
            self.cache[key] = None
            return None
        self.cache[key] = best
        return best


    def word_alpha(self, word: str, variant: int = 0) -> np.ndarray | None:
        """用英文/公式模型生成整词手写 alpha（内容图=印刷体单词 96×96，与 en_math_dataset 一致）。"""
        variant = int(variant) % max(1, self.variants)
        key = ("word", word, variant)
        if key in self.cache:
            return self.cache[key]
        content = render_word_content(word)
        torch = self.torch
        ct = self.tf(Image.fromarray(cv2.cvtColor(content, cv2.COLOR_BGR2RGB)))[None].to(self.device)
        style_t = self.style_tensors[variant % len(self.style_tensors)]
        torch.manual_seed(self.seed + sum(ord(c) for c in word) + variant * 7919)
        with torch.no_grad():
            images = self.pipe.generate(content_images=ct, style_images=style_t, batch_size=1, order=self.ns.order,
                                        num_inference_step=self.steps,
                                        content_encoder_downsample_size=self.ns.content_encoder_downsample_size,
                                        t_start=self.ns.t_start, t_end=self.ns.t_end, dm_size=self.ns.content_image_size,
                                        algorithm_type=self.ns.algorithm_type, skip_type=self.ns.skip_type, method=self.ns.method,
                                        correcting_x0_fn=self.ns.correcting_x0_fn)
        arr = np.array(images[0].resize((SIZE, SIZE)).convert("L")).astype(np.float32)
        alpha = np.clip((255.0 - arr) / 205.0, 0.0, 1.0) ** 0.80
        alpha[alpha < 0.03] = 0.0
        frac = float((alpha > 0.3).mean())
        self.logs[f"word:{word}#{variant}"] = {"ink_frac": round(frac, 4), "engine": "en_math_model"}
        if frac < 0.004:
            self.cache[key] = None; return None
        self.cache[key] = alpha
        return alpha


    def image_alpha(self, content_bgr: np.ndarray, key: str, variant: int = 0) -> np.ndarray | None:
        """通用：给定 96×96 白底黑字内容图，用本模型生成 96×96 手写 alpha（英文单字/公式共用）。"""
        variant = int(variant) % max(1, self.variants)
        ck = ("img", key, variant)
        if ck in self.cache:
            return self.cache[ck]
        torch = self.torch
        pil = Image.fromarray(cv2.cvtColor(content_bgr, cv2.COLOR_BGR2RGB))
        ct = self.tf(pil)[None].to(self.device)
        style_t = self.style_tensors[variant % len(self.style_tensors)]
        torch.manual_seed(self.seed + sum(ord(c) for c in key) + variant * 7919)
        with torch.no_grad():
            images = self.pipe.generate(content_images=ct, style_images=style_t, batch_size=1, order=self.ns.order,
                                        num_inference_step=self.steps,
                                        content_encoder_downsample_size=self.ns.content_encoder_downsample_size,
                                        t_start=self.ns.t_start, t_end=self.ns.t_end, dm_size=self.ns.content_image_size,
                                        algorithm_type=self.ns.algorithm_type, skip_type=self.ns.skip_type, method=self.ns.method,
                                        correcting_x0_fn=self.ns.correcting_x0_fn)
        arr = np.array(images[0].resize((SIZE, SIZE)).convert("L")).astype(np.float32)
        alpha = np.clip((255.0 - arr) / 205.0, 0.0, 1.0) ** 0.80
        alpha[alpha < 0.03] = 0.0
        frac = float((alpha > 0.3).mean())
        self.logs[f"{key}#{variant}"] = {"ink_frac": round(frac, 4), "engine": "en_math_v2"}
        if frac < 0.004:
            self.cache[ck] = None; return None
        self.cache[ck] = alpha
        return alpha


def ttf_alpha(ch: str, px: int, font_path: str) -> np.ndarray:
    font = ImageFont.truetype(font_path, max(10, px))
    bb = font.getbbox(ch)
    w, h = max(1, bb[2] - bb[0]), max(1, bb[3] - bb[1])
    im = Image.new("L", (w + 8, h + 8), 255)
    ImageDraw.Draw(im).text((4 - bb[0], 4 - bb[1]), ch, font=font, fill=20)
    arr = 255.0 - np.array(im).astype(np.float32)
    return np.clip(arr / 225.0, 0.0, 1.0)


def char_advance(ch: str, font_px: float) -> float:
    if ch == " ":
        return font_px * 0.34
    if CJK_RE.match(ch):
        return font_px * 1.03
    if ch in "，。、；：？！":
        return font_px * 0.62
    if ch in "ilI.,:;'!|":
        return font_px * 0.36
    if ch in "mwMW@":
        return font_px * 0.82
    if MATH_GLYPH_RE.match(ch):
        return font_px * 0.62
    return font_px * 0.55


def _trim_alpha(a: np.ndarray) -> np.ndarray | None:
    ys, xs = np.where(a > 0.08)
    if len(xs) < 10:
        return None
    return a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def _flush_buf(buf: str, font_px: float, toks: list[dict], gen_en) -> None:
    i = 0
    while i < len(buf):
        m = re.match(r"[A-Za-z][A-Za-z'\-]*[A-Za-z]|[A-Za-z]{2,}", buf[i:])
        if m and gen_en is not None:
            word = m.group(0)
            raw = gen_en.word_alpha(word, 0)
            a = _trim_alpha(raw) if raw is not None else None
            if a is not None:
                th = font_px * 1.06
                w = a.shape[1] * (th / a.shape[0]) + font_px * 0.16
                toks.append({"type": "word", "text": word, "alpha0": a, "h": th, "w": w})
                i += len(word); continue
        c = buf[i]
        toks.append({"type": "char", "ch": c, "w": char_advance(c, font_px)})
        i += 1


def tokenize_paragraph(para: str, font_px: float, gen_en=None) -> list[dict]:
    toks: list[dict] = []
    i = 0; buf = ""
    while i < len(para):
        if para[i] == "$":
            j = para.find("$", i + 1)
            if j > i + 1:
                if buf:
                    _flush_buf(buf, font_px, toks, gen_en); buf = ""
                expr = para[i + 1:j].strip()
                a = latex_alpha(expr, int(round(font_px * 1.42)))
                if a is not None:
                    toks.append({"type": "latex", "expr": expr, "alpha": a, "w": a.shape[1] + font_px * 0.26})
                else:
                    for c in expr:
                        toks.append({"type": "char", "ch": c, "w": char_advance(c, font_px)})
                i = j + 1; continue
        buf += para[i]; i += 1
    if buf:
        _flush_buf(buf, font_px, toks, gen_en)
    return toks


def wrap_tokens(text: str, font_px: float, max_w: float, gen_en=None) -> list[list[dict]]:
    lines: list[list[dict]] = []
    for para in text.split("\n"):
        cur: list[dict] = []; w = 0.0
        for t in tokenize_paragraph(para, font_px, gen_en):
            if w + t["w"] > max_w and cur:
                lines.append(cur); cur = []; w = 0.0
                if t["type"] == "char" and t["ch"] == " ":
                    continue
            cur.append(t); w += t["w"]
        lines.append(cur)
    return lines


def paste_alpha(page: np.ndarray, tile: np.ndarray, x: int, y: int, opacity: float = 1.0) -> None:
    h, w = tile.shape[:2]
    H, W = page.shape
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(W, x + w), min(H, y + h)
    if x1 <= x0 or y1 <= y0:
        return
    sub = tile[y0 - y:y1 - y, x0 - x:x1 - x] * opacity
    page[y0:y1, x0:x1] = np.maximum(page[y0:y1, x0:x1], sub)


LATIN_DESCENDERS = set("gpqy")
LATIN_ASCENDERS = set("bdfhklti")


def latin_metrics(ch: str, font_px: float) -> tuple[float, float]:
    """英文小写字母的墨迹 bbox 总高度(px)与基线下方下沉量(em 系数)。

    - x-height 字母 (a c e m n o r s u v w x z)：总高 ≈ 0.68em，底边齐基线；
    - 上伸字母 (b d f h k l t i)：总高 ≈ 0.92em，底边齐基线；
    - 下伸字母 (g p q y)：总高 ≈ 0.95em（x-height 0.70 + 下沉 0.25em），底边低于基线 0.25em；
    - j：含点且下伸，总高 ≈ 1.10em，底边低于基线 0.26em；
    - 大写/数字：总高 ≈ 0.95em，底边齐基线。
    """
    if ch == "j":
        return font_px * 1.10, 0.26
    if ch in LATIN_DESCENDERS:
        return font_px * 0.95, 0.25
    if ch in LATIN_ASCENDERS:
        return font_px * 0.92, 0.0
    if ch.islower():
        return font_px * 0.68, 0.0
    return font_px * 0.95, 0.0


def compose(text: str, gen: Diffuser, paper_w_mm: float = 200.0, paper_h_mm: float = 128.0, dpi: int = 200,
            font_mm: float = 7.0, margin_mm: float = 12.0, line_spacing: float = 1.85,
            paragraph_gap: float = 0.6, seed: int = 1, use_model: bool = True, variants: int = 3, gen_en=None) -> dict:
    px_per_mm = dpi / 25.4
    W, H = int(round(paper_w_mm * px_per_mm)), int(round(paper_h_mm * px_per_mm))
    margin = margin_mm * px_per_mm; font_px = font_mm * px_per_mm; line_h = font_px * line_spacing
    max_w = W - 2 * margin
    start_y = margin + font_px * 1.0
    lines = wrap_tokens(text, font_px, max_w, gen_en=gen_en)
    page = np.zeros((H, W), dtype=np.float32)
    rng = np.random.default_rng(seed)
    y = start_y; drawn = 0; meta = []; occurrences: dict[str, int] = {}
    for line in lines:
        if not line:
            y += line_h * paragraph_gap; continue
        x = margin
        phase = rng.uniform(0, 6.28)
        for t in line:
            if t["type"] == "word":
                word = t["text"]
                occ_w = occurrences.get("word:" + word, 0); occurrences["word:" + word] = occ_w + 1
                a = None
                if gen_en is not None:
                    raw = gen_en.word_alpha(word, occ_w % max(1, gen_en.variants))
                    if raw is None and occ_w > 0:
                        raw = gen_en.word_alpha(word, 0)
                    a = _trim_alpha(raw) if raw is not None else None
                if a is None:
                    for c in word:
                        cadv = char_advance(c, font_px)
                        a1 = ttf_alpha(c, int(round(font_px * 1.32)), FALLBACK_LATIN_FONT if Path(FALLBACK_LATIN_FONT).exists() else r"C:\Windows\Fonts\cambria.ttc")
                        paste_alpha(page, a1, int(x + (cadv - a1.shape[1]) / 2), int(y - a1.shape[0] * 0.86))
                        x += cadv; drawn += 1
                    continue
                th = font_px * 1.06 * (1.0 + float(rng.normal(0, 0.035 if occ_w == 0 else 0.06)))
                scale = th / a.shape[0]
                nw, nh = max(1, int(round(a.shape[1] * scale))), max(1, int(round(th)))
                a_r = cv2.resize(a, (nw, nh), interpolation=cv2.INTER_AREA)
                a_r = np.clip(a_r * 1.30, 0.0, 1.0)
                rot = float(rng.normal(0, 1.4 if occ_w == 0 else 3.0))
                if abs(rot) > 0.15:
                    pad = int(max(nw, nh) * 0.15) + 2
                    a_pad = cv2.copyMakeBorder(a_r, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
                    M = cv2.getRotationMatrix2D((a_pad.shape[1] / 2, a_pad.shape[0] / 2), rot, 1.0)
                    a_r = cv2.warpAffine(a_pad, M, (a_pad.shape[1], a_pad.shape[0]), flags=cv2.INTER_LINEAR, borderValue=0)
                    ys2, xs2 = np.where(a_r > 0.08)
                    if len(xs2):
                        a_r = a_r[ys2.min():ys2.max() + 1, xs2.min():xs2.max() + 1]
                th2, tw2 = a_r.shape
                wob = font_px * 0.02 * np.sin((x / px_per_mm) / 6.0 + phase)
                ty = int(round(y - th2 * 0.90 + wob + rng.normal(0, font_px * (0.012 if occ_w == 0 else 0.03))))
                paste_alpha(page, a_r, int(round(x + font_px * 0.05)), ty)
                meta.append({"type": "word", "text": word, "engine": "en_math_model",
                             "variant": occ_w % max(1, getattr(gen_en, "variants", 1)), "occurrence": occ_w})
                x += tw2 + font_px * 0.14; drawn += 1
                continue
            if t["type"] == "latex":
                expr = t["expr"]
                occ_l = occurrences.get("latex:" + expr, 0); occurrences["latex:" + expr] = occ_l + 1
                used_model = False
                if gen_en is not None and getattr(gen_en, "latex_model", False):
                    cont = render_latex_content_96(expr)
                    if cont is not None:
                        raw = gen_en.image_alpha(cont, "latex:" + expr, occ_l % max(1, gen_en.variants))
                        a_m = _trim_alpha(raw) if raw is not None else None
                        if a_m is not None:
                            # 公式高度≈1.75em；太宽时按可用宽度缩小
                            th = font_px * 1.75
                            sc = th / a_m.shape[0]
                            nw, nh = max(1, int(round(a_m.shape[1] * sc))), max(1, int(round(th)))
                            if nw > max_w * 0.5:
                                sc2 = (max_w * 0.5) / max(1, nw)
                                nw, nh = max(1, int(round(nw * sc2))), max(1, int(round(nh * sc2)))
                            a_r = cv2.resize(a_m, (nw, nh), interpolation=cv2.INTER_AREA)
                            a_r = np.clip(a_r * 1.30, 0.0, 1.0)
                            tx = int(round(x + font_px * 0.1)); ty = int(round(y - nh * 0.97 + rng.normal(0, font_px * 0.02)))
                            paste_alpha(page, a_r, tx, ty)
                            meta.append({"type": "latex", "expr": expr, "engine": "en_math_v2", "variant": occ_l % max(1, gen_en.variants)})
                            x += nw + font_px * 0.32; drawn += 1
                            used_model = True
                if used_model:
                    continue
                a = t["alpha"]; th, tw = a.shape
                if abs(rot := float(rng.normal(0, 0.9))) > 0.15:
                    M = cv2.getRotationMatrix2D((tw / 2, th / 2), rot, 1.0)
                    a = cv2.warpAffine(a, M, (tw, th), flags=cv2.INTER_LINEAR, borderValue=0)
                tx = int(round(x + font_px * 0.08)); ty = int(round(y - font_px * 1.08 + rng.normal(0, font_px * 0.02)))
                paste_alpha(page, a, tx, ty)
                meta.append({"type": "latex", "expr": expr, "engine": "latex_mathtext"})
                x += t["w"]; drawn += 1
                continue
            ch = t["ch"]; adv = t["w"]
            if ch == " ":
                x += adv; continue
            occ = occurrences.get(ch, 0); occurrences[ch] = occ + 1
            variant_used = -1; tile = None; engine = None
            is_cjk = bool(CJK_RE.match(ch))
            is_latin = (not is_cjk) and bool(re.match(r"[A-Za-z0-9]", ch))
            if use_model and (is_cjk or is_latin):
                tgen = gen
                nvar = max(1, int(getattr(tgen, "variants", variants)))
                variant_used = occ % nvar
                pool = "en" if is_latin else "cjk"
                a = tgen.glyph_alpha(ch, variant_used, pool=pool)
                if a is None and variant_used != 0:
                    variant_used = 0; a = tgen.glyph_alpha(ch, 0, pool=pool)
                if a is not None:
                    if is_cjk:
                        sc = 1.12 * (1.0 + float(rng.normal(0, 0.03 if occ == 0 else 0.07)))
                        target = int(round(font_px * sc))
                        a_big = cv2.resize(a, (target, target), interpolation=cv2.INTER_AREA)
                        a_big = np.clip(a_big * 1.45, 0.0, 1.0)
                        # 轻微闭运算 + 膨胀，桥接细笔断口（针对「裂字」）
                        k3 = np.ones((3, 3), np.uint8)
                        a_big = cv2.morphologyEx(a_big, cv2.MORPH_CLOSE, k3)
                        a_big = cv2.dilate(a_big, np.ones((2, 2), np.uint8)) * 0.92
                        a_big = np.clip(a_big, 0.0, 1.0)
                        rot = float(rng.normal(0, 1.6 if occ == 0 else 4.2))
                        shear = float(rng.normal(0, 0.03 if occ == 0 else 0.085))
                        M = cv2.getRotationMatrix2D((target / 2, target / 2), rot, 1.0)
                        M[0, 1] += shear; M[1, 0] -= shear * 0.45
                        a_big = cv2.warpAffine(a_big, M, (target, target), flags=cv2.INTER_LINEAR, borderValue=0)
                        tile = a_big; engine = "fontdiffuser_v3"
                    else:
                        # 英文/数字：模型输出 96×96 字母 → 裁 bbox → 按字号缩放，比例间距
                        a_trim = _trim_alpha(a)
                        if a_trim is not None:
                            th_base, desc = latin_metrics(ch, font_px)
                            th = th_base * (1.0 + float(rng.normal(0, 0.04 if occ == 0 else 0.07)))
                            sc = th / a_trim.shape[0]
                            nw, nh = max(1, int(round(a_trim.shape[1] * sc))), max(1, int(round(th)))
                            a_r = cv2.resize(a_trim, (nw, nh), interpolation=cv2.INTER_AREA)
                            a_r = np.clip(a_r * 1.45, 0.0, 1.0)
                            a_r = cv2.morphologyEx(a_r, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
                            a_r = np.clip(cv2.dilate(a_r, np.ones((2, 2), np.uint8)) * 0.92, 0.0, 1.0)
                            rot = float(rng.normal(0, 2.0 if occ == 0 else 4.5))
                            if abs(rot) > 0.15:
                                pad = int(max(nw, nh) * 0.18) + 2
                                a_p = cv2.copyMakeBorder(a_r, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
                                M = cv2.getRotationMatrix2D((a_p.shape[1] / 2, a_p.shape[0] / 2), rot, 1.0)
                                a_r = cv2.warpAffine(a_p, M, (a_p.shape[1], a_p.shape[0]), flags=cv2.INTER_LINEAR, borderValue=0)
                                ys2, xs2 = np.where(a_r > 0.08)
                                if len(xs2):
                                    a_r = a_r[ys2.min():ys2.max() + 1, xs2.min():xs2.max() + 1]
                            tile = a_r; engine = "fontdiffuser_v7"
                            # 英文用比例宽度；小写按 x-height 缩放并底边对齐基线
                            th2, tw2 = tile.shape
                            wob = font_px * 0.018 * np.sin((x / px_per_mm) / 6.0 + phase)
                            baseline = y + 0.13 * font_px * 0.95 + desc * font_px
                            ty = int(round(baseline - th2 + wob + rng.normal(0, font_px * (0.012 if occ == 0 else 0.03))))
                            paste_alpha(page, tile, int(round(x + (adv - tw2) / 2.0)), ty)
                            meta.append({"type": "char", "char": ch, "engine": engine, "variant": variant_used, "occurrence": occ, "adv_mm": round(adv / px_per_mm, 2)})
                            x += adv; drawn += 1
                            continue
            if tile is None:
                if CJK_RE.match(ch):
                    fpath = r"C:\Windows\Fonts\simkai.ttf" if ch in PUNCT else FALLBACK_HAND_FONT
                else:
                    cjk_punct = "，。、；：？！“”‘’（）【】《》—…·"
                    if ch in cjk_punct:
                        fpath = r"C:\Windows\Fonts\simkai.ttf"
                    elif ch.isascii() and (ch.isalnum() or ch in ".,;:?!'\"()[]{}+-*/=<>%&@#"):
                        fpath = FALLBACK_LATIN_FONT if Path(FALLBACK_LATIN_FONT).exists() else r"C:\Windows\Fonts\cambria.ttc"
                    else:
                        fpath = r"C:\Windows\Fonts\cambriai.ttf"
                if not ttf_supports(fpath, ch):
                    cands = [r"C:\Windows\Fonts\comic.ttf", r"C:\Windows\Fonts\Inkfree.ttf", r"C:\Windows\Fonts\cambriai.ttf",
                             r"C:\Windows\Fonts\cambria.ttc", r"C:\Windows\Fonts\seguisym.ttf", r"C:\Windows\Fonts\simkai.ttf",
                             FALLBACK_HAND_FONT] if not CJK_RE.match(ch) else [FALLBACK_HAND_FONT, r"C:\Windows\Fonts\simkai.ttf"]
                    for cand in cands:
                        if Path(cand).exists() and ttf_supports(cand, ch):
                            fpath = cand; break
                px = int(round(font_px * (1.04 if CJK_RE.match(ch) else 1.32)))
                a = ttf_alpha(ch, px, fpath)
                if a.size == 0:
                    x += adv; continue
                if not CJK_RE.match(ch) and ch not in PUNCT:
                    rot = float(rng.normal(0, 1.8 if occ == 0 else 4.2))
                    if abs(rot) > 0.15:
                        hh, ww = a.shape[:2]
                        M = cv2.getRotationMatrix2D((ww / 2, hh / 2), rot, 1.0)
                        a = cv2.warpAffine(a, M, (ww, hh), flags=cv2.INTER_LINEAR, borderValue=0)
                tile = a; engine = "ttf_fallback"
            th, tw = tile.shape
            tx = int(round(x + (adv - tw) / 2.0)) if not CJK_RE.match(ch) else int(round(x - (tw - font_px) / 2.0))
            wob = font_px * 0.02 * np.sin((x / px_per_mm) / 6.0 + phase)
            ty = int(round(y - th * 0.86 + wob + rng.normal(0, font_px * (0.012 if occ == 0 else 0.035))))
            paste_alpha(page, tile, tx, ty)
            meta.append({"type": "char", "char": ch, "engine": engine, "variant": variant_used, "occurrence": occ, "adv_mm": round(adv / px_per_mm, 2)})
            x += adv; drawn += 1
        y += line_h
        if y > H - margin:
            raise SystemExit("文本超出纸张范围，请缩短文段或减小字号")
    amp = 0.45
    gw, gh = max(3, W // 70 + 2), max(3, H // 70 + 2)
    dx = cv2.resize(rng.uniform(-1, 1, (gh, gw)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC) * amp
    dy = cv2.resize(rng.uniform(-1, 1, (gh, gw)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC) * amp
    gx, gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    page = cv2.remap(page, gx + dx, gy + dy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return {"alpha": np.clip(page, 0, 1), "px_per_mm": px_per_mm, "W": W, "H": H, "drawn": drawn,
            "chars_meta": meta, "paper_w_mm": paper_w_mm, "paper_h_mm": paper_h_mm}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", required=True, help="文段；\\n 表示换行；行内数学公式用 $...$ LaTeX")
    ap.add_argument("--ckpt", default="", help="FontDiffuser 权重目录（微调后的 global_step_N 或官方 ckpt）")
    ap.add_argument("--style", required=True, help="主风格参考字图")
    ap.add_argument("--style-extra", nargs="*", default=None, help="额外风格参考字图（用于同字多变体）；默认自动取 data/char_pairs_clean/images 中的多张真实字")
    ap.add_argument("--out", default=str(ROOT / "data" / "passage_demo"))
    ap.add_argument("--repo", default=str(ROOT / "research" / "FontDiffuser"))
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--guidance", type=float, default=7.5)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--dpi", type=int, default=200)
    ap.add_argument("--paper-w", type=float, default=200.0)
    ap.add_argument("--paper-h", type=float, default=128.0)
    ap.add_argument("--font-mm", type=float, default=7.0)
    ap.add_argument("--no-model", action="store_true", help="只用 TTF 回退（调试排版/着色）")
    ap.add_argument("--variants", type=int, default=3, help="每个字生成的形态变体数（轮换风格参考+种子）")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--best-of", type=int, default=2, help="每个字形生成 N 个候选，按与内容字形形状相关性选最佳（默认 2，1 为关闭）")
    ap.add_argument("--en-ckpt", default="", help="英文/公式扩散模型权重目录（留空则英文走回退手写字体）")
    args = ap.parse_args()
    text = args.text.replace("\\n", "\n")
    out = Path(args.out)
    if not out.is_absolute():
        out = (ROOT / out)
    out = out.resolve(); out.mkdir(parents=True, exist_ok=True)
    repo = Path(args.repo).resolve()
    ckpt = Path(args.ckpt).resolve() if args.ckpt else repo / "ckpt"
    if args.style_extra:
        extra = [Path(x) for x in args.style_extra]
    else:
        extra = []
        # 中文变体优先用「中文手写真实字」风格参考（避免数学符号/英文参考带偏汉字）：
        # 顺序 yolo 汉字目标 -> 稿纸页汉字 -> 笔记真实字块
        for ds in ("train", "test"):
            d = ROOT / "data" / "yolo_chars_dataset" / ds / "TargetImage" / "writer0"
            for sid in ("zh_005", "zh_015", "zh_030", "zh_040", "zh_050", "zh_060"):
                pth = d / f"writer0+{sid}.jpg"
                if pth.exists() and pth not in extra:
                    extra.append(pth)
        for ds in ("train", "test"):
            d = ROOT / "data" / "he_yolo_chars" / ds / "TargetImage" / "writer0"
            if d.exists():
                for pth in sorted(d.glob("*.jpg"))[:6]:
                    if pth not in extra:
                        extra.append(pth)
        note_dir = ROOT / "data" / "style_refs_notes" / "pick"
        for pth in sorted(note_dir.glob("ref_*.png"))[:4]:
            if pth not in extra:
                extra.append(pth)
    t0 = time.time()
    gen = None; gen_en = None
    if not args.no_model:
        en_refs = []
        for ds in ("train", "test"):
            d2 = ROOT / "data" / "eng_words_dataset" / ds / "TargetImage" / "writer0"
            if d2.exists():
                for pth in sorted(d2.glob("*.jpg"))[:6]:
                    if pth not in en_refs:
                        en_refs.append(pth)
            d1 = ROOT / "data" / "yolo_chars_dataset" / ds / "TargetImage" / "writer0"
            for sid in ("en_001", "en_004", "en_007", "en_010", "en_013", "en_016", "en_019", "en_022"):
                pth = d1 / f"writer0+{sid}.jpg"
                if pth.exists() and pth not in en_refs:
                    en_refs.append(pth)
        gen = Diffuser(repo, ckpt, Path(args.style), device=args.device, steps=args.steps, guidance=args.guidance,
                       seed=args.seed, variants=args.variants, extra_styles=extra, en_style_paths=en_refs)
        gen.best_of = max(1, int(args.best_of))
        if args.en_ckpt:
            en_ckpt = Path(args.en_ckpt)
            if not en_ckpt.is_absolute():
                en_ckpt = ROOT / en_ckpt
            fstyles = []
            for ds in ("train", "test"):
                d = ROOT / "data" / "eng_words_dataset" / ds / "TargetImage" / "writer0"
                if d.exists():
                    for pth in sorted(d.glob("*.jpg"))[:10]:
                        if pth not in fstyles:
                            fstyles.append(pth)
            fstyles = fstyles or [Path(args.style)]
            gen_en = Diffuser(repo, en_ckpt, fstyles[0], device=args.device, steps=args.steps, guidance=args.guidance,
                              seed=args.seed + 17, variants=max(1, min(args.variants, len(fstyles))), extra_styles=fstyles[1:])
            gen_en.latex_model = ("formula" in str(en_ckpt).lower())
    try:
        res = compose(text, gen, paper_w_mm=args.paper_w, paper_h_mm=args.paper_h, dpi=args.dpi,
                      font_mm=args.font_mm, seed=args.seed, use_model=not args.no_model, variants=args.variants, gen_en=gen_en)
    finally:
        if gen is not None:
            gen.close()
        if gen_en is not None:
            gen_en.close()
    alpha = res["alpha"]
    rgb, p = P.colorize(alpha)
    cv2.imwrite(str(out / "passage_pressure.png"), rgb[:, :, ::-1], [int(cv2.IMWRITE_PNG_COMPRESSION), 3])
    legend = P.legend_image(width=min(1200, rgb.shape[1]))
    comp = np.full((rgb.shape[0] + legend.shape[0] + 8, rgb.shape[1], 3), 255, np.uint8)
    comp[:rgb.shape[0], :, :] = rgb[:, :, ::-1]
    comp[rgb.shape[0] + 8:, :legend.shape[1]] = legend
    cv2.imwrite(str(out / "passage_with_legend.png"), comp, [int(cv2.IMWRITE_PNG_COMPRESSION), 3])
    (out / "passage_pressure.svg").write_text(P.to_svg(alpha, p, res["paper_w_mm"], res["paper_h_mm"]), encoding="utf-8")
    ink_png = 255 - np.clip(alpha, 0, 1) * 225
    cv2.imwrite(str(out / "ink.png"), ink_png.astype(np.uint8))
    cv2.imwrite(str(out / "pressure_map.png"), np.clip(p * 255, 0, 255).astype(np.uint8))
    engines = {}
    for m in res["chars_meta"]:
        e = m["engine"]; engines[e] = engines.get(e, 0) + 1
    info = {
        "text": text, "ckpt": str(ckpt), "style": str(args.style), "styles": ([str(x) for x in gen.style_paths] if gen else []),
        "steps": args.steps, "guidance": args.guidance, "variants": args.variants,
        "paper_mm": [res["paper_w_mm"], res["paper_h_mm"]], "dpi": args.dpi, "drawn_chars": res["drawn"],
        "image_px": [res["W"], res["H"]], "seconds": round(time.time() - t0, 1),
        "pressure": {"light_color": "#e53935", "deep_color": "#4a148c", "mean": round(float(p[alpha > 0.25].mean()) if (alpha > 0.25).any() else 0, 4)},
        "engine_counts": engines, "chars": res["chars_meta"], "model_logs": (gen.logs if gen else {}),
    }
    (out / "result.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: info[k] for k in ("drawn_chars", "seconds", "engine_counts", "image_px")}, ensure_ascii=False))
    print("saved", out)


if __name__ == "__main__":
    main()
