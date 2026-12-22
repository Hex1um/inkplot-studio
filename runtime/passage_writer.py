"""用微调后的 FontDiffuser 写一段中英/公式混排文段，并用「红→紫」表示落笔深浅。

特点：
  - 汉字/英文/数字/希腊字母/数学符号统一走模型（内容图由对应字体渲染），标点等回退到手写 TTF；
  - 逐字粘贴排版（支持换行、段落、空格、字母/公式比例间距），字迹宽窄来自模型墨迹本身；
  - 落笔深浅（笔画粗细）映射为 红(浅)→紫(深)，导出 PNG/SVG/压力图/墨迹图与 JSON 统计。

用法（训练完成后本机 GPU 空闲时运行）：
  python runtime/passage_writer.py --ckpt research/FontDiffuser/outputs/inkplot_fd_v1/global_step_XXXX \
      --style data/char_pairs_clean/images/g0101.png --text "见字如面..." --out data/passage_demo
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from core import pressure as P  # noqa: E402

SIZE = 96
CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
# 走模型的非汉字范围：英文、数字、希腊字母、常用数学符号
MATH_GLYPH_RE = re.compile(r"[A-Za-z0-9α-ωΑ-Ω∞∑∏∫∂∇√±×÷≠≈≤≥∈∉⊂⊃∪∩→←↑↓↔⇒⇔°′″·^_+\-=()\[\]{}<>/|⁰¹²³⁴⁵⁶⁷⁸⁹₀₁₂₃₄₅₆₇₈₉]")
CONTENT_FONTS_MATH = [
    r"C:\Windows\Fonts\cambria.ttc",
    r"C:\Windows\Fonts\seguisym.ttf",
    r"C:\Windows\Fonts\arial.ttf",
    r"C:\Windows\Fonts\simsun.ttc",
]
FALLBACK_HAND_FONT = str(ROOT / "assets" / "fonts" / "liguofu.ttf")
FALLBACK_LATIN_FONT = r"C:\Windows\Fonts\Inkfree.ttf"


def pick_content_font(ch: str) -> tuple[str, float] | None:
    """为字符选择能渲染它的内容字体与字号；汉字用宋体，英文/公式优先 Cambria/符号字体。"""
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
    # 非汉字字形常偏宽/偏扁，等比例缩放到 96px 框内
    if not CJK_RE.match(ch):
        font2 = ImageFont.truetype(fpath, 96)
        scale = min(1.0, 92.0 / max(w, h))
        if scale < 0.999:
            font = ImageFont.truetype(fpath, max(8, int(96 * scale)))
            bb = font.getbbox(ch); w, h = bb[2] - bb[0], bb[3] - bb[1]
    d.text(((128 - w) / 2 - bb[0], (128 - h) / 2 - bb[1]), ch, font=font, fill=(0, 0, 0))
    return np.array(im)


class Diffuser:
    def __init__(self, repo: Path, ckpt: Path, style_path: Path, device: str = "cuda:0",
                 steps: int = 20, guidance: float = 7.5, seed: int = 2026, variants: int = 3):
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
        # 直接复用 runtime/fontdiffuser_runner.py 的 make_args
        sys.path.insert(0, str(ROOT / "runtime"))
        from fontdiffuser_runner import make_args as _mk
        self.ns = _mk(ckpt, steps, guidance, device)
        self.pipe = load_fontdiffuer_pipeline(self.ns)
        self.tf = T.Compose([T.Resize((96, 96), interpolation=T.InterpolationMode.BILINEAR),
                             T.ToTensor(), T.Normalize([0.5] * 3, [0.5] * 3)])
        self.style_t = self.tf(Image.open(style_path).convert("RGB"))[None].to(device)
        self.cache: dict[str, np.ndarray | None] = {}
        self.logs: dict[str, dict] = {}

    def close(self):
        os.chdir(self.old_cwd)

    def glyph_alpha(self, ch: str, variant: int = 0) -> np.ndarray | None:
        """生成单字 96×96 墨迹 alpha(0..1)；同一字的不同 variant 用不同随机种子，保证重复出现时形态有差异。"""
        variant = int(variant) % self.variants
        key = (ch, variant)
        if key in self.cache:
            return self.cache[key]
        content = render_content(ch)
        if content is None:
            self.cache[key] = None
            return None
        torch = self.torch
        ct = self.tf(Image.fromarray(content))[None].to(self.device)
        torch.manual_seed(self.seed + (ord(ch) % 9973) + variant * 7919)
        t0 = time.time()
        with torch.no_grad():
            images = self.pipe.generate(content_images=ct, style_images=self.style_t, batch_size=1, order=self.ns.order,
                                        num_inference_step=self.steps,
                                        content_encoder_downsample_size=self.ns.content_encoder_downsample_size,
                                        t_start=self.ns.t_start, t_end=self.ns.t_end, dm_size=self.ns.content_image_size,
                                        algorithm_type=self.ns.algorithm_type, skip_type=self.ns.skip_type, method=self.ns.method,
                                        correcting_x0_fn=self.ns.correcting_x0_fn)
        img = images[0].resize((SIZE, SIZE))
        arr = np.array(img.convert("L")).astype(np.float32)
        alpha = np.clip((255.0 - arr) / 210.0, 0.0, 1.0)
        # 去纸底噪点：很浅的灰归零
        alpha[alpha < 0.10] = 0.0
        frac = float((alpha > 0.3).mean())
        self.logs[f"{ch}#{variant}"] = {"seconds": round(time.time() - t0, 2), "ink_frac": round(frac, 4), "engine": "fontdiffuser"}
        if frac < 0.004:
            self.cache[key] = None
            return None
        self.cache[key] = alpha
        return alpha


def ttf_supports(font_path: str, ch: str) -> bool:
    try:
        f = ImageFont.truetype(font_path, 64)
        bb = f.getbbox(ch)
        if not bb or bb[2] <= bb[0] or bb[3] <= bb[1]:
            return False
        # 缺字时 FreeType 常返回相同宽度的豆腐块（□）：用 mask 与替换字符的 mask 比较
        m = np.array(f.getmask(ch))
        m2 = np.array(f.getmask("\ufffe"))
        if m.shape == m2.shape and m.size > 0 and np.array_equal(m, m2):
            return False
        return True
    except Exception:  # noqa: BLE001
        return False


def ttf_alpha(ch: str, px: int, font_path: str) -> np.ndarray:
    """TTF 回退字形 alpha（用于标点/模型失败字符）。"""
    font = ImageFont.truetype(font_path, max(10, px))
    bb = font.getbbox(ch)
    w, h = max(1, bb[2] - bb[0]), max(1, bb[3] - bb[1])
    im = Image.new("L", (w + 8, h + 8), 255)
    ImageDraw.Draw(im).text((4 - bb[0], 4 - bb[1]), ch, font=font, fill=20)
    arr = 255.0 - np.array(im).astype(np.float32)
    return np.clip(arr / 225.0, 0.0, 1.0)


def char_advance(ch: str, font_px: float) -> float:
    if ch == " ":
        return font_px * 0.36
    if CJK_RE.match(ch):
        return font_px * 1.0
    if ch in "，。、；：？！":
        return font_px * 0.62
    if ch in "ilI.,:;'!|":
        return font_px * 0.36
    if ch in "mwMW@":
        return font_px * 0.82
    if MATH_GLYPH_RE.match(ch):
        return font_px * 0.62
    return font_px * 0.55


def wrap_text(text: str, font_px: float, max_w: float) -> list[list[str]]:
    lines: list[list[str]] = []
    for para in text.split("\n"):
        cur: list[str] = []; w = 0.0
        for ch in para:
            cw = char_advance(ch, font_px)
            if w + cw > max_w and cur:
                lines.append(cur); cur = []; w = 0.0
                if ch == " ":
                    continue
            cur.append(ch); w += cw
        lines.append(cur)
    return lines


def paste_alpha(page: np.ndarray, tile: np.ndarray, x: int, y: int, opacity: float = 1.0) -> None:
    """把 tile 的 alpha 以 max 方式贴到 page 上（x,y 为 tile 左上角）。"""
    h, w = tile.shape[:2]
    H, W = page.shape
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(W, x + w), min(H, y + h)
    if x1 <= x0 or y1 <= y0:
        return
    sub = tile[y0 - y:y1 - y, x0 - x:x1 - x] * opacity
    page[y0:y1, x0:x1] = np.maximum(page[y0:y1, x0:x1], sub)


def compose(text: str, gen: Diffuser, paper_w_mm: float = 180.0, paper_h_mm: float = 128.0, dpi: int = 200,
            font_mm: float = 8.2, margin_mm: float = 12.0, line_spacing: float = 1.75,
            paragraph_gap: float = 0.6, seed: int = 1, use_model: bool = True, variants: int = 3) -> dict:
    px_per_mm = dpi / 25.4
    W, H = int(round(paper_w_mm * px_per_mm)), int(round(paper_h_mm * px_per_mm))
    margin = margin_mm * px_per_mm; font_px = font_mm * px_per_mm; line_h = font_px * line_spacing
    max_w = W - 2 * margin
    start_y = margin + font_px * 0.9
    lines = wrap_text(text, font_px, max_w)
    page = np.zeros((H, W), dtype=np.float32)
    rng = np.random.default_rng(seed)
    y = start_y; drawn = 0; meta = []; prev_blank = False
    occurrences: dict[str, int] = {}   # 每个字已出现次数 → 轮换不同 variant，避免重复感
    fallback_fonts = {"cjk": FALLBACK_HAND_FONT, "latin": FALLBACK_LATIN_FONT if Path(FALLBACK_LATIN_FONT).exists() else FALLBACK_HAND_FONT}
    for li, line in enumerate(lines):
        if not line:
            y += line_h * paragraph_gap; prev_blank = True; continue
        # 中心/左对齐：左对齐 + 轻微基线起伏
        x = margin
        phase = rng.uniform(0, 6.28)
        for ch in line:
            adv = char_advance(ch, font_px)
            if ch == " ":
                x += adv; continue
            tile = None; engine = None
            occ = occurrences.get(ch, 0); occurrences[ch] = occ + 1
            variant_used = -1
            # 模型只对汉字微调过：仅汉字走 FontDiffuser；英文/公式在补齐英数训练数据前走手写体回退
            if use_model and CJK_RE.match(ch):
                nvar = max(1, int(getattr(gen, "variants", variants)))
                # 同一字多次出现：轮换不同 variant（第 1 次用 0，第 2 次用 1…），并叠加逐次不同的微旋转/缩放
                variant_used = occ % nvar
                a = gen.glyph_alpha(ch, variant_used)
                if a is None and variant_used != 0:
                    variant_used = 0
                    a = gen.glyph_alpha(ch, 0)
                if a is not None:
                    sc = 1.16 * (1.0 + float(rng.normal(0, 0.03 if occ == 0 else 0.065)))
                    target = int(round(font_px * sc))
                    a_big = cv2.resize(a, (target, target), interpolation=cv2.INTER_AREA)
                    # 逐次不同的旋转（±2.4°）+ 轻微错切，让重复字形态明显不同
                    rot = float(rng.normal(0, 1.7 if occ == 0 else 3.6))
                    shear = float(rng.normal(0, 0.035 if occ == 0 else 0.07))
                    M = cv2.getRotationMatrix2D((target / 2, target / 2), rot, 1.0)
                    M[0, 1] += shear
                    a_big = cv2.warpAffine(a_big, M, (target, target), flags=cv2.INTER_LINEAR, borderValue=0)
                    tile = a_big; engine = "fontdiffuser"
            if tile is None:
                # 回退：手写 TTF 直出
                PUNCT = "，。、；：？！“”‘’（）【】《》—…·,.;:?!'\"()[]"
                if CJK_RE.match(ch):
                    if ch in PUNCT:
                        fpath = r"C://Windows//Fonts//simkai.ttf"
                    else:
                        fpath = fallback_fonts["cjk"]
                else:
                    # 英文/数字 → Ink Free（手写印刷体）；希腊字母/数学符号 → Cambria Italic（数学斜体）
                    cjk_punct = "，。、；：？！“”‘’（）【】《》—…·"
                    if ch in cjk_punct:
                        fpath = r"C://Windows//Fonts//simkai.ttf"
                    elif ch.isascii() and (ch.isalnum() or ch in ".,;:?!'\"()[]{}+-*/=<>%&@#"):
                        fpath = r"C://Windows//Fonts//comic.ttf" if Path(r"C://Windows//Fonts//comic.ttf").exists() else r"C://Windows//Fonts//cambria.ttc"
                    else:
                        fpath = r"C://Windows//Fonts//cambriai.ttf" if Path(r"C://Windows//Fonts//cambriai.ttf").exists() else r"C://Windows//Fonts//cambria.ttc"
                # 字体缺字时逐级回退
                if not ttf_supports(fpath, ch):
                    for cand in ([r"C://Windows//Fonts//comic.ttf", r"C://Windows//Fonts//Inkfree.ttf", r"C://Windows//Fonts//cambriai.ttf", r"C://Windows//Fonts//cambria.ttc", r"C://Windows//Fonts//seguisym.ttf", r"C://Windows//Fonts//simkai.ttf", fallback_fonts["cjk"]] if not CJK_RE.match(ch) else [fallback_fonts["cjk"], r"C://Windows//Fonts//simkai.ttf"]):
                        if Path(cand).exists() and ttf_supports(cand, ch):
                            fpath = cand; break
                px = int(round(font_px * (1.04 if CJK_RE.match(ch) else 1.32)))
                a = ttf_alpha(ch, px, fpath)
                if a.size == 0:
                    x += adv; continue
                # 非汉字手写/公式字形叠加逐次不同的微旋转，避免重复感
                if not CJK_RE.match(ch) and not (ch in PUNCT):
                    rot = float(rng.normal(0, 1.8))
                    if abs(rot) > 0.15:
                        hh, ww = a.shape[:2]
                        M = cv2.getRotationMatrix2D((ww / 2, hh / 2), rot, 1.0)
                        a = cv2.warpAffine(a, M, (ww, hh), flags=cv2.INTER_LINEAR, borderValue=0)
                tile = a; engine = "ttf_fallback"
            th, tw = tile.shape
            tx = int(round(x + (adv - tw) / 2.0)) if not CJK_RE.match(ch) else int(round(x - (tw - font_px) / 2.0))
            wob = font_px * 0.018 * np.sin((x / px_per_mm) / 6.0 + phase)
            ty = int(round(y - th * 0.86 + wob + rng.normal(0, font_px * 0.012)))
            paste_alpha(page, tile, tx, ty)
            meta.append({"char": ch, "engine": engine, "variant": variant_used, "occurrence": occ, "adv_mm": round(adv / px_per_mm, 2)})
            x += adv; drawn += 1
        y += line_h
        if y > H - margin:
            raise SystemExit("文本超出纸张范围，请缩短文段或减小字号")
    # 轻微纸面起伏
    amp = 0.5
    gw, gh = max(3, W // 70 + 2), max(3, H // 70 + 2)
    dx = cv2.resize(rng.uniform(-1, 1, (gh, gw)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC) * amp
    dy = cv2.resize(rng.uniform(-1, 1, (gh, gw)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC) * amp
    gx, gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    page = cv2.remap(page, gx + dx, gy + dy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return {"alpha": np.clip(page, 0, 1), "px_per_mm": px_per_mm, "W": W, "H": H, "drawn": drawn,
            "chars_meta": meta, "paper_w_mm": paper_w_mm, "paper_h_mm": paper_h_mm}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", required=True, help="文段；\\n 表示换行")
    ap.add_argument("--ckpt", default="", help="FontDiffuser 权重目录（微调后的 global_step_N 或官方 ckpt）")
    ap.add_argument("--style", required=True, help="风格参考字图")
    ap.add_argument("--out", default=str(ROOT / "data" / "passage_demo"))
    ap.add_argument("--repo", default=str(ROOT / "research" / "FontDiffuser"))
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--guidance", type=float, default=7.5)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--dpi", type=int, default=200)
    ap.add_argument("--paper-w", type=float, default=180.0)
    ap.add_argument("--paper-h", type=float, default=128.0)
    ap.add_argument("--font-mm", type=float, default=8.2)
    ap.add_argument("--no-model", action="store_true", help="只用 TTF 回退（调试排版/着色）")
    ap.add_argument("--variants", type=int, default=3, help="每个字生成的形态变体数（重复出现时轮换，防重复感）")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    text = args.text.replace("\\n", "\n")
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    repo = Path(args.repo)
    ckpt = Path(args.ckpt) if args.ckpt else repo / "ckpt"
    t0 = time.time()
    gen = None
    if not args.no_model:
        gen = Diffuser(repo, ckpt, Path(args.style), device=args.device, steps=args.steps, guidance=args.guidance, seed=args.seed, variants=args.variants)
    try:
        res = compose(text, gen, paper_w_mm=args.paper_w, paper_h_mm=args.paper_h, dpi=args.dpi,
                      font_mm=args.font_mm, seed=args.seed, use_model=not args.no_model, variants=args.variants)
    finally:
        if gen is not None:
            gen.close()
    alpha = res["alpha"]
    rgb, p = P.colorize(alpha)
    cv2.imwrite(str(out / "passage_pressure.png"), rgb[:, :, ::-1], [int(cv2.IMWRITE_PNG_COMPRESSION), 3])
    legend = P.legend_image(width=min(1200, rgb.shape[1]))
    comp = np.full((rgb.shape[0] + legend.shape[0] + 8, rgb.shape[1], 3), 255, np.uint8)
    comp[:rgb.shape[0], :, :] = rgb[:, :, ::-1]
    comp[rgb.shape[0] + 8:, :legend.shape[1]] = legend
    cv2.imwrite(str(out / "passage_with_legend.png"), comp, [int(cv2.IMWRITE_PNG_COMPRESSION), 3])
    (out / "passage_pressure.svg").write_text(P.to_svg(alpha, p, res["paper_w_mm"], res["paper_h_mm"]), encoding="utf-8")
    # 墨迹图（白底黑字）供矢量/刀路
    ink_png = 255 - np.clip(alpha, 0, 1) * 225
    cv2.imwrite(str(out / "ink.png"), ink_png.astype(np.uint8))
    # 压力灰度图（调试）
    cv2.imwrite(str(out / "pressure_map.png"), np.clip(p * 255, 0, 255).astype(np.uint8))
    info = {
        "text": text, "ckpt": str(ckpt), "style": str(args.style), "steps": args.steps, "guidance": args.guidance,
        "paper_mm": [res["paper_w_mm"], res["paper_h_mm"]], "dpi": args.dpi, "drawn_chars": res["drawn"],
        "image_px": [res["W"], res["H"]], "seconds": round(time.time() - t0, 1),
        "pressure": {"light_color": "#e53935", "deep_color": "#4a148c", "mean": round(float(p[alpha > 0.3].mean()) if (alpha > 0.3).any() else 0, 4)},
        "engine_counts": {e: sum(1 for m in res["chars_meta"] if m["engine"] == e) for e in {m["engine"] for m in res["chars_meta"]}},
        "chars": res["chars_meta"], "model_logs": (gen.logs if gen else {}),
    }
    (out / "result.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: info[k] for k in ("drawn_chars", "seconds", "engine_counts", "image_px")}, ensure_ascii=False))
    print("saved", out)


if __name__ == "__main__":
    main()
