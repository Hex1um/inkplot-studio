"""FontDiffuser 外部推理 runner（非商业研究用途，不随仓库分发其代码与权重）。

前置条件：
1. 自行获取 FontDiffuser 仓库与权重（来源见 docs/FONTDIFFUSER_STUDY.md）：
   - 仓库放到 runtime/repos/FontDiffuser（或 --repo 指定）
   - 权重 ckpt/{unet.pth, content_encoder.pth, style_encoder.pth} 放到该目录 ckpt/ 下
2. pip install pygame fonttools info-nce-pytorch kornia pyyaml（当前环境 diffusers/torch 可直接用）

用法：
    python runtime/fontdiffuser_runner.py --text "智能感知" \
        --style path/to/clean_style_char.png --out data/fontdiffuser_out
输出：
    <out>/<序号>_<unicode>.png  96×96 手写单字
    <out>/strip.jpg             上排内容字形、下排生成手写
    <out>/results.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent


def find_repo(explicit: str | None) -> Path:
    cands = []
    if explicit:
        cands.append(Path(explicit))
    if os.environ.get("FONTDIFFUSER_DIR"):
        cands.append(Path(os.environ["FONTDIFFUSER_DIR"]))
    cands += [ROOT / "runtime" / "repos" / "FontDiffuser", ROOT / "research" / "FontDiffuser"]
    for c in cands:
        if (c / "sample.py").exists() and (c / "ckpt" / "unet.pth").exists():
            return c.resolve()
    raise SystemExit("未找到 FontDiffuser 仓库或权重：请设置 FONTDIFFUSER_DIR，或把仓库+ckpt 放到 runtime/repos/FontDiffuser/")


def pick_font(explicit: str | None) -> str:
    cands = [explicit] if explicit else []
    cands += [os.environ.get("INKPLOT_CONTENT_FONT", ""), r"C:\Windows\Fonts\simsun.ttc", str(ROOT / "assets" / "fonts" / "zhimangxing.ttf")]
    for c in cands:
        if c and Path(c).exists():
            return c
    raise SystemExit("找不到内容字形渲染字体，请用 --font 指定 TTF/TTC")


def make_args(ckpt_dir: Path, steps: int, guidance: float, device: str) -> SimpleNamespace:
    return SimpleNamespace(
        ckpt_dir=str(ckpt_dir), resolution=96, unet_channels=(64, 128, 256, 512),
        style_image_size=(96, 96), content_image_size=(96, 96), content_encoder_downsample_size=3,
        channel_attn=True, content_start_channel=64, style_start_channel=64,
        model_type="noise", beta_scheduler="scaled_linear", guidance_type="classifier-free", guidance_scale=float(guidance),
        algorithm_type="dpmsolver++", order=2, skip_type="time_uniform", method="multistep",
        t_start=None, t_end=None, correcting_x0_fn=None, num_inference_steps=int(steps), seed=123, device=device,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", default="", help="要生成的中文字符串（逐个汉字生成，标点/英文/数字跳过）")
    ap.add_argument("--chars", default="", help="直接给空格分隔的汉字列表，优先于 --text")
    ap.add_argument("--style", required=True, help="风格参考字图（单个干净手写字的 PNG/JPG）")
    ap.add_argument("--out", default=str(ROOT / "data" / "fontdiffuser_out"))
    ap.add_argument("--font", default="", help="内容字形渲染字体 TTF/TTC")
    ap.add_argument("--repo", default="", help="FontDiffuser 仓库目录")
    ap.add_argument("--ckpt", default="", help="权重目录；默认 <repo>/ckpt")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--guidance", type=float, default=7.5)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--device", default="cuda:0" if os.environ.get("CUDA_VISIBLE_DEVICES", "") != "" or True else "cpu")
    args = ap.parse_args()

    import re
    import torch
    from PIL import Image, ImageDraw, ImageFont
    import torchvision.transforms as T

    repo = find_repo(args.repo or None)
    ckpt = Path(args.ckpt) if args.ckpt else repo / "ckpt"
    font_path = pick_font(args.font or None)
    # 只处理汉字；字体缺字时跳过并记录
    raw = args.chars.split() if args.chars.strip() else list(args.text)
    chars: list[str] = []
    for ch in raw:
        if len(ch) == 1 and ("\u4e00" <= ch <= "\u9fff") and ch not in chars:
            chars.append(ch)
    if not chars:
        raise SystemExit("没有可生成的汉字")
    out = Path(args.out).resolve(); out.mkdir(parents=True, exist_ok=True)
    style_path = Path(args.style).resolve()
    if not style_path.exists():
        raise SystemExit(f'风格参考图不存在：{style_path}')

    sys.path.insert(0, str(repo))
    old_cwd = os.getcwd(); os.chdir(repo)   # FontDiffuser 内部按相对路径加载 configs/ckpt
    try:
        from sample import load_fontdiffuer_pipeline
        ns = make_args(ckpt, args.steps, args.guidance, args.device)
        t0 = time.time()
        pipe = load_fontdiffuer_pipeline(ns)
        load_s = time.time() - t0
        tf = T.Compose([T.Resize((96, 96), interpolation=T.InterpolationMode.BILINEAR), T.ToTensor(), T.Normalize([0.5] * 3, [0.5] * 3)])
        style_t = tf(Image.open(style_path).convert("RGB"))[None].to(args.device)
        font = ImageFont.truetype(font_path, 96)
        results = []
        with torch.no_grad():
            for i, ch in enumerate(chars, 1):
                cimg = Image.new("RGB", (128, 128), "white")
                d = ImageDraw.Draw(cimg)
                bb = font.getbbox(ch)
                if not bb or bb[2] <= bb[0] or bb[3] <= bb[1]:
                    results.append({"char": ch, "ok": False, "reason": "glyph missing in content font"}); continue
                w, h = bb[2] - bb[0], bb[3] - bb[1]
                d.text(((128 - w) / 2 - bb[0], (128 - h) / 2 - bb[1]), ch, font=font, fill=(0, 0, 0))
                cpath = out / f"content_{i:02d}.jpg"; cimg.save(cpath, quality=95)
                ct = tf(Image.open(cpath).convert("RGB"))[None].to(args.device)
                torch.manual_seed(args.seed + i)
                tc = time.time()
                images = pipe.generate(content_images=ct, style_images=style_t, batch_size=1, order=ns.order,
                                       num_inference_step=ns.num_inference_steps,
                                       content_encoder_downsample_size=ns.content_encoder_downsample_size,
                                       t_start=ns.t_start, t_end=ns.t_end, dm_size=ns.content_image_size,
                                       algorithm_type=ns.algorithm_type, skip_type=ns.skip_type, method=ns.method,
                                       correcting_x0_fn=ns.correcting_x0_fn)
                img = images[0]
                fn = f"{i:02d}_{ord(ch):04x}.png"; img.save(out / fn)
                results.append({"char": ch, "ok": True, "file": fn, "seconds": round(time.time() - tc, 2)})
                print(f"[fd] {i}/{len(chars)} {ch} -> {fn} ({results[-1]['seconds']}s)", flush=True)
        # 拼图：上排内容字形，下排生成结果
        ok = [r for r in results if r.get("ok")]
        if ok:
            W = 96; sheet = Image.new("RGB", (W * len(ok), W * 2), "white")
            for j, r in enumerate(ok):
                sheet.paste(Image.open(out / f"content_{chars.index(r['char']) + 1:02d}.jpg").resize((W, W)), (j * W, 0))
                sheet.paste(Image.open(out / r["file"]).resize((W, W)), (j * W, W))
            sheet.save(out / "strip.jpg", quality=95)
        info = {"repo": str(repo), "ckpt": str(ckpt), "style": str(style_path), "font": font_path,
                "steps": args.steps, "guidance": args.guidance, "load_seconds": round(load_s, 1),
                "total_seconds": round(time.time() - t0, 1), "engine": "FontDiffuser (non-commercial research)",
                "results": results}
        (out / "results.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[fd] done: {len(ok)}/{len(chars)} chars, total {info['total_seconds']}s, load {info['load_seconds']}s -> {out}")
    finally:
        os.chdir(old_cwd)


if __name__ == "__main__":
    main()
