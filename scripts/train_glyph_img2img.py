"""Glyph2Hand：手写 TTF 字形图 → 个人手写单字 的成对图生图模型（pix2pix 架构）。

- 生成器：带跳连的 U-Net（96×96，1 通道灰度）
- 判别器：PatchGAN（LSGAN）
- 损失：L1(λ=100) + 对抗损失；输入与目标同步做轻微平移/旋转/缩放增强
- 验证：按“字符”切分（同一字符的不同样本不会同时出现在训练与验证），观察对未见字的泛化
- 产出：data/glyph_model/glyph2hand.pt + history.json + samples/step_*.png

用法：python scripts/train_glyph_img2img.py --steps 1600 --batch 16
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "char_pairs"
OUT = ROOT / "data" / "glyph_model"
SIZE = 96


class Down(nn.Module):
    def __init__(self, ci, co, norm=True):
        super().__init__()
        layers = [nn.Conv2d(ci, co, 4, 2, 1, bias=not norm), nn.LeakyReLU(0.2, inplace=True)]
        if norm:
            layers.insert(1, nn.InstanceNorm2d(co, affine=True))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class Up(nn.Module):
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
        self.e1 = Down(1, base, norm=False)          # 96 -> 48
        self.e2 = Down(base, base * 2)               # 48 -> 24
        self.e3 = Down(base * 2, base * 4)           # 24 -> 12
        self.b = nn.Sequential(
            nn.Conv2d(base * 4, base * 4, 3, 1, 1, bias=False), nn.InstanceNorm2d(base * 4, affine=True), nn.ReLU(inplace=True),
            nn.Conv2d(base * 4, base * 4, 3, 1, 1, bias=False), nn.InstanceNorm2d(base * 4, affine=True), nn.ReLU(inplace=True),
        )                                             # 12
        self.d3 = Up(base * 4, base * 2, base * 2)   # 12 -> 24, skip e2
        self.d2 = Up(base * 2, base, base)           # 24 -> 48, skip e1
        self.up1 = nn.ConvTranspose2d(base, base, 4, 2, 1)  # 48 -> 96
        self.c1 = nn.Sequential(
            nn.Conv2d(base + 1, base, 3, 1, 1, bias=False), nn.InstanceNorm2d(base, affine=True), nn.ReLU(inplace=True),
            nn.Conv2d(base, base, 3, 1, 1, bias=False), nn.InstanceNorm2d(base, affine=True), nn.ReLU(inplace=True),
        )
        self.out = nn.Sequential(nn.Conv2d(base, 1, 3, 1, 1))
        nn.init.zeros_(self.out[0].weight); nn.init.zeros_(self.out[0].bias)  # 残差起点：恒等映射（输出=输入字形）

    def forward(self, x):
        e1 = self.e1(x); e2 = self.e2(e1); e3 = self.e3(e2)
        b = self.b(e3)
        d = self.d3(b, e2); d = self.d2(d, e1)
        d = self.up1(d)
        if d.shape[-2:] != x.shape[-2:]:
            d = F.interpolate(d, size=x.shape[-2:], mode="bilinear", align_corners=False)
        d = self.c1(torch.cat([d, x], dim=1))
        logits = self.out(d)
        x_cl = x.clamp(-0.95, 0.95)
        base = 0.5 * torch.log((1.0 + x_cl) / (1.0 - x_cl))  # atanh，起点输出=x（保证保留字形结构）
        return torch.tanh(base + logits)


class PatchDiscriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(2, 32, 4, 2, 1), nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(32, 64, 4, 2, 1, bias=False), nn.InstanceNorm2d(64, affine=True), nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 128, 4, 2, 1, bias=False), nn.InstanceNorm2d(128, affine=True), nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(128, 1, 4, 1, 1),
        )

    def forward(self, glyph, img):
        return self.net(torch.cat([glyph, img], dim=1))


def load_pair(item):
    inp = Image.open(DATA / item["input"]).convert("L").resize((SIZE, SIZE), Image.LANCZOS)
    tgt = Image.open(DATA / item["image"]).convert("L").resize((SIZE, SIZE), Image.LANCZOS)
    return inp, tgt


def aug_pair(inp: Image.Image, tgt: Image.Image) -> tuple[np.ndarray, np.ndarray]:
    a_in = 255.0 - np.array(inp, dtype=np.float32)
    a_tg = 255.0 - np.array(tgt, dtype=np.float32)
    angle = random.uniform(-4.0, 4.0)
    scale = random.uniform(0.94, 1.06)
    tx, ty = random.uniform(-3.5, 3.5), random.uniform(-3.5, 3.5)
    M = cv2_get_rot(angle, scale, SIZE, tx, ty)
    a_in = cv2_warp(a_in, M); a_tg = cv2_warp(a_tg, M)
    x = 1.0 - 2.0 * np.clip(a_in / 255.0, 0, 1)   # 墨迹→-1，白底→+1
    y = 1.0 - 2.0 * np.clip(a_tg / 255.0, 0, 1)
    return x[None].astype(np.float32), y[None].astype(np.float32)


def cv2_get_rot(angle, scale, size, tx, ty):
    import cv2
    M = cv2.getRotationMatrix2D((size / 2, size / 2), angle, scale)
    M[0, 2] += tx; M[1, 2] += ty
    return M


def cv2_warp(arr, M):
    import cv2
    return cv2.warpAffine(arr, M, (arr.shape[1], arr.shape[0]), flags=cv2.INTER_LINEAR, borderValue=0.0)


def to_tensor(x):
    return torch.from_numpy(x)


def make_grid(model, items, device, path, n=8):
    model.eval()
    rows = []
    with torch.no_grad():
        for it in items[:n]:
            inp, tgt = load_pair(it)
            x = torch.from_numpy((2.0 * np.array(inp, dtype=np.float32) / 255.0 - 1.0))[None, None].to(device)
            pred = model(x)
            p = np.clip((pred[0, 0].cpu().numpy() + 1) / 2 * 255, 0, 255).astype(np.uint8)
            rows.append((it["char"], np.array(inp), np.array(tgt), p))
    w = 96; sheet = Image.new("RGB", (w * len(rows), w * 3 + 4), "white")
    for i, (ch, a, b, p) in enumerate(rows):
        sheet.paste(Image.fromarray(a).convert("RGB"), (i * w, 0))
        sheet.paste(Image.fromarray(b).convert("RGB"), (i * w, w + 2))
        sheet.paste(Image.fromarray(p).convert("RGB"), (i * w, 2 * w + 4))
    sheet.save(path)
    model.train()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1600)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--l1", type=float, default=100.0)
    ap.add_argument("--base", type=int, default=64)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--seed", type=int, default=20261222)
    args = ap.parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[env] torch {torch.__version__} device={device}")

    items = [json.loads(l) for l in (DATA / "metadata.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    if len(items) < 30:
        raise SystemExit("样本不足；先运行 build_char_dataset.py")
    # 字符级切分：约 10% 字符作验证
    chars = sorted({it["char"] for it in items})
    random.Random(args.seed).shuffle(chars)
    val_chars = set(chars[:max(4, len(chars) // 10)])
    train_items = [it for it in items if it["char"] not in val_chars]
    val_items = [it for it in items if it["char"] in val_chars]
    print(f"[data] pairs={len(items)} unique_chars={len(chars)} train={len(train_items)} val={len(val_items)} val_chars={len(val_chars)}")

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True); (out / "samples").mkdir(exist_ok=True)
    G = GlyphGenerator(args.base).to(device); D = PatchDiscriminator().to(device)
    optG = torch.optim.Adam(G.parameters(), lr=args.lr, betas=(0.5, 0.999))
    optD = torch.optim.Adam(D.parameters(), lr=args.lr * 0.5, betas=(0.5, 0.999))
    schedG = torch.optim.lr_scheduler.LambdaLR(optG, lambda s: 1.0 if s < args.steps * 0.5 else max(0.05, 0.5 * (1 + math.cos(math.pi * (s - args.steps * 0.5) / (args.steps * 0.5)))))
    schedD = torch.optim.lr_scheduler.LambdaLR(optD, lambda s: 1.0 if s < args.steps * 0.5 else max(0.05, 0.5 * (1 + math.cos(math.pi * (s - args.steps * 0.5) / (args.steps * 0.5)))))

    def val_metrics():
        G.eval(); l1s, ious = [], []
        with torch.no_grad():
            for it in val_items[:400]:
                inp, tgt = load_pair(it)
                x = torch.from_numpy((2.0 * np.array(inp, dtype=np.float32) / 255.0 - 1.0))[None, None].to(device)
                y = torch.from_numpy((2.0 * np.array(tgt, dtype=np.float32) / 255.0 - 1.0))[None, None].to(device)
                pred = G(x)
                l1s.append(float(F.l1_loss(pred, y)))
                pm = (pred < 0.2); tm = (y < 0.2)
                inter = float((pm & tm).sum()); uni = float((pm | tm).sum()) + 1e-6
                ious.append(inter / uni)
        G.train()
        return round(float(np.mean(l1s)), 4), round(float(np.mean(ious)), 4)

    t0 = time.time(); hist = []; step_times = []
    for step in range(1, args.steps + 1):
        batch = [train_items[random.randrange(len(train_items))] for _ in range(args.batch)]
        xs, ys = [], []
        for it in batch:
            inp, tgt = load_pair(it)
            x, y = aug_pair(inp, tgt); xs.append(x); ys.append(y)
        x = to_tensor(np.stack(xs)).to(device); y = to_tensor(np.stack(ys)).to(device)
        # D
        with torch.no_grad():
            fake = G(x)
        d_real = D(x, y); d_fake = D(x, fake)
        lossD = 0.5 * ((d_real - 1) ** 2).mean() + 0.5 * (d_fake ** 2).mean()
        optD.zero_grad(); lossD.backward(); optD.step()
        # G
        fake = G(x)
        d_fake2 = D(x, fake)
        lossL1 = F.l1_loss(fake, y)
        # 墨迹像素 BCE：抑制“模糊灰团”塌缩，迫使笔画清晰（约定：白=+1，墨=负值）
        ink_t = ((1.0 - y) * 0.5).clamp(0.0, 1.0)
        ink_p = ((1.0 - fake) * 0.5).clamp(1e-4, 1.0 - 1e-4)
        lossInk = F.binary_cross_entropy(ink_p, ink_t)
        lossAdv = 0.5 * ((d_fake2 - 1) ** 2).mean()
        lossG = args.l1 * lossL1 + 8.0 * lossInk + lossAdv
        optG.zero_grad(); lossG.backward(); optG.step(); schedG.step(); schedD.step()

        if step % 100 == 0 or step == 1:
            l1v, iouv = val_metrics()
            hist.append({"step": step, "lossG": round(float(lossG), 4), "lossL1": round(float(lossL1), 4), "lossInk": round(float(lossInk), 4), "lossD": round(float(lossD), 4), "val_l1": l1v, "val_iou": iouv, "elapsed": round(time.time() - t0, 1)})
            print(f"[train] step {step}/{args.steps} L1 {float(lossL1):.4f} Ink {float(lossInk):.4f} val_L1 {l1v:.4f} val_IoU {iouv:.3f} D {float(lossD):.3f} elapsed {time.time() - t0:.0f}s", flush=True)
        if step in (1, args.steps // 2, args.steps):
            make_grid(G, val_items[:8] or items[:8], device, out / "samples" / f"step_{step:04d}.png")

    final_l1, final_iou = val_metrics()
    torch.save({"state_dict": G.state_dict(), "base": args.base, "size": SIZE, "steps": args.steps}, out / "glyph2hand.pt")
    info = {"steps": args.steps, "batch": args.batch, "lr": args.lr, "l1_lambda": args.l1, "base": args.base, "seed": args.seed,
            "pairs": len(items), "train_pairs": len(train_items), "val_pairs": len(val_items), "unique_chars": len(chars), "val_chars": len(val_chars),
            "val_l1": final_l1, "val_iou": final_iou, "train_seconds": round(time.time() - t0, 1), "history": hist, "trained_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    (out / "history.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[save] {out / 'glyph2hand.pt'} val_L1={final_l1} val_IoU={final_iou} time={info['train_seconds']}s")


if __name__ == "__main__":
    main()
