"""SD1.5 风格 LoRA 小实验（本机 8 GB 可跑）。

这不是「任意中文手写字体模型」，而是把 5 页笔记的纸面/墨色/手写观感蒸馏进 SD1.5 的
UNet LoRA，用来验证本机扩散训练链路；要任意文本 → 个人笔迹，请走 docs/TRAINING_PLAYBOOK.md 的 TGC-Diff / Qwen-Image 路线。

用法：
    python scripts/train_sd15_lora.py --prepare-only          # 只下载 SD1.5 fp16 组件
    python scripts/train_sd15_lora.py --steps 250 --rank 8    # 训练并出样图
    python scripts/train_sd15_lora.py --sample_only --lora data/lora_writer --out data/lora_writer/samples
"""
from __future__ import annotations

import argparse
import gc
import math
import random
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = "stable-diffusion-v1-5/stable-diffusion-v1-5"
BASE_PATTERNS = [
    "model_index.json",
    "scheduler/*",
    "tokenizer/*",
    "text_encoder/config.json",
    "text_encoder/model.fp16.safetensors",
    "unet/config.json",
    "unet/diffusion_pytorch_model.fp16.safetensors",
    "vae/config.json",
    "vae/diffusion_pytorch_model.fp16.safetensors",
]
PROMPTS = [
    "writer handwriting, a page of handwritten Chinese notes on manuscript paper, dark blue-black ink, neat semi-cursive script, top-down view",
    "writer handwriting, 方格稿纸上的中文手写课堂笔记，蓝黑墨水，字迹工整略右倾，俯拍",
    "writer handwriting, a short handwritten Chinese letter on white paper, dark ink, neat handwriting",
]
NEGATIVE = "printed font, typeset text, digital text, blurry, low quality, watermark, logo"


def ensure_base(model_id: str, local_dir: Path) -> Path:
    local_dir.mkdir(parents=True, exist_ok=True)
    need = [local_dir / "unet/diffusion_pytorch_model.fp16.safetensors", local_dir / "vae/diffusion_pytorch_model.fp16.safetensors", local_dir / "text_encoder/model.fp16.safetensors", local_dir / "model_index.json"]
    if all(p.exists() and p.stat().st_size > 1024 for p in need):
        return local_dir
    from huggingface_hub import snapshot_download

    print(f"[base] downloading {model_id} fp16 components -> {local_dir}")
    snapshot_download(repo_id=model_id, allow_patterns=BASE_PATTERNS, local_dir=str(local_dir))
    missing = [str(p) for p in need if not p.exists()]
    if missing:
        raise RuntimeError("SD1.5 组件下载不完整，缺少：" + ", ".join(missing))
    return local_dir


def load_sd_pipe(base_dir: Path, unet_dtype, device: str):
    import torch
    from diffusers import AutoencoderKL, DDPMScheduler, StableDiffusionPipeline, UNet2DConditionModel
    from transformers import CLIPTextModel, CLIPTokenizer

    tokenizer = CLIPTokenizer.from_pretrained(base_dir, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(base_dir, subfolder="text_encoder", variant="fp16", torch_dtype=torch.float16, use_safetensors=True)
    unet = UNet2DConditionModel.from_pretrained(base_dir, subfolder="unet", variant="fp16", torch_dtype=unet_dtype, use_safetensors=True)
    vae = AutoencoderKL.from_pretrained(base_dir, subfolder="vae", variant="fp16", torch_dtype=torch.float16, use_safetensors=True)
    scheduler = DDPMScheduler.from_pretrained(base_dir, subfolder="scheduler")
    pipe = StableDiffusionPipeline(vae=vae, text_encoder=text_encoder, tokenizer=tokenizer, unet=unet, scheduler=scheduler,
                                   safety_checker=None, feature_extractor=None, requires_safety_checker=False)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def prepare_cached_data(data_dir: Path, base_dir: Path, res: int, device: str):
    import torch
    from PIL import Image
    from diffusers import AutoencoderKL
    from transformers import CLIPTextModel, CLIPTokenizer

    files = sorted(data_dir.glob("*.png"))
    if not files:
        raise SystemExit(f"{data_dir} 里没有 png；先运行 prepare_lora_dataset.py")
    imgs, caps = [], []
    for f in files:
        im = Image.open(f).convert("RGB")
        if im.size != (res, res):
            im = im.resize((res, res), Image.LANCZOS)
        imgs.append(im)
        txt = f.with_suffix(".txt")
        caps.append(txt.read_text(encoding="utf-8").strip() if txt.exists() else PROMPTS[0])
    print(f"[data] {len(files)} images, captions sample: {caps[0][:70]}…")

    tok = CLIPTokenizer.from_pretrained(base_dir, subfolder="tokenizer")
    te = CLIPTextModel.from_pretrained(base_dir, subfolder="text_encoder", variant="fp16", torch_dtype=torch.float16, use_safetensors=True).to(device).eval()
    embeds = []
    with torch.no_grad():
        for c in caps:
            batch = tok(c, padding="max_length", max_length=tok.model_max_length, truncation=True, return_tensors="pt")
            out = te(batch.input_ids.to(device))[0]
            embeds.append(out.float().cpu())
    del te
    gc.collect(); torch.cuda.empty_cache()

    vae = AutoencoderKL.from_pretrained(base_dir, subfolder="vae", variant="fp16", torch_dtype=torch.float32, use_safetensors=True).to(device).eval()
    latents = []
    with torch.no_grad():
        for im in imgs:
            arr = torch.from_numpy(__import__("numpy").array(im, dtype="float32") / 127.5 - 1.0).permute(2, 0, 1).unsqueeze(0).to(device)
            lat = vae.encode(arr).latent_dist.sample() * vae.config.scaling_factor
            latents.append(lat.float().cpu())
    del vae
    gc.collect(); torch.cuda.empty_cache()
    return latents, embeds


def train(args) -> None:
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model_state_dict
    from safetensors.torch import save_file
    from diffusers import UNet2DConditionModel

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device != "cuda":
        raise SystemExit("未检测到 CUDA，SD1.5 LoRA 训练需要 NVIDIA GPU")
    torch.manual_seed(args.seed); random.seed(args.seed)
    print(f"[env] torch {torch.__version__} · {torch.cuda.get_device_name(0)} · VRAM {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

    base_dir = ensure_base(args.model, Path(args.base_dir))
    if args.prepare_only:
        print("[base] ready:", base_dir); return

    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)
    latents, embeds = prepare_cached_data(Path(args.data), base_dir, args.resolution, device)

    unet = UNet2DConditionModel.from_pretrained(base_dir, subfolder="unet", variant="fp16", torch_dtype=torch.float32, use_safetensors=True)
    unet.requires_grad_(False)
    unet.enable_gradient_checkpointing()
    lora_cfg = LoraConfig(r=args.rank, lora_alpha=args.rank, init_lora_weights="gaussian", target_modules=["to_q", "to_k", "to_v", "to_out.0"])
    unet.add_adapter(lora_cfg)
    unet.to(device)
    trainable = [p for p in unet.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in trainable)
    print(f"[lora] rank={args.rank} trainable={n_train / 1e6:.2f}M params ({100 * n_train / sum(p.numel() for p in unet.parameters()):.2f}% of UNet)")

    from diffusers import DDPMScheduler
    scheduler = DDPMScheduler.from_pretrained(base_dir, subfolder="scheduler")
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01, betas=(0.9, 0.999))
    warmup = max(1, args.steps // 20)

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return step / warmup
        prog = (step - warmup) / max(1, args.steps - warmup)
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))

    unet.train()
    t0 = time.time(); losses = []
    for step in range(1, args.steps + 1):
        for g in opt.param_groups:
            g["lr"] = args.lr * lr_lambda(step - 1)
        idx = random.randrange(len(latents))
        lat = (latents[idx].to(device) * 0.18215).to(torch.float32)
        noise = torch.randn_like(lat)
        ts = torch.randint(0, scheduler.config.num_train_timesteps, (1,), device=device).long()
        noisy = scheduler.add_noise(lat, noise, ts)
        emb = embeds[idx].to(device).to(torch.float32)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = unet(noisy, ts, encoder_hidden_states=emb).sample
        loss = F.mse_loss(pred.float(), noise.float())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step(); opt.zero_grad(set_to_none=True)
        losses.append(float(loss.detach()))
        if step % 10 == 0 or step == 1:
            avg = sum(losses[-20:]) / len(losses[-20:])
            mem = torch.cuda.max_memory_allocated() / 1024**3
            print(f"[train] step {step}/{args.steps} loss {avg:.4f} lr {opt.param_groups[0]['lr']:.2e} peakVRAM {mem:.2f}GB elapsed {time.time() - t0:.0f}s", flush=True)

    # 保存 diffusers 兼容的 LoRA 权重（unet. 前缀 + lora.down/up 命名）
    import re
    state = get_peft_model_state_dict(unet)
    converted = {}
    for k, v in state.items():
        k = k.replace("base_model.model.", "")
        k = re.sub(r"\.lora_A(\.[A-Za-z0-9_]+)?\.weight$", ".lora.down.weight", k)
        k = re.sub(r"\.lora_B(\.[A-Za-z0-9_]+)?\.weight$", ".lora.up.weight", k)
        converted["unet." + k] = v.detach().float().cpu().contiguous()
    print(f"[save] lora keys sample: {list(converted)[:2]}")
    lora_file = out_dir / "pytorch_lora_weights.safetensors"
    save_file(converted, str(lora_file))
    meta = {"base_model": args.model, "rank": args.rank, "steps": args.steps, "lr": args.lr, "resolution": args.resolution,
            "train_images": len(latents), "final_loss": round(sum(losses[-20:]) / len(losses[-20:]), 4),
            "train_seconds": round(time.time() - t0, 1), "trigger": "writer handwriting", "note": "SD1.5 style LoRA experiment; not a text-accurate handwriting font"}
    (out_dir / "lora_meta.json").write_text(__import__("json").dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[save] {lora_file} ({lora_file.stat().st_size / 1e6:.1f} MB)")

    del unet, opt, trainable
    gc.collect(); torch.cuda.empty_cache()
    if not args.no_samples:
        sample(args.lora if args.lora else str(lora_file), str(out_dir / "samples"), args.model, str(base_dir))


def sample(lora_path: str, out_dir: str, model_id: str, base_dir: str | None = None) -> None:
    import torch
    base = Path(base_dir) if base_dir else ensure_base(model_id, ROOT / "data" / "models" / "sd15-base")
    lp = Path(lora_path)
    if lp.is_dir():
        lp = lp / "pytorch_lora_weights.safetensors"
    if not lp.exists():
        raise SystemExit(f"找不到 LoRA 权重：{lp}")
    print(f"[sample] base={base} lora={lp}")
    pipe = load_sd_pipe(base, torch.float16, "cuda")
    pipe.to("cuda")
    pipe.load_lora_weights(str(lp.parent), weight_name=lp.name, adapter_name="writer")
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    for i, prompt in enumerate(PROMPTS, start=1):
        g = torch.Generator("cuda").manual_seed(20261221 + i)
        img = pipe(prompt=prompt, negative_prompt=NEGATIVE, width=512, height=640, num_inference_steps=22, guidance_scale=6.5, generator=g).images[0]
        p = out / f"sample_{i:02d}.png"; img.save(p); print("[sample]", p)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "lora_dataset"))
    ap.add_argument("--out", default=str(ROOT / "data" / "lora_writer"))
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--base-dir", default=str(ROOT / "data" / "models" / "sd15-base"))
    ap.add_argument("--steps", type=int, default=250)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--resolution", type=int, default=512)
    ap.add_argument("--seed", type=int, default=20261221)
    ap.add_argument("--prepare-only", action="store_true")
    ap.add_argument("--no-samples", action="store_true")
    ap.add_argument("--sample_only", action="store_true")
    ap.add_argument("--lora", default="")
    args = ap.parse_args()
    if args.sample_only:
        sample(args.lora or args.out, args.out if not args.lora else str(Path(args.lora) / "samples"), args.model, args.base_dir)
    else:
        train(args)


if __name__ == "__main__":
    main()
