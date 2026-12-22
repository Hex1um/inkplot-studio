"""开源扩散模型运行时探测与训练清单导出。

宿主软件本身不捆绑数 GB 的权重与旧版 CUDA 环境：
- 这里负责识别本机是否已放置对应开源仓库/权重/可用 GPU；
- 训练时把「风格向量 + 清洗后的样本 + 文字标签 + 推荐命令」导出成可复现的清单；
- 生成阶段默认走本地风格模拟引擎；接入扩散推理后，可按 runtime/README.md 的契约替换。
"""
from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

from .config import DATA_DIR, MODEL_DIR, ROOT

def _repos_root() -> Path:
    return Path(os.environ.get("INKPLOT_REPOS_DIR") or (ROOT / "runtime" / "repos"))


MODEL_CATALOG: list[dict] = [
    {
        "id": "diffbrush",
        "name": "DiffBrush",
        "paper": "Beyond Isolated Words: Diffusion Brush for Handwritten Text-Line Generation",
        "venue": "ICCV 2025",
        "license": "MIT",
        "repo": "https://github.com/dailenson/DiffBrush",
        "weights": "Google Drive / 百度网盘（约 1.1 GB，含 UNet + Mix_TR，VAE 用 SD1.5）",
        "chinese": "论文含中文行级实验（CASIA-HWDB），官方公开权重为 IAM 英文；中文需按同一代码用 CASIA 自训",
        "input": "整行 / 整段文本 + 1 张参考文本行图（内容图由 Unifont 字形渲染）",
        "samples": "1–5 张参考；微调建议 ≥ 50 行",
        "gpu": "官方示例 4 卡；社区在 24 GB 单卡跑通推理（16 GB 显存较稳）",
        "role": "主力：整行手写扩散，最贴合「整页排版 → 打样 → 矢量化」",
        "tier": "推荐",
        "env_key": "INKPLOT_DIFFBRUSH_DIR",
        "entry": "generate.py",
        "weights_glob": ["model_zoo/*.pth", "model_zoo/*.pt", "model_zoo/*.safetensors"],
        "command_hint": "CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 generate.py --cfg configs/IAM.yml --stable_dif_path ./model_zoo --dir <out> --pretrained_model model_zoo/<diffbrush_ckpt>",
    },
    {
        "id": "onedm",
        "name": "One-DM",
        "paper": "One-DM: One-Shot Diffusion Mimicker for Handwritten Text Generation",
        "venue": "ECCV 2024",
        "license": "MIT",
        "repo": "https://github.com/dailenson/One-DM",
        "weights": "Google Drive / 百度网盘 / 始智 AI（One-DM-ckpt.pt、vae_HTR138.pth、RN18_class_10400.pth）",
        "chinese": "论文含中/日/英实验；官方权重仅英文，中文权重未单独发布，需要用 CASIA 重训",
        "input": "词 / 短语（词级）+ 单张参考图",
        "samples": "1 张（真正的 one-shot 风格参考）",
        "gpu": "论文自 4×RTX 3090 从头预训练约 3 天；单卡可做推理",
        "role": "冷启动：样本极少时先做单字/短语级风格验证",
        "tier": "备选",
        "env_key": "INKPLOT_ONEDM_DIR",
        "entry": "test.py",
        "weights_glob": ["model_zoo/*.pt", "model_zoo/*.pth"],
        "command_hint": "python test.py --cfg configs/IAM64.yml --one_dm ./model_zoo/One-DM-ckpt.pt --generate_type oov_u --dir ./Generated --device cuda",
    },
    {
        "id": "diffusionpen",
        "name": "DiffusionPen",
        "paper": "DiffusionPen: Towards Controlling the Style of Handwritten Text Generation",
        "venue": "ECCV 2024",
        "license": "代码公开（以仓库 LICENSE 为准）",
        "repo": "https://github.com/koninik/DiffusionPen",
        "weights": "Hugging Face: konnik/DiffusionPen（IAM 风格编码器 + LDM 权重）",
        "chinese": "否（IAM 英文单词级）",
        "input": "英文单词 + 5 张参考",
        "samples": "5 张",
        "gpu": "SD1.5 VAE + LDM，单卡推理可行；训练 1000 epochs 见 README",
        "role": "英文 5-shot 基线：验证风格编码与度量学习路线",
        "tier": "英文参考",
        "env_key": "INKPLOT_DIFFUSIONPEN_DIR",
        "entry": "train.py",
        "weights_glob": ["style_models/*.pth", "diffusionpen_iam_model_path/**/*.pth"],
        "command_hint": "python train.py --save_path ./diffusionpen_iam_model_path --style_path ./style_models/iam_style_diffusionpen.pth --train_mode sampling --sampling_mode single_sampling",
    },
    {
        "id": "tgc_diff",
        "name": "TGC-Diff",
        "paper": "Template-Guided Cascaded Diffusion for Stylized Handwritten Chinese Text-Line Generation",
        "venue": "ICDAR 2025（最佳论文）",
        "license": "未检索到 LICENSE 文件（使用前请向作者确认）",
        "repo": "https://github.com/newbie2niubility/TGC-Diff",
        "weights": "Google Drive / 百度网盘（Layout-Diff、Imitating-Diff、VAE+ResNet18）",
        "chinese": "是（面向中文手写文本行，Layout-Diff + Imitating-Diff 级联）",
        "input": "中文文本行 + 风格模板行",
        "samples": "少量模板行（微调更佳）",
        "gpu": "README 未写明显卡数；级联扩散推理成本高于 DiffBrush",
        "role": "中文整行的替代路线：把「布局」与「模仿」拆成两阶段",
        "tier": "中文备选",
        "env_key": "INKPLOT_TGCDIFF_DIR",
        "entry": "test_ch.py",
        "weights_glob": ["weight/*.pth", "cache/*.pth", "*.pth"],
        "command_hint": "sh test_ch.sh  # 需先按 README 放置 Layout-Diff / Imitating-Diff 权重",
    },
    {
        "id": "fontdiffuser",
        "name": "FontDiffuser",
        "paper": "FontDiffuser: One-Shot Font Generation via Denoising Diffusion with Multi-Scale Content Aggregation and Style Contrastive Learning",
        "venue": "AAAI 2024",
        "license": "仅限非商业研究，商用需联系作者（华南理工）",
        "repo": "https://github.com/yeungchenwa/FontDiffuser",
        "weights": "GitHub / Hugging Face 提供",
        "chinese": "是（字体字形，不是手写笔迹）",
        "input": "内容字形图 + 参考字形图",
        "samples": "1 张（字体图）",
        "gpu": "Python 3.9 + PyTorch 1.13 + CUDA 11.7，需 GPU",
        "role": "不推荐直接做手写：它迁移的是印刷字形风格，可作字形结构参考",
        "tier": "仅作调研",
        "env_key": "INKPLOT_FONTDIFFUSER_DIR",
        "entry": "train.py",
        "weights_glob": [],
        "command_hint": "",
    },
]

CATALOG_BY_ID = {m["id"]: m for m in MODEL_CATALOG}


def _gpu_info() -> dict | None:
    try:
        kwargs = {}
        if sys.platform == "win32":
            kwargs["creationflags"] = 0x08000000  # CREATE_NO_WINDOW
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.used,driver_version", "--format=csv,noheader,nounits"],
            timeout=8, text=True, stderr=subprocess.STDOUT, **kwargs,
        )
        rows = [r.strip() for r in out.strip().splitlines() if r.strip()]
        if not rows:
            return None
        parts = [p.strip() for p in rows[0].split(",")]
        return {
            "name": parts[0] if len(parts) > 0 else "NVIDIA GPU",
            "memory_total_mb": int(float(parts[1])) if len(parts) > 1 else None,
            "memory_used_mb": int(float(parts[2])) if len(parts) > 2 else None,
            "driver": parts[3] if len(parts) > 3 else "",
        }
    except Exception:
        return None


def _torch_info() -> dict:
    spec = importlib.util.find_spec("torch")
    if spec is None:
        return {"installed": False, "version": None, "cuda_available": False}
    try:
        import torch  # type: ignore
        return {"installed": True, "version": getattr(torch, "__version__", "?"),
                "cuda_available": bool(torch.cuda.is_available()),
                "cuda_version": getattr(torch.version, "cuda", None)}
    except Exception as exc:  # noqa: BLE001
        return {"installed": False, "version": None, "cuda_available": False, "error": str(exc)[:120]}


def _backend_probe(item: dict) -> dict:
    repos_root = _repos_root()
    env_dir = os.environ.get(item["env_key"], "").strip()
    repo = Path(env_dir) if env_dir else repos_root / item["id"]
    probe = {
        "id": item["id"],
        "repo_dir": str(repo),
        "repo_present": bool((repo / item["entry"]).exists()) if item["entry"] else False,
        "weights_present": False,
        "weight_files": [],
        "ready": False,
        "env_key": item["env_key"],
    }
    if probe["repo_present"]:
        files: list[str] = []
        for pattern in item.get("weights_glob", []):
            if "**" in pattern:
                files += [str(p) for p in repo.glob(pattern)]
            else:
                files += [str(p) for p in repo.glob(pattern)]
        files = [f for f in files if Path(f).is_file() and Path(f).stat().st_size > 5 * 1024 * 1024]
        probe["weight_files"] = [str(Path(f).relative_to(repo)) for f in files[:6]]
        probe["weights_present"] = bool(files)
    probe["ready"] = bool(probe["repo_present"] and probe["weights_present"])
    return probe


def runtime_status() -> dict:
    gpu = _gpu_info()
    torch = _torch_info()
    backends = []
    for item in MODEL_CATALOG:
        b = _backend_probe(item)
        b["name"] = item["name"]
        backends.append(b)
    ready_any = any(b["ready"] for b in backends if b["id"] in ("diffbrush", "onedm", "tgc_diff"))
    return {
        "gpu": gpu,
        "torch": torch,
        "repos_root": str(_repos_root()),
        "backends": backends,
        "any_diffusion_ready": ready_any,
        "execution_mode": "diffusion_runtime" if ready_any else "local_sim",
        "note": "扩散模型仓库/权重由用户自行下载放置；当前环境未检测到可执行的扩散推理运行时，生成默认使用本地风格模拟引擎。",
    }


def _sanitize_label(label: str) -> str:
    label = (label or "").replace("\t", " ").replace("\r", " ").replace("\n", " ⏎ ").strip()
    return label[:400]


def export_training_manifest(model_id: str, profile: dict, style: dict, samples: list[dict]) -> dict:
    """把训练所需的图片、标签、风格向量与推荐命令整理到 data/models/<id>/。"""
    out_dir = MODEL_DIR / model_id
    ds_dir = out_dir / "dataset"
    ds_dir.mkdir(parents=True, exist_ok=True)
    entries = []
    label_lines = ["image\tlabel\tquality\tlabel_status"]
    for i, s in enumerate(samples, start=1):
        src = Path(s.get("processed_path") or "")
        if not src.is_absolute():
            src = DATA_DIR / src
        if not src.exists():
            continue
        fname = f"{i:03d}.png"
        dst = ds_dir / fname
        shutil.copyfile(src, dst)
        label = _sanitize_label(s.get("label") or "")
        metrics = s.get("metrics") or {}
        entries.append({
            "id": s["id"], "file": f"dataset/{fname}", "label": s.get("label") or "",
            "label_status": s.get("label_status", ""), "quality": metrics.get("quality"),
            "metrics": metrics,
        })
        label_lines.append(f"{fname}\t{label}\t{metrics.get('quality', '')}\t{s.get('label_status', '')}")
    (out_dir / "labels.tsv").write_text("\n".join(label_lines) + "\n", encoding="utf-8")
    manifest = {
        "model_id": model_id,
        "profile": {"id": profile["id"], "name": profile["name"]},
        "created_at": profile.get("updated_at"),
        "style": style,
        "sample_count": len(entries),
        "samples": entries,
        "dataset_dir": str(ds_dir),
        "labels_tsv": str(out_dir / "labels.tsv"),
        "recommended": {
            "backend": "diffbrush",
            "why": "DiffBrush 支持整行中文手写扩散、MIT 许可，官方权重为英文 IAM；中文需用 CASIA-HWDB 或本清单微调。",
            "fallbacks": [
                "One-DM：样本极少时做词级 one-shot 风格验证；中文需重训。",
                "TGC-Diff：中文行级备选，级联扩散但需确认许可证。",
            ],
            "training_command_hint": "见 docs/MODELS.md「训练与微调」一节；先在 DiffBrush 仓库把 labels.tsv 转成其数据加载器格式。",
        },
        "notes": [
            "图片为清洗后的白底墨迹图，标签由 GLM-4V-Flash 识图（不可用时降级 GLM-4.1V-Thinking-Flash）或人工校对产生。",
            "若标签为空，请先在样本页点击「识图转写」补全标签。",
            "导出工具：InkPlot Studio 0.1.0",
        ],
    }
    import json
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"manifest_path": str(manifest_path), "dataset_dir": str(ds_dir), "count": len(entries)}


def recommended_backend(sample_count: int) -> str:
    if sample_count >= 5:
        return "diffbrush"
    return "onedm"
