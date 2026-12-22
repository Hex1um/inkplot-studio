# 开源扩散模型选型与接入说明

核对时间：2026-12-21。完整研究笔记见 `docs/PANACHE_STUDY.md`（Panache 渲染经验）与本文件（扩散模型）。

## 1. 选型矩阵

| 模型 | 会议/许可 | 中文 | 输入粒度 | 样本需求 | 算力（论文/社区） | 结论 |
|---|---|---|---|---|---|---|
| **DiffBrush** | ICCV 2025 / MIT | 论文有中文行级实验（CASIA-HWDB）；**公开权重为 IAM 英文** | 整行/整段 + 参考行图（内容图用 Unifont 渲染） | 1–5 张参考；微调 ≥ 50 行 | 官方 4 卡；社区 24 GB 单卡可跑，16 GB 较稳 | **推荐主力**：最贴合「整页文字 → 行级手写稿 → 矢量 → 笔绘」 |
| **One-DM** | ECCV 2024 / MIT | 论文含中/日/英；**公开权重仅英文**，中文需 CASIA 重训 | 词/短语 + 单张参考 | 1 张（one-shot） | 论文自 4×3090 从头预训练约 3 天；单卡可推理 | 冷启动：少样本词级验证 |
| **DiffusionPen** | ECCV 2024 / 代码公开（以仓库为准） | 否（IAM 英文） | 英文单词 + 5 张参考 | 5 张 | SD1.5 VAE + LDM，单卡推理可行 | 英文 5-shot 基线 |
| **TGC-Diff** | ICDAR 2025 最佳论文 / 未见 LICENSE | **是**（中文行级，Layout-Diff + Imitating-Diff） | 中文行 + 风格模板行 | 少量模板行 | 级联扩散，成本高于 DiffBrush | 中文行备选；商用前必须确认许可 |
| **FontDiffuser** | AAAI 2024 / 仅非商业研究 | 是（字体字形，**不是手写**） | 内容字形图 + 风格字形图 | 1 张 | Python 3.9 + PyTorch 1.13 + CUDA 11.7 | 仅作字形结构参考，不用于手写笔迹 |

> 另：Diff-Writer（ICONIP 2023）是在线轨迹中文单字 DDPM，但未找到官方代码/权重，不列入可落地路线。

### 1.1 2025–2026 年补充（训练视角）

| 模型 | 时间/ venue | 关键事实 | 对「5 页样本训练」的意义 |
|---|---|---|---|
| **Qwen-Image / Qwen-Image-2.1 + LoRA** | 2025-08 起 | 20B MMDiT，原生强中文多行文字渲染；原版 Apache-2.0，**2.1 为研究许可**；DiffSynth-Studio 官方支持 LoRA，社区 12 GB（nf4、512²）实测、24 GB 推荐；10–50 张 + 同名 `.txt` | **任意中文最稳**；但 LoRA 学「提示词/风格」，不是一张参考图换人；训练后必须 OCR 检查字准率 |
| **TGC-Diff** | ICDAR 2025 | 见上表；中文行数据 + `finetune.sh` 均公开；Layout-Diff + Imitating-Diff 级联 | **个人笔迹首选**：先在 24 GB 云卡上微调 Imitating-Diff |
| **DiffInk** | ICLR 2026 | `awei669/DiffInk`；InkVAE（OCR+风格双正则）+ InkDiT；**在线轨迹 N×5**，CASIA-OLHWDB；代码 MIT，权重随 CASIA 许可；DDP 训练 → `tune_dit_ddp.sh` 微调 | 要「可编辑笔顺/轨迹」时唯一完整的中文全行 2026 方案；不是位图模型 |
| **InkSpire** | ICLR 2026 | FLUX.1-Fill 多行掩码补全 + LoRA，中英双语行 FID 10.98；代码状态未确认 | 方向最接近「整页手写」，但底模 12B 级、未放码，24 GB 内不现实 |
| **DiffusionPen 社区 fork** | 2026 活跃 | `ahgamut/DiffusionPen` 支持 IAM/CVL/CSAFE 多数据集 memmap、`torch.compile` 等；仍是英文单词级 | 改中文数据集可参考其数据加载工程 |
| **FontDiffuser / ALD-Font** | AAAI 2024 / 2026 | 96×96 字体扩散、1-shot；ALD-Font 用 PEFT 只更新风格相关模块 | 低显存验证「few-shot 不背参考图内容」思路可借鉴；不是手写 |

完整可执行步骤、数据格式、显存参数和许可证提醒见 **`docs/TRAINING_PLAYBOOK.md`**；FontDiffuser 的架构与接入评估见 **`docs/FONTDIFFUSER_STUDY.md`**（仅非商业研究许可，不建议直接搬进 MIT 仓库）。

### 数据集许可
- **CASIA-HWDB / OLHWDB**：学术研究免费（2020 起下载无需申请表），**商业使用需付费授权**；DiffBrush/One-DM 的中文实验均基于它。
- **SCUT-HCCDoc**：仅非商业研究，需申请。IAM 许可见其官网。

## 2. 与本机的关系（当前探测结果）

- GPU：NVIDIA GeForce RTX 5070 Laptop GPU，**8 GB 显存**，低于 DiffBrush 建议的 16 GB；
- PyTorch：未安装在宿主 Python 3.13 环境；DiffBrush/One-DM 官方环境是 Python 3.8 + torch 1.13.1（旧 CUDA，不支持 RTX 50 系）；
- 权重：未下载（Google Drive 在本机网络不可达；wisemodel 页面为 JS 保护；Hugging Face 的 One-DM 镜像为空仓库）；
- **因此当前生成走「本地风格模拟」引擎**，界面与 API 都明确标注 `backend=local_sim`，不冒充扩散模型。

## 3. 训练清单（已实现）

每次在「笔迹样本」页点击「训练风格模型」都会生成：

```
data/models/<model_id>/
  manifest.json      # 风格向量、样本列表、推荐后端、标签状态
  labels.tsv         # image \t label \t quality \t label_status
  dataset/001.png …  # 清洗后的白底墨迹图
```

- 样本标签由 **GLM-4V-Flash** 识图（不可用时降级 `glm-4.1v-thinking-flash`）自动转写，并做过「汉字间空格清理 / 被拆开的短英文数字拼接」；可在样本卡片上用铅笔按钮**人工校对**，校对后状态为 `manual`，批量识图不覆盖。
- `manifest.json` 中的 `recommended.backend = diffbrush`。

## 4. 在外部机器上跑 DiffBrush / One-DM（手动步骤）

```bash
# 1) 建议 Linux + NVIDIA GPU（≥16GB 显存更稳），按仓库 environment.yml 建 Python 3.8 环境
git clone https://github.com/dailenson/DiffBrush.git
cd DiffBrush && conda env create -f environment.yml && conda activate Diffusion_Brush

# 2) 准备 model_zoo：官方预训练权重 + stable-diffusion-v1-5 的 VAE
#    （中文需用 CASIA-HWDB 或本软件导出的 dataset + labels.tsv 微调/重训）

# 3) 推理（单卡把 --nproc_per_node 改为 1；输出目录换成你的路径）
CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 generate.py \
  --cfg configs/IAM.yml --stable_dif_path ./model_zoo --dir <out_dir> \
  --pretrained_model model_zoo/<diffbrush_ckpt.pth>
```

One-DM（词级 one-shot）：

```bash
git clone https://github.com/dailenson/One-DM.git
# 权重：One-DM-ckpt.pt / vae_HTR138.pth / RN18_class_10400.pth → model_zoo/
python test.py --cfg configs/IAM64.yml --one_dm ./model_zoo/One-DM-ckpt.pt \
  --generate_type oov_u --dir ./Generated --device cuda
```

## 5. 接入本上位机的契约（下一步）

`core/runtime.py` 会探测 `runtime/repos/<id>/` 入口文件与 `model_zoo` 权重；当 `execution_mode=diffusion_runtime` 时，外部运行时需实现 `runtime/README.md` 中的约定（输入：文本、参考图、输出目录；输出：行级/页级 PNG）。当前版本在未接入时只做状态展示与清单导出，不会自动启动扩散训练/推理。
