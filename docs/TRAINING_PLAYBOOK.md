# 扩散模型训练路线（2026-12 核对）

目标：把「写作者的 5 页手写笔记」变成能写任意中文的扩散模型。先说结论：**8 GB 显存的本机没有能直接训出「任意中文 + 个人笔迹」的现成方案**；可行路线分三档：

| 档位 | 路线 | 能得到的 | 需要什么 | 推荐度 |
|---|---|---|---|---|
| 本机 8 GB 试验 | **SD1.5 风格 LoRA**（`scripts/train_sd15_lora.py`） | 学会「稿纸 + 蓝黑墨水 + 手写感」的**风格 LoRA**；不能准确写任意中文（SD1.5 文本渲染弱） | 本机 RTX 5070 8 GB + 约 2.5 GB 权重 | 验证训练链路 |
| 云 GPU 24 GB · 最贴合「个人笔迹」 | **TGC-Diff 微调**（ICDAR 2025 最佳论文，中文行级，MIT，带 `finetune.sh`） | 中文文本行手写；给一行参考风格即可模仿 | AutoDL/趋动云 24 GB 单卡；TGC-Diff 权重与中文行数据（百度网盘/Google Drive） | ★★★★★ |
| 云 GPU 12–24 GB · 生态最好 | **Qwen-Image / Qwen-Image-2.1 LoRA** | 任意中文内容 + 指定「手写风格」；靠触发词/描述，不是逐笔复刻 | 12 GB 实测（nf4 + 512²）或 24 GB 推荐；DiffSynth / SimpleTuner / Unsloth；10–50 张图 + 同名 `.txt` | ★★★★（文字最稳） |
| 云 GPU 24 GB+ · 学术基线 | **One-DM 微调**（ECCV 2024，MIT） | 词/短语级 1-shot 风格模仿；中文需按 CASIA 格式重训/微调 | 4 卡起官方脚本，24 GB 单卡需降 batch；中文数据集要自己按 `data_loader/loader.py` 组织 | ★★★ |
| 仅了解 | DiffInk（ICLR 2026，在线轨迹 DiT，MIT 代码 + 权重）、InkSpire（ICLR 2026，FLUX-Fill 多行页，未见代码）、InkFormer（TMLR 2026） | 轨迹/整页生成的前沿 | DiffInk 是笔迹坐标序列，不是图片；InkSpire 未放码且 FLUX 级底模 | 观望 |

> 许可证提醒：CASIA-HWDB/OLHWDB 学术免费、**商用需授权**；TGC-Diff 仓库显示 MIT（用前再核对权重页）；Qwen-Image 原版 Apache-2.0，**Qwen-Image-2.1 是研究许可**；FLUX.1-dev 系为非商用许可；FontDiffuser 仅非商业研究。

## 路线 A：本机 8 GB 的 SD1.5 风格 LoRA（已实测，仅验证链路）

**实测结果（2026-12-22，RTX 5070 Laptop 8 GB）**：15 张 512 裁剪，rank 8 / lr 1e-4 / 220 步 / 69 s / 峰值显存 **3.71 GB** → 采样塌缩成空白纸（失败）；改为 rank 4 / lr 2e-5 / 100 步 → 输出连贯但仍是底模的毛笔书法风，不像个人笔记风格（失败但链路跑通）。权重见 `data/lora_writer/`、`data/lora_writer_v2/`，样图见各自 `samples/`。**不要把它当个人字体模型**。

```bash
pip install -r requirements-lora.txt          # torch cu128 + diffusers/transformers/peft/accelerate
python scripts/prepare_lora_dataset.py        # data/models/<id>/dataset → data/lora_dataset/（512×512 + 同名 .txt）
python scripts/train_sd15_lora.py --steps 300 --rank 8 --out data/lora_writer
python scripts/train_sd15_lora.py --sample_only --lora data/lora_writer --out data/lora_writer/samples
```

- 原理：冻结 SD1.5 UNet/VAE/CLIP，只给 UNet 的 attention 投影加 rank-8 LoRA；512×512、fp16 + 梯度检查点，显存约 4–6 GB。
- 5 张训练图 = 5 页笔记的 512 随机裁剪；触发词 `writer handwriting`。
- **局限**：它学的是「页面观感/笔触风格」，提示词写「手写中文」只能得到字形像汉字的伪文字，**不能保证内容正确**，也不能当字体用。要「输入任意文本 → 你的字」，走路线 B/C。

## 路线 B：TGC-Diff 中文行级微调（最贴合「个人笔迹」）

1. 租一台 24 GB 单卡（RTX 4090 / A5000），系统选 Ubuntu + CUDA 11.8/12.1，装 Miniconda。
2. 克隆 `newbie2niubility/TGC-Diff`，按 README 下载：中文文本行数据、模板标签数据、Template Generation Model、VAE+ResNet18、Finetuned Imitating-Diff，按位置放好 `./template/`、`./.cache/`、`./weight/`。
3. 按 TGC-Diff 的数据格式，把本软件导出的行级样本（`data/models/<id>/dataset` 的整页图 → 按行切图 + 行文本）整理进 `./data` 与 `./template/temp_data`。本项目后续可补一个「行切分 + 行级 OCR」导出脚本（当前只导出页级）。
4. 修改 `finetune.sh` 里的 `--pre_train` 指向 `./weight/...`，把 batch 降到 1–2、按显存开梯度累积，先只微调 Imitating-Diff，再视效果动 Layout-Diff。
5. `sh finetune.sh` → `sh test_ch.sh`；生成结果回传 `art.png`，本上位机自动接管矢量化/对准/G-code。

**为什么优先它**：ICDAR 2025 最佳论文、原生中文文本行、MIT、唯一同时公开中文数据和 `finetune.sh` 的仓库；代价是级联双扩散，8 GB 本机不现实。

## 路线 C：Qwen-Image / Qwen-Image-2.1 LoRA（任意中文最稳）

- 底模：`Qwen/Qwen-Image`（Apache-2.0）或 `Qwen/Qwen-Image-2.1`（研究许可；社区 LoRA 多基于此 / 2512 / 2512-edit）。
- 训练框架：`modelscope/DiffSynth-Studio`（官方推荐，可 `vram_limit` offload）、`bghira/SimpleTuner`（24 GB 起，nf4/int2-quanto）、`unsloth` 文档（10–50 张 + 同名 `.txt` + 触发词）。
- 数据：把 `data/models/<id>/dataset/*.png` 与人工校对标签的简短描述配成 `xxx.png` + `xxx.txt`（例：`writer handwriting, 一页中文手写笔记，方格稿纸，蓝黑墨水，字迹工整略右倾`）。
- 参数：rank 16–32；512–768 px；batch 1 + 梯度累积 4–8；nf4/int2 量化 + 梯度检查点；lr 1e-4。
- 训练后必须用 GLM 识图对生成图做 OCR 字准率评测，不能只看「像不像」。
- 局限：LoRA 学的是「风格描述 + 触发词」，并非拿一张参考图就能 one-shot 换人；要 one-shot 参考图仍是路线 B / One-DM。

## 路线 D：One-DM 微调（词级，1-shot）

- 权重来自 Google Drive / 百度网盘 / 始智 AI；官方仅发布英文数据与权重；中文实验基于 CASIA 中文数据。
- 数据目录需要 `Chinese_content.pkl / character_dict.pkl / writer_dict.pkl / train,test LMDB / *_style_samples`；高度统一缩到 64 px。
- `train_finetune.py --one_dm <ckpt> --ocr_model model_zoo/vae_HTR138.pth --log MyStyle`；官方 4×3090，单卡 24 GB 需降 `TRAIN.IMS_PER_BATCH` 并加梯度累积。
- 适合先做「单字/短语」风格验证；整行/整页仍建议 DiffBrush/TGC-Diff。

## 路线 E：前沿但暂不落地

- **DiffInk**（ICLR 2026，`awei669/DiffInk`）：中文在线手写轨迹（N×5 坐标 + pen state），InkVAE（OCR+风格双正则）+ InkDiT；代码 MIT，权重沿用 CASIA 许可；`train_vae_ddp.sh → train_dit_ddp.sh → tune_dit_ddp.sh`。若你需要的是「可编辑笔顺/轨迹」而不是位图，这是目前最完整的 2026 方案，但它是轨迹不是图片，且为 DDP 脚本。
- **InkSpire**（ICLR 2026）：FLUX.1-Fill 多行掩码补全，中英双语行 FID 10.98；代码状态未确认，底模级别超出消费卡。
- **InkFormer**（TMLR 2026）：DiffInk 同组的后续，偏重风格化单字生成。

## 与上位机的对接

不管走哪条路线，只要外部训练/推理产物输出「白底墨迹行图/页图」，按 `runtime/README.md` 的运行时契约返回，本上位机现有的矢量化 → 相机对准 → G-code/3MF 链路可直接复用；训练数据统一从 `data/models/<id>/manifest.json + labels.tsv + dataset/` 出发。
