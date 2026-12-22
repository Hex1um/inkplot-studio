# FontDiffuser 仓库研究笔记（2026-12-22）

> 研究对象：<https://github.com/yeungchenwa/FontDiffuser>（本地快照 `research/FontDiffuser/`，15 MB，595 stars，main 分支 2026-12 仍在更新）。
> 论文：*FontDiffuser: One-Shot Font Generation via Denoising Diffusion with Multi-Scale Content Aggregation and Style Contrastive Learning*，AAAI 2024，华南理工大学 DLVC-Lab。
> 目的：评估它能否作为 InkPlot 的「字形图 → 个人手写单字」图生图模型（替代/升级当前实验性的 Glyph2Hand U-Net）。

## 1. 一句话结论

FontDiffuser 是一个**专为「单字字形生成」设计的 96×96 像素空间扩散模型**：输入「内容字形图」（要写哪个字）+「风格参考图」（像谁的字），输出一张新的风格化字形图。它没有 SD/FLUX 那种大底模，整体只有 UNet + 内容编码器 + 风格编码器 + 可选的 SCR 风格对比模块，训练数据格式就是「内容图 + 按风格分目录的目标字形图」，**与 InkPlot 的成对字数据集高度契合**，比我们临时写的 pix2pix U-Net 更适合作为 Glyph2Hand v2 的骨架。

**但有两条硬约束**：
1. **许可**：仓库没有 LICENSE 文件，README 明确写「只能用于非商业研究；商用需联系华南理工 Lianwen Jin 教授」。InkPlot 目前是 MIT 开源仓库，因此**不能拷贝它的代码/权重进本仓库**，只能学习架构思想、独立实现，或把接入做成用户自行下载的可选运行时（并保留非商业限制说明）。
2. **SCR 第二阶段需要多风格数据**：它用同一字符在不同风格下的负样本来做风格对比学习。单人只有一种风格时无法直接搬 Phase 2；单人微调应使用 Phase 1 目标（扩散 MSE + 感知 + offset）并把「风格参考图」换成该写作者的若干真实字。

## 2. 仓库盘点

| 项 | 事实 |
|---|---|
| 论文/会议 | AAAI 2024（arXiv:2312.12142） |
| 规模 | Python 约 3,900 行核心代码；`src/`（model/build/criterion + modules 8 个）+ `dataset/` + `train.py` + `sample.py` + `gradio_app.py` + `configs/fontdiffuser.py` |
| 依赖 | Python 3.9 / PyTorch 1.13.1+cu117 / diffusers 0.22.0 / transformers 4.33.1 / accelerate 0.23.0 / info-nce-pytorch / kornia / gradio 4.8（版本偏旧，直接装到现代环境需适配） |
| 权重 | Google Drive / 百度网盘（`ckpt/`：`unet.pth`、`content_encoder.pth`、`style_encoder.pth`；SCR 另有 `scr_210000.pth`）；HF Space 有在线 Demo |
| 数据示例 | `data_examples/`（内容字形图 + 按 style 分目录的目标字，用于试跑） |
| 许可 | **仅非商业研究**；商用联系 `eelwjin@scut.edu.cn`；Copyright 2023 SCUT DLVC-Lab |
| 未完成 | README TODO：SCR 预训练脚本 "Coming Soon"、InstructPix2Pix 联动未完成 |

## 3. 模型架构（`src/model.py`、`src/build.py`、`src/modules/`）

一次前向（训练/采样）的数据流：

```
内容字形图 c (96×96×3) ──► ContentEncoder ──► 多尺度内容残差特征 F_c[0..4]
风格参考图 s (96×96×3) ──► StyleEncoder ──► 风格特征图 F_s + 池化向量 + 残差
                              │
                              └─► ContentEncoder(s) ──► 风格图的“结构特征” F_sc
噪声潜图 x_t (96×96×3) + timestep ──► UNet（MCA down / StyleRSI up）
       条件注入：
         · MCA down / mid：ChannelAttnBlock 把当前尺度 UNet 特征与同尺度 F_c 拼接 + SE 通道注意力，
           随后 SpatialTransformer 以 F_s 空间 token 做交叉注意力（风格注入）
         · StyleRSI up：OffsetRefStrucInter 用 F_c 与 F_sc 的跨注意力预测可变形卷积 offset，
           对 skip 特征做 DeformConv 对齐（“结构参考/风格-结构解耦”），再进 ResNet + 风格交叉注意力
                              ▼
                 noise_pred + offset_out_sum（offset 正则项）
```

关键点：
- **像素空间扩散**：直接在 96×96 RGB 上做 DDPM（`DDPMScheduler`，1000 步，scaled_linear β 0.0001→0.02，clip_sample），而不是 SD 潜空间；所以体量小、适合 8–24 GB 单卡，天然匹配 96×96 字形数据。
- **UNet 拓扑**（`build_unet`）：`down_block_types=(DownBlock2D, MCADownBlock2D, MCADownBlock2D, DownBlock2D)`，`up_block_types=(UpBlock2D, StyleRSIUpBlock2D, StyleRSIUpBlock2D, UpBlock2D)`，`unet_channels=(64,128,256,512)`，`layers_per_block=2`，`content_encoder_downsample_size=3`，`channel_attn=True`，SE reduction=32。
- **ContentEncoder / StyleEncoder**：沿用 CG-GAN 的 GBlock/DBlock（谱归一化、自注意力）结构，但这里是编码器；ContentEncoder 保存 5 个尺度的残差特征，StyleEncoder 输出整张风格特征图 + 全局风格向量 + 残差特征。
- **MCA（Multi-Scale Content Aggregation）**：在多个分辨率上把内容特征逐级注入 UNet，而不是只在输入端 concat，保证复杂汉字结构不丢。
- **StyleRSI（Style-guided Residual Structure Interpreter）**：用风格参考图自身的结构特征来“解释”内容 skip 特征，通过预测 DeformConv 的 offset 做局部形变对齐；offset 的均值绝对值作为 `offset_loss` 参与训练（系数 0.5），让形变平滑、不跑飞。
- **双编码器（内容 + 风格）与 CFG**：训练时以 0.1 概率丢弃条件以支持 classifier-free guidance；采样时用 DPM-Solver++（20 步，guidance 7.5，multistep order 2）。

## 4. 训练（`train.py`、`scripts/train_phase_*.sh`）

### 数据格式（`dataset/font_dataset.py`）

```
data_root/
  train/
    ContentImage/<content>.jpg        # 内容字形图（要生成哪个字）
    TargetImage/<style>/<style>+<content>.jpg   # 目标字（某风格写出的该字）
  test/ …
```

- 训练时对每个目标图，随机从**同一 style 目录**里抽另一张作为风格参考图（要求每个风格至少有 2 张字图）；负样本从**其他 style 的同字符**里抽。
- **文档/代码不一致的坑**：README 示例树写 `ContentImage/char0.png`，而 `font_dataset.py` 写死读取 `ContentImage/{content}.jpg`；自建数据请统一用 `.jpg`（或改代码）。
- 采样 `--character_input` 模式需要 `ttf/KaiXinSongA.ttf`（仓库未自带），并用 `--ttf_path` 指定一个含目标字的 TTF，把字符渲染成 96×96 内容图。

### Phase 1（主训练，`train_phase_1.sh`）

| 项 | 默认值 |
|---|---|
| 分辨率 | 96×96（内容/风格图均 96） |
| batch | 16；`gradient_accumulation_steps=1`；`max_train_steps=440000`；warmup 10000，linear，lr 1e-4，AdamW wd 1e-2 |
| 损失 | `diff_loss`（噪声 MSE）+ `0.01 × VGG16 感知损失`（relu1-2、2-2、3-2 三层特征 MSE）+ `0.5 × offset_loss` |
| 混合精度 | 默认 `no`（可切 fp16/bf16） |

### Phase 2（可选，`train_phase_2.sh`）

- 恢复 Phase 1 的 `unet.pth / content_encoder.pth / style_encoder.pth`，加载预训练 SCR（`scr_210000.pth`，冻结）。
- **SCR（Style Contrastive Representation）**：固定 VGG 提取多尺度风格特征，过 Projector 得到 2048 维风格嵌入；对生成的样本与真实正样本（随机 ResizedCrop 0.8–1.0）计算 InfoNCE（temperature 0.07），负样本为 16 个其他风格的同字符图；`loss += 0.01 × sc_loss`。
- 30000 步、lr 1e-5（constant）、warmup 1000。目的是让生成结果在风格空间更贴近参考风格。
- TODO 里的 SCR 预训练脚本尚未提供，需要直接用作者发布的 `scr_210000.pth`。

## 5. 采样（`sample.py`）

- 输入方式：`--content_image_path`（内容图）或 `--character_input --content_character "隆" --ttf_path ttf/xxx.ttf`（字符 → 用字体渲染成内容图）；`--style_image_path` 为参考风格图。
- 默认 DPM-Solver++、classifier-free、guidance 7.5、20 步、multistep；输出 `out_single.png` 与 `out_with_cs.png`（内容+风格+结果拼图）。
- 可选接 InstructPix2Pix 做后续装饰（README 展示，但代码未完成整合）。
- 论文卖点：难字（多笔画、结构复杂）与大幅风格变化（跨字体、甚至中文→韩文跨语言字形迁移）表现强于 GAN/早期扩散字形模型。

## 6. 对 InkPlot 的价值与差距

| 维度 | FontDiffuser | 我们当前的 Glyph2Hand v1 |
|---|---|---|
| 任务 | 内容字形 + 风格参考 → 风格化字形（one-shot/少样本） | TTF 字形图 → 个人手写单字（单写作者、成对） |
| 分辨率/空间 | 96×96 像素空间扩散 | 96×96 单通道 pix2pix（L1+BCE+LSGAN） |
| 内容保持 | 多尺度内容编码 + 逐级 MCA + StyleRSI 可变形 skip | 仅 U-Net 跳连 + 输入末端 concat，容易塌缩成模糊字影 |
| 风格建模 | 独立风格编码器 + 交叉注意力 + CFG；无风格类别 ID | 无独立风格编码，只靠成对数据隐式学习 |
| 训练损失 | 噪声 MSE + VGG 感知 + offset 正则 +（Phase 2）风格 InfoNCE | L1 + 墨迹 BCE + 弱对抗；无感知、无风格对比 |
| 许可 | 仅非商业研究 | 自有 MIT 实现 |
| 实测结果 | 论文报告 SOTA；本机未跑（权重在 Google Drive/百度网盘，环境需降级依赖） | 验证 L1 0.146 / IoU 0.040，输出不可用 |

**结论**：Glyph2Hand v1 失败的主要原因是架构太弱（无多尺度内容注入、无风格编码与感知损失）。FontDiffuser 的 MCA + StyleRSI + 感知损失正好补这些短板；对单写作者，可以把它当作「从预训练权重微调的 96×96 条件扩散模型」。

## 7. 如果接入：推荐路线（不改许可边界）

1. **不改本仓库代码/权重**：把 FontDiffuser 作为外部可选运行时（类似 `runtime/` 里其它模型），由用户自行从官方渠道下载权重、遵守非商业研究许可；InkPlot 只按「内容图 + 风格参考图 → 输出 96×96 字形图」调用，可放 `runtime/repos/FontDiffuser/`。
2. **数据准备（几乎零改造）**：
   - ContentImage：用某个 OFL 手写 TTF（如志莽行书）对 330 字表渲染 96×96 白底黑字→转 RGB `.jpg`；
   - TargetImage/`writer/`：同一 330 字表回收的真实手写字（每格裁成 96×96）→ `<writer>+<char>.jpg`；
   - 单风格微调时每个字至少 2 个实例（可让写作者写两遍，或用现有 5 页里同字的多次出现）；风格参考图从同目录随机抽。
3. **训练策略（8–24 GB 单卡）**：
   - 从官方 `ckpt` 初始化，**只做 Phase 1 目标**（不启用 SCR，避免负样本不足）；batch 2–8 + 梯度累积；96×96 分辨率，显存压力主要来自 UNet+双编码器+VGG 感知网络，8 GB 需 fp16/bf16 + 梯度检查点，24 GB 较稳；
   - 语言/字符集无需改模型，因为内容由字形图给出（不是字符 ID），**天然支持任意汉字**，比 One-DM/DiffBrush 的字符集限制更友好；
   - 若想保留风格对比损失，需要 ≥ 3 位写作者（每人同一批字）才能形成有意义的负样本。
4. **工程适配注意**：
   - 依赖 pin 很旧：`diffusers 0.22 / transformers 4.33 / kornia / info-nce`，需要独立 venv；`torchvision.models.vgg16(pretrained=True)` 在新版会告警/需改 `weights=`；
   - README 与 `font_dataset.py` 的图片后缀不一致（`.png` vs `.jpg`）；
   - `font_dataset.py` 的路径用 `/` 拼接，Windows 运行需注意；`--character_input` 需要自备含汉字的 TTF（可用 `assets/fonts/zhimangxing.ttf`）；
   - 生成图是 RGB 白底黑字 96×96，可直接接 InkPlot 现有流程（放大排版 → 矢量化 → 相机对准 → G-code），也可只替换 `core/glyph_engine.py` 的 `predict_char` 后端。
5. **评测**：除 L1/IoU 外，按论文补 FID、SSIM、LPIPS，并用 GLM 识图算字符准确率（AR/CR），避免再出现「loss 降了但字不可读」的情况。

## 8. 可直接借鉴的设计清单

| 设计 | 为什么值得借鉴 | 在 InkPlot 中的落点 |
|---|---|---|
| 独立 ContentEncoder + StyleEncoder，内容/风格解耦 | 同一写作者风格向量可复用，新字只换内容图 | Glyph2Hand v2 双编码器；风格参考可用 1–3 张真实字 |
| 多尺度内容注入（MCA + SE 通道注意力） | 防止复杂字/细笔画在 U-Net 深层丢失 | 替换我们单层 concat 的残差 U-Net |
| StyleRSI（跨注意力预测 offset + DeformConv） | 让参考结构的笔画按风格做局部形变 | 可用于笔画粗细/倾斜/连笔的自适应对齐 |
| 感知损失（VGG 多尺度）+ offset 正则 | 解决 L1 导致的模糊塌缩 | 我们 v1 缺少感知项是输出灰糊的主因之一 |
| 像素空间 96×96 DDPM + DPM-Solver++ 20 步 | 小显存、快采样、直接对字形分辨率 | 比 SD1.5 512px 更适合字形；未来可替换 pix2pix |
| 无字符 ID、以字形图为内容条件 | 天然覆盖任意汉字/跨语言 | 330 字之外的字也能泛化（输入用 TTF 渲染即可） |
| 风格对比学习（SCR） | 强化风格迁移、防只复制内容 | 多写作者版本可用；单人版本跳过 Phase 2 |

## 9. 核对来源

- `research/FontDiffuser/README.md`、`requirements.txt`、`configs/fontdiffuser.py`
- `src/model.py`、`src/build.py`、`src/criterion.py`、`src/modules/{unet.py,unet_blocks.py,attention.py,content_encoder.py,style_encoder.py,scr.py,scr_modules.py}`
- `train.py`、`sample.py`、`dataset/font_dataset.py`、`scripts/train_phase_1.sh`、`train_phase_2.sh`、`sample_content_character.sh`

## 10. 下载与实测记录（2026-12-22，本项目仅非商业研究）

### 权重获取（无需 Google Drive / 百度网盘）
官方 Hugging Face Space `yeungchenwa/FontDiffuser-Gradio` 内含全部推理权重，已下载到 `research/FontDiffuser/ckpt/`：

| 文件 | 大小 | 说明 |
|---|---|---|
| `unet.pth` | 300.5 MiB | 主去噪 UNet |
| `style_encoder.pth` | 78.6 MiB | 风格编码器 |
| `content_encoder.pth` | 4.6 MiB | 内容编码器 |

（SCR 的 `scr_210000.pth` 不在 HF Space 里，仅 Phase 2 需要；推理与 Phase 1 不需要。）

### 环境与兼容性
- 当前环境：Python 3.13 + torch 2.7.1+cu128 + diffusers 0.43.0 + torchvision 0.22.1；额外安装 `pygame fonttools info-nce-pytorch kornia pyyaml` 后，**`sample.py` 可直接运行**（只需忽略 diffusers 的 FutureWarning；无需降级到 Python 3.9 / diffusers 0.22）。
- RTX 5070 Laptop 8 GB 可正常加载并推理（约 402 MB 权重，无 OOM）；首次加载约 8–10 s，之后 96×96、20–25 步 DPM-Solver++ **约 1.3 s/字**。

### 实测结果

| 测试 | 输入 | 结果 |
|---|---|---|
| 官方样例 | 内容「釀」+ 书法风格参考「媚」 | 成功：生成书法体「釀」，见 `docs/assets/fontdiffuser_official_example.jpg`（左：内容，中：风格，右：生成；图源官方示例，非商业研究引用） |
| 真实手写风格参考 | 内容「智」（宋体渲染）+ 1 张真实手写「知」字块 | 生成手写感「智」，笔画粗细/连笔/结构都明显跟随参考，远好于 Glyph2Hand v1（局部样图 `research/FontDiffuser/outputs/handwriting_test/out_with_cs.jpg`，不随仓库分发） |
| 10 字批量 | 内容「智能感知是人工智能的入口」+ 同一张手写参考，25 步，含加载共 16.1 s | 9/10 字可读且风格统一；**「入」被生成为「人」**（1 字结构错误）。拼图见本地 `research/FontDiffuser/outputs/batch/strip.jpg`（上排内容字形、下排生成手写；不随仓库分发） |

### 结论与下一步
- FontDiffuser 在「字形图 → 手写单字」上**立即可用**，生成速度与显存都适合本机 8 GB；预训练权重可直接拿来做少样本风格迁移演示。
- 现有限制：① 单字级生成，整页仍需逐字生成 + 排版（可复用 `core/glyph_engine` 的排版层）；② 偶发结构错字（10 字 1 错），需用 OCR/人工抽检；③ 参考图若带格线残影会被学进去，必须用干净字块；④ 预训练模型是「多字体风格生成」，要真正稳定复刻某个写作者仍需按其数据格式做 Phase 1 微调（单风格、不启用 SCR）。
- 工程落点：新增 `runtime/fontdiffuser_runner.py`（外部调用，不把其代码/权重纳入本 MIT 仓库）；后续在 `core/glyph_engine.py` 增加 `fontdiffuser` 后端与创作台选项，仅用于非商业研究场景并保留许可提示。

## 11. Phase 1 单风格微调数据格式（2026-12-22）

详细操作见 `runtime/fontdiffuser_phase1/README.md`；转换脚本 `scripts/build_fontdiffuser_dataset.py`。

- **结构**（已生成到 `data/fontdiffuser_dataset/`）：
  `train/ContentImage/<content_key>.jpg`（128×128 印刷体字形）+ `train/TargetImage/<style>/<style>+<content_key>.jpg`（128×128 真实手写单字）；`test/` 按字符切分。
- **单风格**：`TargetImage` 下只有一个 `writer0/`；FontDiffuser 的 `FontDataset` 会从同一 style 目录随机抽另一张图作风格参考，单目录 ≥2 张即可，**不需要 Phase 2 / SCR 的多风格负样本**。
- **规模**：当前 543 对 / 291 字 → train 495 对 / 264 字，test 48 对 / 29 个未见字符；`content_key` 用样本 id（`c0001`…），同字多次出现各自成键。
- **预训练初始化**：官方 `train.py` 的 Phase 1 从零训练 44 万步；单风格微调需给 `configs/fontdiffuser.py` 加 `--init_ckpt_dir`、在 `train.py` 里加载 `unet.pth / style_encoder.pth / content_encoder.pth`（补丁代码见 README），之后用 lr 1e-5、常数调度、1–3 万步、batch 2 + 累积 4 + fp16（8 GB 保守值）微调；不启用 `--phase_2`。
- **330 字表回收后**：切格生成同样的 `metadata.jsonl + images/` 后重跑 `python scripts/build_fontdiffuser_dataset.py` 即可替换数据集；同字写两遍更好。
- **本机 smoke 已跑通**：8 GB 单卡 batch 1 / fp16 / 1 步累积，3 步共 18.4 s（约 4.3 s/it），loss 0.096→0.056，未 OOM；VGG16 感知权重需先下载就位（528 MB）。8 GB 全量 1–3 万步耗时过长，建议本机先跑 1500–3000 步小试验或租 24 GB 云卡。
