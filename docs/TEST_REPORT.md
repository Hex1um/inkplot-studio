# 测试与验证记录（2026-12-21）

## 1. 语法与静态检查

| 命令 | 结果 |
|---|---|
| `python -m py_compile app.py core/*.py scripts/*.py tests/*.py` | 通过 |
| `node --check web/app.js` | 通过 |
| `tests/ui_shot.js` 七个页面截图（dashboard/samples/studio/vector/camera/plot/models） | 全部渲染成功，**控制台错误 0**、请求失败 0 |

UI 截图在 `data/ui_*.png`（测试产物，不属于交付代码）。

## 2. API 端到端（独立临时目录）

`python tests/test_api_e2e.py`（`INKPLOT_DATA_DIR=<tmp>`，不触碰 `data/`；测试中不调用外部 GLM）：

```
[1] 元信息与演示数据            meta / 自动演示档案 / no-store 头         ok
[2] 档案 / 上传 / 标签校对      风格指标提取 / 人工标签 manual            ok
[3] 训练任务                     job done / manifest 含样本与标签          ok
[4] 生成手写稿                   grid 底纸预览与原图分离 / 超纸张 400 报错 ok
[5] 矢量化                       骨架中线 path_count>40 / SVG 合法         ok
[6] 相机标定 / 合成抓拍          合成自动标定 / scale_ok / 四角误差 0.48 mm ok
                                手动四角回写                              ok
[7] 上机任务 / G-code / 3MF      G28/关加热/抬落笔/G4 停留 / DRY-RUN      ok
                                3MF 内嵌 gcode 与 MD5 一致                ok
                                PATCH 笔高/速度后 G-code 更新             ok
[8] 运行时探测与选型目录         5 个模型目录完整                           ok
ALL API E2E CHECKS PASSED
```

> 发现并修复的真实缺陷：`runtime.export_training_manifest` 曾把样本的 `processed_path`（相对 `data/`）当工作目录相对路径判断存在性，导致清单 `dataset/` 为空、`sample_count=0`。修复为按 `DATA_DIR` 解析后，自测断言通过，并重新导出了本地测试档案的清单（5 张图 + labels.tsv）。

## 3. 真实手写样本验证（本地私有，不随仓库分发）

| 项 | 结果 |
|---|---|
| 原图 | 5 张 1440×1920 JPEG 方格稿纸手写笔记（本地 `data/`，仓库不包含） |
| 裁剪 | 去页眉/页脚，写作区约 1290–1306 × 1530–1555 px |
| 样式分析 | 右倾 2.98–4.36°、笔宽 0.63–0.85×、质量 82–85、photo_like=true、Hough 去格线 4–69 段/页 |
| 字体直出（默认） | 0.3 s/页；A5 方格稿纸 9 行 95 字样张 + 564 段 / 1247.8 mm 单线刀路 |
| 字符数据集 | 5 页 → 72 行有效逐格 OCR → 543 对 / 291 个不同汉字（另有更严格的 157 对 / 113 字清洗集用于字体评分） |
| Glyph2Hand 图生图 | 96×96 残差 U-Net + PatchGAN，3200 步 / 153.5 s；验证 L1 0.146、IoU 0.040，输出模糊，**未达可用标准**，保留为实验选项 |

## 4. 本地扩散 LoRA 实验（SD1.5，8 GB 显存）

环境：torch 2.7.1+cu128（RTX 5070 Laptop 8 GB，sm120 可用）、diffusers 0.43.0、peft 0.22.0、transformers 5.27.1；SD1.5 fp16 组件（unet 1.7 GB / vae 160 MB / text encoder 235 MB）。训练数据 `data/lora_dataset/`：5 页清洗稿 → 15 张 512×512 裁剪 + 同名 `.txt`。

| 运行 | 配置 | 结果 | 结论 |
|---|---|---|---|
| v1 `data/lora_writer/` | rank 8，lr 1e-4，220 步，69 s，峰值显存 3.71 GB，末 20 步平均 loss 0.0283 | 权重 6.4 MB（256 个 key）；采样输出退化为**空白棕纸 + 少量印章**（scale 0.15 即开始崩） | 学习率/步数过大，过拟合到「大面积空白纸」塌缩，**失败** |
| v2 `data/lora_writer_v2/` | rank 4，lr 2e-5，100 步，47 s | 权重正常，采样得到**连贯的毛笔书法风纸张图**（样图 `samples/sample_01..03.png`），但没有走出 SD1.5 的书法先验，也不像「工整小字课堂笔记」 | **训练链路可用，风格/内容不可用** |

结论（负面但重要）：SD1.5 风格 LoRA 只能验证「8 GB 本机可以微调扩散模型」——单步约 0.3 s、峰值显存 3.7 GB；它既不能准确写任意中文，也难以压过底模的书法先验。要「我的笔迹写任意文本」，按 `docs/TRAINING_PLAYBOOK.md` 走 24 GB 云卡的 **TGC-Diff 微调** 或 12–24 GB 的 **Qwen-Image LoRA**。

## 4.1 字形链路改造（2026-12-22 追加）

| 步骤 | 结果 |
|---|---|
| 稿纸网格/逐格识别 | 5 页 × 20 行 = 100 行条图，GLM 逐格识别格式有效 72 行（72%），缓存于 `data/char_work/` |
| 字符成对数据集 | 仅保留 20 格全满行 + 去格线/过滤贴边碎片 → **543 对 / 291 个不同汉字**（`data/char_pairs/`） |
| 字体相似度 | 8 个候选手写字体评分：志莽行书 0.4734（OFL 第 1）、李国夫手写体 0.4653（严格清洗集第 1 / 0.5132，视觉最接近）→ 直出用李国夫、模型输入用志莽行书 |
| Glyph2Hand 图生图 | 96×96 残差 U-Net + PatchGAN，3200 步 / 153.5 s / 8 GB 峰值约 4 GB；验证 L1 0.146、**IoU 0.040**，预测为浅灰模糊字影，**判定不可用**，保留为实验选项 |
| 字形直出（默认） | 0.3 s/页；新样张 `c_43f54ed4bd`（A5 方格稿纸 9 行 95 字）、矢量 `v_bcbb6007ea`（564 段 / 1247.8 mm）；观感为细笔工整手写稿，明显优于旧楷体模拟，但**不是神经网络个人字体** |
| 红激光检测 | `core/laser_spot.py` 完成：合成红点图检测/单应偏差换算（误差 < 0.05 mm 量级）；MCU 闭环未接硬件 |
| API E2E / UI | `tests/test_api_e2e.py` 全部通过（默认自动走 glyph_ttf）；dashboard/studio 截图控制台错误 0 |

## 5. 尚未验证 / 风险

1. 未在真实拓竹打印机上执行 G-code / `.gcode.3mf`（无硬件）；几何与打包只做了单元/端到端检查。
2. 真实 USB/IP 摄像头取帧未实测（无硬件）；合成相机路径已验证。
3. 扩散模型（DiffBrush / One-DM / TGC-Diff）训练与推理未在本机执行：无权重、无旧版环境、显存 8 GB 不足。
4. 自动识图的连笔/行书误识需要人工校对（已提供编辑标签入口）。

## 6. 2026-12-22 追加：OCR 主模型切换与 FontDiffuser 数据

- **OCR 主模型改为 `glm-4v-flash`**，不可用时按队列降级 `glm-4.1v-thinking-flash`：实测 520×150 测试图主模型 0.54 s 返回「见字如面 2026」；人为把主模型设为不存在时 1.32 s 降级成功；修复了 `glm-4v-flash` 的 `max_tokens ≤ 1024` 限制与 `<|begin_of_box|>` 标记清理。
- **FontDiffuser Phase 1 单风格数据集**：`data/fontdiffuser_dataset/` 已生成（train 495 对 / 264 字，test 48 对 / 29 个未见字，单风格目录 `writer0`，128×128 JPG）；配套 `scripts/build_fontdiffuser_dataset.py`、`runtime/fontdiffuser_phase1/README.md`。
- **Phase 1 单风格微调 smoke**：给本地 FontDiffuser 的 train.py 打 `--init_ckpt_dir` 补丁后，8 GB 单卡 batch 1 / fp16 跑通 3 步（18.4 s，4.3 s/it，loss 0.096→0.056，无 OOM）；产物只在 ckpt_interval 步保存。
- **FontDiffuser 推理实测**：官方权重从 HF Space 下载（402 MB），当前环境可直接跑；官方样例成功，真实手写参考 10 字 9 字正确、约 1.3 s/字（详见 `docs/FONTDIFFUSER_STUDY.md` 第 10 节）。
