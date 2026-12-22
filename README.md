# 墨轨 InkPlot Studio · 拓竹笔迹打字机上位机

仓库：<https://github.com/Hex1um/inkplot-studio> · `git clone https://github.com/Hex1um/inkplot-studio.git`

> 把一个人的字，写回纸上。  
> 本地 Web 上位机：笔迹样本采集 → 风格建模 → 手写稿打样 → 单线矢量刀路 → 相机纸张对准 → 拓竹 G-code / `.gcode.3mf`。

版本：**v0.1.0**（2026-12-21）· Python 3.13 + FastAPI + 原生前端（零构建）· 只监听 `127.0.0.1:8765`

## 快速开始

```bash
pip install -r requirements.txt
python app.py
# 打开 http://127.0.0.1:8765
```

首次启动会自动建库并写入一个演示档案「示例写作者」（6 张合成样本 + 风格模型 + 示例作品/矢量稿）；再次启动不会重复写入。

`.env` 从 `.env.example` 复制，至少需要智谱 Key 才能使用自动识图：

```
ZHIPU_API_KEY=...
GLM_VISION_MODEL=glm-4v-flash
GLM_VISION_FALLBACKS=glm-4.1v-thinking-flash
GLM_API_BASE=https://open.bigmodel.cn/api/paas/v4
```

`.env` 已被 `.gitignore` 忽略；密钥只在后端读取，不回传前端、不写日志、不进 G-code。

## 功能地图

| 页面 | 做什么 | 关键实现 |
|---|---|---|
| **总览** | 流水线 6 阶段、统计、运行状态、最近作品/任务 | `/api/overview` |
| **笔迹样本** | 上传/拖拽样本；去背景、估倾斜角/笔粗/墨色；GLM 自动转写标签并支持人工校对；训练风格模型并导出扩散训练清单 | `core/style_engine.py`、`core/vision.py`、`core/runtime.py` |
| **创作台** | 正文 → 手写稿；纸张预设（按热床过滤）、字号/行距/页边距/对齐/墨色/底纸（纯白/方格/横线）/种子与风格微调；最近作品切换 | `/api/generate` |
| **矢量刀路** | 骨架中线（推荐）/ 墨迹轮廓；RDP 简化、毛刺修剪、最短笔画、二值化阈值；Canvas 预览（线稿/叠加原图/原图）、SVG/JSON 导出 | `core/vectorize.py` |
| **相机对准** | 单应矩阵标定（演示相机/真实相机四点标定）；纸张自动检测 + 四角手动微调；刀路投影叠加；笔尖偏移手动或点击画面取点 | `core/camera.py` |
| **上机打印** | 纸张 → 热床 → 工具头坐标变换；参数调整并重生成；边界检查；热床俯视刀路 + 加速模拟运行；导出 `.gcode` / `.gcode.3mf` / 干跑 G-code；上机安全说明 | `core/gcode.py` |
| **模型与设置** | 5 个开源扩散模型选型矩阵与本机探测；GPU/PyTorch 状态；GLM 识图连通测试；机型与相机源设置；安全清单 | `/api/runtime`、`/api/vision/check` |

## 端到端数据流

```
笔迹图片 ──► analyze_sample ──► 清洗稿 + 风格指标（倾斜/笔宽/墨色/抖动）
                                  │
GLM-4V-Flash（主；不可用时降级 4.1V-Thinking-Flash）──► 逐行文字标签（可人工校对）
                                  ▼
                         aggregate_style ──► 风格模型 vN + data/models/<id>/{manifest.json,labels.tsv,dataset/}
                                  ▼
正文 + 版式 ──► render_handwriting ──► art.png(纯墨迹, 用于矢量化) + art_preview.png(底纸预览)
                                  ▼
                         vectorize ──► 单线笔画路径（mm，纸面坐标）
                                  ▼
相机标定 H_img→bed ──► 检测纸张四角 ──► H_paper→bed ──► 刀路投影叠加
                                  ▼
工具头目标 = H_paper→bed(笔尖点) − 笔尖偏移 ──► 边界检查 ──► G-code ──► .gcode.3mf
```

### 坐标与物理约束
- 热床坐标：原点前左，X 向右、Y 向后；工具头目标 = 落笔点 − 笔尖偏移（笔架前置时偏移 Y 为负）。
- 纸张必须放得进热床且放得进「扣除笔偏移后的可达区域」；例如 A1（256×256）+ 笔偏移 −20 mm 时 A5 可放，A1 mini（180×180）应选 A6/B6/卡片。
- `.gcode.3mf`：基于 MIT 许可的社区 A1 骨架 3MF（`assets/a1_skeleton.gcode.3mf`，来源 `ChenmingHe0126/bambu-gcode-console`）替换 `Metadata/plate_1.gcode` 并更新 MD5；**导入后不要重新切片**。也可以把 `.gcode` 拷到 SD 卡从打印机屏幕运行。
- 冷机笔绘：加热全关，E 仅作查看器虚拟挤出量；Z 升/降实现抬笔/落笔；起笔停留 3 秒供现场微调笔高；可选「干跑」全程抬笔走轨迹。

## 新链路：字形条件图生图（2026-12-22 改造）

按手绘链路图重构生成侧：`文本 → 逐字手写 TTF 字形（96×96）→ 图生图模型/字形直出 → 整页 → 矢量化 → G-code`；右侧 `笔迹拆分/粗细压力` 与硬件 `相机+激光光点+MCU闭环` 已给出设计并完成光点检测模块。详见 **`docs/GLYPH_PIPELINE.md`** 与 `docs/HARDWARE_LOOP.md`。

- **字形直出（当前默认 `glyph_ttf`）**：逐字用「李国夫手写体」栅格化并微调抖动，0.3 s/页；新样张 `data/outputs/c_43f54ed4bd/art_preview.png`（矢量化 `v_bcbb6007ea`，564 段 / 1247.8 mm）。比旧版楷体倾斜明显更接近本人细笔楷行书，但**仍是字体直出，不是学出来的个人字重**。
- **Glyph2Hand 图生图（`glyph2hand`，实验）**：5 页 → 543 对 / 291 字；残差 U-Net + PatchGAN，3200 步 / 153.5 s / RTX 5070 8 GB；验证 L1 0.146、IoU 0.040，输出仍是模糊字影，**未达可用标准，未设为默认**。
- 字体：直出用李国夫手写体（视觉最像；Panache 仓库未附再分发许可，仅个人本地使用）；模型输入用志莽行书（SIL OFL 1.1，`assets/fonts/zhimangxing.ttf` + 许可）。8 个候选字体评分见 `docs/GLYPH_PIPELINE.md`。
- 尚未完成：更干净/更大规模成对字数据、更强的条件图生图模型（ControlNet/FontDiffuser 类）、逐段粗细→压力/速度 G-code 调制、真实相机 + MCU 闭环。

## 真实手写样本验证（本地私有数据，不随仓库分发）

仓库不包含任何真实用户的照片、姓名、学号、班级或手写正文；`data/`、`research/`、`.env` 均被 `.gitignore` 排除。开发时用 5 页 20×20 方格稿纸手写样本做过本地验证，脱敏后的结论：

- 预处理：局部背景 + 滞后阈值 + Hough 去格线 + 白平衡；风格聚合可稳定得到倾斜角、笔重、墨色、抖动等参数；
- GLM 识图 5/5 成功，但存在逐字空格与误识，需人工校对（应用内提供逐样本「编辑标签」）；
- 多用户使用时请为每个写作者建立独立档案；`data/` 下的原图、标签、模型与导出物只保存在本机。

## 开源扩散模型结论（摘要）

推荐 **DiffBrush**（ICCV 2025，MIT，整行手写扩散，中文可用 CASIA 自训）为主力；**One-DM**（ECCV 2024，MIT，单图 one-shot 词级）做冷启动；DiffusionPen 为英文 5-shot 基线；TGC-Diff 为中文行级备选（许可证未明）；FontDiffuser 是字形扩散、不适合手写。**当前机器 RTX 5070 Laptop 8 GB 显存、无权重**；完整矩阵、许可与命令见 `docs/MODELS.md`。

**要真正训练**见 `docs/TRAINING_PLAYBOOK.md`（2026-12 核对）：8 GB 本机已实测 SD1.5 风格 LoRA 链路（`scripts/train_sd15_lora.py`，峰值显存 3.71 GB、220 步 69 s；但两种超参下输出要么塌缩成空白纸、要么仍是毛笔书法风，**不能当个人字体**）；要「个人笔迹 + 任意中文」建议租 24 GB 云卡跑 **TGC-Diff 微调**（ICDAR 2025 最佳论文，中文行级，公开中文数据与 `finetune.sh`）；要「任意中文最稳」走 **Qwen-Image / Qwen-Image-2.1 LoRA**（12–24 GB，DiffSynth/SimpleTuner/Unsloth）；DiffInk（ICLR 2026）是在线轨迹路线、InkSpire 未放码。

## Panache 仓库研究

已通读 <https://github.com/SXP-Simon/Panache>（v1.27.1，Rust + Flutter，AGPL-3.0-only），笔记见 `docs/PANACHE_STUDY.md`。核心结论：Panache 是「手写字体 + 连通域扰动 + 纸样/照片合成 + MCP」的渲染排版工具，**不训练个人字体、不生成刀路/G-code**。已吸收：墨迹/底纸分离（格线只进预览层）、真实稿纸照片去格线与白平衡、底纸样式、显式种子可复现、本机自定义 TTF 环境变量（`INKPLOT_CJK_FONT` / `INKPLOT_LATIN_FONT`）。

## 多用户与隐私（去敏感）

- 仓库**不包含**任何真实用户的姓名、学号、班级、学校、手写照片、手写正文或 API Key；`data/`、`research/`、`.env`、`assets/fonts/liguofu.ttf`（许可待确认）均被 `.gitignore` 排除。
- 每位写作者在应用内建独立档案（`profiles` 表隔离样本/模型/作品）；演示数据只有合成样本，人物名「示例写作者」为虚构占位。
- 训练字表模板位于 `templates/training_sheet/`（A4 三页 · 330 个高频字，不含姓名）；运行 `python scripts/make_training_sheet.py` 可重新生成。
- 真实照片、标签、训练产物只写本机 `data/`；对外分享前请清空 `data/` 或只提交 `templates/`。
- 第三方模型（GLM 识图）会把样本图片发送给对应 API，敏感手写内容请先脱敏或改用本地模型。

## 相关研究笔记

- `docs/PANACHE_STUDY.md`：Panache（手写渲染/纸样/MCP）
- `docs/FONTDIFFUSER_STUDY.md`：FontDiffuser（AAAI 2024，字形内容图 + 风格参考图 → 单字字形；96×96 像素空间扩散，MCA + StyleRSI + SCR；仅非商业研究许可）。已下载权重并实测：8 GB 显存可跑，约 1.3 s/字，真实手写参考 10 字中 9 字可读；外部调用见 `runtime/fontdiffuser_runner.py`（不随仓库分发其代码与权重）
- `docs/MODELS.md` / `docs/TRAINING_PLAYBOOK.md`：扩散模型选型与训练路线
- `docs/GLYPH_PIPELINE.md` / `docs/HARDWARE_LOOP.md`：字形链路与硬件闭环方案

## 目录

```
app.py                 FastAPI 入口（页面、API、静态托管、no-store 响应头）
core/
  config.py            路径、机型/纸张预设、环境变量
  db.py                SQLite（profiles/samples/models/creations/vectors/plots/jobs/settings）
  style_engine.py      风格分析、文本渲染、底纸合成
  vectorize.py         骨架中线/轮廓、RDP、交叉口合并、排序、SVG
  camera.py            单应矩阵、合成相机、纸张检测、场景渲染
  gcode.py             坐标变换、边界检查、G-code、3MF 封装
  vision.py            GLM 识图（清理思维链/空格规范/降级/测试）
  runtime.py           扩散模型目录与本机探测、训练清单导出
  services.py          业务编排（样本/训练任务/生成/矢量/刀路）
  seed.py              首次启动演示数据
web/                   原生 SPA（index.html / styles.css / app.js）
scripts/               apply_he_labels.py 等
tests/                 API 与 UI 冒烟测试
docs/                  MODELS.md / PANACHE_STUDY.md / TEST_REPORT.md
runtime/               运行时接入约定
assets/                a1_skeleton.gcode.3mf + 许可
research/              开源仓库研究快照（不随产品发布）
```

## 验证

```bash
python -m py_compile app.py core/*.py
node --check web/app.js
python tests/test_api_e2e.py        # 后端端到端（独立临时数据库，不污染现有数据）
node tests/ui_shot.js               # 若已 npm i playwright，可对每页截图并检查控制台错误
```

详见 `docs/TEST_REPORT.md`。

## 已知边界

1. 生成默认是**本地风格模拟**（不是扩散模型）；真扩散需按 `docs/MODELS.md` 在合适 GPU 上接入。
2. 自动识图标签存在少量误识（尤其连笔/行书）；已提供逐样本「编辑标签」人工校对。
3. 合成相机与 G-code 只在本机做了几何/打包验证，**未在真实拓竹打印机上执行**；上机前必须干跑、垫板、留人看护。
4. 真实 USB/IP 摄像头取帧依赖 `cv2.VideoCapture`，本机无硬件未实测；合成相机路径已完整验证。
5. 未实现通过局域网 MQTT/FTPS 直接发送到打印机；请用导出的 `.gcode.3mf` / `.gcode`。
