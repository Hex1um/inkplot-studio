# 拓竹写字机（InkPlot Studio）

把拓竹 3D 打印机改成手写打字机：输入文本 → 生成个人笔迹 → 矢量化 → 相机对准 → 拓竹 G-code / `.gcode.3mf`。

仓库：<https://github.com/Hex1um/inkplot-studio> · 版本 `0.1.0` · Python 3.13 + FastAPI + 原生前端（零构建）

## 架构图（本机操作与外部连接）

```mermaid
flowchart TB
    subgraph LOCAL["本机 Windows · 127.0.0.1:8765"]
        UI["浏览器 SPA<br/>创作台 / 样本 / 矢量 / 相机 / 上机"]
        API["FastAPI app.py<br/>no-store 响应头"]
        DB[("SQLite<br/>data/inkplot.db")]
        SVC["core/services.py<br/>样本·生成·矢量·刀路"]
        MEL["core/style_engine.py<br/>风格分析 / 底纸合成"]
        VEC["core/vectorize.py<br/>骨架中线 / 轮廓 / SVG"]
        CAM["core/camera.py<br/>单应矩阵 / 纸张检测"]
        GC["core/gcode.py<br/>坐标变换 / G-code / 3MF"]
        PRS["core/pressure.py<br/>落笔深浅 红→紫"]
        GEN["runtime/passage_writer.py<br/>整段手写生成"]
    end

    subgraph MODELS["本机模型与训练"]
        FD["FontDiffuser 单风格微调<br/>research/FontDiffuser/outputs/inkplot_fd_v1"]
        DATA["训练数据<br/>data/char_pairs_clean → data/fontdiffuser_dataset"]
        OCR["YOLO26-Text + PaddleOCR<br/>scripts/ocr_yolo_paddle.py"]
    end

    subgraph EXT["外部连接"]
        GLM["智谱 GLM API<br/>https://open.bigmodel.cn/api/paas/v4"]
        GPU["本机 GPU · CUDA<br/>RTX 5070 Laptop 8 GB"]
        SD["microSD 卡 / 3MF 文件<br/>拓竹打印机本地执行"]
        CAMHW["USB / IP 摄像头<br/>cv2.VideoCapture"]
    end

    UI <-->|"HTTP 127.0.0.1:8765"| API
    API <--> DB
    API --> SVC
    SVC --> MEL
    SVC --> VEC
    SVC --> CAM
    SVC --> GC
    SVC --> PRS
    SVC --> GEN

    SVC -.->|"HTTPS 上传样本图<br/>GLM-4V-Flash 转写"| GLM
    OCR --> DATA
    GEN -->|"加载权重 · CUDA 推理"| FD
    FD --> GPU
    DATA -->|"python train.py --init_ckpt_dir ckpt"| FD
    GEN -->|"压力色 PNG / SVG / ink.png"| VEC

    CAM <-->|"取帧"| CAMHW
    VEC -->|"笔迹路径 mm"| GC
    GC -->|"plate_1.gcode + MD5"| SD
    SD -->|"拓竹屏幕运行 · 冷机笔绘"| PRN["拓竹打印机热床"]
    CAM -->|"纸张四角 / 笔尖偏移"| GC
```

| 连接 | 端点 / 路径 | 用途 | 必需 |
|---|---|---|---|
| 浏览器 ↔ 后端 | `http://127.0.0.1:8765` | 全部页面操作；只监听本机回环 | 是 |
| 后端 ↔ 数据库 | `data/inkplot.db` | 档案/样本/模型/作品/矢量/刀路/任务 | 是 |
| 后端 ↔ 智谱 GLM | `https://open.bigmodel.cn/api/paas/v4`（`.env` 的 `ZHIPU_API_KEY`） | 样本自动转写；`glm-4v-flash` 主用，失败降级 `glm-4.1v-thinking-flash` | 仅自动识图 |
| 训练/生成 ↔ FontDiffuser | `research/FontDiffuser/` + `ckpt/` 或 `outputs/inkplot_fd_v1/global_step_*` | Phase 1 单风格微调与推理（仅非商业研究；代码/权重不入库） | 模型生成 |
| 训练/生成 ↔ GPU | 本机 CUDA（8 GB 可跑，batch 4 + fp16） | 训练约 3.3 step/s；推理约 1.3 s/字 | 模型生成 |
| 入库 ↔ YOLO26-Text / PaddleOCR | `data/ocr_models/yolo26m-text.pt`；本机 `PP-OCRv6_medium_rec` | 文字框检测 + 识别 | 新数据入库 |
| 打印机 | 导出 `.gcode.3mf` 或 `.gcode` → microSD / 3MF 导入 | 冷机笔绘；**3MF 导入后不要重新切片** | 上机 |
| 摄像头 | `cv2.VideoCapture` 设备号 / IP；无硬件时用合成相机 | 纸张四角检测、笔尖偏移标定、刀路投影 | 真实对准 |

## 本机操作速查

```bash
pip install -r requirements.txt
cp .env.example .env            # 填 ZHIPU_API_KEY
python app.py                   # http://127.0.0.1:8765
```

| 操作 | 命令 |
|---|---|
| 稿纸字表切字（已知标签顺序） | `python scripts/extract_worksheet_grid.py --image data/sheet_inputs/raw/p1.jpg --rows 6 --cols 20 --out data/char_pairs_sheet` |
| YOLO26-Text + PaddleOCR 入库 | `python scripts/ocr_yolo_paddle.py --images <照片...> --out data/ocr_pairs --min-score 0.86` |
| 严格质检（丢弃裁错/看不清/带格线） | `python scripts/curate_pairs.py --src data/char_pairs_sheet --out data/char_pairs_clean` |
| 构建 FontDiffuser 数据集 | `python scripts/build_fontdiffuser_dataset.py --pairs data/char_pairs_clean --out data/fontdiffuser_dataset --style writer0` |
| Phase 1 单风格微调 | 在 `research/FontDiffuser/` 运行 `python train.py --data_root <数据集> --init_ckpt_dir ckpt --output_dir outputs/inkplot_fd_v1 --train_batch_size 4 --max_train_steps 12000 --ckpt_interval 500 --learning_rate 1e-5 --lr_scheduler constant --lr_warmup_steps 200 --mixed_precision fp16 ...`（完整参数见 `runtime/fontdiffuser_phase1/`） |
| 测试集抽查 | `python scripts/eval_fontdiffuser.py --ckpt <绝对路径>/global_step_3000 --style data/char_pairs_clean/images/g0101.png --out data/fd_eval_3000` |
| 重建 YOLO 框数据集 | `python scripts/build_yolo_dataset.py` |
| 写一段文段（红→紫压力色，LaTeX 公式） | `python runtime/passage_writer.py --ckpt <绝对路径>/outputs/inkplot_chars_v4/global_step_1500 --style data/style_refs_notes/pick/ref_15.png --variants 3 --font-mm 7.0 --paper-w 200 --paper-h 128 --dpi 300 --text "文字……\nHello 2026: $E = mc^2$，$\int x^2\,dx = \frac{1}{3}$" --out data/passage_demo` |
| 抽查单字/公式模型 | `python scripts/eval_yolo_chars.py --ckpt <绝对路径>/outputs/inkplot_chars_v3/global_step_1500 --out data/chars_v3_eval`；`python scripts/eval_en_math_v2.py --ckpt <绝对路径>/outputs/inkplot_formula_v3/global_step_600 --dataset data/yolo_formula_dataset --max-chars 0 --out data/formula_v3_eval_600` |
| 生成英文/数学采集表 | `python scripts/make_math_sheet.py` → `data/training_material/english_math_sheet.png` |

## 落笔深浅（红→紫）与真实笔宽

墨迹 alpha 为 $a(x,y)\in[0,1]$，二值化后做欧氏距离变换得到局部笔画半径 $D(x,y)$，按墨迹内分位数归一化为落笔压力：

$$
P(x,y)=\operatorname{clip}\!\left(\frac{D(x,y)-q_{12}}{q_{92}-q_{12}},\,0,\,1\right),\qquad q_k=\operatorname{percentile}\{D(x,y)\mid a>0.45\}_k
$$

颜色随压力从红到紫线性插值（分段）：

$$
\mathbf{c}(P)=(1-P)\,\mathbf{c}_{\text{red}}+P\,\mathbf{c}_{\text{purple}},\qquad
\mathbf{c}_{\text{red}}=\#\mathrm{E53935},\;\mathbf{c}_{\text{purple}}=\#\mathrm{4A148C}
$$

- 字迹宽窄直接取墨迹 alpha，不做等宽描边；SVG 用轮廓填充 $\Rightarrow$ 线宽 = 真实笔迹粗细；
- PNG：纸色底按 $a$ 与 $\mathbf{c}(P)$ 合成；同时导出 `ink.png`（白底黑字，供矢量化/G-code）、`pressure_map.png`、`passage_pressure.svg`、`result.json`。

## 防重复：同一个字多次出现时形态不同

字 $c$ 的第 $k$ 次出现取变体序号 $v=k\bmod K$（默认 $K=3$），每个变体使用**不同的真实字风格参考图**（默认从 `data/yolo_chars_dataset` 取 8 张：`zh_005,zh_015,en_001,en_004,en_007,en_010,zh_030,zh_040`）和不同扩散种子：

$$
s_{c,v}=s_0+\bigl(\operatorname{ord}(c)\bmod 9973\bigr)+7919\,v,\qquad \text{style}_{c,v}=\text{ref}[v\bmod 8]
$$

重复出现（$k>0$）时再叠加逐次独立抖动：旋转 $\theta\sim\mathcal N(0,3.6^\circ)$、错切 $\gamma\sim\mathcal N(0,0.07)$、缩放 $\sigma\sim\mathcal N(0,0.065)$、基线起伏 $\sim\mathcal N(0,0.035\,\text{em})$。英文回退字形与 LaTeX 公式同样叠加随机旋转。

## 细笔画与截断修复

- 墨迹 alpha 改为 $(255-g)/205$ 的 $0.8$ 次幂（gamma 提亮浅灰细横），清零阈值由 0.10 降到 0.03；
- 排版时对 alpha 乘 1.30 增厚细笔画，避免缩放后细横低于阈值出现「截断/横空」；
- 文段按 300 dpi 生成（7 mm 字 ≈ 83 px，接近 96×96 原生分辨率），避免 200 dpi 下笔画被重采样打断。

## 页面与模块

| 页面 | 功能 | 代码 |
|---|---|---|
| 总览 | 流水线 6 阶段、统计、运行状态 | `/api/overview` |
| 笔迹样本 | 上传样本、去底/倾斜/笔宽/墨色分析、GLM 转写 + 人工校对、导出训练清单 | `core/style_engine.py`、`core/vision.py` |
| 创作台 | 正文 → 手写稿；纸张/字号/行距/页边距/底纸/种子 | `core/glyph_engine.py`、`core/services.py` |
| 矢量刀路 | 骨架中线 / 墨迹轮廓、RDP、毛刺修剪、SVG/JSON | `core/vectorize.py` |
| 相机对准 | 单应矩阵标定、纸张四角、笔尖偏移、刀路投影 | `core/camera.py` |
| 上机打印 | 坐标变换、边界检查、G-code / `.gcode.3mf` / 干跑 | `core/gcode.py` |
| 模型与设置 | 模型选型、GPU/PyTorch/GLM 连通测试、机型与相机设置 | `core/runtime.py`、`/api/runtime` |

## 生成链路现状（2026-12-22 重训）

**数据重建（全部改用 YOLO26-Text 方框直接裁剪，旧数据集/旧权重已删除）**

| 数据集 | 组成 | 裁剪方式 | 过滤 |
|---|---|---|---|
| `data/yolo_chars_dataset` | 305 对：汉字 89（字表页）+ 英文字母/数字/数学符号 216（采集表） | `data/yolo_boxes/*.json` 的 OBB 框 bbox，标签由框中心映射格子后取人工核对表 | 蓝色/青色方框线用颜色+inpaint 去除；贴边格线按几何形态抹除；不完整样本丢弃 |
| `data/yolo_formula_dataset` | 16 条：$mc^2$、$a^2$、$f(x)$、$dx$、$\frac{dx}{dt}$、$\sum a$、$E=mc^2$、$a^2+b^2=c^2$、$\int f(x)\,dx$、Hello world、Inkplot 2026、$f(x)=\sin x$、矩阵、$y=kx+b$ | 同一网格/行内 YOLO 框求并集后裁剪 | 同上 |

重建命令：`python scripts/build_yolo_dataset.py`（读取 `data/yolo_boxes/{p1,new_1,new_2}.json`）。

**模型与结果**

1. **单字模型（汉字+英文+数字+符号统一一个模型）** `outputs/inkplot_chars_v3/global_step_1500`：官方 `ckpt/` 初始化，batch 4、fp16、lr $10^{-5}$，1500 步。test 集抽查（`data/chars_v3_eval_1000/grid.jpg`）：汉字「道 大 行 我 多 用 学 分」与字母「W q X k p U」可读且风格统一。
2. **公式/词模型** `outputs/inkplot_formula_v3/global_step_600`：从单字模型 `global_step_1500` 续训 600 步（lr $5\times10^{-6}$）。抽查（`data/formula_v3_eval_600/grid.jpg`）：短式 $mc^2,a^2,b^2,c^2,f(x),dx,\frac{dx}{dt},\sum a$ 生成可读；长式（$E=mc^2$、Hello world、矩阵等）样本仅 1–2 条且部分裁剪不全，输出仍不可读。
3. **文段演示**（`data/passage_demo/`，200×128 mm @300 dpi）：中文 27 字 + 英文/数字「Hello 2026」全部由 `inkplot_chars_v3/global_step_1500` 生成；标点回退楷体；公式仍用 LaTeX 行内语法 `$...$`（matplotlib mathtext），因公式模型对长式尚不可用。防重复：同一字轮换 8 张真实字风格参考（汉字+字母混合）+ 不同种子 + 旋转/错切/缩放/基线抖动；落笔深浅红→紫。

### 2026-12-22 追加：用 5 张笔记/试卷照片继续训练

- **数据尝试**：`scripts/build_note_rows.py` 对新笔记 `new_4..new_6` 的 YOLO 框按行聚类（155 行）+ GLM 逐行转 LaTeX。抽查发现两栏排版/长公式被切分、GLM 标签与裁剪错位，**未把噪声样本混入训练**（按「看不清/裁剪错就丢弃」原则）。
- **实际利用**：从 5 张照片里筛出 7 个干净真实手写字块作为风格参考（`data/style_refs_notes/pick/`，无格线/下划线），并继续训练单字模型：从 `inkplot_chars_v3/global_step_1500` 续训 1500 步（lr $3\times10^{-6}$）→ `outputs/inkplot_chars_v4/global_step_1500`；抽查 `data/chars_v4_eval_1500/grid.jpg`。
- **文段**：`data/passage_demo/` 改用 `chars_v4/global_step_1500` + 笔记真实字块作风格参考（variant 轮换），字形比上一版更细、更斜、更接近日常笔记手写；公式仍为 LaTeX mathtext。
- **说明**：当前目标样本仍以工整字表为主，因此模型学到的是「工整版」的本人笔迹；要复刻数学笔记里的连笔/草写，需要按 330 字表用**自然书写速度**再写一遍（每字 2–3 遍）后重新入库。

### 2026-12-22 追加 2：新 5 张稿纸页（he_new_2..5）严格过滤后继续训练

- 提取：`scripts/extract_he_yolo.py` —— 网格线用 (起点, 间距) 网格搜索拟合 21 线；只用 YOLO 框裁剪；标签取行序列缓存 `data/row_seq_ocr`；**不用网格直接裁字**。
- 过滤（`is_messy/blurry` 全部丢弃）：ink_frac ∉ [0.045,0.30]、bbox 过小/过扁、贴边、连通域 >6 或主连通域 <40%、Laplacian 方差 <120（模糊）、对比度低、与印刷内容字形相关性 <0.20（裁错/半字）。
- 结果：4 页候选 224、保留 **211 对**（另 297 对网格直裁版本因错位已弃用；`data/he_chars_clean` 作废），合并 `data/chars_mix_dataset`（train 454：汉字 264 + 英数 190；test 62）。
- 续训：从 `inkplot_chars_v4/global_step_1500` 再训 1500 步（lr $3\times10^{-6}$）→ `outputs/inkplot_chars_v5/global_step_1500`；抽查 `data/chars_v5_eval_1500/grid.jpg`（度 分 杯 能 用 取 精 离 可读）。
- 文段：`data/passage_demo/` 已用 v5 权重重生成；公式仍为 LaTeX mathtext。

### 2026-12-22 追加 3：清除格线痕迹并再训（chars_v6）

- 现象：生成字里偶尔带横/竖格线残影。原因：① 部分训练目标/风格参考里仍有浅灰格线或下划线；② 采样风格参考 `ref_14` 自带下划线。
- 处理：
  1. `scripts/clean_grid_residue.py`：浅灰阈值 225 检测贴边长直线（≥42/40px）与细长孤立连通域，抹除并清掉抗锯齿边；清理 23 张；同时移除带下划线的 `ref_14.png`。
  2. 仍检测到线残片的样本直接丢弃：`yolo_chars_dataset` 丢 4（301 保留）、`he_yolo_chars` 丢 12（199 保留），重建 `data/chars_mix_dataset`（train 432 / test 59）。
  3. 从 `inkplot_chars_v5/global_step_1500` 再训 800 步（lr $3\times10^{-6}$）→ `outputs/inkplot_chars_v6/global_step_800`。
- 结果：`data/passage_demo/`、`data/passage_long/` 用 v6 重生成，抽查无格线痕迹；字迹仅余模型自身误写问题。

### 2026-12-22 追加 4：白纸手写页（zh_new_1）入库续训 → chars_v7

- 该页无格线；YOLO26-Text 检出 57 框，其中单字框 50 个（多字框不拆）。
- 标签：GLM 单字识别 + 人工逐格校对（修正 5 处：先/突/态/念/件，跳过 1 个双字框），50 → 质量过滤（模糊/碎片/形状不符丢弃 2）保留 **47 对**。
- 合并进 `data/chars_mix_dataset`：共 523 项（train 479 / test 44）；从 `inkplot_chars_v6/global_step_800` 再训 800 步（lr $2.5\times10^{-6}$）→ `outputs/inkplot_chars_v7/global_step_800`。
- `data/passage_demo/` 用 v7 重生成（增测「创新、协调、绿色、开放、共享」新字），无格线痕迹。

### 2026-12-22 追加 5：英文专项改进（英文仍不够好）

- 新 3 张英文笔记/作文页：YOLO26-Text 检出 393 框 → 候选 316 个词框 → GLM 词级 OCR + 英语词典校验（163）→ 去笔记本横线 + 形状相关性校验 + 人工规则剔除误标（`err`/`China` 等）→ 保留 **109 对英文单词/短语**（`data/eng_words_dataset`，train 98/test 11）。
- 训练了整词模型 `outputs/inkplot_en_v4/global_step_1000`（从 `chars_v7` 续训 1000 步，lr $10^{-5}$）；抽查 `data/eng_v4_eval/grid.jpg`：整词生成仍不稳定（词内字母会走形），**不作为默认**，保留作实验。
- 实测更有效的两项修复（已默认启用，`runtime/passage_writer.py`）：
  1. **英文字母专用风格参考池**：英文/数字走 `en_style_tensors`（8 张真实英文字母 + 6 张英文词目标图），汉字走笔记字块风格池；
  2. **小写 x-height 与基线对齐**：小写字母按 0.70em、大写/数字 0.95em 缩放并统一底边对齐基线（之前所有字母同高导致 HELLO 观感）。
- 结果见 `data/passage_demo/`：`Hello 2026, stay curious!` 已能清晰读出大小写混排的手写英文；公式仍为 LaTeX mathtext。

### 2026-12-22 追加 6：英文下伸字母基线修复

- 问题：`y/g/p/q/j` 等下伸字母与普通小写字母同高同底，显得像大写或被压扁。
- 修复（`runtime/passage_writer.py::latin_metrics`）：按字母类别设墨迹总高与基线关系（em 相对字号）：
  - x-height 字母 `a c e m n o r s u v w x z`：总高 0.68em，底边齐基线；
  - 上伸字母 `b d f h k l t i`：总高 0.92em，底边齐基线；
  - 下伸字母 `g p q y`：总高 0.95em，底边低于基线 0.25em；
  - `j`：总高 1.10em，底边低于基线 0.26em；
  - 大写/数字：总高 0.95em，底边齐基线。
- 验证：`data/eng_desc_check/`、`data/passage_demo/`（`Enjoy the journey, my good friend! / Hello 2026, stay curious!`），y/j/g 明显落到基线以下。

### 2026-12-22 追加 7：修复汉字断裂 + 英文候选优选

- 根因：① 文段默认主风格参考用了笔记里的数学符号/英文块（`ref_15` 等），中文汉字被带偏、笔画断裂；② 单次采样随机性大，部分字/字母走形；③ 细笔断口未桥接。
- 修复（`runtime/passage_writer.py`）：
  1. **中文风格参考池只放中文手写字**：yolo 汉字目标（zh_005/015/030/040…）→ 稿纸页汉字 → 笔记字块；英文单独用 `en_style_tensors`（英文词目标 + 英文字母目标）。
  2. **best-of 候选优选**（`--best-of 2` 默认）：每个字形生成 2 个候选，按与印刷体内容字形的形状相关性（24×24 模糊归一化内积）选最接近、最完整的一个。
  3. **断笔桥接**：CJK/Latin 合成前做 3×3 闭运算 + 2×2 轻度膨胀 + alpha 提升（×1.45），桥接细笔断口。
- 结果：`data/passage_demo/`（v7 权重 + zh_005 主参考 + best-of 2 + 中文风格池）。中文「字/温/度/心/见/光」等不再断裂；英文 `Enjoy the journey, my good friend! / Hello 2026, stay curious!` 可读（`good/curious` 等仍有字母走形，受限于 96×96 单字模型）。

## 坐标与物理约束

- 热床原点在前左，X 向右、Y 向后；工具头目标 $\mathbf{t}=\mathbf{p}_{\text{bed}}-\mathbf{o}_{\text{pen}}$（笔尖偏移 $\mathbf{o}_{\text{pen}}$ 前置时为负 Y）。
- 纸张须同时落在热床与扣除笔偏移后的可达区域内：A1 256 mm 热床 + 20 mm 偏移可放 A5；A1 mini 180 mm 选 A6/B6。
- `.gcode.3mf` 基于 `assets/a1_skeleton.gcode.3mf` 替换 `Metadata/plate_1.gcode` 并更新 MD5；冷机笔绘（加热全关、Z 抬落笔、起笔停留 3 s、可干跑）。

## 目录

```
app.py                  FastAPI 入口与静态托管
core/                   config/db/style_engine/vectorize/camera/gcode/vision/runtime/services/glyph_engine/pressure
web/                    原生 SPA（index.html / styles.css / app.js）
runtime/                fontdiffuser_runner.py / passage_writer.py / fontdiffuser_phase1 说明
scripts/                数据采集、OCR、质检、数据集构建、训练与评测脚本
assets/                 a1_skeleton.gcode.3mf、字体（liguofu.ttf 不入库）
templates/              A4 330 字训练字表模板
tests/                  test_api_e2e.py、ui_shot.js
docs/                   OCR_DATA_PIPELINE.md、FONTDIFFUSER_STUDY.md、GLYPH_PIPELINE.md、HARDWARE_LOOP.md、MODELS.md、TRAINING_PLAYBOOK.md、PANACHE_STUDY.md、TEST_REPORT.md
```

## 隐私与许可

- 仓库不含真实姓名、学号、班级、学校、手写照片、正文与 API Key；`data/`、`research/`、`.env` 均在 `.gitignore`。
- `.env` 密钥仅后端读取，不回传前端、不写日志、不进 G-code；GLM 转写会将样本图上传至智谱 API，敏感内容请先脱敏或改用本地模型。
- FontDiffuser 无 LICENSE 文件，仅限非商业研究；其代码/权重只放本机 `research/FontDiffuser/`，不随仓库分发。Panache 为 AGPL-3.0，仅学习其思路，未拷贝代码。

## 验证

```bash
python -m py_compile app.py core/*.py runtime/*.py scripts/*.py
node --check web/app.js
python tests/test_api_e2e.py
```

## 已知边界

1. 本轮微调只覆盖 116 个采集表字，集外字依赖预训练先验，可能偶发结构错误；补数据后重训即可扩展。
2. 英文/公式当前为手写体回退字形，不是模型输出；采集表回收后走同一微调链路。
3. 合成相机与 G-code 只做几何/打包验证，未在真实拓竹上执行；上机前干跑、垫板、留人看护。
4. 真实 USB/IP 摄像头取帧未在本机硬件实测；合成相机路径已验证。
5. 不通过 MQTT/FTPS 直连打印机，统一导出 `.gcode.3mf` / `.gcode`。
