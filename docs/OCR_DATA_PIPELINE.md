# OCR 数据入库与落笔压力着色（2026-12-22）

## 1. 为什么要换 OCR 方案

旧链路「稿纸网格拟合 + 带整页文本提示的 GLM 逐格 OCR」有三类问题：

1. 网格检测在拍歪/边缘处偏移，标签与格子错位（如第 4 页「再」的格子里实际是「精」）；
2. 逐格 prompt 给了整页文本，模型容易照抄提示文本，而不是看图；
3. 旧稿纸裁剪 `pad=2`，格线残片粘在字块边缘，训练目标里带横线。

新链路：**YOLO26-Text 出方框 + PaddleOCR 识别**，裁剪和标签来自同一个框，不存在格线拟合错位。

## 2. 工具与脚本

| 组件 | 版本/模型 | 说明 |
|---|---|---|
| 检测 | `ultralytics 8.4.253` + `data/ocr_models/yolo26m-text.pt`（OBB，47 MB） | 直接输出旋转方框（文字区域）；稿纸单字页上基本逐字成框，笔记页按单词/词组成框 |
| 识别 | `paddleocr 3.8.0` + `PP-OCRv6_medium_rec`（`TextRecognition`，CPU，`enable_mkldnn=False`） | 仅用识别模型对方框裁剪图逐框识别；`paddlepaddle 3.3.1` 在 Python 3.13 可用 |
| 入库 | `scripts/ocr_yolo_paddle.py` | 单字符框且 `rec_score ≥ 0.86` → 拉正裁剪 → 去纸色 → 96×96 → `check_image` 质检 → `data/ocr_pairs`；多字符框存 `words.jsonl` |

```bash
python scripts/ocr_yolo_paddle.py --images data/sheet_inputs/raw/p1.jpg data/sheet_inputs/raw/p2.jpg \
    --out data/ocr_pairs --min-score 0.86
```

**实测结论（坦诚报告）**：YOLO26-Text 框质量很好（稿纸页 106 个框、笔记页 143 个框），但 PaddleOCR 的识别模型是**行/词级**训练的，对**孤立手写单字**置信度低且常认错（0.1~0.7）；对英文单词/词组识别更靠谱。因此：

- 稿纸 330 字表页：标签用字表顺序 + 严格清洗（`scripts/extract_worksheet_grid.py` → `scripts/curate_pairs.py`），得到 **116 对 / 116 字** 的高置信数据集（`data/char_pairs_clean`），本轮微调就用它；
- 新写的笔记页/采集表：用 `ocr_yolo_paddle.py`，单字只接受高置信，词/公式进 `words.jsonl`；脏样本一律丢弃（`curate_pairs.py`：贴边裁切、过小/过大、碎连通域、格线残片、贯穿底线全部 reject）。

## 3. 英文 / 数学公式书写

- 内容图按字符选字体：汉字 → 宋体；英文/数字/希腊字母/数学符号 → Cambria / Segoe UI Symbol / Arial（`scripts/build_fontdiffuser_dataset.py::pick_content_font`）；FontDiffuser 以字形图为条件，不限制字符集，同一模型可生成中/英/数字/符号；
- 生成端 `runtime/passage_writer.py`：Ascender/Descender、英文比例间距、上下标与数学符号比例排版；模型对某字符输出空白时回退手写 TTF/印刷体；标点回退楷体；
- 采集材料：`scripts/make_math_sheet.py` → `data/training_material/english_math_sheet.png`（117 格：A–Z、a–z、0–9、常用数学符号、12 条公式），打印手写回收后用 `ocr_yolo_paddle.py` 入库，重跑 `build_fontdiffuser_dataset.py` 即可把英数公式混进训练集。

## 4. 落笔深浅（红→紫）与真实笔宽

`core/pressure.py`：

1. 对墨迹 alpha 二值化并做距离变换，笔画越粗 = 落笔越深；按墨迹内距离的 12%/92% 分位归一化到 0..1，再轻微高斯平滑；
2. 压力色带：`#E53935`（红，浅/轻）→ `#D81B60` → `#9C27B0` → `#4A148C`（紫，深/重）；
3. PNG：纸色底 + 压力色墨迹，**字迹宽窄=墨迹 alpha 本身**（不做等宽描边）；
4. SVG：按 `findContours` 轮廓填充，闭合区域按内部平均压力着色，宽窄与真实笔迹一致，可直接给 InkPlot 矢量化/刀路；
5. 同时输出 `ink.png`（白底黑字墨迹，供现有矢量化/G-code）、`pressure_map.png`、`result.json`。

`runtime/passage_writer.py` 用法：

```bash
python runtime/passage_writer.py --ckpt <绝对路径>/outputs/inkplot_fd_v1/global_step_XXXX \
  --style <干净手写单字.png> --text "见字如面……\nInkPlot 2026: E = mc², ∫ x² dx = 1/3." \
  --out data/passage_demo
```
