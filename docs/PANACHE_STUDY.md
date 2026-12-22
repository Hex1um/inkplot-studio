# Panache 仓库研究笔记（2026-12-21）

> 研究对象：<https://github.com/SXP-Simon/Panache>（本地快照 `research/PanacheFull/`，v1.27.1，AGPL-3.0-only）。
> 目的：为「拓竹笔迹打字机上位机」吸收成熟的手写稿生成与纸面合成经验，并厘清它**能**与**不能**替我们做的事。

## 1. 一句话结论

Panache 是一个 **Flutter + Rust 的跨平台手写页生成器**：它把 Markdown / LaTeX / 表格 / 流程图 / 电路图排成手写稿，画在**内置纸样**或**用户拍的纸张照片**上，可导出 PNG / PDF / ZIP，并通过本地 MCP 交给 AI 客户端排版、复查、改稿。

它**不是**扩散模型，也**不提供「上传几张手写照片 → 训练出个人字体」的能力**。它的「像手写」来自三件事：

1. 用户选择/导入的 **TTF/OTF 手写字体**（自带 9 个中文手写字体，约 68 MB，含霞鹜文楷、李国夫手写体、志莽行书、神韵英子楷书等）；
2. 基于 handright 思路的 **字形级随机扰动**（位置、旋转、行距、字距、墨深、划改）；
3. **底纸 / 照片合成**（纸纹、格线、透视、景深、墨色受底纸光照影响）。

因此：**Panache 的强项是「渲染与纸张真实感」，不是「笔迹身份建模」**。我们要做的个人字体，需要的是「我们的风格模型 + 扩散后端（DiffBrush/One-DM）」；Panache 则给了我们一套更成熟的「字迹落到纸上」的工程答案。

## 2. 仓库盘点

| 项 | 事实 |
|---|---|
| 许可 | **AGPL-3.0-only**（网络分发/修改需开源；不能直接拷贝代码进闭源项目；字体资产另有各自许可，见 `assets/licenses/FONT-LICENSES.md`） |
| 版本 | `VERSION` = 1.27.1（2026-12-21） |
| Star（抓取时） | 1,154 |
| 技术栈 | Rust 1.94.1（核心/服务/MCP）+ Flutter 3.47.5 / Dart 3.13.4（客户端） |
| 规模 | `crates/` 下 181 个 `.rs`，`app/lib/` 下 168 个 `.dart`，Rust 集成测试 31 个文件，Flutter 测试 102 个文件 |
| 下载快照 | codeload 源码包约 69 MB（解压 109 MB），含 68 MB 字体资产 |

### 2.1 Crate 分工

| crate | 职责 |
|---|---|
| `handwriting-core` | 字体加载与回退、排版、扰动、墨迹效果、纸样、照片投影、文档导入（PDF/DOCX）、PNG/PDF/ZIP 导出；不依赖 HTTP/Flutter |
| `handwriting-bridge` | 移动端 C ABI：`handwriting_bridge_call/free`，后台任务、进度、取消、异步结果 |
| `handwriting-server` | HTTP API + WebSocket + SQLite 任务队列 + 下载租约 + 静态托管；桌面用带随机端口/令牌的 sidecar |
| `panache-mcp` | stdio MCP：分节存稿、按页预览、逐字微调、复查对比、导出；还包含 paper guides、focus、RSI 实验等 |

### 2.2 核心渲染管线（`handwriting-core/src/render.rs` 及子模块）

1. **参数**（`parameters.rs`）：`font_size / line_spacing / 四边 margin / perturb_{x,y,theta}_sigma / ink_depth_sigma / ink_thickness / ink_softness / ink_opacity / fill / strikethrough_* / paper_pattern / underlines / homework / grid_layout / seed / preview` 等 60+ 项。
2. **文本解析**（`text/`）：Markdown、LaTeX 数学节点（分式、根式、上下标、求和、矩阵、化学式、箭头……）、表格、CircuiTikZ 电路/流程图、插图。
3. **排版**（`paragraph.rs / line.rs / units.rs / composition.rs / optical.rs / rhythm.rs`）：逐字/逐词成行，计算行盒与垂直位置，处理右对齐、光学字距、连续书写节奏、作业版心；分页由外层驱动。
4. **字形**（`fonts.rs / render/glyph*`）：`fontdue` 栅格化字形；`FontBook` 维护主字体 + 备用链（霞鹜文楷、霞鹜漫黑、李国夫手写体、悠哉手写体），缺字时回退；公式/电路/表格/流程图由 `render/glyph/pen*` 用笔路直接「画」出来，线宽随正文字体。
5. **墨迹**（`render/ink.rs`）：把所有字形贴到墨迹 mask 后，做**四邻域连通区域整体扰动**（`legacy_perturb`，移植自 handright 8.7.0，BSD-3-Clause 许可保留在 `licenses/`）：每个连通块加高斯位移、旋转、墨深变化，再按种子（ChaCha8）可复现地合成到画布。
6. **墨迹滤镜**（`ink_effects.rs`）：`shape()` 通过 Max/Min/Mean 可分离滤波模拟笔画**粗细**与**边缘柔化**，`composite()` 把墨迹混合到底纸/透明画布。
7. **纸张**：`blank_paper()` 依据 `paper_pattern`（Grid/Dots）或 `underlined` 画底纹；底纹与正文共享行距相位。
8. **导出**（`export.rs / export_blur.rs`）：PNG/PDF/ZIP；`Finish::Uniform/Gradient` 可按位置对成图做 0–2 px 的景深/虚焦柔化，并在 PDF 里记录；只复制底纸照片的相机/曝光 EXIF，不带 GPS 与拍摄时间。
9. **确定性**：显式 `seed: u64` + ChaCha8，固定构建可复现；`Cancellation` 原子标志贯穿逐页/逐像素循环。

### 2.3 写在照片上的纸（`photo.rs / imaging.rs / imaging/rulings.rs`）

- `identify_paper / identify_photo` 识别底纸与可写区域；
- `PaperProjection::Rotated` 处理整体旋转的纸；`PaperProjection::Rulings` 沿照片里检测到的横线建立 9 列采样 + 行高曲线，支持弯曲/透视纸面逐点投影；
- 参数里有 `photo_ink_light`（墨色受拍摄底纸光照调制的比例）与 `photo_ink_focus`（墨迹焦点梯度），让新写的字与照片里的旧字、阴影、虚焦协调；
- 另有 `guided_rows`、`flatten`、手工 `paper_guides` 校准（左右端点、弓形 `via` 点）。

### 2.4 字体体系

- 主字体由用户选择，支持上传 TTF/OTF 并在稿件里保留；`local_fonts.rs` 用 `fontdb` 建本机可搜索字体目录（Bundled / User / System，`PANACHE_USER_FONT_DIR` 可配），SHA-256 去重；
- 拉丁字体内置 Handlee、Patrick Hand、Indie Flower、Kalam、Shadows Into Light 等 OFL 字体；
- 缺字回退不改用户主字体选择；对「cmap 有映射但实际渲染为空」的手写字体做了可见字形检查（`visible_glyph`）。

### 2.5 客户端与 MCP 工程

- 客户端分层：`screens/`（页面与交互）→ `view_models/`（生成任务状态、选区拖动）→ `services/engine_contract.dart`（契约）/ `engine_gateway.dart`（传输适配）/ `workspace.dart`（业务协调）→ 平台引擎（HTTP sidecar / FFI）；UI 不直接轮询、不写偏好；
- 每个生成任务带代次，迟到响应不得覆盖新状态；取消作用于提交时的同一引擎；预览与导出绑定同一版本；
- 本地 MCP 的典型工作流：`list_fonts` → `save_section` → `preview_handwriting`（PNG / layout / review 三种视图）→ `tune_handwriting / adjust_glyphs / replace_text` → `export_handwriting`；`review` 会在原尺寸像素上比较底纸与成品（RGB 差 ≥ 8 计为可见变化），给出叠图、参考线与测量；
- 桌面 sidecar 只监听 loopback、随机访问令牌、父进程持有 stdin，EOF 即退出；文档约定「只保留稳定事实」。

### 2.6 可借鉴的具体手法清单

| 手法 | Panache 做法 | 对我们的价值 |
|---|---|---|
| 墨迹 / 底纸分离 | 透明墨迹层 + 底纸合成；透明 PNG 只留墨迹 | **高**：刀路只能从纯墨迹层提取，格线/横线必须留在预览底纸里，不能混进矢量 |
| 四邻域连通块扰动 | 每个连通块整体平移/旋转/变墨深 | 中：比逐字随机更接近手写，我们的「语义分块」可沿用类似思路 |
| 格线 / 点阵 / 横线底纹 | `paper_pattern` 与行距同相位 | **高**：用户样本正是 20×20 方格稿纸；已实现方格/横线/纯白三种底纸预览 |
| 照片底纸与透视 | 检测横线、9 列采样、投影落笔 | 中：我们的相机纸张对齐是另一条路线（单应矩阵 + 检测纸边），将来可在纸张摆放后直接叠真实拍照底纸 |
| 墨色受底纸光照 | `photo_ink_light` / `photo_ink_focus` | 中：我们已在对用户照片做局部背景 + 白平衡；可继续加入纸纹与景深 |
| 可复现种子 | ChaCha8 + 显式 seed | 高：我们已用显式种子控制手写稿，可复现 |
| 自定义 TTF | 上传并随稿保留 | **高**：已加 `INKPLOT_CJK_FONT` 环境变量支持指向任意本机个人手写字体 |
| 缺字回退 / 可见字形 | 主字体优先、备用链、cmap 空轮廓检查 | 中：当前只用系统中文字体；后续可加字体上传与回退 |
| 逐字精修 / 版本 / 复查 | 字框 ID、位移、粗细、透明度、版本对比 | 中：可作为后续「拖拽改字」功能参考 |
| MCP 工具化 | 一套工具让 AI 建稿、预览、改稿、导出 | 中：我们的上位机也可暴露 MCP，让 agent 直接驱动「生成→矢量→对准→G-code」 |

## 3. 局限与边界（必须说清）

1. **不训练个人字体**：没有图像→字体的模型；「训一个我的字体」在 Panache 里等同于「找/做一个包含我字形的 TTF 再导入」。
2. **不生成矢量刀路，也不控制打印机**：导出是位图/PDF/ZIP，没有骨架化、笔尖偏移、相机对纸、G-code/3MF。
3. **不处理真实手写样本的风格提取**：它不会从照片里估计你的倾斜角、笔宽、墨色、抖动。
4. **许可证**：AGPL-3.0-only；我们可以学习算法思想并独立实现（本项目的 Python 实现未拷贝其源码），但若直接复用其代码/分发包，需要按 AGPL 处理；字体另行核对各自许可。
5. **体量与依赖**：Rust 1.94 + Flutter 3.47 工具链；我们当前环境不安装 Flutter/Rust 工具链，也不应把整套 Panache 塞进上位机。

## 4. 我们已落地的吸收（InkPlot Studio 0.1.0）

| 学到的点 | 在 InkPlot 中的实现 |
|---|---|
| 墨迹与底纸分离 | `render_handwriting` 输出透明 RGBA 墨迹；`compose_substrate` 生成方格/横线**预览**；`art.png`（纯墨迹图）用于矢量化，`art_preview.png` 仅用于展示/下载，格线永不进入刀路 |
| 真实稿纸照片的风格提取 | 重写 `analyze_sample`：局部背景估计 → 滞后阈值（强墨迹核心 + 邻域弱墨迹）→ Hough 去除近水平/竖直格线 → 连通域去噪 → 墨迹颜色白平衡；5 张 20×20 方格稿纸手写样本的倾斜角/笔宽/墨色可稳定提取 |
| 多字体支持 | `INKPLOT_CJK_FONT` / `INKPLOT_LATIN_FONT` 可指向本机任意手写 TTF/OTF；默认用系统楷体 + Segoe Script，不随项目分发第三方字体 |
| 可复现生成 | 每次生成带显式 `seed`，同种子同内容同版式得到同一张手写稿 |
| 精细三步闭环 | 我们的「相机对准 → 刀路 → G-code」与 Panache 的「写在照片纸上」互补：它解决观感，我们解决**落到真实热床的毫米级位置**（单应矩阵 + 相机检测 + 笔尖偏移 + 边界检查 + 干跑） |
| 内容整理 | Panache 的数学/表格/电路是另一个量级；我们暂不重复造轮子，创作台只支持文本+段落的版式控制 |

## 5. 下一步路线（按价值排序）

1. **个人字体上传**：在「笔迹样本」页支持上传 TTF/OTF（`fontTools` 读取 cmap、缺字回退链），让用户用专门工具做好的个人字体直接进入「本地风格模拟」，而不是只靠环境变量。
2. **连通块扰动**：把当前逐字抖动升级为「按行/词连通块整体扰动 + 弹性形变」，更接近 Panache 的手写质感。
3. **纸面真实感**：给生成图加纸纹、轻微景深与墨色受底纸光照的调制（只用于预览层，不污染墨迹层）。
4. **字体级评测**：用 GLM 识图对生成稿做识别率评测（字准率）并与原文本对比，作为风格模型的可量化指标。
5. **MCP 控制面**：把「生成 → 矢量 → 对准 → 刀路」做成工具，让 AI 客户端直接编排整条拓竹笔绘流水线。

## 6. 核对来源

- `research/PanacheFull/README.md`、`README.zh-CN.md`、`AGENTS.md`、`CHANGELOG.md`（v1.27.1）
- `crates/README.md`、`crates/handwriting-core/src/{lib.rs,parameters.rs,render.rs,fonts.rs,local_fonts.rs,photo.rs,ink_effects.rs,export_blur.rs,imaging/rulings.rs}`
- `crates/handwriting-core/src/render/ink.rs`、`render/homework.rs`、`export/camera.rs`
- `crates/panache-mcp/tool-design.md`、`docs/flutter-architecture.md`
- 字体清单与许可：`assets/font_assets/`、`assets/licenses/`
