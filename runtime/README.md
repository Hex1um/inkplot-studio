# 扩散运行时接入约定（草案）

宿主软件不捆绑扩散权重/旧版 CUDA 环境。接入外部运行时后，`/api/runtime` 的 `any_diffusion_ready` 会变为 `true`，前端「模型与设置」显示「扩散运行时就绪」。

## 目录约定

```
runtime/repos/
  DiffBrush/    # 放 DiffBrush 仓库；权重放 DiffBrush/model_zoo/*.pth 或 *.safetensors
  One-DM/       # 或 .env 里用 INKPLOT_ONEDM_DIR 指向别处
  DiffusionPen/
  TGC-Diff/
```

环境变量（见 `.env.example`）：`INKPLOT_DIFFBRUSH_DIR`、`INKPLOT_ONEDM_DIR`、`INKPLOT_DIFFUSIONPEN_DIR`、`INKPLOT_TGCDIFF_DIR`、`INKPLOT_REPOS_DIR`。

## 运行契约

1. **风格参考**：每个 `models/<id>/manifest.json` 含 `samples[].file` 与 `labels_tsv`；DiffBrush 用一张参考行图作为风格输入，One-DM 用单张参考图。
2. **生成**：输入 `{text, style_ref_images[], style_vector, out_dir, seed}`，输出 `out_dir/page_001.png`（或按行 `line_001.png`），白底、宽度 ≥ 1200 px、无底纹（底纹只由上位机的预览层合成，避免污染矢量化）。
3. **接入点**：在 `core/services.py::generate_creation` 中把 `backend != 'local_sim'` 分支改为调用外部 worker；生成结果与现在相同（写入 `art.png` / `art_preview.png`、注册 `creations` 行）。
4. **输出**：位图返回后端后，现有路径自动接管：矢量骨架 → 视图叠加 → 相机对准 → G-code / `.gcode.3mf`。

## 为什么现在不直接跑

本机 RTX 5070 Laptop 仅 8 GB 显存；DiffBrush 社区建议 ≥16 GB，官方示例为 4 卡；官方代码要求 Python 3.8 + torch 1.13.1（CUDA 11.7，不支持 RTX 50 系）。此外公开权重为英文 IAM，中文需要 CASIA-HWDB 重训。详见 `docs/MODELS.md`。
