"""生成个人字形训练字表（A4 · 3 页 · 330 个高频汉字），用于收集任意写作者的手写字形训练数据。

版式（A4 210×297mm，300 DPI）：
- 四角 8×8mm 黑色定位块（用于拍照后自动扶正/切格），坐标写入 layout.json；
- 每页 10 列 × 11 行 = 110 格；每格 18×21mm：
  上方 5.2mm 提示带（印刷提示字 + 编号），下方 15.8×15.8mm 空白书写格（淡蓝田字格）；
- 提示字与书写区分开，回收时可只裁下方书写格，印刷字不会混进墨迹。
"""
from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "training_material"
OUT.mkdir(parents=True, exist_ok=True)
DPI = 300
S = DPI / 25.4
W_MM, H_MM = 210.0, 297.0
W, H = int(round(W_MM * S)), int(round(H_MM * S))

# 高频汉字（约前 330，覆盖现代汉语文本约 60%+）
RAW = """
的 一 是 不 了 在 人 有 我 他 这 个 们 中 来 上 大 为 和 国 地 到 以 说 时 要 就 出 会 可 也 你
对 生 能 而 子 那 得 于 着 下 自 之 年 过 发 后 作 里 用 道 行 所 然 家 种 事 成 方 多 经 么 去
法 学 如 都 同 现 当 没 动 面 起 看 定 天 分 还 进 好 小 部 其 些 主 样 理 心 她 本 前 开 但
因 只 从 想 实 日 军 者 意 无 力 它 与 长 把 机 十 民 第 公 此 已 工 使 情 明 性 知 全 三 又
关 点 正 业 外 将 两 高 间 由 问 很 最 重 并 物 手 应 战 向 头 文 体 政 美 相 见 被 利 什 二
等 产 或 新 己 制 身 果 加 西 斯 月 话 合 回 特 代 内 信 表 化 老 给 世 位 次 度 门 任 常 先
海 通 教 儿 原 东 声 提 立 及 比 员 解 水 名 真 论 处 走 义 各 入 几 口 认 条 平 系 气 题 活
尔 更 别 打 女 变 四 神 总 何 电 数 安 少 报 才 结 反 受 目 太 量 再 感 建 务 做 接 必 场 件
计 管 期 市 直 德 资 命 山 金 指 克 许 统 区 保 至 队 形 社 便 空 决 治 展 马 科 司 五 基 眼
书 非 则 听 白 却 界 达 光 放 强 即 像 难 且 权 思 王 象 完 设 式 色 路 记 南 品 住 告 类 求
据 程 北 边 死 张 该 交 规 万 取 拉 格 望 觉 术 领 共 确 传 师 观 清 今 切 院 让 识 候 带 导
"""


def build_chars() -> list[str]:
    seen: set[str] = set(); out: list[str] = []
    for ch in RAW.split():
        if len(ch) != 1 or ch in seen:
            continue
        seen.add(ch); out.append(ch)
    return out


def font(name: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(Path(r"C:\Windows\Fonts") / name), size)


def main() -> None:
    chars = build_chars()[:330]
    # 若不足 330，用常用字补足（此处打印提示便于维护）
    print("chars", len(chars), "unique", len(set(chars)))
    cols, rows = 10, 11
    per_page = cols * rows
    pages = (len(chars) + per_page - 1) // per_page
    grid_x0, grid_y0 = 15.0, 44.0
    cell_w, cell_h = 18.0, 21.0
    prompt_h = 5.2
    line_c = (143, 176, 204)       # 淡蓝格线
    cross_c = (208, 220, 233)      # 更淡的田字格
    text_c = (38, 42, 48)
    muted = (110, 122, 134)

    f_title = font("msyhbd.ttc", int(5.6 * S))
    f_inst = font("msyh.ttc", int(2.9 * S))
    f_prompt = font("msyh.ttc", int(3.85 * S))
    f_idx = font("msyh.ttc", int(1.9 * S))
    f_foot = font("msyh.ttc", int(2.2 * S))

    def mm(v: float) -> int:
        return int(round(v * S))

    def dashed_line(d: ImageDraw.ImageDraw, p0, p1, fill, width=2, dash=10, gap=8):
        import math
        x0, y0 = p0; x1, y1 = p1
        L = math.hypot(x1 - x0, y1 - y0)
        if L <= 0:
            return
        ux, uy = (x1 - x0) / L, (y1 - y0) / L
        t = 0.0
        while t < L:
            a = (x0 + ux * t, y0 + uy * t); b = (x0 + ux * min(L, t + dash), y0 + uy * min(L, t + dash))
            d.line([a, b], fill=fill, width=width)
            t += dash + gap

    layout = {
        "paper": "A4", "dpi": DPI, "size_mm": [W_MM, H_MM], "pages": pages,
        "fiducials_mm": {"size": 8.0, "boxes_tl": [[12, 4], [190, 4], [12, 283], [190, 283]]},
        "grid": {"x0_mm": grid_x0, "y0_mm": grid_y0, "cols": cols, "rows": rows, "cell_w_mm": cell_w, "cell_h_mm": cell_h,
                 "prompt_band_mm": prompt_h, "write_box_mm": [1.1, prompt_h, 15.8, 15.8]},
        "chars": [],
    }
    images: list[Image.Image] = []
    for pg in range(pages):
        im = Image.new("RGB", (W, H), (255, 255, 255)); d = ImageDraw.Draw(im)
        # 四角黑色定位块
        for (fx, fy) in layout["fiducials_mm"]["boxes_tl"]:
            d.rectangle([mm(fx), mm(fy), mm(fx + 8), mm(fy + 8)], fill=(0, 0, 0))
        # 页眉
        total = len(chars)
        d.text((mm(15), mm(15.2)), f"个人字形训练字表　第 {pg + 1} / {pages} 页", font=f_title, fill=text_c)
        d.text((mm(150), mm(16.4)), f"高频 {total} 字 · 每页 {per_page} 字", font=f_inst, fill=muted)
        d.text((mm(15), mm(25.2)), "写法：用平时写字的黑色中性笔，在每格下方空白方格内写上方提示的汉字；一格一字，不要描印刷字，尽量写满方格、不要出格。", font=f_inst, fill=(60, 66, 74))
        d.text((mm(15), mm(31.2)), "回收：每页正对、光线均匀拍一张清晰照片（必须包含四角黑色定位块），三页分别拍照发回；建议先写第 1 页（最高频 110 字）。", font=f_inst, fill=(60, 66, 74))
        d.line([mm(15), mm(38.5), mm(195), mm(38.5)], fill=(205, 213, 222), width=3)
        # 格子
        for r in range(rows):
            for c in range(cols):
                idx = pg * per_page + r * cols + c
                if idx >= len(chars):
                    break
                ch = chars[idx]
                x = grid_x0 + c * cell_w; y = grid_y0 + r * cell_h
                d.rectangle([mm(x), mm(y), mm(x + cell_w), mm(y + cell_h)], outline=line_c, width=4)
                d.line([mm(x), mm(y + prompt_h), mm(x + cell_w), mm(y + prompt_h)], fill=line_c, width=3)
                # 提示字
                bbox = d.textbbox((0, 0), ch, font=f_prompt)
                tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
                px = mm(x + cell_w / 2) - tw / 2 - bbox[0]
                py = mm(y + prompt_h / 2) - th / 2 - bbox[1]
                d.text((px, py), ch, font=f_prompt, fill=(45, 50, 58))
                # 编号
                tag = f"P{pg + 1}-{idx - pg * per_page + 1:03d}"
                tb = d.textbbox((0, 0), tag, font=f_idx)
                d.text((mm(x + cell_w - 1.1) - (tb[2] - tb[0]), mm(y + 0.55)), tag, font=f_idx, fill=(150, 160, 170))
                # 书写格：田字格淡虚线
                wx0, wy0 = x + 1.1, y + prompt_h + 0.5
                ww = 15.8
                wm_x, wm_y = wx0 + ww / 2, wy0 + ww / 2
                dashed_line(d, (mm(wm_x), mm(wy0)), (mm(wm_x), mm(wy0 + ww)), cross_c, 2, 8, 8)
                dashed_line(d, (mm(wx0), mm(wm_y)), (mm(wx0 + ww), mm(wm_y)), cross_c, 2, 8, 8)
                layout["chars"].append({"page": pg + 1, "row": r + 1, "col": c + 1, "index": idx + 1, "char": ch,
                                        "tag": tag, "write_box_mm_top_left": [round(wx0, 2), round(wy0, 2)], "write_box_mm": [15.8, 15.8]})
        # 页脚
        foot = f"墨轨 InkPlot · 字形训练材料 · 第 {pg + 1} 页 / 共 {pages} 页　（拍照时请让整页平整、四角定位块清晰）"
        fb = d.textbbox((0, 0), foot, font=f_foot)
        d.text(((W - (fb[2] - fb[0])) / 2, mm(288.0)), foot, font=f_foot, fill=(140, 150, 160))
        images.append(im)
        im.save(OUT / f"handwriting_training_sheet_P{pg + 1}.png", optimize=True)
        print("page", pg + 1, "chars", [c["char"] for c in layout["chars"] if c["page"] == pg + 1][:12], "...")

    # PDF（3 页，300 DPI）
    pdf_path = OUT / "handwriting_training_sheet_330_A4.pdf"
    images[0].save(pdf_path, "PDF", resolution=DPI, save_all=True, append_images=images[1:])
    # 文本与布局
    (OUT / "chars_330.txt").write_text("\n".join(f"第{c['page']}页 第{c['row']}行 第{c['col']}列  {c['tag']}  {c['char']}" for c in layout["chars"]), encoding="utf-8")
    (OUT / "chars_330_plain.txt").write_text("".join(c["char"] for c in layout["chars"]), encoding="utf-8")
    (OUT / "layout.json").write_text(json.dumps(layout, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", pdf_path, "pages", pages, "chars", len(layout["chars"]))


if __name__ == "__main__":
    main()
