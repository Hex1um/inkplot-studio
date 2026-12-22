"""生成 A4「英文/数字/数学符号/公式」手写采集表（打印后按格手写，回收即可用 YOLO26-Text+PaddleOCR 入库）。

输出：data/training_material/english_math_sheet.png（2480×3508, 300dpi）与 english_math_sheet.json（每格参考内容）
用法：python scripts/make_math_sheet.py
"""
from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "training_material"
W, H = 2480, 3508
COLS = 12

UPPER = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
LOWER = list("abcdefghijklmnopqrstuvwxyz")
DIGITS = list("0123456789")
SYMBOLS = list("+-×÷=≠≈≤≥±∞∑∏∫√∂∇∈∉⊂⊃∪∩→←↑↓⇒⇔αβγθλμπσωΔΩ°′″")
FORMULAS = [
    "E = mc²", "a² + b² = c²", "∫ f(x) dx", "∑ aₙ", "lim x→0", "Hello, world!",
    "InkPlot 2026", "α + β = γ", "f(x) = sin x", "x = (-b ± √Δ) / 2a", "dx/dt", "y = kx + b",
]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    items = UPPER + LOWER + DIGITS + SYMBOLS + FORMULAS
    rows = (len(items) + COLS - 1) // COLS
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    f_title = ImageFont.truetype(r"C:\Windows\Fonts\simhei.ttf", 52)
    f_sub = ImageFont.truetype(r"C:\Windows\Fonts\simsun.ttc", 30)
    f_ref = ImageFont.truetype(r"C:\Windows\Fonts\cambria.ttc", 50)
    f_ref_cjk = ImageFont.truetype(r"C:\Windows\Fonts\simsun.ttc", 44)
    f_idx = ImageFont.truetype(r"C:\Windows\Fonts\simhei.ttf", 20)

    d.text((70, 40), "InkPlot 英文 / 数学符号 手写采集表", font=f_title, fill=(20, 20, 20))
    d.text((70, 108), "说明：每格上方灰色为参考内容，请在格子中间手写一遍；保持每格只写一个符号或一条公式，写满 1 页即可。", font=f_sub, fill=(80, 80, 80))
    top = 175
    cell_w = (W - 120) // COLS
    cell_h = min(205, (H - top - 70) // rows)
    cells = []
    for i, txt in enumerate(items):
        r, c = divmod(i, COLS)
        x0 = 60 + c * cell_w; y0 = top + r * cell_h
        x1, y1 = x0 + cell_w - 6, y0 + cell_h - 6
        d.rectangle([x0, y0, x1, y1], outline=(170, 170, 170), width=2)
        d.text((x0 + 5, y0 + 3), f"{i+1:03d}", font=f_idx, fill=(150, 150, 150))
        # 参考字（左上小灰字）
        small = txt if len(txt) <= 2 else (txt[:10] + "…" if len(txt) > 14 else txt)
        is_cjk = any("\u4e00" <= ch <= "\u9fff" for ch in txt)
        fnt = (f_ref_cjk if (is_cjk and len(txt) == 1) else (f_ref if len(txt) <= 2 else ImageFont.truetype(r"C:\Windows\Fonts\simsun.ttc", 24)))
        d.text((x0 + 12, y0 + 26), small, font=fnt, fill=(185, 185, 185))
        cells.append({"i": i + 1, "row": r + 1, "col": c + 1, "text": txt, "xyxy": [x0, y0, x1, y1]})
    p = OUT / "english_math_sheet.png"
    img.save(p, dpi=(300, 300))
    (OUT / "english_math_sheet.json").write_text(json.dumps({"page": p.name, "items": cells}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"saved {p} cells={len(items)} rows={rows} cell={cell_w}x{cell_h}")


if __name__ == "__main__":
    main()
