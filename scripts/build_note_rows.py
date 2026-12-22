"""从 5 张新笔记/试卷照片中按 YOLO26-Text 框聚类成行，GLM 转录为 LaTeX/文本，生成公式行数据集。

- 行框：把同一行、水平相邻（列间不跨栏）的 YOLO 框求并集；
- 标签：GLM-4V-Flash 逐行转录（只输出 LaTeX/中文本身，不解释）；结果缓存 data/note_rows/ocr_cache；
- 输出：
    data/note_rows_dataset/{train,test}/...   公式/英文行（LaTeX/纯英文）→ 供公式模型续训
    data/note_text_rows/{images,metadata.jsonl} 含中文的行（供短语/风格参考）
"""
from __future__ import annotations

import json
import os
import random
import re
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")
from core import vision  # noqa: E402
from build_yolo_dataset import ink_tile, content_text, save_dataset  # noqa: E402

CACHE = ROOT / "data" / "note_rows" / "ocr_cache"
RAW = ROOT / "data/sheet_inputs/raw"
BOX = ROOT / "data/yolo_boxes"
PAGES = ["new_4", "new_5", "new_6"]   # 纯手写笔记页（new_7/8 是印刷试卷+手写解答，另行处理）
CJK_RE = re.compile(r"[\u4e00-\u9fff]")
PROMPT = (
    "这是一行手写数学/文字笔记的裁剪图。请只转录这一行的内容：数学式写成 LaTeX（不要加 $、不要代码块、不要解释），"
    "中文原样保留；看不清的部分用 ? 代替。只输出转录结果本身，无法辨认时输出 UNKNOWN。"
)


def cluster_rows(boxes: list[dict], gap_x: int = 70, min_h: int = 12, min_w: int = 26) -> list[tuple[int, int, int, int]]:
    """把同一行相邻的框合并成行外接框（不跨大间隙，避免跨栏/跨公式合并）。"""
    bs = [b for b in boxes if (b["bbox"][2] - b["bbox"][0]) >= 8 and (b["bbox"][3] - b["bbox"][1]) >= 8]
    n = len(bs); parent = list(range(n))
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb: parent[rb] = ra
    for i in range(n):
        x0, y0, x1, y1 = bs[i]["bbox"]
        for j in range(i + 1, n):
            a0, b0, a1, b1 = bs[j]["bbox"]
            oy = min(y1, b1) - max(y0, b0)
            minh = max(1.0, min(y1 - y0, b1 - b0))
            if oy < 0.35 * minh:
                continue
            gap = max(a0 - x1, x0 - a1, 0.0)
            if gap <= gap_x:
                union(i, j)
    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    rows = []
    for idxs in groups.values():
        x0 = min(bs[i]["bbox"][0] for i in idxs); y0 = min(bs[i]["bbox"][1] for i in idxs)
        x1 = max(bs[i]["bbox"][2] for i in idxs); y1 = max(bs[i]["bbox"][3] for i in idxs)
        if (x1 - x0) >= min_w and (y1 - y0) >= min_h:
            rows.append((int(x0), int(y0), int(x1), int(y1)))
    rows.sort(key=lambda r: (r[1] // 20, r[0]))
    return rows


def ocr_row(page: str, idx: int, row: tuple[int, int, int, int], jpg: bytes) -> tuple[str, str]:
    cache = CACHE / f"{page}_{idx:02d}.txt"
    if cache.exists():
        return page, cache.read_text(encoding="utf-8").strip()
    du, _ = vision._prepare_image(jpg)
    out = "UNKNOWN"
    for model in ("glm-4v-flash", "glm-4.1v-thinking-flash"):
        for _ in range(2):
            try:
                raw, _ = vision._chat(model, PROMPT, du, max_tokens=600, timeout=90)
                out = raw.strip().strip("`").replace("```latex", "").replace("```", "").strip()
                out = re.sub(r"\n+", " ", out).strip()
                if out:
                    break
            except Exception:  # noqa: BLE001
                time.sleep(1.2)
        if out and out != "UNKNOWN":
            break
    CACHE.mkdir(parents=True, exist_ok=True)
    cache.write_text(out, encoding="utf-8")
    return page, out


def main() -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    crops = []
    for page in PAGES:
        img = cv2.imread(str(RAW / f"{page}.jpg"))
        H, W = img.shape[:2]
        boxes = json.loads((BOX / f"{page}.json").read_text(encoding="utf-8"))
        rows = cluster_rows(boxes)
        print(page, "boxes", len(boxes), "rows", len(rows))
        for i, (x0, y0, x1, y1) in enumerate(rows):
            xa, ya, xb, yb = max(0, x0 - 6), max(0, y0 - 6), min(W, x1 + 6), min(H, y1 + 6)
            if xb - xa < 30 or yb - ya < 16:
                continue
            crop = img[ya:yb, xa:xb]
            jpg = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 92])[1].tobytes()
            crops.append((page, i, (xa, ya, xb, yb), jpg, crop))
    print("row crops:", len(crops), flush=True)
    texts = {}
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=3) as ex:
        futs = [ex.submit(ocr_row, p, i, r, jpg) for p, i, r, jpg, _ in crops]
        for k, f in enumerate(futs, 1):
            p, txt = f.result(); texts[(p, k - 1)] = txt
            if k % 20 == 0:
                print("  glm", k, "/", len(crops), round(time.time() - t0, 1), "s", flush=True)

    formulas = []; text_rows = []; report = []
    TR = ROOT / "data/note_text_rows"; (TR / "images").mkdir(parents=True, exist_ok=True)
    n_txt = 0
    for page, i, rect, jpg, crop in crops:
        txt = texts.get((page, i), "").strip()
        if not txt or txt == "UNKNOWN" or "?" in txt and txt.count("?") >= max(2, len(txt) * 0.35):
            report.append({"page": page, "row": i, "rect": rect, "status": "skip_unclear", "text": txt}); continue
        if CJK_RE.search(txt):
            # 含中文：存文本行（供短语/风格参考），不进公式 LaTeX 数据集
            n_txt += 1
            fn = f"{page}_{i:02d}.jpg"; cv2.imwrite(str(TR / "images" / fn), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            text_rows.append({"id": f"{page}_{i:02d}", "page": page, "row": i, "rect": rect, "text": txt, "image": f"images/{fn}"})
            report.append({"page": page, "row": i, "rect": rect, "status": "text_cjk", "text": txt})
            continue
        # 纯公式/英文行：清理前后标点、转 LaTeX
        latex = txt.strip().strip("。.,;；").strip()
        if len(latex) < 2 or len(latex) > 110:
            report.append({"page": page, "row": i, "rect": rect, "status": "skip_len", "text": txt}); continue
        tgt = ink_tile(crop, "formula")
        cont = content_text("word", latex) if re.fullmatch(r"[A-Za-z0-9 ,.!?'-]+", latex) else content_text("latex", latex)
        if tgt is None or cont is None:
            report.append({"page": page, "row": i, "rect": rect, "status": "skip_render", "text": latex}); continue
        formulas.append({"id": f"{page}_{i:02d}", "text": latex, "kind": "formula", "content": cont, "target": tgt, "info": {"page": page, "row": i}})
        report.append({"page": page, "row": i, "rect": rect, "status": "formula", "text": latex})
    # 保存公式行数据集
    save_dataset(ROOT / "data/note_rows_dataset", formulas, "笔记行公式（YOLO 框行聚类 + GLM LaTeX 转录）", test_ratio=0.1)
    with open(TR / "metadata.jsonl", "w", encoding="utf-8") as f:
        for m in text_rows:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")
    (ROOT / "data/note_rows").mkdir(parents=True, exist_ok=True)
    (ROOT / "data/note_rows/report.json").write_text(json.dumps({"formulas": len(formulas), "text_rows": n_txt, "items": report}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"formulas={len(formulas)} text_rows={n_txt} total_rows={len(crops)}")
    print("sample formulas:", [f["text"][:40] for f in formulas[:10]])


if __name__ == "__main__":
    main()
