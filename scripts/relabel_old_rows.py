"""用「整行顺序转录」重新给 5 页旧稿纸行打标签并裁出干净单字。

背景：旧 build_char_dataset.py 的逐格 token 来自带整页文本提示的 OCR，模型会照抄提示文本，
导致 token 与真实格子错位（例如 p4 r15 的「再」实际格子里是「精」），旧 543 对里存在系统性错标。
本脚本对每个「20 格全满」的行：
  1) 裁出整行条带，交给 GLM 只按图片从左到右顺序转录 20 个字符（不给整页文本，不要求分组）；
  2) 若正好 20 个字符，则第 c 个字符就是第 c 格的标签（满行一一对应，无需对齐搜索）；
  3) 用 reextract_char_pairs.extract_clean 裁出干净 96×96 字图（去格线）。

输出：data/char_pairs_rows/{images/<id>.png, metadata.jsonl}
用法：python scripts/relabel_old_rows.py --out data/char_pairs_rows
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")
from core import vision  # noqa: E402
import build_char_dataset as B  # noqa: E402
from reextract_char_pairs import extract_clean  # noqa: E402

WORK = ROOT / "data" / "char_work"
PAGES = ROOT / "data" / "user_staging"
CACHE = ROOT / "data" / "row_seq_ocr"
CJK_RE = re.compile(r"^[\u3400-\u4dbf\u4e00-\u9fff]$")

PROMPT = (
    "图片是一行 20 格稿纸的手写内容，每格写了一个字符（含标点）。"
    "请从左到右逐格转录，只输出 20 个字符，用空格隔开；不要合并、不要解释、不要编号。"
)


def ocr_seq(p: int, r: int, strip_jpg: bytes) -> str | None:
    cache = CACHE / f"p{p}_r{r}.txt"
    if cache.exists():
        s = cache.read_text(encoding="utf-8").strip()
        return s or None
    data_url, _ = vision._prepare_image(strip_jpg)
    seq = ""
    for model in ("glm-4v-flash", "glm-4.1v-thinking-flash"):
        try:
            raw, _ = vision._chat(model, PROMPT, data_url, max_tokens=300, timeout=120)
            cand = raw.strip().strip("`").replace("\n", "")
            # 统一标点：去掉空格后长度必须为 20
            cand = re.sub(r"\s+", "", cand)
            if len(cand) == 20:
                seq = cand
                break
            last = cand
        except Exception:  # noqa: BLE001
            time.sleep(1.2)
    if not seq:
        # 缓存失败，避免重复请求
        (CACHE).mkdir(parents=True, exist_ok=True)
        cache.write_text("", encoding="utf-8")
        return None
    CACHE.mkdir(parents=True, exist_ok=True)
    cache.write_text(seq, encoding="utf-8")
    return seq


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data" / "char_pairs_rows"))
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)

    # 收集全满行
    rows = []
    for p in range(1, 6):
        for r in range(20):
            f = WORK / f"row_p{p}_r{r}.json"
            if not f.exists():
                continue
            o = json.loads(f.read_text(encoding="utf-8"))
            toks = o.get("tokens") or []
            if not o.get("ok") or len(toks) != 20 or any((t or "") == "" for t in toks):
                continue
            rows.append((p, r))
    print("full rows:", len(rows), flush=True)

    pages = {}
    for p in range(1, 6):
        im = cv2.imread(str(PAGES / f"he_page_{p}.jpg"))
        xs, ys = B.find_grid(im)
        pages[p] = (im, xs, ys)

    def task(pr):
        p, r = pr
        im, xs, ys = pages[p]
        hh, ww = im.shape[:2]
        ya, yb = max(0, int(ys[r]) - 2), min(hh, int(ys[r + 1]) + 2)
        xa, xb = max(0, int(xs[0]) - 2), min(ww, int(xs[-1]) + 2)
        strip = cv2.resize(im[ya:yb, xa:xb], None, fx=1.8, fy=1.8, interpolation=cv2.INTER_CUBIC)
        jpg = cv2.imencode(".jpg", strip, [int(cv2.IMWRITE_JPEG_QUALITY), 93])[1].tobytes()
        seq = ocr_seq(p, r, jpg)
        return p, r, seq

    seqs = {}
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for i, (p, r, seq) in enumerate(ex.map(task, rows), 1):
            seqs[(p, r)] = seq
            if i % 10 == 0:
                ok = sum(1 for v in seqs.values() if v)
                print(f"  ocr {i}/{len(rows)} ok={ok}", flush=True)

    meta = []; skipped_rows = []
    for p, r in rows:
        seq = seqs.get((p, r))
        if not seq:
            skipped_rows.append((p, r, "ocr_fail")); continue
        im, xs, ys = pages[p]
        got = 0
        for c, ch in enumerate(seq):
            if not CJK_RE.match(ch):
                continue
            xb0, xb1, yb0, yb1 = B.local_cell_bounds(im, xs, ys, r, c)
            img = extract_clean(im, xb0, xb1, yb0, yb1, pad=8)
            if img is None:
                continue
            sid = f"r{p}_{r:02d}_{c:02d}"
            img.save(out / "images" / f"{sid}.png")
            meta.append({"id": sid, "char": ch, "page": p, "row": r, "col": c, "image": f"images/{sid}.png", "source": "row_seq_ocr"})
            got += 1
        if got == 0:
            skipped_rows.append((p, r, "no_cells"))
    with open(out / "metadata.jsonl", "w", encoding="utf-8") as f:
        for m in meta:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")
    print(f"pairs={len(meta)} unique_chars={len({m['char'] for m in meta})} rows_ok={len(rows) - len(skipped_rows)}/{len(rows)} skipped={skipped_rows[:12]}")


if __name__ == "__main__":
    main()
