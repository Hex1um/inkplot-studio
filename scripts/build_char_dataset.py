"""从 5 页方格稿纸照片构建「TTF 字形 → 个人手写单字」成对数据集。

链路（对应设计图左半部分）：
  稿纸照片 → 21×21 网格线检测 → 逐行 20 格视觉识别（GLM，带整页校对文本提示）
  → 每个非空格子裁出真实手写字（目标）→ 用候选手写 TTF 渲染同字（输入）
  → 灰度、去格线、统一 96×96 → 自动给候选字体打分，选最像的字体。

输出：data/char_pairs/{images,inputs,metadata.jsonl,font_ranking.json}
"""
from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.signal import find_peaks
from scipy.ndimage import uniform_filter1d

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from core import vision  # noqa: E402

PAGES_DIR = ROOT / "data" / "user_staging"
WORK = ROOT / "data" / "char_work"
OUT = ROOT / "data" / "char_pairs"
PANACHE_FONTS = ROOT / "research" / "PanacheFull" / "assets" / "font_assets"
FONT_CANDIDATES = [
    ("霞鹜文楷", PANACHE_FONTS / "霞鹜文楷.ttf"),
    ("悠哉手写体", PANACHE_FONTS / "悠哉手写体.ttf"),
    ("志莽行书", PANACHE_FONTS / "志莽行书.ttf"),
    ("神韵英子楷书", PANACHE_FONTS / "神韵英子楷书.ttf"),
    ("华阳手写体", PANACHE_FONTS / "华阳手写体.ttf"),
    ("青叶手写体", PANACHE_FONTS / "青叶手写体.ttf"),
    ("云烟体", PANACHE_FONTS / "云烟体.ttf"),
    ("李国夫手写体", PANACHE_FONTS / "李国夫手写体.ttf"),
]
SIZE = 96
CJK_RE = re.compile(r"^[\u3400-\u4dbf\u4e00-\u9fff]$")
EMPTY_TOKENS = {"□", "口", "〇", "○", "▢", "空", "空白", "_", "—空", "[]", "［］"}


def find_grid(im_bgr: np.ndarray):
    g = cv2.cvtColor(im_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    h, w = g.shape
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    px = np.mean(np.abs(gx), axis=0)
    pk, _ = find_peaks(px, distance=w // 30, prominence=np.std(px) * 0.4)
    if len(pk) != 21:
        pk, _ = find_peaks(px, distance=w // 30, prominence=np.std(px) * 0.2)
        pk = np.array(sorted(sorted(pk, key=lambda p: px[p], reverse=True)[:21]))
    xs = np.array(sorted(pk), dtype=np.float64)
    # 横向格线位于两行字之间的空隙：最小化 21 条预测线上“浓墨像素”的穿越量
    hp = cv2.GaussianBlur(g, (0, 0), 15) - g
    ink = (hp > 72).astype(np.float32)
    prof = ink.mean(axis=1)
    prof = np.convolve(prof, np.ones(3) / 3.0, mode="same")
    best = (1e9, 0.0, 77.0)
    for y0 in np.arange(0, 45.01, 0.5):
        for dy in np.arange(73.0, 80.01, 0.25):
            yy = y0 + dy * np.arange(21)
            if yy[-1] > h - 5:
                continue
            idx = np.round(yy).astype(int)
            sc = float(sum(prof[max(0, i - 1):i + 2].min() for i in idx))
            if sc < best[0]:
                best = (sc, float(y0), float(dy))
    ys = best[1] + best[2] * np.arange(21)
    return xs, ys


def local_cell_bounds(im_bgr: np.ndarray, xs: np.ndarray, ys: np.ndarray, r: int, c: int, half: int = 20):
    """在全局网格预测附近，按当前行/列局部梯度重新吸附到真实格线（页照片有倾斜和弯曲）。"""
    g = cv2.cvtColor(im_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    h, w = g.shape
    gx = np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3))
    ya, yb = max(0, int(ys[r]) - 6), min(h, int(ys[r + 1]) + 6)
    prof_x = uniform_filter1d(gx[ya:yb].mean(axis=0), size=5)
    xb = []
    for i in (c, c + 1):
        lo, hi = max(1, int(round(xs[i])) - half), min(w - 2, int(round(xs[i])) + half)
        xb.append(lo + int(np.argmax(prof_x[lo:hi + 1])))
    hp = np.maximum(cv2.GaussianBlur(g, (0, 0), 5) - g, 0)
    xa, xb2 = xb[0] + 3, max(xb[0] + 8, xb[1] - 3)
    prof_y = uniform_filter1d(hp[:, xa:xb2].mean(axis=1), size=5)
    yb_ = []
    for j in (r, r + 1):
        lo, hi = max(1, int(round(ys[j])) - half), min(h - 2, int(round(ys[j])) + half)
        yb_.append(lo + int(np.argmax(prof_y[lo:hi + 1])))
    return xb[0], xb[1], yb_[0], yb_[1]


def page_texts_from_db(profile_name: str | None = None) -> list[str]:
    """读取已校对的整页文本标签。profile_name 留空时使用当前激活档案。"""
    dbp = ROOT / "data" / "inkplot.db"
    con = sqlite3.connect(dbp); con.row_factory = sqlite3.Row
    prof = None
    if profile_name:
        prof = con.execute("SELECT id FROM profiles WHERE name=?", (profile_name,)).fetchone()
    else:
        row = con.execute("SELECT value FROM settings WHERE key='active_profile_id'").fetchone()
        if row:
            try:
                pid = json.loads(row["value"])
                prof = con.execute("SELECT id FROM profiles WHERE id=?", (pid,)).fetchone()
            except Exception:
                prof = None
        if prof is None:
            prof = con.execute("SELECT id FROM profiles ORDER BY created_at ASC LIMIT 1").fetchone()
    if not prof:
        raise SystemExit("数据库里没有可用档案；请先在应用中创建档案并上传手写样本")
    rows = con.execute("SELECT label FROM samples WHERE profile_id=? ORDER BY created_at ASC", (prof["id"],)).fetchall()
    return [re.sub(r"\s+", "", r["label"]) for r in rows]


def clean_cell_tokens(raw: str) -> list[str] | None:
    txt = vision.clean_transcription(raw)
    txt = re.sub(r"<\|[^|>]*\|>", "", txt)
    # 取包含最多 | 的一行
    lines = [ln.strip() for ln in txt.split("\n") if "|" in ln]
    if not lines:
        return None
    line = max(lines, key=lambda s: s.count("|"))
    line = line.strip("` ").strip()
    # 去掉可能的前后缀说明
    toks = [t.strip().strip("`") for t in line.split("|")]
    tokens: list[str] = []
    for t in toks:
        t = re.sub(r"^\s*\d+[\.、:：]\s*", "", t).strip()
        if t == "":
            continue
        if t in EMPTY_TOKENS:
            tokens.append("")
        elif len(t) >= 1:
            tokens.append(t[0] if len(t) > 1 and not CJK_RE.match(t) else t)
    return tokens if len(tokens) == 20 else None


def ocr_row_task(args):
    page, r, strip_jpg, page_text = args
    cache = WORK / f"row_p{page}_r{r}.json"
    if cache.exists():
        try:
            return json.loads(cache.read_text(encoding="utf-8"))
        except Exception:
            pass
    prompt = ("这是一行 20 格稿纸的手写内容。整页已校对文本如下（仅供定位，以图片为准）：\n" + page_text +
              "\n请从左到右逐格输出这一行的 20 个格子：每格只写一个字符；空方格写 □；英文/数字按每格一个字符拆开；标点单独占格。"
              "只输出 20 个 token，用 | 分隔，必须正好 20 个，不要解释、不要编号。")
    data_url, _ = vision._prepare_image(strip_jpg)
    tokens = None; err = ""
    for model in ("glm-4v-flash", "glm-4.1v-thinking-flash"):
        for attempt in range(2):
            try:
                raw, meta = vision._chat(model, prompt, data_url, max_tokens=3200, timeout=120)
                tokens = clean_cell_tokens(raw)
                if tokens:
                    break
            except Exception as exc:  # noqa: BLE001
                err = str(exc)[:160]
                time.sleep(1.5)
        if tokens:
            break
    out = {"page": page, "row": r, "tokens": tokens, "ok": tokens is not None, "err": err}
    cache.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    return out


def extract_target(im_bgr: np.ndarray, g: np.ndarray, x0: float, x1: float, y0: float, y1: float) -> Image.Image | None:
    pad = 2
    xa, xb = max(0, int(round(x0)) + pad), int(round(x1)) - pad
    ya, yb = max(0, int(round(y0)) + pad), int(round(y1)) - pad
    if xb - xa < 12 or yb - ya < 12:
        return None
    cell_g = g[ya:yb, xa:xb].astype(np.float32)
    cell_bgr = im_bgr[ya:yb, xa:xb]
    sig = max(5.0, min(cell_g.shape) / 7.0)
    bg = cv2.GaussianBlur(cell_g, (0, 0), sig)
    diff = bg - cell_g
    p95 = float(np.percentile(diff, 95))
    if p95 < 55:
        return None
    thr = max(30.0, min(52.0, p95 * 0.34))
    mask = (diff > thr).astype(np.uint8)
    # 清掉左右/上下边缘的格线与残影（只清 1px 外圈）
    mask[:2, :] = 0; mask[-2:, :] = 0; mask[:, :2] = 0; mask[:, -2:] = 0
    # 若靠近边缘的某一行/列大部分是墨迹（说明是横/竖格线），把该线抹掉
    hh, ww = mask.shape
    def wipe_lines(m):
        for y in list(range(0, min(11, hh))) + list(range(max(0, hh - 11), hh)):
            if m[y].mean() > 0.6:
                m[max(0, y - 1):min(hh, y + 2), :] = 0
        for x in list(range(0, min(9, ww))) + list(range(max(0, ww - 9), ww)):
            if m[:, x].mean() > 0.6:
                m[:, max(0, x - 1):min(ww, x + 2)] = 0
        return m
    mask = wipe_lines(mask)
    num, lab, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    clean = np.zeros_like(mask)
    for i in range(1, num):
        if stats[i, cv2.CC_STAT_AREA] >= 4:
            clean[lab == i] = 1
    clean = wipe_lines(clean)
    # 仍残留横格线（上下 12px 内某一行墨迹占比过高）→ 丢弃
    hh2, ww2 = clean.shape
    for yy in list(range(0, min(12, hh2))) + list(range(max(0, hh2 - 12), hh2)):
        if clean[yy].mean() > 0.62:
            return None
    ys, xs = np.where(clean > 0)
    if len(xs) < 18:
        return None
    # 笔画贴到格子左右/上下边界、或字形占满整个格子（被裁切/跨格）→ 丢弃
    if xs.min() <= 1 or xs.max() >= clean.shape[1] - 2:
        return None
    bw_, bh_ = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
    if bw_ > 0.94 * ww2 or bh_ > 0.96 * hh2:
        return None
    # 连通域过于碎片化（说明混入邻格/格线残片）→ 丢弃
    n2, lab2, st2, _ = cv2.connectedComponentsWithStats(clean, 8)
    areas = sorted([int(st2[i, cv2.CC_STAT_AREA]) for i in range(1, n2)], reverse=True)
    if not areas or areas[0] / max(1, sum(areas)) < 0.32:
        return None
    bx0, bx1, by0, by1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    # alpha：以墨迹内部对比度为基准归一化，让目标字迹足够黑、边缘保留抗锯齿
    core_vals = diff[clean > 0]
    p90c = float(np.percentile(core_vals, 90)) if core_vals.size else max(70.0, p95)
    alpha = np.clip((diff - 22.0) / max(30.0, p90c * 0.72 - 22.0), 0, 1) * cv2.dilate(clean, np.ones((3, 3), np.uint8))
    alpha = cv2.GaussianBlur(alpha.astype(np.float32), (0, 0), 0.45)
    amax = float(alpha.max()) if alpha.size else 0.0
    if amax > 0.05:
        alpha = np.clip(alpha / amax, 0, 1)   # 每个目标字自身归一化到纯黑，避免照片光照造成灰淡
    sub = alpha[by0:by1, bx0:bx1]
    h, w = sub.shape
    # 纸面留白：把字缩放到 68px 的框内
    scale = 68.0 / max(h, w)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    sub_r = cv2.resize(sub, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((SIZE, SIZE), dtype=np.float32)
    ox, oy = (SIZE - nw) // 2, (SIZE - nh) // 2
    canvas[oy:oy + nh, ox:ox + nw] = sub_r
    ink_val = 255 - np.clip(canvas, 0, 1) * 225
    img = Image.fromarray(np.clip(ink_val, 0, 255).astype(np.uint8), mode="L").convert("RGB")
    return img


def render_glyph(ch: str, font_path: Path) -> Image.Image | None:
    try:
        font = ImageFont.truetype(str(font_path), 78)
    except Exception:
        return None
    img = Image.new("L", (SIZE, SIZE), 255)
    d = ImageDraw.Draw(img)
    bbox = font.getbbox(ch)
    if not bbox or bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
        return None
    # 先画在大画布再按墨迹框缩放到 68px，与 target 归一化一致
    big = Image.new("L", (256, 256), 255)
    ImageDraw.Draw(big).text((90, 60), ch, font=ImageFont.truetype(str(font_path), 110), fill=0)
    arr = 255 - np.array(big)
    ys, xs = np.where(arr > 40)
    if len(xs) < 10:
        return None
    sub = arr[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.float32) / 255.0
    h, w = sub.shape
    scale = 68.0 / max(h, w)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    sub_r = cv2.resize(sub, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((SIZE, SIZE), dtype=np.float32)
    ox, oy = (SIZE - nw) // 2, (SIZE - nh) // 2
    canvas[oy:oy + nh, ox:ox + nw] = sub_r
    out = 255 - np.clip(canvas, 0, 1) * 235
    return Image.fromarray(out.astype(np.uint8), mode="L").convert("RGB")


def similarity(a: Image.Image, b: Image.Image) -> float:
    aa = 255 - np.array(a.convert("L").resize((64, 64)), dtype=np.float32)
    bb = 255 - np.array(b.convert("L").resize((64, 64)), dtype=np.float32)
    aa = cv2.GaussianBlur(aa, (0, 0), 1.6); bb = cv2.GaussianBlur(bb, (0, 0), 1.6)
    aa -= aa.mean(); bb -= bb.mean()
    den = float(np.sqrt((aa * aa).sum() * (bb * bb).sum()))
    return float((aa * bb).sum() / den) if den > 1e-6 else 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--max-pages", type=int, default=5)
    ap.add_argument("--profile", default="", help="档案名称；留空使用当前激活档案")
    args = ap.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    texts = page_texts_from_db(args.profile or None)
    print(f"pages={len(texts)} texts_len={[len(t) for t in texts]}")

    # 1) 读图、网格、行条
    pages = {}
    tasks = []
    for p in range(1, min(args.max_pages, 5) + 1):
        im = cv2.imread(str(PAGES_DIR / f"he_page_{p}.jpg"))
        if im is None:
            continue
        xs, ys = find_grid(im)
        pages[p] = (im, xs, ys)
        hh, ww = im.shape[:2]
        for r in range(20):
            ya, yb = max(0, int(ys[r]) - 2), min(hh, int(ys[r + 1]) + 2)
            xa, xb = max(0, int(xs[0]) - 2), min(ww, int(xs[-1]) + 2)
            strip = im[ya:yb, xa:xb]
            strip = cv2.resize(strip, None, fx=1.8, fy=1.8, interpolation=cv2.INTER_CUBIC)
            jpg = cv2.imencode(".jpg", strip, [int(cv2.IMWRITE_JPEG_QUALITY), 93])[1].tobytes()
            tasks.append((p, r, jpg, texts[p - 1]))
    print(f"row OCR tasks: {len(tasks)}")
    results = {}
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for i, res in enumerate(ex.map(ocr_row_task, tasks), 1):
            results[(res["page"], res["row"])] = res
            if i % 10 == 0:
                ok = sum(1 for k in results if results[k]["ok"])
                print(f"  OCR progress {i}/{len(tasks)} ok={ok}", flush=True)
    ok_rows = [k for k, v in results.items() if v["ok"]]
    print(f"OCR valid rows: {len(ok_rows)}/{len(tasks)}")

    # 2) 裁字 + 渲染输入
    OUT.mkdir(parents=True, exist_ok=True)
    for d in ("images", "inputs", "inputs_all"):
        (OUT / d).mkdir(exist_ok=True)
    meta = []
    idx = 0
    for (p, r), valid in sorted(results.items()):
        # 只保留“20 格全满”的正文行：没有空格子，OCR token 与列号严格一一对应，避免缩进行错位
        if not valid["ok"] or any(tok == "" for tok in valid["tokens"]):
            continue
        im, xs, ys = pages[p]
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        for c, tok in enumerate(valid["tokens"]):
            if not CJK_RE.match(tok or ""):
                continue
            target = extract_target(im, g, xs[c], xs[c + 1], ys[r], ys[r + 1])
            if target is None:
                continue
            idx += 1
            sid = f"{idx:04d}"
            target.save(OUT / "images" / f"{sid}.png")
            meta.append({"id": sid, "char": tok, "page": p, "row": r, "col": c})

    # 3) 字体打分（全部 8 个候选；再标出可再分发许可）
    ranking = []
    for name, fpath in FONT_CANDIDATES:
        if not fpath.exists():
            continue
        scores = []
        for m in meta[:]:
            glyph = render_glyph(m["char"], fpath)
            if glyph is None:
                continue
            glyph.save(OUT / "inputs_all" / f"{name}_{m['id']}.png")
            if len(scores) < 260:
                scores.append(similarity(glyph, Image.open(OUT / "images" / f"{m['id']}.png")))
        if scores:
            ranking.append({"font": name, "path": str(fpath), "mean_sim": round(float(np.mean(scores)), 4), "n_scored": len(scores),
                            "license_note": "SIL OFL 1.1（可再分发）" if name in ("霞鹜文楷", "悠哉手写体", "志莽行书") else "仓库未附完整再分发许可，仅作对比"})
    ranking.sort(key=lambda x: -x["mean_sim"])
    best = ranking[0]["font"] if ranking else ""
    print("font ranking:")
    for x in ranking:
        print(f"  {x['font']}: {x['mean_sim']:.4f} ({x['license_note']})")
    for x in ranking:
        x["selected"] = (x["font"] == best)
    (OUT / "font_ranking.json").write_text(json.dumps({"selected": best, "ranking": ranking}, ensure_ascii=False, indent=2), encoding="utf-8")

    # 4) 用最优字体生成输入图 + metadata
    best_path = dict(FONT_CANDIDATES)[best]
    pairs = []
    for m in meta:
        glyph = render_glyph(m["char"], best_path)
        if glyph is None:
            continue
        glyph.save(OUT / "inputs" / f"{m['id']}.png")
        m["input"] = f"inputs/{m['id']}.png"; m["image"] = f"images/{m['id']}.png"; m["font"] = best
        pairs.append(m)
    with open(OUT / "metadata.jsonl", "w", encoding="utf-8") as f:
        for m in pairs:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")
    chars = sorted({m["char"] for m in pairs})
    (OUT / "summary.json").write_text(json.dumps({"pairs": len(pairs), "unique_chars": len(chars), "font": best,
                                                  "font_path": str(best_path), "valid_rows": len(ok_rows), "total_pages": len(pages)}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"pairs={len(pairs)} unique_chars={len(chars)} font={best}")


if __name__ == "__main__":
    main()
