"""栅格手写稿 → 矢量路径（拓竹笔绘刀路的前置步骤）。

两种模式：
- centerline（默认，推荐笔绘）：细化骨架 → 去毛刺 → 交叉口直连合并 → RDP 简化 → 路径排序；
  得到单线笔画，笔尖沿着字的骨架走，写出来像真的手写。
- outline：沿墨迹外轮廓/内孔描边，适合签名、粗笔刷或空心美术字。
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import cv2
import numpy as np

EPS = 1e-9


# ----------------------------------------------------------------------------- RDP
def _rdp(points: list[tuple[float, float]], eps: float) -> list[tuple[float, float]]:
    if len(points) <= 2:
        return points
    pts = np.asarray(points, dtype=np.float64)
    keep = np.zeros(len(pts), dtype=bool)
    keep[0] = keep[-1] = True
    stack = [(0, len(pts) - 1)]
    while stack:
        a, b = stack.pop()
        if b <= a + 1:
            continue
        pa, pb = pts[a], pts[b]
        seg = pb - pa
        seg_len2 = float(seg @ seg)
        sub = pts[a + 1:b]
        if seg_len2 < EPS:
            d2 = np.sum((sub - pa) ** 2, axis=1)
        else:
            t = np.clip(((sub - pa) @ seg) / seg_len2, 0.0, 1.0)
            proj = pa + t[:, None] * seg
            d2 = np.sum((sub - proj) ** 2, axis=1)
        idx = int(np.argmax(d2))
        if d2[idx] > eps * eps:
            m = a + 1 + idx
            keep[m] = True
            stack.append((a, m))
            stack.append((m, b))
    return [tuple(map(float, p)) for p in pts[keep]]


def _polyline_length(pts: list[tuple[float, float]], closed: bool = False) -> float:
    total = 0.0
    for i in range(1, len(pts)):
        total += math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1])
    if closed and len(pts) > 2:
        total += math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1])
    return total


# ----------------------------------------------------------------------------- mask
def load_mask(image_path: str | Path, paper_w_mm: float, paper_h_mm: float,
              threshold: int | None = None, min_area_mm2: float = 0.02) -> tuple[np.ndarray, float, float, float]:
    """返回二值墨迹 mask（1=墨迹）、px_per_mm、图像宽高。"""
    im = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    if im is None:
        raise ValueError("生成的图像文件不存在或无法读取")
    if im.ndim == 2:
        gray = im
        alpha = None
    elif im.shape[2] == 4:
        # 透明 PNG：alpha 即墨迹覆盖度；同时参考亮度
        alpha = im[:, :, 3].astype(np.float32) / 255.0
        gray = cv2.cvtColor(im[:, :, :3], cv2.COLOR_BGR2GRAY)
    else:
        gray = cv2.cvtColor(im[:, :, :3], cv2.COLOR_BGR2GRAY)
        alpha = None
    h, w = gray.shape[:2]
    px_per_mm_x = w / float(paper_w_mm)
    px_per_mm_y = h / float(paper_h_mm)
    px_per_mm = (px_per_mm_x + px_per_mm_y) / 2.0

    if alpha is not None and alpha.max() > 0.2:
        mask = (alpha > 0.28).astype(np.uint8)
    else:
        blur = cv2.GaussianBlur(gray, (3, 3), 0)
        if threshold is None or threshold <= 0:
            thr, _ = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            # Otsu 在纸面很干净时可能把阈值压得很低，给出一个安全下限
            thr = max(90.0, min(235.0, float(thr)))
        else:
            thr = float(threshold)
        mask = (blur < thr).astype(np.uint8)
    # 去掉孤立小噪点
    min_area_px = max(1.5, min_area_mm2 * px_per_mm * px_per_mm)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    cleaned = np.zeros_like(mask)
    for i in range(1, num):
        if stats[i, cv2.CC_STAT_AREA] >= min_area_px:
            cleaned[labels == i] = 1
    return cleaned, px_per_mm, w, h


# ----------------------------------------------------------------------------- centerline
def _build_skeleton_graph(skel: np.ndarray):
    ys, xs = np.nonzero(skel)
    nodes = list(zip(xs.tolist(), ys.tolist()))
    node_set = set(nodes)
    adj: dict[tuple[int, int], list[tuple[int, int]]] = {p: [] for p in nodes}
    offsets = [(1, 0), (0, 1), (1, 1), (1, -1), (-1, 1), (-1, -1), (0, -1), (-1, 0)]
    for (x, y) in nodes:
        for dx, dy in offsets:
            q = (x + dx, y + dy)
            if q not in node_set:
                continue
            if dx != 0 and dy != 0:
                # 若存在正交中间像素，则去掉对角边，避免骨架三角形造成虚假分叉
                if (x + dx, y) in node_set or (x, y + dy) in node_set:
                    continue
            adj[(x, y)].append(q)
    return adj


def _trace_chains(adj: dict) -> list[list[tuple[int, int]]]:
    def ekey(a, b):
        return (a, b) if a <= b else (b, a)

    visited: set[tuple] = set()
    chains: list[list[tuple[int, int]]] = []

    def walk(start, nxt):
        chain = [start, nxt]
        visited.add(ekey(start, nxt))
        prev, cur = start, nxt
        while len(adj[cur]) == 2:
            a, b = adj[cur]
            nn = b if a == prev else a
            k = ekey(cur, nn)
            if k in visited:
                break
            visited.add(k)
            chain.append(nn)
            prev, cur = cur, nn
        return chain

    order = sorted(adj.keys(), key=lambda p: (len(adj[p]) == 2, len(adj[p])))
    for p in order:
        if len(adj[p]) == 2:
            continue
        for q in adj[p]:
            if ekey(p, q) not in visited:
                chains.append(walk(p, q))
    # 剩余的边属于纯环（所有点度数为 2）
    for p in order:
        for q in adj[p]:
            if ekey(p, q) not in visited:
                chains.append(walk(p, q))
    return chains


def _degrees_from_chains(chains: list[list[tuple[int, int]]]) -> dict:
    deg: dict[tuple[int, int], int] = {}
    seen_edges: set[tuple] = set()
    for ch in chains:
        if len(ch) < 2:
            deg.setdefault(ch[0], 2)
            continue
        for a, b in zip(ch, ch[1:]):
            k = (a, b) if a <= b else (b, a)
            if k in seen_edges:
                continue
            seen_edges.add(k)
            deg[a] = deg.get(a, 0) + 1
            deg[b] = deg.get(b, 0) + 1
    return deg


def _prune_spurs(chains: list[list[tuple[int, int]]], px_per_mm: float, prune_mm: float, rounds: int = 2):
    kept = [ch for ch in chains if len(ch) >= 1]
    for _ in range(rounds):
        deg = _degrees_from_chains(kept)
        new_kept = []
        removed = 0
        for ch in kept:
            if len(ch) < 2:
                new_kept.append(ch)
                continue
            a, b = ch[0], ch[-1]
            da, db = deg.get(a, 0), deg.get(b, 0)
            # 单像素自环
            if a == b:
                new_kept.append(ch)
                continue
            length_mm = (len(ch) - 1) / px_per_mm
            if length_mm <= prune_mm and ((da == 1 and db >= 3) or (db == 1 and da >= 3)):
                removed += 1
                continue
            new_kept.append(ch)
        kept = new_kept
        if removed == 0:
            break
    return kept


def _merge_at_junctions(chains: list[list[tuple[int, int]]], deg: dict) -> list[list[tuple[int, int]]]:
    """在交叉点把「最接近直线」的两条笔画接起来，减少抬笔与锯齿。"""
    chains = [list(c) for c in chains]
    for _ in range(2000):
        # 收集每个交叉点上的链端点
        ends: dict[tuple[int, int], list[tuple[int, int, bool]]] = {}
        for ci, ch in enumerate(chains):
            if len(ch) < 2 or ch[0] == ch[-1]:
                continue
            if deg.get(ch[0], 0) >= 3:
                ends.setdefault(ch[0], []).append((ci, 0, True))
            if deg.get(ch[-1], 0) >= 3:
                ends.setdefault(ch[-1], []).append((ci, 1, False))
        best = None  # (dot, node, end1, end2)
        for node, lst in ends.items():
            if len(lst) < 2:
                continue
            vecs = []
            for ci, side, _is_start in lst:
                ch = chains[ci]
                if side == 0:
                    far = ch[min(len(ch) - 1, 3)]
                else:
                    far = ch[max(0, len(ch) - 4)]
                vx, vy = far[0] - node[0], far[1] - node[1]
                n = math.hypot(vx, vy) or 1.0
                vecs.append((vx / n, vy / n))
            for i in range(len(lst)):
                for j in range(i + 1, len(lst)):
                    if lst[i][0] == lst[j][0]:
                        continue
                    dot = vecs[i][0] * vecs[j][0] + vecs[i][1] * vecs[j][1]
                    if dot < -0.45 and (best is None or dot < best[0]):
                        best = (dot, lst[i], lst[j])
        if best is None:
            break
        _, (ci, side_i, start_i), (cj, side_j, start_j) = best
        a = chains[ci] if side_i == 1 else list(reversed(chains[ci]))  # 让 a 以 node 结尾
        b = chains[cj] if side_j == 0 else list(reversed(chains[cj]))  # 让 b 以 node 开头
        if a[-1] != b[0]:
            break
        merged = a[:-1] + b
        # 删除原链（索引大的先删）
        for idx in sorted([ci, cj], reverse=True):
            chains.pop(idx)
        chains.append(merged)
    return chains


def centerline_paths(mask: np.ndarray, px_per_mm: float, rdp_mm: float = 0.16,
                     prune_mm: float = 1.1, min_len_mm: float = 0.28) -> list[list[tuple[float, float]]]:
    from skimage.morphology import skeletonize

    skel = skeletonize(mask > 0)
    if not skel.any():
        return []
    adj = _build_skeleton_graph(skel)
    chains = _trace_chains(adj)
    chains = _prune_spurs(chains, px_per_mm, prune_mm, rounds=2)
    deg = _degrees_from_chains(chains)
    chains = _merge_at_junctions(chains, deg)

    paths_mm: list[list[tuple[float, float]]] = []
    for ch in chains:
        if not ch:
            continue
        if len(ch) == 1:
            x, y = ch[0]
            paths_mm.append([((x + 0.5) / px_per_mm, (y + 0.5) / px_per_mm)])
            continue
        pts = [((x + 0.5) / px_per_mm, (y + 0.5) / px_per_mm) for x, y in ch]
        simp = _rdp(pts, rdp_mm)
        # 合并共线点后可能只剩 1 个点
        if len(simp) >= 2:
            length = _polyline_length(simp)
            if length < min_len_mm:
                # 很短的笔画：保留为小点（书写时的顿笔/标点）；过短且无意义的丢弃
                if len(simp) == 2 and length < 0.08:
                    mid = ((simp[0][0] + simp[1][0]) / 2, (simp[0][1] + simp[1][1]) / 2)
                    paths_mm.append([mid])
                elif length >= 0.12:
                    paths_mm.append(simp)
                continue
            paths_mm.append(simp)
    return paths_mm


# ----------------------------------------------------------------------------- outline
def outline_paths(mask: np.ndarray, px_per_mm: float, rdp_mm: float = 0.12,
                  min_len_mm: float = 0.3) -> list[list[tuple[float, float]]]:
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    eps_px = max(0.4, rdp_mm * px_per_mm)
    paths: list[list[tuple[float, float]]] = []
    for cnt in contours:
        if len(cnt) < 3:
            continue
        approx = cv2.approxPolyDP(cnt, eps_px, True).reshape(-1, 2).astype(np.float64)
        if len(approx) < 3:
            continue
        pts = [((float(x) + 0.5) / px_per_mm, (float(y) + 0.5) / px_per_mm) for x, y in approx]
        pts.append(pts[0])
        if _polyline_length(pts) >= min_len_mm:
            paths.append(pts)
    return paths


# ----------------------------------------------------------------------------- ordering
def order_paths(paths: list[list[tuple[float, float]]], closed: bool = False,
                start_xy: tuple[float, float] = (0.0, 0.0)) -> list[list[tuple[float, float]]]:
    """最近邻 + 可反转方向的贪心排序，减少空走行程。"""
    if not paths:
        return []
    remaining = list(range(len(paths)))
    ordered = []
    cx, cy = start_xy
    # 首条：离纸张左上角最近的端点
    best = None
    for i in remaining:
        p = paths[i]
        for rev in (False, True):
            end = p[0] if rev else p[-1]
            d = math.hypot(end[0] - cx, end[1] - cy)
            if best is None or d < best[0]:
                best = (d, i, rev)
    _, i, rev = best
    remaining.remove(i)
    p = list(paths[i])
    if rev:
        p = p[::-1]
    ordered.append(p)
    cx, cy = p[-1]
    while remaining:
        best = None
        for i in remaining:
            p = paths[i]
            d0 = math.hypot(p[0][0] - cx, p[0][1] - cy)
            d1 = math.hypot(p[-1][0] - cx, p[-1][1] - cy)
            if d0 <= d1:
                if best is None or d0 < best[0]:
                    best = (d0, i, False)
            else:
                if best is None or d1 < best[0]:
                    best = (d1, i, True)
        _, i, rev = best
        remaining.remove(i)
        p = list(paths[i])
        if rev:
            p = p[::-1]
        ordered.append(p)
        cx, cy = p[-1]
    return ordered


def path_stats(paths: list[list[tuple[float, float]]], closed: bool = False,
               draw_feed: float = 2400.0, travel_feed: float = 9000.0,
               pen_lift_s: float = 0.18) -> dict:
    draw_len = sum(_polyline_length(p, closed=closed) for p in paths)
    travel_len = 0.0
    prev = (0.0, 0.0)
    for p in paths:
        if not p:
            continue
        travel_len += math.hypot(p[0][0] - prev[0], p[0][1] - prev[1])
        prev = p[-1]
    xs = [pt[0] for p in paths for pt in p]
    ys = [pt[1] for p in paths for pt in p]
    est = draw_len / (draw_feed / 60.0) + travel_len / (travel_feed / 60.0) + len(paths) * pen_lift_s
    return {
        "path_count": len(paths),
        "point_count": int(sum(len(p) for p in paths)),
        "length_mm": round(draw_len, 2),
        "travel_mm": round(travel_len, 2),
        "est_seconds": round(est, 1),
        "bounds_mm": [round(min(xs), 2), round(min(ys), 2), round(max(xs), 2), round(max(ys), 2)] if xs else [0, 0, 0, 0],
    }


def vectorize_image(image_path: str | Path, paper_w_mm: float, paper_h_mm: float,
                    mode: str = "centerline", rdp_mm: float = 0.16, prune_mm: float = 1.1,
                    min_len_mm: float = 0.28, threshold: int | None = None,
                    out_svg: str | Path | None = None, out_paths: str | Path | None = None) -> dict:
    t0 = time.time()
    mask, px_per_mm, W, H = load_mask(image_path, paper_w_mm, paper_h_mm, threshold=threshold)
    if mask.sum() == 0:
        raise ValueError("图稿中没有检测到墨迹，无法矢量化")
    closed = mode == "outline"
    if mode == "centerline":
        paths = centerline_paths(mask, px_per_mm, rdp_mm=rdp_mm, prune_mm=prune_mm, min_len_mm=min_len_mm)
    elif mode == "outline":
        paths = outline_paths(mask, px_per_mm, rdp_mm=rdp_mm, min_len_mm=min_len_mm)
    else:
        raise ValueError("不支持的矢量化模式，应为 centerline 或 outline")
    if not paths:
        raise ValueError("矢量化结果为空，请尝试降低简化容差或更换模式")
    paths = order_paths(paths, closed=closed, start_xy=(0.0, 0.0))
    # 排序后方向可能改变：统一为 [x,y] 列表
    result_paths = [[[round(x, 3), round(y, 3)] for x, y in p] for p in paths]
    stats = path_stats([[(x, y) for x, y in p] for p in paths], closed=closed)
    stats.update({
        "mode": mode,
        "rdp_mm": rdp_mm,
        "prune_mm": prune_mm,
        "min_len_mm": min_len_mm,
        "closed": closed,
        "paper_w_mm": paper_w_mm,
        "paper_h_mm": paper_h_mm,
        "px_per_mm": round(px_per_mm, 3),
        "elapsed_s": round(time.time() - t0, 2),
        "ink_ratio": round(float(mask.mean()), 4),
    })
    if out_paths:
        Path(out_paths).write_text(json.dumps({
            "paper_w_mm": paper_w_mm, "paper_h_mm": paper_h_mm, "mode": mode,
            "closed": closed, "paths": result_paths,
        }, ensure_ascii=False), encoding="utf-8")
    if out_svg:
        Path(out_svg).write_text(build_svg(result_paths, paper_w_mm, paper_h_mm, closed=closed, mode=mode, stats=stats),
                                 encoding="utf-8")
    return {"paths": result_paths, "stats": stats, "closed": closed,
            "paper_w_mm": paper_w_mm, "paper_h_mm": paper_h_mm}


def build_svg(paths: list, paper_w_mm: float, paper_h_mm: float, closed: bool = False,
              mode: str = "centerline", stats: dict | None = None) -> str:
    d_parts = []
    for p in paths:
        if not p:
            continue
        seg = [f"M{p[0][0]:.2f} {p[0][1]:.2f}"]
        seg += [f"L{pt[0]:.2f} {pt[1]:.2f}" for pt in p[1:]]
        if closed and len(p) > 1:
            seg.append("Z")
        d_parts.append(" ".join(seg))
    st = stats or {}
    title = f"InkPlot {mode} | paths={st.get('path_count', len(paths))} length={st.get('length_mm', '?')}mm"
    stroke_w = 0.32 if mode == "centerline" else 0.22
    return (
        f'<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{paper_w_mm}mm" height="{paper_h_mm}mm" '
        f'viewBox="0 0 {paper_w_mm} {paper_h_mm}">\n'
        f'  <title>{title}</title>\n'
        f'  <g fill="none" stroke="#14181c" stroke-width="{stroke_w}" stroke-linecap="round" stroke-linejoin="round">\n'
        + "\n".join(f'    <path d="{d}"/>' for d in d_parts) +
        '\n  </g>\n</svg>\n'
    )
