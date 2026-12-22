"""外置摄像头：相机标定、合成场景、纸张检测与摆放对齐。

坐标约定：
- 图像像素：原点左上，x 向右，y 向下；
- 热床毫米：原点前左角，x 向右，y 向后（拓竹机型常用坐标），单位 mm；
- 纸张毫米：原点纸张左上角，x 向右，y 向下。
"""
from __future__ import annotations

import math
import random
import time
from typing import Any

import cv2
import numpy as np

from .config import DATA_DIR, OUTPUT_DIR

CAM_DIR = OUTPUT_DIR / "camera"
CAM_DIR.mkdir(parents=True, exist_ok=True)

DEMO_IMG_W, DEMO_IMG_H = 1280, 960
DEMO_QUAD = [(150, 850), (1130, 800), (1230, 130), (60, 170)]  # 热床四角在画面中的位置


def now_iso() -> str:
    from .db import now_iso as _n
    return _n()


# ----------------------------------------------------------------------------- homography
def compute_homography(src: list[list[float]], dst: list[list[float]]) -> np.ndarray:
    if len(src) < 4 or len(dst) < 4 or len(src) != len(dst):
        raise ValueError("至少需要 4 组一一对应的点")
    s = np.asarray(src, dtype=np.float64).reshape(-1, 1, 2)
    d = np.asarray(dst, dtype=np.float64).reshape(-1, 1, 2)
    H, _ = cv2.findHomography(s, d, 0)
    if H is None or not np.isfinite(H).all():
        raise ValueError("无法求解单应矩阵，请检查点位是否共线")
    return H


def apply_h(H, pts: list[list[float]] | np.ndarray) -> list[list[float]]:
    arr = np.asarray(pts, dtype=np.float64).reshape(-1, 1, 2)
    out = cv2.perspectiveTransform(arr, np.asarray(H, dtype=np.float64))
    return [[float(x), float(y)] for x, y in out.reshape(-1, 2)]


def order_quad(pts: list[list[float]]) -> list[list[float]]:
    """按 左上、右上、右下、左下 排序（适用于旋转不超过 45° 的四边形）。"""
    p = np.asarray(pts, dtype=np.float64)
    s = p.sum(axis=1)
    tl = p[np.argmin(s)]
    br = p[np.argmax(s)]
    d = np.diff(p, axis=1).ravel()
    tr = p[np.argmin(d)]
    bl = p[np.argmax(d)]
    return [[float(q[0]), float(q[1])] for q in (tl, tr, br, bl)]


# ----------------------------------------------------------------------------- calibration
def make_demo_calibration(machine: dict) -> dict:
    bw, bh = float(machine["bed_w"]), float(machine["bed_h"])
    bed_quad = [[0, 0], [bw, 0], [bw, bh], [0, bh]]
    H_bed_to_img = compute_homography(bed_quad, DEMO_QUAD)
    H_img_to_bed = np.linalg.inv(H_bed_to_img)
    H_img_to_bed = H_img_to_bed / H_img_to_bed[2, 2]
    return {
        "H_img_to_bed": H_img_to_bed.tolist(),
        "image_size": [DEMO_IMG_W, DEMO_IMG_H],
        "machine_id": machine["id"],
        "bed_w": bw,
        "bed_h": bh,
        "method": "synthetic-demo",
        "updated_at": now_iso(),
    }


def calibration_from_points(img_pts: list[list[float]], bed_pts: list[list[float]], image_size,
                            machine: dict, method: str = "manual-4pt") -> dict:
    H = compute_homography(img_pts, bed_pts)
    H = H / H[2, 2]
    return {
        "H_img_to_bed": H.tolist(),
        "image_size": [int(image_size[0]), int(image_size[1])],
        "machine_id": machine["id"],
        "bed_w": float(machine["bed_w"]),
        "bed_h": float(machine["bed_h"]),
        "method": method,
        "updated_at": now_iso(),
    }


# ----------------------------------------------------------------------------- paper placement
def paper_quad_bed(bed_w: float, bed_h: float, paper_w: float, paper_h: float,
                   angle_deg: float = 0.0, cx: float | None = None, cy: float | None = None) -> list[list[float]]:
    """返回纸张 [左上, 右上, 右下, 左下] 在热床坐标系中的位置（mm）。"""
    if cx is None:
        cx = bed_w / 2.0
    if cy is None:
        cy = bed_h / 2.0
    th = math.radians(angle_deg)
    c, s = math.cos(th), math.sin(th)
    local = [(-paper_w / 2, paper_h / 2), (paper_w / 2, paper_h / 2), (paper_w / 2, -paper_h / 2), (-paper_w / 2, -paper_h / 2)]
    out = []
    for u, v in local:
        x = cx + u * c - v * s
        y = cy + u * s + v * c
        out.append([x, y])
    return out


def random_placement(bed_w: float, bed_h: float, paper_w: float, paper_h: float,
                     seed: int | str | None = None, margin: float = 12.0,
                     usable_w: float | None = None, usable_h: float | None = None) -> dict:
    """随机生成一个纸张摆放。

    usable_w / usable_h：扣除笔尖偏移后工具头实际可达的热床范围（靠前/靠左）。
    若纸张放不进可达范围，会逐步缩小边距与倾角；仍放不下则给出明确中文提示。
    """
    eff_w = min(bed_w, float(usable_w)) if usable_w else bed_w
    eff_h = min(bed_h, float(usable_h)) if usable_h else bed_h
    rng = random.Random(seed if seed is not None else time.time_ns())
    # 依次尝试更小的边距与倾角，优先保证能放进可达区域
    for m, max_angle in ((margin, 6.5), (max(6.0, margin * 0.6), 4.5), (max(2.0, margin * 0.3), 2.5), (1.5, 1.2)):
        for _ in range(50):
            angle = rng.uniform(-max_angle, max_angle)
            th = math.radians(abs(angle))
            c, s = math.cos(th), math.sin(th)
            ex = paper_w / 2 * c + paper_h / 2 * s
            ey = paper_w / 2 * s + paper_h / 2 * c
            lo_x, hi_x = m + ex, eff_w - m - ex
            lo_y, hi_y = m + ey, eff_h - m - ey
            if lo_x > hi_x or lo_y > hi_y:
                continue
            cx = rng.uniform(lo_x, hi_x)
            cy = rng.uniform(lo_y, hi_y)
            quad = paper_quad_bed(bed_w, bed_h, paper_w, paper_h, angle, cx, cy)
            if all(0 <= x <= eff_w + 1e-6 and 0 <= y <= eff_h + 1e-6 for x, y in quad):
                return {"angle_deg": round(angle, 2), "cx": round(cx, 2), "cy": round(cy, 2), "quad_bed_mm": quad}
    raise ValueError(
        f"纸张 {paper_w:g}×{paper_h:g} mm 放不进当前的可达区域（热床 {bed_w:g}×{bed_h:g} mm，"
        f"扣除笔偏移后可用 {eff_w:g}×{eff_h:g} mm）。请换小一号纸张、减小笔偏移，或改用更大的机型。"
    )


def placement_from_quad(quad_bed: list[list[float]], paper_w: float, paper_h: float,
                        quad_px: list[list[float]] | None = None) -> dict:
    corners = np.asarray(quad_bed, dtype=np.float64)
    center = corners.mean(axis=0)
    # 以顶边方向估计旋转角
    top = corners[1] - corners[0]
    angle = math.degrees(math.atan2(top[1], top[0]))
    edge_w = float(np.linalg.norm(corners[1] - corners[0]))
    edge_h = float(np.linalg.norm(corners[3] - corners[0]))
    return {
        "quad_bed_mm": [[float(x), float(y)] for x, y in quad_bed],
        "quad_img_px": quad_px,
        "angle_deg": round(angle, 2),
        "cx": round(float(center[0]), 2),
        "cy": round(float(center[1]), 2),
        "paper_w_mm": float(paper_w),
        "paper_h_mm": float(paper_h),
        "detected_w_mm": round(edge_w, 2),
        "detected_h_mm": round(edge_h, 2),
        "scale_ok": bool(0.86 <= edge_w / paper_w <= 1.14 and 0.86 <= edge_h / paper_h <= 1.14),
    }


# ----------------------------------------------------------------------------- detection
def _order_quad_px(pts: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, dtype=np.float32).reshape(-1, 2)
    s = pts.sum(axis=1)
    tl = pts[np.argmin(s)]
    br = pts[np.argmax(s)]
    d = np.diff(pts, axis=1).ravel()
    tr = pts[np.argmin(d)]
    bl = pts[np.argmax(d)]
    return np.array([tl, tr, br, bl], dtype=np.float32)


def detect_paper_quad(image_bgr: np.ndarray) -> dict:
    """在相机画面里找最亮的大块纸张轮廓，返回原图坐标下的四角（TL,TR,BR,BL）。"""
    H0, W0 = image_bgr.shape[:2]
    proc_w = 960
    scale = proc_w / float(W0)
    small = cv2.resize(image_bgr, (proc_w, int(H0 * scale)), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (7, 7), 0)
    thr, _ = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # 纸张一定比 Otsu 分割线亮；若整幅偏亮，再提高下限
    thr = max(thr, float(np.percentile(blur, 55)))
    bw = (blur > thr).astype(np.uint8) * 255
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
    cnts, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        raise ValueError("未检测到纸张轮廓，请调整摄像头或手动拖动四角")
    cnt = max(cnts, key=cv2.contourArea)
    area = float(cv2.contourArea(cnt))
    area_ratio = area / float(bw.shape[0] * bw.shape[1])
    if area_ratio < 0.04:
        raise ValueError("未检测到足够大的纸张区域")
    peri = cv2.arcLength(cnt, True)
    approx = None
    for eps in (0.015, 0.02, 0.03, 0.045, 0.06):
        ap = cv2.approxPolyDP(cnt, eps * peri, True)
        if len(ap) == 4 and cv2.isContourConvex(ap):
            approx = ap.reshape(-1, 2)
            break
    if approx is None:
        rect = cv2.minAreaRect(cnt)
        approx = cv2.boxPoints(rect)
    quad = _order_quad_px(approx) / scale
    quad = [[float(x), float(y)] for x, y in quad]
    conf = float(min(0.99, 0.55 + area_ratio * 1.4))
    return {"quad_px": quad, "confidence": round(conf, 3), "area_ratio": round(area_ratio, 3), "method": "auto"}


# ----------------------------------------------------------------------------- synthetic scene
def render_synthetic_scene(calibration: dict, paper_w_mm: float, paper_h_mm: float,
                           placement: dict, seed: int | None = None, with_paper: bool = True) -> np.ndarray:
    """按相机标定渲染一张逼真的俯视「相机快照」（BGR），并绘制当前纸张摆放。"""
    bw, bh = float(calibration["bed_w"]), float(calibration["bed_h"])
    H_img_to_bed = np.asarray(calibration["H_img_to_bed"], dtype=np.float64)
    H_bed_to_img = np.linalg.inv(H_img_to_bed)
    img_w, img_h = int(calibration["image_size"][0]), int(calibration["image_size"][1])
    rng = np.random.default_rng(seed if seed is not None else time.time_ns() % (2**31))
    S = 4  # 热床栅格 px/mm
    bw_r, bh_r = int(round(bw * S)), int(round(bh * S))

    # 热床底：深色磨砂 + 细网格 + 细微噪点
    bed = np.zeros((bh_r, bw_r, 3), dtype=np.float32)
    bed[:] = (44.0, 39.0, 35.0)  # BGR 深灰蓝
    noise = rng.normal(0, 5.0, (bh_r // 2, bw_r // 2)).astype(np.float32)
    noise = cv2.resize(noise, (bw_r, bh_r), interpolation=cv2.INTER_CUBIC)
    bed += noise[..., None]
    # 网格（10mm 细线 / 50mm 粗线）
    for x_mm in range(0, int(bw) + 1, 10):
        x = int(x_mm * S)
        major = x_mm % 50 == 0
        col = (58, 53, 49) if major else (50, 46, 42)
        cv2.line(bed, (x, 0), (x, bh_r - 1), col, 2 if major else 1)
    for y_mm in range(0, int(bh) + 1, 10):
        y = int(y_mm * S)
        major = y_mm % 50 == 0
        col = (58, 53, 49) if major else (50, 46, 42)
        cv2.line(bed, (0, y), (bw_r - 1, y), col, 2 if major else 1)
    cv2.rectangle(bed, (2, 2), (bw_r - 3, bh_r - 3), (78, 72, 66), 3)
    # 热床角落的小十字标记（可用于人工标定参照）
    for mx, my in [(16, 16), (bw - 16, 16), (bw - 16, bh - 16), (16, bh - 16)]:
        cx, cy = int(mx * S), int(my * S)
        cv2.line(bed, (cx - 16, cy), (cx + 16, cy), (96, 88, 80), 2)
        cv2.line(bed, (cx, cy - 16), (cx, cy + 16), (96, 88, 80), 2)

    if with_paper:
        quad_bed = placement.get("quad_bed_mm")
        if not quad_bed:
            quad_bed = paper_quad_bed(bw, bh, paper_w_mm, paper_h_mm, placement.get("angle_deg", 0),
                                      placement.get("cx"), placement.get("cy"))
        dst = np.asarray(quad_bed, dtype=np.float32)
        # 1) 阴影
        sh = np.zeros_like(bed)
        shadow_pts = (dst + np.array([1.8, -2.0], dtype=np.float32)) * S
        cv2.fillConvexPoly(sh, shadow_pts.astype(np.int32), (1, 1, 1))
        sh = cv2.GaussianBlur(sh, (0, 0), 7.0)[..., 0]
        bed *= (1.0 - 0.52 * sh[..., None])

        # 2) 纸张栅格
        pw_r, ph_r = int(round(paper_w_mm * S)), int(round(paper_h_mm * S))
        paper = np.zeros((ph_r, pw_r, 3), dtype=np.float32)
        paper[:] = (236.0, 242.0, 246.0)  # BGR 暖白
        # 纸纤维：低频起伏 + 细颗粒
        low = rng.normal(0, 1.8, (max(2, ph_r // 24), max(2, pw_r // 24))).astype(np.float32)
        low = cv2.resize(low, (pw_r, ph_r), interpolation=cv2.INTER_CUBIC)
        fine = rng.normal(0, 1.1, (ph_r, pw_r)).astype(np.float32)
        paper += (low + fine)[..., None]
        # 很淡的横向信笺线
        for gy in range(int(10 * S), ph_r, int(12 * S)):
            cv2.line(paper, (int(6 * S), gy), (pw_r - int(6 * S), gy), (225, 229, 232), 1)
        # 底部小标签
        label = f"{paper_w_mm:g} x {paper_h_mm:g} mm"
        paper_u8 = np.clip(paper, 0, 255).astype(np.uint8)
        cv2.putText(paper_u8, label, (int(6 * S), ph_r - int(4.2 * S)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (188, 192, 196), 1, cv2.LINE_AA)
        paper = paper_u8.astype(np.float32)
        quad_r = (dst * S).astype(np.float32)
        M_p = cv2.getPerspectiveTransform(np.float32([[0, 0], [pw_r, 0], [pw_r, ph_r], [0, ph_r]]), quad_r)
        warped = cv2.warpPerspective(paper, M_p, (bw_r, bh_r), flags=cv2.INTER_LINEAR)
        pmask = cv2.warpPerspective(np.ones((ph_r, pw_r), np.float32), M_p, (bw_r, bh_r), flags=cv2.INTER_LINEAR)
        pmask = cv2.GaussianBlur(pmask, (0, 0), 0.6)[..., None]
        bed = bed * (1 - pmask) + warped * pmask
        # 纸边轻微压痕高光
        bed_u8 = np.clip(bed, 0, 255).astype(np.uint8)
        cv2.polylines(bed_u8, [quad_r.astype(np.int32)], True, (250, 250, 248), 1, cv2.LINE_AA)
        bed = bed_u8.astype(np.float32)

    # 3) 变到相机视角
    S_mat = np.diag([float(S), float(S), 1.0])
    M_cam = H_bed_to_img @ np.linalg.inv(S_mat)
    M_cam = M_cam / M_cam[2, 2]
    img = cv2.warpPerspective(bed, M_cam, (img_w, img_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(22, 24, 26))

    # 4) 光照渐变 + 暗角 + 镜头柔化 + 噪声
    yy, xx = np.mgrid[0:img_h, 0:img_w].astype(np.float32)
    lightmap = 0.86 + 0.18 * np.exp(-(((xx - img_w * 0.46) / (img_w * 0.62)) ** 2 + ((yy - img_h * 0.48) / (img_h * 0.62)) ** 2))
    img = img * lightmap[..., None]
    img = cv2.GaussianBlur(img, (0, 0), 0.55)
    img += rng.normal(0, 2.6, img.shape).astype(np.float32)
    img = np.clip(img, 0, 255).astype(np.uint8)
    return img


# ----------------------------------------------------------------------------- snapshot orchestration
def _save_camera_image(img_bgr: np.ndarray, prefix: str = "snap") -> dict:
    fname = f"{prefix}_{int(time.time() * 1000)}.jpg"
    path = CAM_DIR / fname
    cv2.imwrite(str(path), img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 93])
    return {"path": str(path), "url": f"/media/outputs/camera/{fname}", "width": int(img_bgr.shape[1]), "height": int(img_bgr.shape[0])}


def try_real_camera(source: str) -> np.ndarray:
    """尝试打开真实摄像头/视频流并抓一帧。失败时抛出带中文说明的异常。"""
    cap = None
    try:
        src: int | str = int(source) if str(source).isdigit() else str(source)
        cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            raise RuntimeError(f"无法打开摄像头源「{source}」")
        frame = None
        for _ in range(4):
            ok, f = cap.read()
            if ok and f is not None:
                frame = f
        if frame is None:
            raise RuntimeError("摄像头未返回画面")
        return frame
    finally:
        if cap is not None:
            cap.release()


def camera_snapshot(calibration: dict, paper_w: float, paper_h: float, placement: dict | None,
                    source: str, reangle: bool = False, seed: int | str | None = None,
                    usable: tuple[float, float] | None = None) -> dict:
    """拍摄一张快照（真实或合成），自动检测纸张并返回对齐结果。"""
    bw, bh = float(calibration["bed_w"]), float(calibration["bed_h"])
    if source == "synthetic":
        if placement is None or reangle or "quad_bed_mm" not in placement:
            uw, uh = usable if usable else (bw, bh)
            placement = random_placement(bw, bh, paper_w, paper_h, seed=seed, usable_w=uw, usable_h=uh)
        else:
            # 保持已有摆放，仅校验纸张尺寸字段
            placement = dict(placement)
            placement["paper_w_mm"], placement["paper_h_mm"] = float(paper_w), float(paper_h)
        img = render_synthetic_scene(calibration, paper_w, paper_h, placement)
        det = detect_paper_quad(img)
        saved = _save_camera_image(img, "synth")
        H = np.asarray(calibration["H_img_to_bed"], dtype=np.float64)
        quad_bed = apply_h(H, det["quad_px"])
        placed = placement_from_quad(quad_bed, paper_w, paper_h, det["quad_px"])
        placed["ground_truth"] = {"quad_bed_mm": placement.get("quad_bed_mm"), "angle_deg": placement.get("angle_deg")}
        placed["source"] = "synthetic"
    else:
        img = try_real_camera(source)
        det = detect_paper_quad(img)
        saved = _save_camera_image(img, "cam")
        H = np.asarray(calibration["H_img_to_bed"], dtype=np.float64)
        quad_bed = apply_h(H, det["quad_px"])
        placed = placement_from_quad(quad_bed, paper_w, paper_h, det["quad_px"])
        placed["source"] = "camera"
    placed["snapshot_url"] = saved["url"]
    placed["snapshot_path"] = saved["path"]
    placed["image_width"] = saved["width"]
    placed["image_height"] = saved["height"]
    placed["detection"] = det
    placed["updated_at"] = now_iso()
    return {"snapshot": saved, "detection": det, "placement": placed}


def detect_from_upload(image_bytes: bytes, calibration: dict, paper_w: float, paper_h: float) -> dict:
    arr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("无法解析上传的图像")
    # 若与标定画面比例不同，仍按当前标定做单应映射（适用于同一相机分辨率；不同分辨率需重新标定）
    det = detect_paper_quad(img)
    H = np.asarray(calibration["H_img_to_bed"], dtype=np.float64)
    quad_bed = apply_h(H, det["quad_px"])
    placed = placement_from_quad(quad_bed, paper_w, paper_h, det["quad_px"])
    placed["source"] = "upload"
    placed["image_width"], placed["image_height"] = int(img.shape[1]), int(img.shape[0])
    placed["detection"] = det
    placed["updated_at"] = now_iso()
    # 保存一份副本供前端显示
    saved = _save_camera_image(img, "upload")
    placed["snapshot_url"] = saved["url"]
    placed["snapshot_path"] = saved["path"]
    return {"snapshot": saved, "detection": det, "placement": placed}


def paper_to_bed_homography(paper_w: float, paper_h: float, quad_bed: list[list[float]]) -> np.ndarray:
    src = [[0, 0], [paper_w, 0], [paper_w, paper_h], [0, paper_h]]
    return compute_homography(src, quad_bed)
