"""坐标 → 笔绘 G-code → 拓竹可识别的 .gcode / .gcode.3mf。

核心约定（与社区 A1 笔绘方案一致）：
- 热床坐标 X 向右、Y 向后；纸面图稿先经单应矩阵落到热床，再扣除笔尖相对工具头的偏移；
- 抬笔/落笔由 Z 轴完成（笔架为弹簧浮动结构），加热关闭，E 仅作为切片器预览用的虚拟挤出量；
- 附带边界检查、设置停留（方便现场调笔高）与干跑模式（全程抬笔走轨迹）。
"""
from __future__ import annotations

import hashlib
import math
import zipfile
from pathlib import Path

import cv2
import numpy as np

from .camera import paper_to_bed_homography
from .config import SKELETON_3MF


def _fmt(v: float, nd: int = 3) -> str:
    s = f"{v:.{nd}f}"
    return s.rstrip("0").rstrip(".") if "." in s else s


def transform_paths_paper_to_bed(paths: list, H: np.ndarray) -> list[list[list[float]]]:
    flat = [(p[0], p[1]) for path in paths for p in path]
    if not flat:
        return []
    arr = np.asarray(flat, dtype=np.float64).reshape(-1, 1, 2)
    proj = cv2.perspectiveTransform(arr, np.asarray(H, dtype=np.float64)).reshape(-1, 2)
    out: list[list[list[float]]] = []
    k = 0
    for path in paths:
        n = len(path)
        out.append([[float(x), float(y)] for x, y in proj[k:k + n]])
        k += n
    return out


def validate_bounds(bed_paths: list, tool_paths: list, bed_w: float, bed_h: float, margin: float = 0.6) -> list[str]:
    issues: list[str] = []
    for name, paths, lo_x, hi_x, lo_y, hi_y in (
        ("笔尖/热床", bed_paths, margin, bed_w - margin, margin, bed_h - margin),
        ("工具头行程", tool_paths, margin, bed_w - margin, margin, bed_h - margin),
    ):
        for pi, path in enumerate(paths):
            for (x, y) in path:
                if not (lo_x <= x <= hi_x and lo_y <= y <= hi_y):
                    issues.append(f"{name}越界：第 {pi + 1} 条路径点 ({x:.1f}, {y:.1f}) 超出 [{lo_x:.0f}, {hi_x:.0f}]×[{lo_y:.0f}, {hi_y:.0f}]")
                    break
            if issues:
                break
    return issues[:5]


def compute_plot_geometry(paths: list, paper_w: float, paper_h: float, quad_bed: list[list[float]],
                          pen_offset: tuple[float, float]) -> dict:
    H = paper_to_bed_homography(paper_w, paper_h, quad_bed)
    bed_paths = transform_paths_paper_to_bed(paths, H)
    ox, oy = float(pen_offset[0]), float(pen_offset[1])
    tool_paths = [[[x - ox, y - oy] for x, y in path] for path in bed_paths]
    return {"bed_paths": bed_paths, "tool_paths": tool_paths, "pen_offset": [ox, oy], "placement": {"quad_bed_mm": quad_bed, "paper_w_mm": paper_w, "paper_h_mm": paper_h}}


def compute_plot_stats(tool_paths: list[list[list[float]]], params: dict, setup_hold: bool = True) -> dict:
    draw_feed = float(params["draw_feed"])
    travel_feed = float(params["travel_feed"])
    z_feed = float(params["z_feed"])
    pen_up = float(params["pen_up_z"])
    pen_down = float(params["pen_down_z"])
    length = 0.0
    travel = 0.0
    prev = None
    for path in tool_paths:
        if not path:
            continue
        if prev is None:
            travel += math.hypot(path[0][0] - 10.0, path[0][1] - 10.0)
        else:
            travel += math.hypot(path[0][0] - prev[0], path[0][1] - prev[1])
        for a, b in zip(path, path[1:]):
            length += math.hypot(b[0] - a[0], b[1] - a[1])
        prev = path[-1]
    z_time = abs(pen_up - pen_down) / (z_feed / 60.0) * 2 * len(tool_paths)
    est = length / (draw_feed / 60.0) + travel / (travel_feed / 60.0) + z_time + len(tool_paths) * 0.05
    if setup_hold:
        est += float(params.get("setup_hold_s", 3))
        # 设置停留 + 边界空跑
        est += 2 * abs(pen_up - pen_down) / (z_feed / 60.0) + 6.0
    return {"path_count": len(tool_paths), "point_count": sum(len(p) for p in tool_paths),
            "draw_length_mm": round(length, 2), "travel_length_mm": round(travel, 2),
            "est_seconds": round(est, 1)}


def build_gcode(tool_paths: list[list[list[float]]], machine: dict, params: dict,
                stats: dict | None = None, dry_run: bool = False, title: str = "InkPlot job") -> str:
    bw, bh = float(machine["bed_w"]), float(machine["bed_h"])
    pen_up = float(params["pen_up_z"])
    pen_down = float(params["pen_down_z"])
    draw_feed = float(params["draw_feed"])
    travel_feed = float(params["travel_feed"])
    z_feed = float(params["z_feed"])
    hold_s = int(params.get("setup_hold_s", 3))
    e_per_mm = 0.0333  # 仅供切片器/查看器识别为挤出路径；关闭加热后固件不会真正挤出
    lines: list[str] = []
    add = lines.append

    add("; HEADER_BLOCK_START")
    add("; InkPlot Studio — Bambu pen-plotter job")
    add(f"; title: {title.replace(chr(10), ' ')[:80]}")
    add(f"; machine: {machine.get('label', machine.get('id', 'Bambu'))} | bed {bw:g}x{bh:g} mm")
    add(f"; mode: {'DRY-RUN (pen up)' if dry_run else 'PLOT (pen down at Z=' + _fmt(pen_down, 2) + ')'}")
    add(f"; paths: {len(tool_paths)}")
    if stats:
        add(f"; estimated time: {stats['est_seconds']:.0f}s | draw {stats['draw_length_mm']:.1f} mm | travel {stats['travel_length_mm']:.1f} mm")
    add("; NOTE: cold machine. Heaters are kept off and E values are viewer tokens only.")
    add("; HEADER_BLOCK_END")
    add("")
    add("; EXECUTABLE_BLOCK_START")
    add("M73 P0 R" + str(max(1, int((stats or {}).get("est_seconds", 60) / 60))))
    add("G21 ; mm units")
    add("G90 ; absolute positioning")
    add("M83 ; relative extrusion (viewer tokens only)")
    add("M104 S0 ; hotend heater OFF")
    add("M140 S0 ; bed heater OFF")
    add("M106 S0")
    add("G28 ; home all axes (WARNING: keep pen clear of the plate while homing)")
    safe_up = max(pen_up, 10.0) if dry_run else pen_up
    add(f"G1 Z{_fmt(safe_up, 2)} F{_fmt(z_feed, 0)} ; lift")
    add("M400")
    add("")

    if tool_paths:
        first = tool_paths[0][0]
        add("; ---- setup hold: lower pen at artwork corner to fine-tune pen height ----")
        add(f"G0 X{_fmt(first[0], 2)} Y{_fmt(first[1], 2)} F{_fmt(travel_feed, 0)}")
        if dry_run:
            add("; DRY RUN: skip pen-down hold, pen stays lifted")
        else:
            add(f"G1 Z{_fmt(pen_down, 2)} F{_fmt(z_feed, 0)} ; pen down")
            add("M400")
            add(f"G4 S{hold_s} ; HOLD {hold_s}s — adjust pen height here if needed")
            add(f"G1 Z{_fmt(pen_up, 2)} F{_fmt(z_feed, 0)} ; pen up")
        add("")
        # 边界检查：抬笔沿图稿包围盒走一圈
        xs = [p[0] for path in tool_paths for p in path]
        ys = [p[1] for path in tool_paths for p in path]
        minx, maxx, miny, maxy = min(xs), max(xs), min(ys), max(ys)
        add("; ---- boundary check (pen up): toolhead traces the artwork outline ----")
        add("G0 X{:.2f} Y{:.2f} F{}".format(minx, miny, _fmt(travel_feed, 0)))
        add("G0 X{:.2f} Y{:.2f}".format(maxx, miny))
        add("G0 X{:.2f} Y{:.2f}".format(maxx, maxy))
        add("G0 X{:.2f} Y{:.2f}".format(minx, maxy))
        add("G0 X{:.2f} Y{:.2f}".format(minx, miny))
        add("")

    add(";LAYER_CHANGE")
    add(f";Z:{_fmt(safe_up if dry_run else pen_down, 2)}")
    add("; layer num/total_layer_count: 1/1")
    add(";TYPE:Outer wall")
    add("")
    total_paths = max(1, len(tool_paths))
    for pi, path in enumerate(tool_paths, start=1):
        if not path:
            continue
        add(f"; --- path {pi}/{total_paths} ---")
        add(f"G0 X{_fmt(path[0][0], 2)} Y{_fmt(path[0][1], 2)} F{_fmt(travel_feed, 0)} ; travel")
        if not dry_run:
            add(f"G1 Z{_fmt(pen_down, 2)} F{_fmt(z_feed, 0)} ; pen down")
        if len(path) == 1:
            add("G4 P120 ; dot dwell")
        else:
            prev = path[0]
            for pt in path[1:]:
                seg = math.hypot(pt[0] - prev[0], pt[1] - prev[1])
                line = f"G1 X{_fmt(pt[0], 2)} Y{_fmt(pt[1], 2)}"
                if not dry_run:
                    line += f" E{seg * e_per_mm:.4f}"
                add(line + f" F{_fmt(draw_feed, 0)}")
                prev = pt
        if not dry_run:
            add(f"G1 Z{_fmt(pen_up, 2)} F{_fmt(z_feed, 0)} ; pen up")
        if pi % 25 == 0 or pi == total_paths:
            pct = min(99, int(pi / total_paths * 100))
            add(f"M73 P{pct} R{max(1, int((stats or {}).get('est_seconds', 60) / 60 * (1 - pct / 100)))}")
    add("")
    add("; ---- park & finish ----")
    add(f"G1 Z{_fmt(safe_up, 2)} F{_fmt(z_feed, 0)}")
    add(f"G0 X10 Y10 F{_fmt(travel_feed, 0)}")
    add("M400")
    add("M73 P100 R0")
    add("M104 S0")
    add("M140 S0")
    add("M106 S0")
    add("M84 ; disable motors")
    add("; EXECUTABLE_BLOCK_END")
    add("")
    return "\n".join(lines)


def package_gcode_3mf(gcode_text: str, out_path: str | Path, skeleton: Path = SKELETON_3MF) -> None:
    """用 MIT 许可的 A1 骨架 3MF 封装切片文件（替换 plate_1.gcode 并更新 md5）。"""
    if not Path(skeleton).exists():
        raise FileNotFoundError("缺少 3MF 骨架模板 assets/a1_skeleton.gcode.3mf")
    gcode_bytes = gcode_text.encode("utf-8")
    md5_hex = hashlib.md5(gcode_bytes).hexdigest().upper().encode("ascii")
    out_path = Path(out_path)
    with zipfile.ZipFile(skeleton, "r") as zin, zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            if item.filename == "Metadata/plate_1.gcode":
                data = gcode_bytes
            elif item.filename == "Metadata/plate_1.gcode.md5":
                data = md5_hex
            else:
                data = zin.read(item.filename)
            zi = zipfile.ZipInfo(item.filename, date_time=item.date_time)
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = item.external_attr
            zout.writestr(zi, data)


def build_plot_files(tool_paths: list, machine: dict, params: dict, out_dir: str | Path, title: str = "InkPlot job") -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stats = compute_plot_stats(tool_paths, params, setup_hold=not params.get("dry_run", False))
    gcode = build_gcode(tool_paths, machine, params, stats=stats, dry_run=False, title=title)
    (out_dir / "plot.gcode").write_text(gcode, encoding="utf-8")
    package_gcode_3mf(gcode, out_dir / "plot.gcode.3mf")
    dry = build_gcode(tool_paths, machine, params, stats=stats, dry_run=True, title=title + " (dry run)")
    (out_dir / "dryrun.gcode").write_text(dry, encoding="utf-8")
    return {"stats": stats, "gcode_path": str(out_dir / "plot.gcode"), "gcode3mf_path": str(out_dir / "plot.gcode.3mf"),
            "dryrun_path": str(out_dir / "dryrun.gcode")}
