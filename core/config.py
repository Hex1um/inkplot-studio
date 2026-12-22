"""拓竹写字机（InkPlot Studio）— 配置、路径与设备预设。"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# 允许用 INKPLOT_DATA_DIR 指向独立数据目录（自动化测试 / 多实例）
DATA_DIR = Path(os.environ.get("INKPLOT_DATA_DIR") or (ROOT / "data")).resolve()
UPLOAD_DIR = DATA_DIR / "uploads"
OUTPUT_DIR = DATA_DIR / "outputs"
MODEL_DIR = DATA_DIR / "models"
DB_PATH = DATA_DIR / "inkplot.db"
SKELETON_3MF = ROOT / "assets" / "a1_skeleton.gcode.3mf"
WEB_DIR = ROOT / "web"

for _d in (DATA_DIR, UPLOAD_DIR, OUTPUT_DIR, MODEL_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def _load_dotenv() -> None:
    """极简 .env 读取：不覆盖已有环境变量，不打印任何值。"""
    env_file = ROOT / ".env"
    if not env_file.exists():
        return
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


_load_dotenv()

APP_NAME = "拓竹写字机 InkPlot"
APP_VERSION = "0.1.0"

# 拓竹机型打印范围（mm），A1 / P1 / X1 系列均为 256×256；A1 mini 为 180×180
MACHINES: dict[str, dict] = {
    "a1": {"id": "a1", "label": "Bambu Lab A1", "bed_w": 256, "bed_h": 256, "bed_z": 256},
    "a1mini": {"id": "a1mini", "label": "Bambu Lab A1 mini", "bed_w": 180, "bed_h": 180, "bed_z": 180},
    "p1s": {"id": "p1s", "label": "Bambu Lab P1S", "bed_w": 256, "bed_h": 256, "bed_z": 256},
    "x1c": {"id": "x1c", "label": "Bambu Lab X1 Carbon", "bed_w": 256, "bed_h": 256, "bed_z": 256},
    "h2d": {"id": "h2d", "label": "Bambu Lab H2D", "bed_w": 325, "bed_h": 320, "bed_z": 325},
}

PAPERS: dict[str, dict] = {
    "a6": {"id": "a6", "label": "A6", "w": 105, "h": 148, "note": "明信片 / 便签"},
    "b6": {"id": "b6", "label": "B6", "w": 125, "h": 176, "note": "手账页"},
    "a5": {"id": "a5", "label": "A5", "w": 148, "h": 210, "note": "信纸（A1 系列可放）"},
    "a4": {"id": "a4", "label": "A4", "w": 210, "h": 297, "note": "仅 H2D 等大尺寸机型可直接放"},
    "card": {"id": "card", "label": "卡片 100×148", "w": 100, "h": 148, "note": "小卡片"},
    "sq": {"id": "sq", "label": "方形 148×148", "w": 148, "h": 148, "note": "便签纸"},
}

DEFAULT_SETTINGS: dict = {
    "machine_id": "a1",
    "camera_source": "synthetic",
    "active_profile_id": None,
    "plot": {
        "pen_up_z": 5.0,
        "pen_down_z": 1.2,
        "pen_offset_x_mm": 0.0,
        # 笔尖相对工具头的偏移（mm）：默认按「笔架前置 20 mm」占位，实际使用前务必在相机页校准
        "pen_offset_y_mm": -20.0,
        "draw_feed": 2400,
        "travel_feed": 9000,
        "z_feed": 1200,
        "setup_hold_s": 3,
    },
    "vision_last_check": None,
}


def machine_cfg(machine_id: str | None = None) -> dict:
    mid = machine_id or "a1"
    return MACHINES.get(mid, MACHINES["a1"])


def default_font_candidates() -> tuple[list[str], list[str]]:
    """CJK 手写感字体与拉丁手写字体候选路径（按优先级）。"""
    win = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    cjk = [
        win / "STKAITI.TTF",
        win / "simkai.ttf",
        win / "SIMLI.TTF",
        win / "simfang.ttf",
        win / "STFANGSO.TTF",
        win / "SIMYOU.TTF",
        win / "msyh.ttc",
    ]
    latin = [
        win / "segoesc.ttf",
        win / "segoepr.ttf",
        win / "Inkfree.ttf",
        win / "LHANDW.TTF",
        win / "comic.ttf",
        win / "arial.ttf",
    ]
    if sys.platform != "win32":
        linux_cjk = [
            "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/truetype/arphic/ukai.ttc",
            "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
            "/System/Library/Fonts/STHeiti Medium.ttc",
        ]
        linux_latin = [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/System/Library/Fonts/Supplemental/Snell Roundhand.ttc",
            "/System/Library/Fonts/Supplemental/Bradley Hand Bold.ttf",
        ]
        cjk += [Path(p) for p in linux_cjk]
        latin += [Path(p) for p in linux_latin]
    return [str(p) for p in cjk], [str(p) for p in latin]


def pick_font(candidates: list[str]) -> str | None:
    for p in candidates:
        if Path(p).exists():
            return p
    return None


CJK_FONTS, LATIN_FONTS = default_font_candidates()
# 允许指定本机任意 TTF/OTF 作为渲染底字（例如用户自己做的个人手写字体），不随项目分发字体文件
CJK_FONT_PATH = os.environ.get("INKPLOT_CJK_FONT") or pick_font(CJK_FONTS)
LATIN_FONT_PATH = os.environ.get("INKPLOT_LATIN_FONT") or pick_font(LATIN_FONTS)
