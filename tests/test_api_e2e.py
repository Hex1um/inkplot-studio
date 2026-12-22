"""端到端 API 冒烟测试：独立临时数据目录，不触碰 data/。

运行：python tests/test_api_e2e.py
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import sys
import tempfile
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TMP = tempfile.mkdtemp(prefix="inkplot_test_")
os.environ["INKPLOT_DATA_DIR"] = TMP
os.environ.pop("ZHIPU_API_KEY", None)  # 测试不调用外部识图
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image  # noqa: E402

from app import app  # noqa: E402
from core import style_engine  # noqa: E402


def expect(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)
    print("  ok -", msg)


def main() -> None:
    try:
        with TestClient(app) as c:
            print("[1] 元信息与演示数据")
            r = c.get("/api/meta"); expect(r.status_code == 200 and r.json()["app"].startswith("拓竹写字机"), "meta 可读")
            ov = c.get("/api/overview").json(); expect(ov["counts"]["profiles"] >= 1 and ov["counts"]["samples"] >= 6, "演示档案已自动写入")
            expect(c.get("/", ).headers.get("cache-control", "").startswith("no-store"), "HTML 带 no-store 防缓存头")

            print("[2] 档案 / 上传 / 标签校对")
            p = c.post("/api/profiles", json={"name": "测试写作者", "note": "e2e"}).json()["profile"]
            pid = p["id"]; c.post(f"/api/profiles/{pid}/activate")
            img = style_engine.make_sample_sheet("见字如面，纸短情长。\n愿你在每一个清晨，\n都能遇见更好的自己。", 132, 96, seed=3)["rgb"]
            buf = io.BytesIO(); Image.fromarray(img).save(buf, "PNG")
            r = c.post(f"/api/profiles/{pid}/samples", files=[("files", ("s1.png", buf.getvalue(), "image/png"))], data={"auto_ocr": "false"})
            js = r.json(); expect(r.status_code == 200 and len(js["samples"]) == 1, "样本上传并分析成功")
            s = js["samples"][0]; expect(s["metrics"]["quality"] >= 40 and "slant_deg" in s["metrics"], "风格指标已提取")
            sid = s["id"]
            r = c.patch(f"/api/samples/{sid}", json={"label": "见字如面，纸短情长。\n愿你在每一个清晨，都能遇见更好的自己。"})
            expect(r.json()["sample"]["label_status"] == "manual", "人工标签保存成功")

            print("[3] 训练任务（本地风格模拟 + 扩散训练清单）")
            job = c.post(f"/api/profiles/{pid}/train", json={"backend": "auto"}).json()["job"]
            for _ in range(80):
                j = c.get(f"/api/jobs/{job['id']}").json()["job"]
                if j["status"] in ("done", "failed"):
                    break
                time.sleep(0.15)
            expect(j["status"] == "done" and j["result"]["model_id"], "风格模型训练完成")
            mid = j["result"]["model_id"]
            mresp = c.get(f"/api/models/{mid}/manifest")
            mf = json.loads(mresp.text)
            expect(mf.get("sample_count") == 1 and mf["samples"][0]["label"].startswith("见字如面"), "训练清单含样本与标签: " + str(mf)[:160])

            print("[4] 生成手写稿（含超版心报错）")
            body = {"profile_id": pid, "model_id": mid, "title": "端到端测试", "text": "见字如面，纸短情长。\n愿你在每一个清晨，\n都能遇见更好的自己。\n\n—— 测试",
                    "paper_w": 105, "paper_h": 148, "margin_mm": 10, "font_size_mm": 6.4, "line_spacing": 1.7, "paper_style": "grid", "seed": 7, "ink_color": "#22304a"}
            r = c.post("/api/generate", json=body); cj = r.json()["creation"]
            expect(r.status_code == 200 and cj["params"]["line_count"] >= 4 and cj["params"]["paper_style"] == "grid", "手写稿生成（方格底纸预览）")
            expect(c.get(cj["preview_url"]).status_code == 200 and c.get(cj["image_url"]).status_code == 200, "墨迹图与预览图可访问")
            expect(cj["preview_url"] != cj["image_url"], "底纸预览与纯墨迹图分离")
            bad = dict(body, text="字" * 1200, font_size_mm=12); rbad = c.post("/api/generate", json=bad)
            expect(rbad.status_code == 400 and "超出纸张" in rbad.json()["detail"], "超出纸张时明确报错而不是截断")

            print("[5] 矢量化")
            r = c.post("/api/vectorize", json={"creation_id": cj["id"], "mode": "centerline", "rdp_mm": 0.14, "prune_mm": 0.9, "min_len_mm": 0.26})
            vj = r.json()["vector"]
            expect(r.status_code == 200 and vj["stats"]["path_count"] > 40 and vj["stats"]["length_mm"] > 50, "骨架中线提取成功")
            expect(vj["paper_w_mm"] == 105 and len(vj["paths"]) == vj["stats"]["path_count"], "路径与纸张尺寸一致")
            svg = c.get(f"/api/vectors/{vj['id']}/svg").text
            expect(svg.startswith("<?xml") and "<svg" in svg and "mm" in svg, "SVG 导出可读")

            print("[6] 相机标定 / 合成抓拍 / 纸张检测")
            st = c.get("/api/camera/state").json(); expect(st["calibration"] and st["calibration"]["machine_id"] == "a1", "合成相机自动标定")
            r = c.post("/api/camera/snapshot", json={"paper_w": 105, "paper_h": 148, "reangle": True})
            pj = r.json()["placement"]; expect(r.status_code == 200 and pj["scale_ok"], "合成抓拍并检测纸张（比例吻合）")
            gt = pj["ground_truth"]["quad_bed_mm"]; det = pj["quad_bed_mm"]
            import math
            err = sum(math.hypot(a[0] - b[0], a[1] - b[1]) for a, b in zip(gt, det)) / 4
            expect(err < 3.0, f"纸张四角检测平均误差 {err:.2f} mm < 3 mm")
            # 手动四角更新
            r = c.put("/api/camera/placement", json={"quad_img_px": pj["quad_img_px"], "paper_w": 105, "paper_h": 148, "snapshot": {"snapshot_url": pj["snapshot_url"], "snapshot_path": pj["snapshot_path"]}})
            expect(r.status_code == 200 and r.json()["placement"]["manual_adjusted"], "手动四角可回写")

            print("[7] 上机任务 / G-code / .gcode.3mf / 干跑")
            r = c.post("/api/plots", json={"creation_id": cj["id"], "vector_id": vj["id"], "name": "e2e-plot", "params": {}})
            expect(r.status_code == 200, "生成笔绘任务成功: " + (r.json().get("detail", "") if r.status_code != 200 else ""))
            pl = r.json()["plot"]
            expect(pl["stats"]["est_seconds"] > 0 and len(pl["bed_paths"]) == vj["stats"]["path_count"], "刀路坐标与统计完整")
            g = c.get(f"/api/plots/{pl['id']}/gcode").text
            expect("G28" in g and "M104 S0" in g and "G1 Z" in g and "G4 S" in g, "G-code 含回零/关加热/抬落笔/起笔停留")
            dry = c.get(f"/api/plots/{pl['id']}/gcode?dry_run=1").text
            expect("DRY-RUN" in dry, "干跑 G-code 存在")
            z = c.get(f"/api/plots/{pl['id']}/gcode.3mf")
            zp = Path(TMP) / "out.gcode.3mf"; zp.write_bytes(z.content)
            with zipfile.ZipFile(zp) as zf:
                embedded = zf.read("Metadata/plate_1.gcode")
                md5 = zf.read("Metadata/plate_1.gcode.md5").decode()
            expect(hashlib.md5(embedded).hexdigest().upper() == md5 and b"G28" in embedded, "3MF 内嵌 G-code 与 MD5 一致")
            r = c.patch(f"/api/plots/{pl['id']}", json={"pen_down_z": 1.5, "draw_feed": 2600})
            expect(r.status_code == 200 and r.json()["plot"]["params"]["pen_down_z"] == 1.5, "修改笔高/速度后重生成成功")
            expect("Z1.5" in c.get(f"/api/plots/{pl['id']}/gcode").text, "新 G-code 已应用落笔高度")

            print("[8] 运行时探测与选型目录")
            rt = c.get("/api/runtime").json(); expect(len(rt["catalog"]) >= 5 and rt["catalog"][0]["id"] == "diffbrush", "模型选型目录完整")
            print("\nALL API E2E CHECKS PASSED")
    finally:
        shutil.rmtree(TMP, ignore_errors=True)


if __name__ == "__main__":
    main()
