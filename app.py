"""拓竹写字机（InkPlot Studio）— 把拓竹打印机改成笔迹打字机的上位机（FastAPI 后端 + 静态前端）。

启动：
    python app.py            # http://127.0.0.1:8765
"""
from __future__ import annotations

import json
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import Body, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles

from core import camera, db, glyph_engine, runtime, seed, services, vision
from core.config import (
    APP_NAME, APP_VERSION, DATA_DIR, MACHINES, OUTPUT_DIR, PAPERS, UPLOAD_DIR, WEB_DIR, machine_cfg,
)

NO_CACHE_HEADERS = {
    "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
    "Pragma": "no-cache",
    "Expires": "0",
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    db.init_db()
    try:
        seed.ensure_demo()
    except Exception as exc:  # noqa: BLE001
        print("[inkplot] demo seed skipped:", exc)
    yield


app = FastAPI(title=APP_NAME, version=APP_VERSION, lifespan=lifespan)


@app.middleware("http")
async def no_cache_middleware(request: Request, call_next):
    response = await call_next(request)
    for k, v in NO_CACHE_HEADERS.items():
        response.headers[k] = v
    response.headers["X-Content-Type-Options"] = "nosniff"
    return response


@app.exception_handler(ValueError)
async def value_error_handler(request: Request, exc: ValueError):
    return JSONResponse(status_code=400, content={"detail": str(exc)})


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc: RequestValidationError):
    return JSONResponse(status_code=422, content={"detail": "请求参数不合法：" + str(exc.errors())[:300]})


@app.exception_handler(HTTPException)
async def http_error_handler(request: Request, exc: HTTPException):
    return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail}, headers=NO_CACHE_HEADERS)


app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")
app.mount("/media/uploads", StaticFiles(directory=str(UPLOAD_DIR)), name="media_uploads")
app.mount("/media/outputs", StaticFiles(directory=str(OUTPUT_DIR)), name="media_outputs")


# ============================================================================ meta / pages
@app.get("/", response_class=HTMLResponse)
def index():
    return FileResponse(str(WEB_DIR / "index.html"), media_type="text/html; charset=utf-8", headers=NO_CACHE_HEADERS)


@app.get("/favicon.ico")
def favicon():
    p = WEB_DIR / "favicon.svg"
    if p.exists():
        return FileResponse(str(p), media_type="image/svg+xml")
    return Response(status_code=204)


@app.get("/api/meta")
def api_meta():
    machine_id = db.get_setting("machine_id") or "a1"
    m = machine_cfg(machine_id)
    papers = []
    for p in PAPERS.values():
        papers.append({**p, "fits": bool(p["w"] <= m["bed_w"] and p["h"] <= m["bed_h"])})
    return {
        "app": APP_NAME, "version": APP_VERSION, "machine": m, "machines": list(MACHINES.values()),
        "papers": papers, "plot_defaults": db.get_plot_defaults(),
        "camera_source": db.get_setting("camera_source") or "synthetic",
        "glyph": glyph_engine.status(),
    }


@app.get("/api/glyph/status")
def api_glyph_status():
    return {"glyph": glyph_engine.status()}


# ============================================================================ profiles / samples
@app.get("/api/profiles")
def api_profiles():
    profiles = services.list_profiles()
    active = services.get_active_profile()
    return {"profiles": profiles, "active_profile_id": active["id"] if active else None}


@app.post("/api/profiles")
def api_create_profile(body: dict = Body(...)):
    p = services.create_profile(body.get("name", ""), body.get("note", ""))
    return {"profile": p}


@app.patch("/api/profiles/{profile_id}")
def api_update_profile(profile_id: str, body: dict = Body(...)):
    return {"profile": services.update_profile(profile_id, body.get("name"), body.get("note"))}


@app.post("/api/profiles/{profile_id}/activate")
def api_activate_profile(profile_id: str):
    return {"profile": services.set_active_profile(profile_id)}


@app.get("/api/profiles/{profile_id}/samples")
def api_samples(profile_id: str):
    services.get_profile(profile_id)
    samples = services.list_samples(profile_id)
    latest_model = db.query_one("SELECT * FROM models WHERE profile_id=? ORDER BY created_at DESC, version DESC LIMIT 1", (profile_id,), ("style",))
    return {"samples": samples, "latest_model": latest_model}


@app.post("/api/profiles/{profile_id}/samples")
async def api_upload_samples(profile_id: str, files: list[UploadFile] = File(...), auto_ocr: bool = Form(True)):
    services.get_profile(profile_id)
    if len(files) > 20:
        raise ValueError("一次最多上传 20 张样本")
    created, errors = [], []
    for f in files:
        data = await f.read()
        if len(data) > 25 * 1024 * 1024:
            errors.append(f"{f.filename}: 文件超过 25 MB")
            continue
        try:
            row = services.ingest_sample(profile_id, f.filename or "sample.png", data)
            created.append(services.serialize_sample(row))
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{f.filename}: {exc}")
    job = None
    if created and auto_ocr:
        try:
            job = services.start_ocr_job(profile_id, [c["id"] for c in created])
        except Exception as exc:  # noqa: BLE001
            errors.append(f"识图任务创建失败: {exc}")
    return {"samples": created, "errors": errors, "ocr_job": job}


@app.delete("/api/samples/{sample_id}")
def api_delete_sample(sample_id: str):
    services.delete_sample(sample_id)
    return {"ok": True}


@app.post("/api/samples/{sample_id}/ocr")
def api_ocr_sample(sample_id: str):
    row = services.ocr_one_sync(sample_id)
    return {"sample": services.serialize_sample(row)}


@app.patch("/api/samples/{sample_id}")
def api_update_sample(sample_id: str, body: dict = Body(...)):
    row = services.update_sample_label(sample_id, body.get("label", ""))
    return {"sample": services.serialize_sample(row)}


@app.post("/api/profiles/{profile_id}/ocr")
def api_ocr_all(profile_id: str, body: dict = Body(default={})):
    job = services.start_ocr_job(profile_id, body.get("sample_ids"))
    return {"job": job}


@app.post("/api/profiles/{profile_id}/train")
def api_train(profile_id: str, body: dict = Body(default={})):
    job = services.start_training_job(profile_id, body.get("backend", "auto"))
    return {"job": job}


@app.get("/api/models")
def api_models(profile_id: str | None = None):
    return {"models": services.list_models(profile_id)}


@app.get("/api/models/{model_id}/manifest")
def api_model_manifest(model_id: str):
    m = services.get_model(model_id)
    p = Path(m["manifest_path"])
    if not p.exists():
        raise HTTPException(404, "训练清单不存在")
    return FileResponse(str(p), media_type="application/json", filename=f"inkplot_manifest_{model_id}.json")


# ============================================================================ jobs / overview
@app.get("/api/jobs/{job_id}")
def api_job(job_id: str):
    job = services.get_job(job_id)
    if not job:
        raise HTTPException(404, "任务不存在")
    return {"job": job}


@app.get("/api/overview")
def api_overview():
    active = services.get_active_profile()
    counts = {
        "profiles": db.query_one("SELECT COUNT(*) c FROM profiles")["c"],
        "samples": db.query_one("SELECT COUNT(*) c FROM samples")["c"],
        "models": db.query_one("SELECT COUNT(*) c FROM models")["c"],
        "creations": db.query_one("SELECT COUNT(*) c FROM creations")["c"],
        "vectors": db.query_one("SELECT COUNT(*) c FROM vectors")["c"],
        "plots": db.query_one("SELECT COUNT(*) c FROM plots")["c"],
    }
    placement = db.get_setting("placement")
    cal = db.get_setting("camera_calibration")
    rt = runtime.runtime_status()
    return {
        "app": APP_NAME, "version": APP_VERSION, "counts": counts,
        "active_profile": active, "active_style": (
            (db.query_one("SELECT * FROM models WHERE profile_id=? ORDER BY created_at DESC, version DESC LIMIT 1", (active["id"],), ("style",)) or {}).get("style") if active else None
        ),
        "recent_creations": services.list_creations(limit=6),
        "recent_plots": services.list_plots(limit=5),
        "jobs": services.list_jobs(6),
        "vision": vision.status(),
        "runtime": {
            "gpu": rt["gpu"], "torch": rt["torch"], "execution_mode": rt["execution_mode"],
            "any_diffusion_ready": rt["any_diffusion_ready"], "note": rt["note"],
        },
        "camera": {
            "source": db.get_setting("camera_source") or "synthetic",
            "calibrated": bool(cal and cal.get("H_img_to_bed")),
            "placement": placement if placement and placement.get("quad_bed_mm") else None,
        },
        "plot_defaults": db.get_plot_defaults(),
        "machine": machine_cfg(db.get_setting("machine_id") or "a1"),
        "glyph": glyph_engine.status(),
    }


# ============================================================================ generation
@app.post("/api/generate")
def api_generate(body: dict = Body(...)):
    return {"creation": services.generate_creation(body)}


@app.get("/api/creations")
def api_creations(profile_id: str | None = None, limit: int = 30):
    return {"creations": services.list_creations(profile_id, limit)}


@app.get("/api/creations/{creation_id}")
def api_creation_detail(creation_id: str):
    row = services.get_creation(creation_id)
    creation = services.serialize_creation(row)
    vecs = db.query("SELECT * FROM vectors WHERE creation_id=? ORDER BY created_at DESC", (creation_id,), ("stats", "params"))
    plots = db.query("SELECT pl.*, c.title AS creation_title FROM plots pl JOIN creations c ON c.id=pl.creation_id WHERE pl.creation_id=? ORDER BY pl.created_at DESC", (creation_id,), ("stats", "params", "placement", "machine"))
    return {"creation": creation, "vectors": [services.serialize_vector(v) for v in vecs], "plots": [services.serialize_plot(p) for p in plots]}


@app.delete("/api/creations/{creation_id}")
def api_delete_creation(creation_id: str):
    services.delete_creation(creation_id)
    return {"ok": True}


@app.post("/api/vectorize")
def api_vectorize(body: dict = Body(...)):
    return {"vector": services.vectorize_creation(body)}


@app.get("/api/vectors/{vector_id}")
def api_vector_detail(vector_id: str):
    row = services.get_vector_row(vector_id)
    out = services.serialize_vector(row, include_paths=True, include_svg=True)
    out["creation"] = services.serialize_creation(services.get_creation(row["creation_id"]))
    return {"vector": out}


@app.get("/api/vectors/{vector_id}/svg")
def api_vector_svg(vector_id: str, download: bool = False):
    row = services.get_vector_row(vector_id)
    p = services.abs_path(row["svg_path"])
    if not p.exists():
        raise HTTPException(404, "SVG 文件不存在")
    headers = dict(NO_CACHE_HEADERS)
    if download:
        headers["Content-Disposition"] = f'attachment; filename="inkplot_{vector_id}.svg"'
    return FileResponse(str(p), media_type="image/svg+xml", headers=headers)


@app.get("/api/vectors/{vector_id}/paths")
def api_vector_paths(vector_id: str):
    row = services.get_vector_row(vector_id)
    data = json.loads(services.abs_path(row["paths_file"]).read_text(encoding="utf-8"))
    return {"vector_id": vector_id, **data}


# ============================================================================ camera
def _ensure_calibration(allow_demo: bool = True) -> dict | None:
    machine = machine_cfg(db.get_setting("machine_id") or "a1")
    cal = db.get_setting("camera_calibration")
    if cal and cal.get("H_img_to_bed") and cal.get("machine_id") == machine["id"] and int(cal.get("bed_w", 0)) == int(machine["bed_w"]) and int(cal.get("bed_h", 0)) == int(machine["bed_h"]):
        return cal
    source = db.get_setting("camera_source") or "synthetic"
    if allow_demo and source == "synthetic":
        cal = camera.make_demo_calibration(machine)
        db.set_setting("camera_calibration", cal)
        return cal
    return None


@app.get("/api/camera/state")
def api_camera_state():
    machine = machine_cfg(db.get_setting("machine_id") or "a1")
    cal = _ensure_calibration()
    return {
        "machine": machine, "camera_source": db.get_setting("camera_source") or "synthetic",
        "calibration": cal, "placement": db.get_setting("placement"),
        "plot_defaults": db.get_plot_defaults(),
        "demo_corners_bed": [[16, 16], [machine["bed_w"] - 16, 16], [machine["bed_w"] - 16, machine["bed_h"] - 16], [16, machine["bed_h"] - 16]],
    }


@app.post("/api/camera/raw")
def api_camera_raw(body: dict = Body(default={})):
    """抓一张未标定的原始画面，用于四点标定向导。"""
    source = db.get_setting("camera_source") or "synthetic"
    try:
        if source == "synthetic":
            machine = machine_cfg(db.get_setting("machine_id") or "a1")
            cal = _ensure_calibration(allow_demo=True) or camera.make_demo_calibration(machine)
            if cal.get("machine_id") != machine["id"] or int(cal.get("bed_w", 0)) != int(machine["bed_w"]):
                cal = camera.make_demo_calibration(machine)
            img = camera.render_synthetic_scene(cal, 148, 210, {}, seed=body.get("seed"), with_paper=False)
            saved = camera._save_camera_image(img, "raw")
        else:
            img = camera.try_real_camera(source)
            saved = camera._save_camera_image(img, "raw")
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"抓取原始画面失败：{exc}") from exc
    return {"snapshot": saved}


@app.post("/api/camera/calibrate")
def api_camera_calibrate(body: dict = Body(...)):
    machine = machine_cfg(db.get_setting("machine_id") or "a1")
    if body.get("simulated"):
        cal = camera.make_demo_calibration(machine)
    else:
        img_pts = body.get("img_points")
        bed_pts = body.get("bed_points")
        size = body.get("image_size")
        if not img_pts or not bed_pts or not size:
            raise ValueError("请提供 4 个图像点、对应的热床毫米坐标以及图像尺寸")
        if len(img_pts) != 4 or len(bed_pts) != 4:
            raise ValueError("四点标定需要恰好 4 组点")
        # 图像点与热床点必须按同一顺序一一对应（左上、右上、右下、左下），不做自动重排
        cal = camera.calibration_from_points(img_pts, bed_pts, size, machine, method=body.get("method", "manual-4pt"))
    db.set_setting("camera_calibration", cal)
    # 标定变化后，旧的摆放记录失效
    db.set_setting("placement", None)
    return {"calibration": cal}


@app.post("/api/camera/snapshot")
def api_camera_snapshot(body: dict = Body(default={})):
    source = db.get_setting("camera_source") or "synthetic"
    cal = _ensure_calibration()
    if cal is None:
        raise ValueError("尚未完成相机标定，请先在本页完成「四点标定」或启用演示相机")
    machine = cal
    paper_w = float(body.get("paper_w", 148))
    paper_h = float(body.get("paper_h", 210))
    if not (20 <= paper_w <= machine["bed_w"] and 20 <= paper_h <= machine["bed_h"]):
        raise ValueError(f"纸张 {paper_w:g}×{paper_h:g} mm 超出相机标定对应的热床 {machine['bed_w']:g}×{machine['bed_h']:g} mm")
    existing = db.get_setting("placement")
    reuse = None
    if existing and not body.get("reangle") and abs(float(existing.get("paper_w_mm", 0)) - paper_w) < 0.6 and abs(float(existing.get("paper_h_mm", 0)) - paper_h) < 0.6 and existing.get("quad_bed_mm"):
        reuse = existing
    pd = db.get_plot_defaults()
    usable = (machine["bed_w"] + min(0.0, float(pd.get("pen_offset_x_mm", 0.0))),
              machine["bed_h"] + min(0.0, float(pd.get("pen_offset_y_mm", 0.0))))
    try:
        res = camera.camera_snapshot(cal, paper_w, paper_h, reuse, source=source, reangle=bool(body.get("reangle")), usable=usable)
    except ValueError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"抓拍失败：{exc}") from exc
    db.set_setting("placement", res["placement"])
    return {"snapshot": res["snapshot"], "detection": res["detection"], "placement": res["placement"]}


@app.post("/api/camera/detect-upload")
async def api_camera_detect_upload(file: UploadFile = File(...), paper_w: float = Form(148), paper_h: float = Form(210)):
    cal = _ensure_calibration()
    if cal is None:
        raise ValueError("尚未完成相机标定")
    data = await file.read()
    try:
        res = camera.detect_from_upload(data, cal, paper_w, paper_h)
    except ValueError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"纸张检测失败：{exc}") from exc
    db.set_setting("placement", res["placement"])
    return {"snapshot": res["snapshot"], "detection": res["detection"], "placement": res["placement"]}


@app.put("/api/camera/placement")
def api_camera_placement(body: dict = Body(...)):
    cal = _ensure_calibration()
    if cal is None:
        raise ValueError("尚未完成相机标定")
    quad = body.get("quad_img_px")
    if not quad or len(quad) != 4:
        raise ValueError("需要纸张的 4 个图像角点")
    quad = camera.order_quad([[float(x), float(y)] for x, y in quad])
    paper_w, paper_h = float(body.get("paper_w", 148)), float(body.get("paper_h", 210))
    src = body.get("snapshot") or {}
    if src.get("snapshot_url"):
        # 保留原有快照信息
        placed = camera.placement_from_quad(camera.apply_h(cal["H_img_to_bed"], quad), paper_w, paper_h, quad)
        for k in ("snapshot_url", "snapshot_path", "image_width", "image_height", "source"):
            if k in src:
                placed[k] = src[k]
        placed["detection"] = {"quad_px": quad, "confidence": 1.0, "method": "manual"}
        placed["updated_at"] = camera.now_iso()
        placed["manual_adjusted"] = True
    else:
        placed = camera.placement_from_quad(camera.apply_h(cal["H_img_to_bed"], quad), paper_w, paper_h, quad)
        placed["updated_at"] = camera.now_iso()
        placed["manual_adjusted"] = True
    db.set_setting("placement", placed)
    return {"placement": placed}


@app.post("/api/camera/calibrate-pen")
def api_calibrate_pen(body: dict = Body(...)):
    cal = _ensure_calibration()
    if cal is None:
        raise ValueError("尚未完成相机标定")
    tip = body.get("tip_px")
    if not tip:
        raise ValueError("请在画面中点击笔尖位置")
    tx, ty = float(body.get("toolhead_x", 0)), float(body.get("toolhead_y", 0))
    tip_bed = camera.apply_h(cal["H_img_to_bed"], [[float(tip[0]), float(tip[1])]])[0]
    ox, oy = tip_bed[0] - tx, tip_bed[1] - ty
    plot = db.get_plot_defaults()
    plot["pen_offset_x_mm"] = round(max(-80, min(80, ox)), 2)
    plot["pen_offset_y_mm"] = round(max(-120, min(120, oy)), 2)
    db.set_setting("plot", plot)
    return {"pen_offset": [plot["pen_offset_x_mm"], plot["pen_offset_y_mm"]], "tip_bed_mm": [round(tip_bed[0], 2), round(tip_bed[1], 2)], "plot_defaults": plot}


@app.put("/api/plot/defaults")
def api_plot_defaults(body: dict = Body(...)):
    current = db.get_plot_defaults()
    allowed = {"pen_up_z", "pen_down_z", "pen_offset_x_mm", "pen_offset_y_mm", "draw_feed", "travel_feed", "z_feed", "setup_hold_s"}
    for k, v in body.items():
        if k in allowed and v is not None and v != "":
            try:
                current[k] = float(v)
            except (TypeError, ValueError):
                raise ValueError(f"参数 {k} 必须是数字")
    # 复用生成任务中的范围保护
    merged = services._merge_plot_params(current)
    db.set_setting("plot", merged)
    return {"plot_defaults": merged}


@app.get("/api/settings")
def api_settings():
    return {
        "machine_id": db.get_setting("machine_id") or "a1",
        "camera_source": db.get_setting("camera_source") or "synthetic",
        "plot_defaults": db.get_plot_defaults(),
        "machines": list(MACHINES.values()),
    }


@app.put("/api/settings")
def api_settings_update(body: dict = Body(...)):
    old_machine = db.get_setting("machine_id") or "a1"
    if "machine_id" in body:
        mid = body["machine_id"]
        if mid not in MACHINES:
            raise ValueError("未知机型")
        if mid != old_machine:
            db.set_setting("machine_id", mid)
            db.set_setting("camera_calibration", None)
            db.set_setting("placement", None)
    if "camera_source" in body:
        src = str(body["camera_source"]).strip()
        if not src:
            raise ValueError("摄像头源不能为空")
        if src != (db.get_setting("camera_source") or "synthetic"):
            db.set_setting("camera_source", src)
            if src != "synthetic":
                # 真实摄像头需要重新四点标定，旧合成标定不能复用
                cal = db.get_setting("camera_calibration")
                if cal and cal.get("method") == "synthetic-demo":
                    db.set_setting("camera_calibration", None)
            db.set_setting("placement", None)
    return api_settings()


# ============================================================================ plots
@app.post("/api/plots")
def api_create_plot(body: dict = Body(...)):
    plot = services.create_plot(body)
    return {"plot": plot}


@app.get("/api/plots")
def api_list_plots():
    return {"plots": services.list_plots(30)}


@app.get("/api/plots/{plot_id}")
def api_get_plot(plot_id: str):
    row = services.get_plot_row(plot_id)
    out = services.serialize_plot(row, include_paths=True)
    out["gcode_preview"] = services.abs_path(row["gcode_path"]).read_text(encoding="utf-8")[:6000]
    return {"plot": out}


@app.patch("/api/plots/{plot_id}")
def api_update_plot(plot_id: str, body: dict = Body(...)):
    plot = services.update_plot_params(plot_id, body)
    return {"plot": plot}


@app.get("/api/plots/{plot_id}/gcode")
def api_plot_gcode(plot_id: str, dry_run: bool = False):
    row = services.get_plot_row(plot_id)
    if dry_run:
        text = services.plot_dryrun_gcode(plot_id)
        headers = dict(NO_CACHE_HEADERS)
        headers["Content-Disposition"] = 'attachment; filename="inkplot_dryrun.gcode"'
        return PlainTextResponse(text, media_type="text/plain; charset=utf-8", headers=headers)
    p = services.abs_path(row["gcode_path"])
    if not p.exists():
        raise HTTPException(404, "G-code 文件不存在")
    return FileResponse(str(p), media_type="text/plain; charset=utf-8", filename=f"inkplot_{plot_id}.gcode")


@app.get("/api/plots/{plot_id}/dryrun")
def api_plot_dryrun(plot_id: str):
    text = services.plot_dryrun_gcode(plot_id)
    return PlainTextResponse(text, media_type="text/plain; charset=utf-8", headers={**NO_CACHE_HEADERS, "Content-Disposition": 'inline; filename="dryrun.gcode"'})


@app.get("/api/plots/{plot_id}/gcode.3mf")
def api_plot_3mf(plot_id: str):
    row = services.get_plot_row(plot_id)
    p = services.abs_path(row["gcode3mf_path"])
    if not p.exists():
        raise HTTPException(404, "3MF 文件不存在")
    return FileResponse(str(p), media_type="application/octet-stream", filename=f"inkplot_{plot_id}.gcode.3mf")


# ============================================================================ runtime / vision
@app.get("/api/runtime")
def api_runtime():
    rt = runtime.runtime_status()
    probes = {b["id"]: b for b in rt["backends"]}
    catalog = []
    for item in runtime.MODEL_CATALOG:
        catalog.append({**item, "probe": probes.get(item["id"], {})})
    return {"runtime": rt, "catalog": catalog}


@app.get("/api/vision/status")
def api_vision_status():
    return {"vision": vision.status()}


@app.post("/api/vision/check")
def api_vision_check():
    return {"result": vision.verify()}


if __name__ == "__main__":
    import uvicorn

    db.init_db()
    seed.ensure_demo()
    uvicorn.run("app:app", host="127.0.0.1", port=8765, reload=False, log_level="info")
