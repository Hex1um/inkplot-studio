"""业务服务层：样本、训练、生成、矢量化、打印任务。"""
from __future__ import annotations

import json
import math
import re
import secrets
import shutil
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from . import db, gcode, glyph_engine, runtime, style_engine, vectorize, vision
from .config import DATA_DIR, MACHINES, MODEL_DIR, OUTPUT_DIR, PAPERS, UPLOAD_DIR, machine_cfg

JOB_POOL = ThreadPoolExecutor(max_workers=2, thread_name_prefix="inkplot-job")
OCR_POOL = ThreadPoolExecutor(max_workers=2, thread_name_prefix="inkplot-ocr")


# ----------------------------------------------------------------------------- helpers
def new_id(prefix: str = "") -> str:
    return (prefix + secrets.token_hex(5)) if prefix else secrets.token_hex(6)


def rel_path(p: str | Path) -> str:
    p = Path(p).resolve()
    try:
        return p.relative_to(DATA_DIR.resolve()).as_posix()
    except Exception:
        return p.as_posix()


def abs_path(rel: str) -> Path:
    p = Path(rel)
    if p.is_absolute():
        return p
    return (DATA_DIR / rel).resolve()


def media_url(rel: str | None) -> str | None:
    if not rel:
        return None
    if str(rel).startswith("http") or str(rel).startswith("/media/"):
        return str(rel)
    return "/media/" + Path(rel).as_posix().lstrip("/")


def _safe_filename(name: str) -> str:
    base = Path(name or "upload").name
    base = re.sub(r"[^\w.\-\u4e00-\u9fff]+", "_", base)
    return base[:80] or "upload.png"


def _write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


# ----------------------------------------------------------------------------- profiles
def list_profiles() -> list[dict]:
    rows = db.query("SELECT * FROM profiles ORDER BY created_at ASC")
    active_id = db.get_setting("active_profile_id")
    out = []
    for r in rows:
        sc = db.query_one("SELECT COUNT(*) AS c FROM samples WHERE profile_id=?", (r["id"],))["c"]
        mc = db.query_one("SELECT COUNT(*) AS c FROM models WHERE profile_id=?", (r["id"],))["c"]
        latest = db.query_one("SELECT * FROM models WHERE profile_id=? ORDER BY created_at DESC, version DESC LIMIT 1", (r["id"],), ("style",))
        out.append({**r, "sample_count": sc, "model_count": mc, "is_active": r["id"] == active_id,
                    "latest_model": latest, "style": latest["style"] if latest else None})
    return out


def get_profile(profile_id: str) -> dict:
    row = db.query_one("SELECT * FROM profiles WHERE id=?", (profile_id,))
    if not row:
        raise ValueError("风格档案不存在")
    return row


def create_profile(name: str, note: str = "") -> dict:
    name = (name or "").strip()
    if not name:
        raise ValueError("请填写写作者名称")
    if len(name) > 40:
        raise ValueError("名称过长（最多 40 字）")
    pid = new_id("p_")
    ts = db.now_iso()
    db.execute("INSERT INTO profiles(id,name,note,created_at,updated_at) VALUES(?,?,?,?,?)",
               (pid, name, (note or "").strip()[:200], ts, ts))
    if not db.get_setting("active_profile_id"):
        db.set_setting("active_profile_id", pid)
    return get_profile(pid)


def update_profile(profile_id: str, name: str | None = None, note: str | None = None) -> dict:
    get_profile(profile_id)
    if name is not None and name.strip():
        db.execute("UPDATE profiles SET name=?, updated_at=? WHERE id=?", (name.strip()[:40], db.now_iso(), profile_id))
    if note is not None:
        db.execute("UPDATE profiles SET note=?, updated_at=? WHERE id=?", (note.strip()[:200], db.now_iso(), profile_id))
    return get_profile(profile_id)


def set_active_profile(profile_id: str) -> dict:
    get_profile(profile_id)
    db.set_setting("active_profile_id", profile_id)
    return get_profile(profile_id)


def get_active_profile() -> dict | None:
    pid = db.get_setting("active_profile_id")
    if pid:
        row = db.query_one("SELECT * FROM profiles WHERE id=?", (pid,))
        if row:
            return row
    row = db.query_one("SELECT * FROM profiles ORDER BY created_at ASC LIMIT 1")
    if row:
        db.set_setting("active_profile_id", row["id"])
    return row


# ----------------------------------------------------------------------------- jobs
def _create_job(kind: str, payload: dict | None = None) -> str:
    jid = new_id("j_")
    ts = db.now_iso()
    db.execute("INSERT INTO jobs(id,kind,status,progress,message,payload,created_at,updated_at) VALUES(?,?,?,?,?,?,?,?)",
               (jid, kind, "queued", 0, "排队中", json.dumps(payload or {}, ensure_ascii=False), ts, ts))
    return jid


def _update_job(job_id: str, **fields) -> None:
    allowed = {"status", "progress", "message", "result", "error"}
    sets, params = [], []
    for k, v in fields.items():
        if k not in allowed:
            continue
        if k in ("result",):
            v = json.dumps(v, ensure_ascii=False)
        sets.append(f"{k}=?")
        params.append(v)
    sets.append("updated_at=?")
    params.append(db.now_iso())
    params.append(job_id)
    db.execute(f"UPDATE jobs SET {', '.join(sets)} WHERE id=?", params)


def get_job(job_id: str) -> dict | None:
    return db.query_one("SELECT * FROM jobs WHERE id=?", (job_id,), ("payload", "result"))


def list_jobs(limit: int = 12) -> list[dict]:
    return db.query("SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?", (int(limit),), ("payload", "result"))


# ----------------------------------------------------------------------------- samples
def serialize_sample(row: dict, include_full: bool = False) -> dict:
    out = {
        "id": row["id"], "profile_id": row["profile_id"], "filename": row["filename"],
        "width": row["width"], "height": row["height"], "label": row["label"] or "",
        "label_status": row["label_status"], "label_model": row["label_model"] or "",
        "metrics": row["metrics"] or {}, "created_at": row["created_at"],
        "processed_url": media_url(row["processed_path"]),
        "thumb_url": media_url(row["thumb_path"]),
        "raw_url": media_url(row["raw_path"]),
    }
    if include_full:
        out["processed_path"] = row["processed_path"]
    return out


def list_samples(profile_id: str) -> list[dict]:
    rows = db.query("SELECT * FROM samples WHERE profile_id=? ORDER BY created_at ASC, id ASC", (profile_id,), ("metrics",))
    return [serialize_sample(r) for r in rows]


def get_sample_row(sample_id: str) -> dict:
    row = db.query_one("SELECT * FROM samples WHERE id=?", (sample_id,), ("metrics",))
    if not row:
        raise ValueError("样本不存在")
    return row


def ingest_sample(profile_id: str, filename: str, data: bytes) -> dict:
    profile = get_profile(profile_id)
    try:
        analyzed = style_engine.analyze_sample(data)
    except ValueError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"样本处理失败：{exc}") from exc
    sid = new_id("s_")
    raw_dir = UPLOAD_DIR / profile_id / "raw"
    proc_dir = UPLOAD_DIR / profile_id / "proc"
    raw_dir.mkdir(parents=True, exist_ok=True)
    proc_dir.mkdir(parents=True, exist_ok=True)
    # 原图扩展名按实际内容判定
    ext = ".png"
    try:
        im = Image.open(__import__("io").BytesIO(data))
        fmt = (im.format or "PNG").upper()
        ext = {"JPEG": ".jpg", "WEBP": ".webp", "BMP": ".bmp", "TIFF": ".tiff"}.get(fmt, ".png")
    except Exception:
        pass
    raw_file = raw_dir / f"{sid}_{_safe_filename(filename).rsplit('.', 1)[0]}{ext}"
    raw_file.write_bytes(data)
    proc_file = proc_dir / f"{sid}.png"
    proc_file.write_bytes(analyzed["processed_bytes"])
    thumb_file = proc_dir / f"{sid}_thumb.png"
    thumb_file.write_bytes(analyzed["thumb_bytes"])
    ts = db.now_iso()
    metrics = analyzed["metrics"]
    db.execute(
        "INSERT INTO samples(id,profile_id,filename,raw_path,processed_path,thumb_path,width,height,label,label_status,label_model,metrics,created_at) "
        "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (sid, profile_id, _safe_filename(filename), rel_path(raw_file), rel_path(proc_file), rel_path(thumb_file),
         analyzed["width"], analyzed["height"], "", "pending", "", json.dumps(metrics, ensure_ascii=False), ts),
    )
    db.execute("UPDATE profiles SET updated_at=? WHERE id=?", (ts, profile_id))
    return get_sample_row(sid)


def update_sample_label(sample_id: str, label: str) -> dict:
    row = get_sample_row(sample_id)
    label = (label or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if len(label) > 4000:
        raise ValueError("标签文本过长（最多 4000 字）")
    _set_sample_label(sample_id, label, "manual" if label else "pending", "人工校对" if label else "")
    return get_sample_row(sample_id)


def delete_sample(sample_id: str) -> None:
    row = get_sample_row(sample_id)
    for key in ("raw_path", "processed_path", "thumb_path"):
        if row.get(key):
            p = abs_path(row[key])
            try:
                p.unlink(missing_ok=True)
            except Exception:
                pass
    db.execute("DELETE FROM samples WHERE id=?", (sample_id,))


def _set_sample_label(sample_id: str, label: str, status: str, model: str = "", error: str | None = None) -> None:
    row = get_sample_row(sample_id)
    metrics = dict(row.get("metrics") or {})
    metrics.pop("ocr_error", None)
    if error:
        metrics["ocr_error"] = error[:300]
    db.execute("UPDATE samples SET label=?, label_status=?, label_model=?, metrics=? WHERE id=?",
               (label[:4000], status, model[:80], json.dumps(metrics, ensure_ascii=False), sample_id))


def ocr_one_sync(sample_id: str) -> dict:
    row = get_sample_row(sample_id)
    raw = abs_path(row["raw_path"])
    if not raw.exists():
        raise ValueError("样本原图文件丢失")
    try:
        res = vision.transcribe(raw.read_bytes())
        _set_sample_label(sample_id, res["text"], "done", res["model"])
        return get_sample_row(sample_id)
    except vision.VisionError as exc:
        _set_sample_label(sample_id, row.get("label") or "", "failed", "", str(exc))
        raise ValueError(str(exc)) from exc


def _run_ocr_job(job_id: str, profile_id: str, sample_ids: list[str]) -> None:
    total = max(1, len(sample_ids))
    _update_job(job_id, status="running", progress=2, message="准备识别样本文字…")
    ok, fail = 0, 0
    for i, sid in enumerate(sample_ids):
        try:
            row = get_sample_row(sid)
            if row["label"] and row["label_status"] in ("done", "manual"):
                ok += 1
                continue
            res = vision.transcribe(abs_path(row["raw_path"]).read_bytes())
            _set_sample_label(sid, res["text"], "done", res["model"])
            ok += 1
        except Exception as exc:  # noqa: BLE001
            fail += 1
            try:
                _set_sample_label(sid, get_sample_row(sid).get("label") or "", "failed", "", str(exc))
            except Exception:
                pass
        _update_job(job_id, progress=round(2 + 96 * (i + 1) / total, 1),
                    message=f"识图转写 {i + 1}/{total} · 成功 {ok} · 失败 {fail}")
    _update_job(job_id, status="done" if ok or not fail else "failed", progress=100,
                message=f"识图完成：成功 {ok} 张，失败 {fail} 张",
                result={"ok": ok, "failed": fail, "profile_id": profile_id, "sample_ids": sample_ids})


def start_ocr_job(profile_id: str, sample_ids: list[str] | None = None) -> dict:
    get_profile(profile_id)
    if sample_ids is None:
        rows = db.query("SELECT id FROM samples WHERE profile_id=? ORDER BY created_at ASC", (profile_id,))
        sample_ids = [r["id"] for r in rows]
    if not sample_ids:
        raise ValueError("还没有可识别的样本")
    jid = _create_job("ocr", {"profile_id": profile_id, "sample_ids": sample_ids})
    OCR_POOL.submit(_run_ocr_job, jid, profile_id, sample_ids)
    return get_job(jid)  # type: ignore[return-value]


# ----------------------------------------------------------------------------- training
def list_models(profile_id: str | None = None) -> list[dict]:
    if profile_id:
        rows = db.query("SELECT m.*, p.name AS profile_name FROM models m JOIN profiles p ON p.id=m.profile_id WHERE m.profile_id=? ORDER BY m.created_at DESC, m.version DESC", (profile_id,), ("style",))
    else:
        rows = db.query("SELECT m.*, p.name AS profile_name FROM models m JOIN profiles p ON p.id=m.profile_id ORDER BY m.created_at DESC, m.version DESC", (), ("style",))
    for r in rows:
        r["manifest_url"] = media_url(rel_path(Path(r["manifest_path"]))) if r.get("manifest_path") else None
    return rows


def get_model(model_id: str) -> dict:
    row = db.query_one("SELECT m.*, p.name AS profile_name FROM models m JOIN profiles p ON p.id=m.profile_id WHERE m.id=?", (model_id,), ("style",))
    if not row:
        raise ValueError("风格模型不存在")
    return row


def start_training_job(profile_id: str, requested_backend: str = "auto") -> dict:
    profile = get_profile(profile_id)
    samples = db.query("SELECT * FROM samples WHERE profile_id=? ORDER BY created_at ASC", (profile_id,), ("metrics",))
    if not samples:
        raise ValueError("请先上传至少 1 张笔迹样本")
    jid = _create_job("train", {"profile_id": profile_id, "requested_backend": requested_backend})
    JOB_POOL.submit(_run_training_job, jid, profile_id, requested_backend)
    return get_job(jid)  # type: ignore[return-value]


def _run_training_job(job_id: str, profile_id: str, requested_backend: str) -> None:
    try:
        profile = get_profile(profile_id)
        samples = db.query("SELECT * FROM samples WHERE profile_id=? ORDER BY created_at ASC", (profile_id,), ("metrics",))
        if not samples:
            raise ValueError("没有样本")
        _update_job(job_id, status="running", progress=8, message="校验样本质量与标签…")
        time.sleep(0.35)
        usable = [s for s in samples if s.get("metrics")]
        labeled = [s for s in samples if (s.get("label") or "").strip()]
        _update_job(job_id, progress=24, message=f"聚合书写风格向量（{len(usable)} 张样本 · {len(labeled)} 张已转写）…")
        style = style_engine.aggregate_style(usable)
        style["labeled_count"] = len(labeled)
        time.sleep(0.45)
        _update_job(job_id, progress=46, message="匹配扩散运行时与推荐后端…")
        rt = runtime.runtime_status()
        rec = runtime.recommended_backend(len(usable))
        time.sleep(0.35)
        _update_job(job_id, progress=65, message="导出扩散模型训练清单与数据集…")
        model_id = new_id("m_")
        prev = db.query_one("SELECT MAX(version) AS v FROM models WHERE profile_id=?", (profile_id,))
        version = int(prev["v"] or 0) + 1
        manifest = runtime.export_training_manifest(model_id, profile, style, samples)
        time.sleep(0.35)
        _update_job(job_id, progress=86, message="注册风格模型…")
        backend_note = (
            "当前使用本地风格模拟引擎；检测到扩散运行时，可切换到外部扩散后端（见 manifest / docs/MODELS.md）。"
            if rt["any_diffusion_ready"] else
            f"本地风格模拟引擎；未检测到可用扩散运行时。已导出 {rec} 训练清单，接入后可切换为真扩散推理。"
        )
        ts = db.now_iso()
        name = f"风格模型 v{version}"
        db.execute(
            "INSERT INTO models(id,profile_id,name,version,backend,status,style,manifest_path,note,created_at) VALUES(?,?,?,?,?,?,?,?,?,?)",
            (model_id, profile_id, name, version, "local_sim", "ready", json.dumps(style, ensure_ascii=False),
             manifest["manifest_path"], backend_note, ts),
        )
        db.execute("UPDATE profiles SET updated_at=? WHERE id=?", (ts, profile_id))
        model = get_model(model_id)
        _update_job(job_id, status="done", progress=100, message=f"{name} 已就绪（{len(usable)} 张样本）",
                    result={"model_id": model_id, "version": version, "backend": "local_sim",
                            "style": style, "recommended_backend": rec,
                            "runtime_ready": rt["any_diffusion_ready"],
                            "manifest_path": rel_path(manifest["manifest_path"]),
                            "labeled_count": len(labeled), "sample_count": len(usable),
                            "model": model})
    except Exception as exc:  # noqa: BLE001
        _update_job(job_id, status="failed", message="训练失败", error=str(exc)[:300])


# ----------------------------------------------------------------------------- creations
def serialize_creation(row: dict) -> dict:
    out = dict(row)
    params = row.get("params")
    if isinstance(params, str):
        try:
            params = json.loads(params)
        except Exception:
            params = {}
    out["params"] = params if isinstance(params, dict) else {}
    out["image_url"] = media_url(row.get("image_path"))
    out["preview_url"] = media_url(row.get("preview_path") or row.get("image_path"))
    out["transparent_url"] = media_url(row.get("transparent_path")) if row.get("transparent_path") else None
    latest = db.query_one("SELECT id, stats, created_at FROM vectors WHERE creation_id=? ORDER BY created_at DESC LIMIT 1", (row["id"],), ("stats",))
    out["latest_vector"] = latest
    plot = db.query_one("SELECT id, name, created_at, stats FROM plots WHERE creation_id=? ORDER BY created_at DESC LIMIT 1", (row["id"],), ("stats",))
    out["latest_plot"] = plot
    return out


def get_creation(creation_id: str) -> dict:
    row = db.query_one("SELECT * FROM creations WHERE id=?", (creation_id,))
    if not row:
        raise ValueError("作品不存在")
    return row


def list_creations(profile_id: str | None = None, limit: int = 30) -> list[dict]:
    if profile_id:
        rows = db.query("SELECT c.*, p.name AS profile_name FROM creations c JOIN profiles p ON p.id=c.profile_id WHERE c.profile_id=? ORDER BY c.created_at DESC LIMIT ?", (profile_id, int(limit)))
    else:
        rows = db.query("SELECT c.*, p.name AS profile_name FROM creations c JOIN profiles p ON p.id=c.profile_id ORDER BY c.created_at DESC LIMIT ?", (int(limit),))
    return [serialize_creation(r) for r in rows]


def _paper_validate(machine_id: str, paper_w: float, paper_h: float) -> dict:
    m = machine_cfg(machine_id)
    paper_w, paper_h = float(paper_w), float(paper_h)
    if not (20 <= paper_w <= 600 and 20 <= paper_h <= 600):
        raise ValueError("纸张尺寸应在 20–600 mm 之间")
    if paper_w > m["bed_w"] or paper_h > m["bed_h"]:
        # 允许面板旋转？不允许自动，给出明确提示
        raise ValueError(f"{paper_w:g}×{paper_h:g} mm 的纸张超过当前机型 {m['label']} 的 {m['bed_w']}×{m['bed_h']} mm 热床，请换小一号纸张或切换机型")
    return {"w": paper_w, "h": paper_h}


def generate_creation(payload: dict) -> dict:
    profile_id = payload.get("profile_id")
    profile = get_profile(profile_id or (get_active_profile() or {}).get("id", ""))
    text = (payload.get("text") or "").strip("\n")
    if not text.strip():
        raise ValueError("请输入要书写的文本")
    if len(text) > 3000:
        raise ValueError("单次文本过长（最多 3000 字），请分段生成")
    model_id = payload.get("model_id")
    if model_id:
        model = get_model(model_id)
        if model["profile_id"] != profile["id"]:
            raise ValueError("所选模型不属于当前风格档案")
    else:
        model = db.query_one("SELECT * FROM models WHERE profile_id=? ORDER BY created_at DESC, version DESC LIMIT 1", (profile["id"],), ("style",))
    if not model:
        raise ValueError("这个档案还没有风格模型，请先在「笔迹样本」页训练")
    requested = str(payload.get("backend") or "auto").lower()
    gs = glyph_engine.status()
    glyph_ready, direct_ready = gs["ready"], gs.get("direct_ready", False)
    if requested in ("auto", ""):
        backend = "glyph_ttf" if direct_ready else ("glyph2hand" if glyph_ready else "local_sim")
    elif requested in ("glyph_ttf", "glyph_direct"):
        if not direct_ready:
            raise ValueError("缺少字形直出字体 assets/fonts/liguofu.ttf")
        backend = "glyph_ttf"
    elif requested in ("glyph2hand", "glyph_img2img"):
        if not glyph_ready:
            raise ValueError("Glyph2Hand 图生图模型尚未训练：请运行 scripts/build_char_dataset.py 与 scripts/train_glyph_img2img.py")
        backend = "glyph2hand"
    elif requested == "local_sim":
        backend = "local_sim"
    else:
        raise ValueError("当前只支持 Glyph2Hand 字形条件图生图与 local_sim 本地风格模拟；真扩散模型接入见 docs/TRAINING_PLAYBOOK.md")
    machine_id = db.get_setting("machine_id") or "a1"
    paper_ok = _paper_validate(machine_id, payload.get("paper_w", 148), payload.get("paper_h", 210))
    pw, ph = float(paper_ok["w"]), float(paper_ok["h"])
    margin = float(payload.get("margin_mm", 12))
    font_size = float(payload.get("font_size_mm", 7.0))
    line_spacing = float(payload.get("line_spacing", 1.65))
    align = payload.get("align", "left")
    if align not in ("left", "center"):
        raise ValueError("对齐方式仅支持 left / center")
    paper_style = (payload.get("paper_style") or "plain").lower()
    if paper_style not in ("plain", "grid", "ruled"):
        raise ValueError("底纸样式仅支持 plain / grid / ruled")
    if not (0.3 <= line_spacing <= 3.0):
        raise ValueError("行距倍数应在 0.3–3.0 之间")
    if not (2.5 <= font_size <= 40):
        raise ValueError("字号应在 2.5–40 mm 之间")
    seed = payload.get("seed")
    if seed is None or seed == "":
        seed = int(time.time_ns() % 2_000_000_000)
    cid = new_id("c_")
    out_dir = OUTPUT_DIR / cid
    out_dir.mkdir(parents=True, exist_ok=True)
    style = dict(model.get("style") or {})
    ink_color = (payload.get("ink_color") or "").strip()
    if ink_color:
        m = re.fullmatch(r"#?([0-9a-fA-F]{6})", ink_color)
        if not m:
            raise ValueError("墨色格式应为 #RRGGBB")
        hx = m.group(1)
        style["ink_rgb"] = [int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16)]
    if payload.get("slant_override") not in (None, ""):
        style["slant_deg"] = max(-16.0, min(16.0, float(payload["slant_override"])))
    if payload.get("jitter_override") not in (None, ""):
        style["jitter"] = max(0.3, min(2.2, float(payload["jitter_override"])))
    layout = {"margin_mm": margin, "font_size_mm": font_size, "line_spacing": line_spacing,
              "align": align, "paragraph_gap": float(payload.get("paragraph_gap", 0.25))}
    try:
        if backend in ("glyph2hand", "glyph_ttf"):
            res = glyph_engine.generate_page_glyph2hand(text, pw, ph, layout, ink_rgb=style.get("ink_rgb"), seed=seed, paper_style=paper_style,
                                                        use_model=(backend == "glyph2hand"))
        else:
            res = style_engine.render_handwriting(text, style, pw, ph, layout, seed=seed, dpi=200)
    except ValueError:
        raise
    image_file = out_dir / "art.png"
    Image.fromarray(res["rgb"]).save(image_file, format="PNG", optimize=True)
    if paper_style == "plain":
        preview_file = image_file
    else:
        preview_file = out_dir / "art_preview.png"
        lay_px = {"margin_px": res["margin_px"], "font_px": res["font_px"], "line_h": res["line_h"], "start_y": res["start_y"]}
        prev_rgb = style_engine.compose_substrate(res["rgba"], lay_px, paper_style=paper_style)
        Image.fromarray(prev_rgb).save(preview_file, format="PNG", optimize=True)
    trans_file = out_dir / "art_transparent.png"
    Image.fromarray(res["rgba"], mode="RGBA").save(trans_file, format="PNG", optimize=True)
    title = (payload.get("title") or "").strip() or re.sub(r"\s+", " ", text).strip()[:14]
    ts = db.now_iso()
    params = {
        "layout": layout, "seed": seed,
        "style_used": {"slant_deg": style.get("slant_deg"), "weight": style.get("weight"),
                       "jitter": style.get("jitter"), "ink_hex": style.get("ink_hex"),
                       "ink_rgb": style.get("ink_rgb")},
        "dpi": 200, "line_count": res["line_count"], "char_count": res["char_count"],
        "capacity_lines": res["capacity_lines"], "paper_style": paper_style,
        "engine": {"glyph2hand": "Glyph2Hand 字形图生图", "glyph_ttf": "最像 TTF 字形直出", "local_sim": "本地风格模拟"}[backend],
    }
    if backend in ("glyph2hand", "glyph_ttf"):
        params["glyph_font"] = gs.get("model_font_name") if backend == "glyph2hand" else gs.get("font_name", "")
        if backend == "glyph_ttf":
            params["glyph_font"] = gs.get("font_name", "")
        params["style_used"]["weight"] = None; params["style_used"]["jitter"] = None
        if backend == "glyph2hand":
            params["style_used"]["slant_deg"] = None
    db.execute(
        "INSERT INTO creations(id,profile_id,model_id,title,text,backend,params,image_path,preview_path,width_px,height_px,paper_w_mm,paper_h_mm,created_at) "
        "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (cid, profile["id"], model["id"], title[:60], text, backend, json.dumps(params, ensure_ascii=False),
         rel_path(image_file), rel_path(preview_file), res["width_px"], res["height_px"], pw, ph, ts),
    )
    row = get_creation(cid)
    row["transparent_path"] = rel_path(trans_file)
    out = serialize_creation(row)
    out["profile_name"] = profile["name"]
    out["model_name"] = model["name"]
    return out


def delete_creation(creation_id: str) -> None:
    get_creation(creation_id)
    db.execute("DELETE FROM plots WHERE creation_id=?", (creation_id,))
    db.execute("DELETE FROM vectors WHERE creation_id=?", (creation_id,))
    db.execute("DELETE FROM creations WHERE id=?", (creation_id,))
    shutil.rmtree(OUTPUT_DIR / creation_id, ignore_errors=True)


# ----------------------------------------------------------------------------- vectors
def serialize_vector(row: dict, include_paths: bool = False, include_svg: bool = False) -> dict:
    out = dict(row)
    out["stats"] = row.get("stats") or {}
    out["params"] = row.get("params") or {}
    out["svg_url"] = f"/api/vectors/{row['id']}/svg"
    out["paths_url"] = f"/api/vectors/{row['id']}/paths"
    out["preview_url"] = media_url(rel_path(OUTPUT_DIR / row["creation_id"] / "art.png"))
    if include_svg:
        try:
            out["svg"] = Path(abs_path(row["svg_path"])).read_text(encoding="utf-8")
        except Exception:
            out["svg"] = ""
    if include_paths:
        try:
            data = json.loads(Path(abs_path(row["paths_file"])).read_text(encoding="utf-8"))
            out["paths"] = data.get("paths", [])
            out["paper_w_mm"] = data.get("paper_w_mm")
            out["paper_h_mm"] = data.get("paper_h_mm")
            out["closed"] = data.get("closed", False)
        except Exception:
            out["paths"] = []
    return out


def get_vector_row(vector_id: str) -> dict:
    row = db.query_one("SELECT * FROM vectors WHERE id=?", (vector_id,), ("stats", "params"))
    if not row:
        raise ValueError("矢量结果不存在")
    return row


def vectorize_creation(payload: dict) -> dict:
    creation = get_creation(payload.get("creation_id", ""))
    mode = payload.get("mode", "centerline")
    if mode not in ("centerline", "outline"):
        raise ValueError("矢量化模式应为 centerline 或 outline")
    rdp_mm = float(payload.get("rdp_mm", 0.14 if mode == "centerline" else 0.10))
    prune_mm = float(payload.get("prune_mm", 0.9))
    min_len_mm = float(payload.get("min_len_mm", 0.26))
    threshold = payload.get("threshold")
    threshold = int(threshold) if threshold not in (None, "", "auto") else None
    rdp_mm = max(0.04, min(1.2, rdp_mm))
    prune_mm = max(0.2, min(4.0, prune_mm))
    min_len_mm = max(0.05, min(3.0, min_len_mm))
    if threshold is not None:
        threshold = max(40, min(245, threshold))
    img_path = abs_path(creation["image_path"])
    vid = new_id("v_")
    out_dir = OUTPUT_DIR / creation["id"]
    out_dir.mkdir(parents=True, exist_ok=True)
    svg_path = out_dir / f"vec_{vid}_{mode}.svg"
    paths_path = out_dir / f"vec_{vid}_{mode}.paths.json"
    try:
        res = vectorize.vectorize_image(
            img_path, float(creation["paper_w_mm"]), float(creation["paper_h_mm"]),
            mode=mode, rdp_mm=rdp_mm, prune_mm=prune_mm, min_len_mm=min_len_mm, threshold=threshold,
            out_svg=svg_path, out_paths=paths_path,
        )
    except ValueError:
        raise
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        raise ValueError(f"矢量化失败：{exc}") from exc
    ts = db.now_iso()
    params = {"mode": mode, "rdp_mm": rdp_mm, "prune_mm": prune_mm, "min_len_mm": min_len_mm, "threshold": threshold}
    db.execute(
        "INSERT INTO vectors(id,creation_id,mode,params,paths_file,svg_path,stats,created_at) VALUES(?,?,?,?,?,?,?,?)",
        (vid, creation["id"], mode, json.dumps(params, ensure_ascii=False), rel_path(paths_path), rel_path(svg_path),
         json.dumps({**res["stats"], **params}, ensure_ascii=False), ts),
    )
    row = get_vector_row(vid)
    out = serialize_vector(row, include_paths=True, include_svg=True)
    out["creation_title"] = creation["title"]
    return out


# ----------------------------------------------------------------------------- plots
def serialize_plot(row: dict, include_paths: bool = False) -> dict:
    out = dict(row)
    out["stats"] = row.get("stats") or {}
    out["params"] = row.get("params") or {}
    out["placement"] = row.get("placement") or {}
    out["machine"] = row.get("machine") or {}
    out["gcode_url"] = f"/api/plots/{row['id']}/gcode"
    out["gcode3mf_url"] = f"/api/plots/{row['id']}/gcode.3mf"
    out["dryrun_url"] = f"/api/plots/{row['id']}/dryrun"
    if include_paths:
        try:
            data = json.loads(Path(abs_path(row["paths_file"])).read_text(encoding="utf-8"))
            out["bed_paths"] = data.get("bed_paths", [])
            out["tool_paths"] = data.get("tool_paths", [])
            out["paper_paths"] = data.get("paper_paths", [])
            out["paper_w_mm"] = data.get("paper_w_mm")
            out["paper_h_mm"] = data.get("paper_h_mm")
        except Exception:
            out["bed_paths"] = []
    return out


def get_plot_row(plot_id: str) -> dict:
    row = db.query_one("SELECT pl.*, c.title AS creation_title, c.profile_id AS profile_id FROM plots pl JOIN creations c ON c.id=pl.creation_id WHERE pl.id=?", (plot_id,), ("stats", "params", "placement", "machine"))
    if not row:
        raise ValueError("打印任务不存在")
    return row


def list_plots(limit: int = 30) -> list[dict]:
    rows = db.query("SELECT pl.*, c.title AS creation_title, c.profile_id AS profile_id FROM plots pl JOIN creations c ON c.id=pl.creation_id ORDER BY pl.created_at DESC LIMIT ?", (int(limit),), ("stats", "params", "placement", "machine"))
    return [serialize_plot(r) for r in rows]


def _merge_plot_params(overrides: dict | None) -> dict:
    params = db.get_plot_defaults()
    allowed = {"pen_up_z", "pen_down_z", "pen_offset_x_mm", "pen_offset_y_mm", "draw_feed", "travel_feed", "z_feed", "setup_hold_s"}
    if overrides:
        for k, v in overrides.items():
            if k in allowed and v is not None and v != "":
                params[k] = float(v)
    # 范围保护
    params["pen_up_z"] = max(2.0, min(30.0, float(params["pen_up_z"])))
    params["pen_down_z"] = max(0.0, min(float(params["pen_up_z"]) - 0.5, float(params["pen_down_z"])))
    params["pen_offset_x_mm"] = max(-80.0, min(80.0, float(params["pen_offset_x_mm"])))
    params["pen_offset_y_mm"] = max(-120.0, min(120.0, float(params["pen_offset_y_mm"])))
    params["draw_feed"] = max(300.0, min(12000.0, float(params["draw_feed"])))
    params["travel_feed"] = max(1200.0, min(30000.0, float(params["travel_feed"])))
    params["z_feed"] = max(120.0, min(3000.0, float(params["z_feed"])))
    params["setup_hold_s"] = max(0.0, min(60.0, float(params["setup_hold_s"])))
    return params


def create_plot(payload: dict) -> dict:
    creation = get_creation(payload.get("creation_id", ""))
    vector_id = payload.get("vector_id")
    if vector_id:
        vec = get_vector_row(vector_id)
        if vec["creation_id"] != creation["id"]:
            raise ValueError("所选矢量结果不属于当前作品")
    else:
        vec = db.query_one("SELECT * FROM vectors WHERE creation_id=? ORDER BY created_at DESC LIMIT 1", (creation["id"],), ("stats", "params"))
        if not vec:
            raise ValueError("请先在「矢量化」页生成矢量刀路")
    replacement = payload.get("placement")
    placement = replacement or db.get_setting("placement")
    if not placement or not placement.get("quad_bed_mm"):
        raise ValueError("请先到「相机对准」页抓拍并检测纸张摆放")
    pw, ph = float(creation["paper_w_mm"]), float(creation["paper_h_mm"])
    ppw, pph = float(placement.get("paper_w_mm") or 0), float(placement.get("paper_h_mm") or 0)
    if abs(ppw - pw) > 0.6 or abs(pph - ph) > 0.6:
        raise ValueError(f"纸张尺寸不一致：作品为 {pw:g}×{ph:g} mm，相机对准记录为 {ppw:g}×{pph:g} mm。请到「相机对准」页按当前作品纸张重新抓拍。")
    if len(placement.get("quad_bed_mm", [])) != 4:
        raise ValueError("纸张摆放四角数据不完整，请重新对准")
    vdata = json.loads(abs_path(vec["paths_file"]).read_text(encoding="utf-8"))
    vpaths = vdata["paths"]
    if abs(float(vdata.get("paper_w_mm", pw)) - pw) > 0.6 or abs(float(vdata.get("paper_h_mm", ph)) - ph) > 0.6:
        raise ValueError("矢量刀路与作品纸张尺寸不一致，请重新矢量化")
    params = _merge_plot_params(payload.get("params"))
    machine = machine_cfg(db.get_setting("machine_id") or "a1")
    geo = gcode.compute_plot_geometry(vpaths, pw, ph, placement["quad_bed_mm"],
                                      (params["pen_offset_x_mm"], params["pen_offset_y_mm"]))
    issues = gcode.validate_bounds(geo["bed_paths"], geo["tool_paths"], float(machine["bed_w"]), float(machine["bed_h"]))
    if issues:
        # 若设置了笔偏移，提示可调整偏移或图稿位置
        raise ValueError("；".join(issues) + "。请检查笔偏移/纸张摆放，或缩小页边距/字号。")
    pid = new_id("pl_")
    out_dir = OUTPUT_DIR / "plots" / pid
    out_dir.mkdir(parents=True, exist_ok=True)
    title = (payload.get("name") or "").strip() or creation["title"]
    files = gcode.build_plot_files(geo["tool_paths"], machine, params, out_dir, title=title)
    stats = gcode.compute_plot_stats(geo["tool_paths"], params, setup_hold=True)
    stats.update({
        "vector_mode": vec["mode"], "bounds_paper_mm": vec["stats"].get("bounds_mm"),
        "pen_offset": [params["pen_offset_x_mm"], params["pen_offset_y_mm"]],
        "pen_down_z": params["pen_down_z"], "pen_up_z": params["pen_up_z"],
        "draw_feed": params["draw_feed"], "travel_feed": params["travel_feed"],
        "paper_w_mm": pw, "paper_h_mm": ph, "dryrun": False,
    })
    paths_file = out_dir / "geometry.json"
    paths_file.write_text(json.dumps({
        "paper_w_mm": pw, "paper_h_mm": ph, "paper_paths": vpaths,
        "bed_paths": geo["bed_paths"], "tool_paths": geo["tool_paths"],
        "placement": placement, "pen_offset": [params["pen_offset_x_mm"], params["pen_offset_y_mm"]],
    }, ensure_ascii=False), encoding="utf-8")
    ts = db.now_iso()
    db.execute(
        "INSERT INTO plots(id,creation_id,vector_id,name,machine,params,placement,gcode_path,gcode3mf_path,paths_file,stats,status,created_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (pid, creation["id"], vec["id"], title[:60], json.dumps(machine, ensure_ascii=False),
         json.dumps(params, ensure_ascii=False), json.dumps(placement, ensure_ascii=False),
         rel_path(files["gcode_path"]), rel_path(files["gcode3mf_path"]), rel_path(paths_file),
         json.dumps(stats, ensure_ascii=False), "ready", ts),
    )
    row = get_plot_row(pid)
    out = serialize_plot(row, include_paths=True)
    out["gcode_preview"] = Path(abs_path(row["gcode_path"])).read_text(encoding="utf-8")[:4000]
    return out


def update_plot_params(plot_id: str, overrides: dict) -> dict:
    """调整笔高/速度/笔偏移后重新生成 G-code。"""
    row = get_plot_row(plot_id)
    geo = json.loads(abs_path(row["paths_file"]).read_text(encoding="utf-8"))
    new_params = dict(row["params"] or {})
    allowed = {"pen_up_z", "pen_down_z", "pen_offset_x_mm", "pen_offset_y_mm", "draw_feed", "travel_feed", "z_feed", "setup_hold_s"}
    for k, v in (overrides or {}).items():
        if k in allowed and v is not None and v != "":
            new_params[k] = float(v)
    new_params = _merge_plot_params(new_params)
    machine = row["machine"]
    paper_paths = geo.get("paper_paths") or []
    placement = row["placement"]
    pw, ph = float(geo["paper_w_mm"]), float(geo["paper_h_mm"])
    geo2 = gcode.compute_plot_geometry(paper_paths, pw, ph, placement["quad_bed_mm"],
                                       (new_params["pen_offset_x_mm"], new_params["pen_offset_y_mm"]))
    issues = gcode.validate_bounds(geo2["bed_paths"], geo2["tool_paths"], float(machine["bed_w"]), float(machine["bed_h"]))
    if issues:
        raise ValueError("；".join(issues))
    out_dir = OUTPUT_DIR / "plots" / plot_id
    files = gcode.build_plot_files(geo2["tool_paths"], machine, new_params, out_dir, title=row["name"])
    stats = gcode.compute_plot_stats(geo2["tool_paths"], new_params, setup_hold=True)
    stats.update({k: row["stats"].get(k) for k in ("vector_mode", "bounds_paper_mm") if k in (row["stats"] or {})})
    stats.update({
        "pen_offset": [new_params["pen_offset_x_mm"], new_params["pen_offset_y_mm"]],
        "pen_down_z": new_params["pen_down_z"], "pen_up_z": new_params["pen_up_z"],
        "draw_feed": new_params["draw_feed"], "travel_feed": new_params["travel_feed"],
        "paper_w_mm": pw, "paper_h_mm": ph,
    })
    geo2["paper_paths"] = paper_paths
    geo2["placement"] = placement
    geo2["paper_w_mm"], geo2["paper_h_mm"] = pw, ph
    abs_path(row["paths_file"]).write_text(json.dumps(geo2, ensure_ascii=False), encoding="utf-8")
    db.execute("UPDATE plots SET params=?, stats=?, gcode_path=?, gcode3mf_path=? WHERE id=?",
               (json.dumps(new_params, ensure_ascii=False), json.dumps(stats, ensure_ascii=False),
                rel_path(files["gcode_path"]), rel_path(files["gcode3mf_path"]), plot_id))
    out = serialize_plot(get_plot_row(plot_id), include_paths=True)
    out["gcode_preview"] = Path(abs_path(out["gcode_path"])).read_text(encoding="utf-8")[:4000]
    return out


def plot_dryrun_gcode(plot_id: str) -> str:
    row = get_plot_row(plot_id)
    geo = json.loads(abs_path(row["paths_file"]).read_text(encoding="utf-8"))
    return gcode.build_gcode(geo["tool_paths"], row["machine"], row["params"], stats=row["stats"], dry_run=True, title=row["name"] + " (dry run)")
