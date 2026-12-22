"""首次启动时写入演示档案，保证打开即可体验完整流程。"""
from __future__ import annotations

import io

from . import db, runtime, services, style_engine

SEED_TEXTS = [
    "见字如面，纸短情长。\n愿你在每一个清晨，\n都能遇见更好的自己。",
    "读书的意义，\n是让今天的自己\n比昨天更辽阔。",
    "山高路远，\n看世界，也找自己。",
    "慢慢来，比较快。\n把每一件小事做好，\n就是了不起的积累。",
    "夜色难免黑凉，\n前行必有曙光。\n—— 示例",
    "保持热爱，\n奔赴下一场山海。\n愿所有努力都有回响。",
]


def _label_seed_sample(sample_id: str, label: str) -> None:
    db.execute("UPDATE samples SET label=?, label_status='seeded', label_model='示例预置' WHERE id=?",
               (label.replace("\n", " / "), sample_id))


def ensure_demo() -> None:
    db.init_db()
    if db.query_one("SELECT COUNT(*) AS c FROM profiles")["c"] > 0:
        return
    profile = services.create_profile("示例写作者", "系统预置示例档案：带轻微右倾的楷体手写风格，供快速体验采集 → 建模 → 生成 → 矢量 → 上机全流程。")
    db.set_setting("active_profile_id", profile["id"])
    base = style_engine.demo_writer_style()
    for i, text in enumerate(SEED_TEXTS):
        st = dict(base)
        st["slant_deg"] = base["slant_deg"] + (-1.2 + i * 0.45)
        st["jitter"] = 0.98 + (i % 3) * 0.05
        res = style_engine.make_sample_sheet(text, 132, 96, st, seed=100 + i, layout={"font_size_mm": 7.4, "line_spacing": 1.68})
        buf = io.BytesIO()
        from PIL import Image
        Image.fromarray(res["rgb"]).save(buf, format="PNG")
        row = services.ingest_sample(profile["id"], f"linmo_sample_{i + 1:02d}.png", buf.getvalue())
        _label_seed_sample(row["id"], text)
    samples = db.query("SELECT * FROM samples WHERE profile_id=? ORDER BY created_at ASC", (profile["id"],), ("metrics",))
    style = style_engine.aggregate_style(samples)
    style["labeled_count"] = len(samples)
    model_id = services.new_id("m_")
    manifest = runtime.export_training_manifest(model_id, profile, style, samples)
    db.execute(
        "INSERT INTO models(id,profile_id,name,version,backend,status,style,manifest_path,note,created_at) VALUES(?,?,?,?,?,?,?,?,?,?)",
        (model_id, profile["id"], "风格模型 v1", 1, "local_sim", "ready",
         __import__("json").dumps(style, ensure_ascii=False), manifest["manifest_path"],
         "示例档案的初始风格模型（本地风格模拟）；可用 GLM 识图重新转写样本标签，并导出扩散训练清单。", db.now_iso()),
    )
    # 预置一张示例作品 + 矢量化结果
    creation = services.generate_creation({
        "profile_id": profile["id"], "model_id": model_id,
        "title": "示例 · 见字如面",
        "text": "见字如面，纸短情长。\n愿你在每一个清晨，\n都能遇见更好的自己。\n\n—— 示例",
        "paper_w": 148, "paper_h": 210, "margin_mm": 18, "font_size_mm": 8.2,
        "line_spacing": 1.72, "seed": 20261221, "align": "left",
    })
    try:
        services.vectorize_creation({"creation_id": creation["id"], "mode": "centerline"})
    except Exception as exc:  # noqa: BLE001
        print("[inkplot] seed vectorize skipped:", exc)


if __name__ == "__main__":
    ensure_demo()
    print("demo seeded")
