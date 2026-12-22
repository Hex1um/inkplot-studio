"""InkPlot Studio 数据层（SQLite，连接按操作创建，兼容后台线程）。"""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from typing import Any, Iterable

from .config import DB_PATH, DEFAULT_SETTINGS

SCHEMA = """
CREATE TABLE IF NOT EXISTS profiles (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    note TEXT DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS samples (
    id TEXT PRIMARY KEY,
    profile_id TEXT NOT NULL,
    filename TEXT,
    raw_path TEXT,
    processed_path TEXT,
    thumb_path TEXT,
    width INTEGER DEFAULT 0,
    height INTEGER DEFAULT 0,
    label TEXT DEFAULT '',
    label_status TEXT DEFAULT 'pending',
    label_model TEXT DEFAULT '',
    metrics TEXT DEFAULT '{}',
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS models (
    id TEXT PRIMARY KEY,
    profile_id TEXT NOT NULL,
    name TEXT NOT NULL,
    version INTEGER DEFAULT 1,
    backend TEXT DEFAULT 'local_sim',
    status TEXT DEFAULT 'ready',
    style TEXT DEFAULT '{}',
    manifest_path TEXT DEFAULT '',
    note TEXT DEFAULT '',
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS creations (
    id TEXT PRIMARY KEY,
    profile_id TEXT NOT NULL,
    model_id TEXT,
    title TEXT NOT NULL,
    text TEXT NOT NULL,
    backend TEXT DEFAULT 'local_sim',
    params TEXT DEFAULT '{}',
    image_path TEXT,
    preview_path TEXT,
    width_px INTEGER DEFAULT 0,
    height_px INTEGER DEFAULT 0,
    paper_w_mm REAL DEFAULT 148,
    paper_h_mm REAL DEFAULT 210,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS vectors (
    id TEXT PRIMARY KEY,
    creation_id TEXT NOT NULL,
    mode TEXT DEFAULT 'centerline',
    params TEXT DEFAULT '{}',
    paths_file TEXT,
    svg_path TEXT,
    stats TEXT DEFAULT '{}',
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS plots (
    id TEXT PRIMARY KEY,
    creation_id TEXT NOT NULL,
    vector_id TEXT NOT NULL,
    name TEXT NOT NULL,
    machine TEXT DEFAULT '{}',
    params TEXT DEFAULT '{}',
    placement TEXT DEFAULT '{}',
    gcode_path TEXT,
    gcode3mf_path TEXT,
    paths_file TEXT,
    stats TEXT DEFAULT '{}',
    status TEXT DEFAULT 'ready',
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    status TEXT DEFAULT 'queued',
    progress REAL DEFAULT 0,
    message TEXT DEFAULT '',
    payload TEXT DEFAULT '{}',
    result TEXT DEFAULT '{}',
    error TEXT DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


@contextmanager
def connect():
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db() -> None:
    with connect() as conn:
        conn.executescript(SCHEMA)
        conn.execute("PRAGMA journal_mode=WAL")


def _row_to_dict(row: sqlite3.Row | None, json_cols: Iterable[str] = ()) -> dict | None:
    if row is None:
        return None
    d = dict(row)
    for col in json_cols:
        if col in d and isinstance(d[col], str):
            try:
                d[col] = json.loads(d[col])
            except Exception:
                d[col] = {}
    return d


def query(sql: str, params: tuple | list = (), json_cols: Iterable[str] = ()) -> list[dict]:
    with connect() as conn:
        rows = conn.execute(sql, params).fetchall()
    return [_row_to_dict(r, json_cols) for r in rows]  # type: ignore[misc]


def query_one(sql: str, params: tuple | list = (), json_cols: Iterable[str] = ()) -> dict | None:
    with connect() as conn:
        row = conn.execute(sql, params).fetchone()
    return _row_to_dict(row, json_cols)


def execute(sql: str, params: tuple | list = ()) -> int:
    with connect() as conn:
        cur = conn.execute(sql, params)
        return cur.rowcount


def get_setting(key: str, default: Any = None) -> Any:
    row = query_one("SELECT value FROM settings WHERE key=?", (key,))
    if row is None:
        if default is not None:
            return default
        return DEFAULT_SETTINGS.get(key)
    try:
        return json.loads(row["value"])
    except Exception:
        return row["value"]


def set_setting(key: str, value: Any) -> None:
    with connect() as conn:
        conn.execute(
            "INSERT INTO settings(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (key, json.dumps(value, ensure_ascii=False)),
        )


def get_plot_defaults() -> dict:
    base = dict(DEFAULT_SETTINGS["plot"])
    saved = get_setting("plot", {})
    if isinstance(saved, dict):
        base.update(saved)
    return base


def now_ms() -> int:
    return int(datetime.now().timestamp() * 1000)
