"""GLM 视觉模型接入（智谱开放平台 OpenAI 兼容接口）。

用于给上传的笔迹样本自动转录文字标签，供扩散模型微调数据集导出使用。
模型：GLM-4V-Flash（主，快且直接），GLM-4.1V-Thinking-Flash（主模型不可用时降级）。
密钥只从环境变量 / .env 读取，任何接口都不回传密钥原文。
"""
from __future__ import annotations

import base64
import io
import json
import os
import re
import time
import urllib.error
import urllib.request

from PIL import Image

from . import db

API_BASE = os.environ.get("GLM_API_BASE", "https://open.bigmodel.cn/api/paas/v4").rstrip("/")
PRIMARY_MODEL = os.environ.get("GLM_VISION_MODEL", "glm-4v-flash")
FALLBACKS = [m.strip() for m in os.environ.get("GLM_VISION_FALLBACKS", "glm-4.1v-thinking-flash").split(",") if m.strip()]

OCR_PROMPT = (
    "请逐行转录图片中的手写文字，保留原有换行与标点，只输出转录结果本身；"
    "不要翻译、不要解释、不要补充图片里没有的内容。"
)


class VisionError(RuntimeError):
    pass


def api_key() -> str:
    return os.environ.get("ZHIPU_API_KEY", "").strip()


def model_queue() -> list[str]:
    out = []
    env_model = os.environ.get("GLM_VISION_MODEL", PRIMARY_MODEL).strip() or PRIMARY_MODEL
    for m in [env_model] + FALLBACKS:
        if m and m not in out:
            out.append(m)
    return out


def status() -> dict:
    last = db.get_setting("vision_last_check")
    return {
        "configured": bool(api_key()),
        "primary_model": model_queue()[0],
        "models": model_queue(),
        "api_base": API_BASE,
        "last_check": last,
    }


def _prepare_image(image_bytes: bytes) -> tuple[str, str]:
    """转成适合接口的 JPEG data URL，限制最长边 1600px。"""
    try:
        im = Image.open(io.BytesIO(image_bytes))
        im = ImageOps_exif(im)
        if im.mode in ("RGBA", "LA", "P"):
            im = im.convert("RGBA")
            bg = Image.new("RGB", im.size, (255, 255, 255))
            bg.paste(im, mask=im.split()[-1])
            im = bg
        else:
            im = im.convert("RGB")
        im.thumbnail((1600, 1600), Image.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=90)
        data = buf.getvalue()
    except Exception as exc:  # noqa: BLE001
        raise VisionError(f"图片预处理失败：{exc}") from exc
    return "data:image/jpeg;base64," + base64.b64encode(data).decode("ascii"), "image/jpeg"


def ImageOps_exif(im: Image.Image) -> Image.Image:
    from PIL import ImageOps
    try:
        return ImageOps.exif_transpose(im)
    except Exception:
        return im


def clean_transcription(text: str) -> str:
    if not text:
        return ""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S | re.I)
    # 个别情况下推理段没有闭合标签，取最后一个 </think> 之后
    if "</think>" in text.lower():
        text = re.split(r"</think>", text, flags=re.I)[-1]
    m = re.search(r"<answer>(.*?)</answer>", text, flags=re.S | re.I)
    if m:
        text = m.group(1)
    text = re.sub(r"</?answer>", "", text, flags=re.I)
    text = re.sub(r"<\|[^|>]*\|>", "", text)  # 去掉 <|begin_of_box|> 等特殊标记
    text = re.sub(r"^```[a-zA-Z]*\n?", "", text.strip())
    text = re.sub(r"\n?```$", "", text.strip())
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\u200b", "")
    lines = [_normalize_line(ln.strip()) for ln in text.split("\n")]
    text = "\n".join(ln for ln in lines if ln != "")
    return text.strip()


def _normalize_line(line: str) -> str:
    """去掉视觉模型逐字加的空格，并拼回被拆开的短英文/数字片段。"""
    cjk = r"\u2e80-\u9fff\uf900-\ufaff\ufe30-\ufe4f\uff00-\uffef\u3000-\u303f"
    line = re.sub(rf"(?<=[{cjk}])\s+(?=[{cjk}])", "", line)
    parts = [p for p in line.split(" ") if p != ""]
    out: list[str] = []
    buf: list[str] = []

    def flush():
        if buf:
            out.append("".join(buf))
            buf.clear()

    for tok in parts:
        if re.fullmatch(r"[A-Za-z0-9]+", tok) and len(tok) <= 2:
            buf.append(tok)
        else:
            flush()
            out.append(tok)
    flush()
    return " ".join(out)


def _chat(model: str, prompt: str, data_url: str, max_tokens: int = 4096, timeout: int = 120) -> tuple[str, dict]:
    key = api_key()
    if not key:
        raise VisionError("未配置 ZHIPU_API_KEY，请在 .env 中填写智谱开放平台 API Key")
    body = {
        "model": model,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": data_url}},
                {"type": "text", "text": prompt},
            ],
        }],
        "temperature": 0.01,
        "max_tokens": max_tokens,
    }
    req = urllib.request.Request(
        API_BASE + "/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.load(resp)
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")
        try:
            j = json.loads(detail)
            msg = j.get("error", {}).get("message") or detail
        except Exception:
            msg = detail
        raise VisionError(f"HTTP {exc.code}: {msg[:200]}") from exc
    except Exception as exc:  # noqa: BLE001
        raise VisionError(f"请求失败：{exc}") from exc
    choices = data.get("choices") or []
    if not choices:
        raise VisionError("接口返回中没有 choices")
    msg = choices[0].get("message") or {}
    raw = msg.get("content") or ""
    if isinstance(raw, list):
        raw = "".join(part.get("text", "") for part in raw if isinstance(part, dict))
    usage = data.get("usage") or {}
    meta = {"model": data.get("model") or model, "usage": usage, "finish_reason": choices[0].get("finish_reason")}
    return raw, meta


def _cap_tokens(model: str, max_tokens: int) -> int:
    """GLM-4V-Flash 系列的 max_tokens 上限为 1024；Thinking-Flash 支持更大输出。"""
    if model.lower().startswith("glm-4v"):
        return max(1, min(int(max_tokens), 1024))
    return max(1, int(max_tokens))


def transcribe(image_bytes: bytes, prompt: str | None = None, max_tokens: int = 4096) -> dict:
    """识别手写图片文字。按模型队列依次尝试，全部失败时抛出 VisionError。"""
    data_url, _ = _prepare_image(image_bytes)
    last_err = None
    t0 = time.time()
    for model in model_queue():
        for attempt in range(2):
            try:
                raw, meta = _chat(model, prompt or OCR_PROMPT, data_url, max_tokens=_cap_tokens(model, max_tokens))
                text = clean_transcription(raw)
                if not text:
                    raise VisionError("模型返回了空文本")
                return {"text": text, "model": meta.get("model", model), "requested_model": model,
                        "elapsed_s": round(time.time() - t0, 2), "usage": meta.get("usage", {})}
            except VisionError as exc:
                last_err = exc
                msg = str(exc)
                if "HTTP 429" in msg or "HTTP 5" in msg or "请求失败" in msg:
                    time.sleep(0.8 * (attempt + 1))
                    continue
                break  # 鉴权/模型不存在等错误不重试，直接尝试降级模型
    raise VisionError(f"识图失败：{last_err}")


def verify() -> dict:
    """用一张程序生成的小图验证 Key 与模型连通性。"""
    from PIL import ImageDraw
    im = Image.new("RGB", (520, 150), (252, 250, 244))
    d = ImageDraw.Draw(im)
    try:
        font = ImageFont_truetype("C:/Windows/Fonts/STKAITI.TTF", 46)
    except Exception:
        from PIL import ImageFont
        font = ImageFont.load_default()
    d.text((28, 42), "见字如面 2026", font=font, fill=(24, 33, 66))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    t0 = time.time()
    err = ""
    try:
        res = transcribe(buf.getvalue(), max_tokens=600)
        result = {
            "ok": True,
            "model": res["model"],
            "sample_text": res["text"],
            "elapsed_s": round(time.time() - t0, 2),
            "checked_at": db.now_iso(),
        }
    except VisionError as exc:
        err = str(exc)
        result = {"ok": False, "error": err, "checked_at": db.now_iso()}
    db.set_setting("vision_last_check", result)
    return result


def ImageFont_truetype(path: str, size: int):
    from PIL import ImageFont
    import os as _os
    if not _os.path.exists(path):
        raise FileNotFoundError(path)
    return ImageFont.truetype(path, size)


def ocr_sample_file(path: str) -> dict:
    with open(path, "rb") as f:
        return transcribe(f.read())
