#!/usr/bin/env python3
"""Reusable client for the Qwen4-35B-A3B vision API (llama.cpp llama-server, OpenAI-compatible).

    from vision_api_client import VisionClient
    c = VisionClient("http://127.0.0.1:8091/v1")                 # key: $VISION_API_KEY or configs/api_key
    r = c.chat("Describe this image.", images=["photo.png"])
    print(r.text, r.ttft_s, r.timings["prompt_per_second"])

Features: images as file/bytes/URL/PIL (base64 data-URI, optional down-scaling), multi-image, streaming with
client-side TTFT, thinking on/off, JSON-schema output, multi-turn history, video-by-frames with timestamps
(PyAV), and native video via `video_url` (needs ffmpeg/ffprobe visible to the server, see --video-ffmpeg-dir).
Only needs `requests`; `Pillow` and `av` are optional (resize / frame extraction).
The API key is never printed or logged by this module.
"""
from __future__ import annotations
import base64, io, json, mimetypes, os, time
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional

import requests

ROOT = os.path.dirname(os.path.abspath(__file__))


@dataclass
class ChatResult:
    text: str = ""
    reasoning: str = ""
    finish_reason: Optional[str] = None
    usage: dict = field(default_factory=dict)
    timings: dict = field(default_factory=dict)     # llama.cpp server timings (prompt_ms, predicted_per_second, ...)
    ttft_s: Optional[float] = None                  # client-side time to first streamed token (stream=True only)
    e2e_s: float = 0.0
    http_status: int = 200
    error: Optional[str] = None
    raw: Any = None

    @property
    def ok(self) -> bool:
        return self.error is None and self.http_status == 200


def _find_key(explicit: Optional[str]) -> Optional[str]:
    if explicit:
        return explicit
    if os.environ.get("VISION_API_KEY"):
        return os.environ["VISION_API_KEY"]
    for p in (os.path.join(ROOT, "configs", "api_key"), os.path.join(os.path.dirname(ROOT), "configs", "api_key"),
              os.path.join(os.path.dirname(os.path.dirname(ROOT)), "configs", "api_key")):
        if os.path.isfile(p):
            return open(p).read().strip()
    return None


def image_part(src, max_side: Optional[int] = None, fmt: str = "PNG", quality: int = 90) -> dict:
    """Build an OpenAI `image_url` content part from a path / bytes / http(s) URL / data-URI / PIL image."""
    if isinstance(src, str) and (src.startswith("http://") or src.startswith("https://") or src.startswith("data:")):
        return {"type": "image_url", "image_url": {"url": src}}
    img = None
    if isinstance(src, (bytes, bytearray)):
        data, mime = bytes(src), "image/png"
    elif isinstance(src, str):
        data, mime = open(src, "rb").read(), mimetypes.guess_type(src)[0] or "image/png"
    else:                                               # PIL.Image
        img = src; data = None; mime = None
    if max_side or img is not None:
        from PIL import Image
        img = img or Image.open(io.BytesIO(data))
        if max_side and max(img.size) > max_side:
            s = max_side / max(img.size); img = img.resize((max(1, round(img.width * s)), max(1, round(img.height * s))), Image.LANCZOS)
        buf = io.BytesIO(); img.convert("RGB").save(buf, format=fmt, quality=quality) if fmt.upper() == "JPEG" else img.save(buf, format=fmt)
        data, mime = buf.getvalue(), "image/" + fmt.lower().replace("jpg", "jpeg")
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{base64.b64encode(data).decode()}"}}


def extract_frames(video: str, fps: float = 1.0, max_frames: Optional[int] = None, max_side: int = 768,
                   start_s: float = 0.0, end_s: Optional[float] = None):
    """Sample frames at `fps` using PyAV. Returns [(timestamp_s, PIL.Image)] in temporal order (frame-sampling, NOT native video)."""
    import av
    out = []
    with av.open(video) as con:
        st = con.streams.video[0]; tb = float(st.time_base)
        step = 1.0 / fps; nxt = start_s
        for fr in con.decode(st):
            t = float(fr.pts * tb) if fr.pts is not None else 0.0
            if t + 1e-6 < nxt:
                continue
            if end_s is not None and t > end_s:
                break
            im = fr.to_image()
            if max(im.size) > max_side:
                s = max_side / max(im.size); im = im.resize((round(im.width * s), round(im.height * s)))
            out.append((round(t, 2), im)); nxt += step
            if max_frames and len(out) >= max_frames:
                break
    return out


def snapshot_rtsp(url: str, timeout_s: float = 10.0):
    """Grab one frame from an RTSP/HTTP camera stream (PyAV). Returns PIL.Image. NOT TESTED against a real camera."""
    import av
    with av.open(url, timeout=timeout_s, options={"rtsp_transport": "tcp"}) as con:
        for fr in con.decode(video=0):
            return fr.to_image()
    raise RuntimeError("no frame received")


class VisionClient:
    def __init__(self, base_url: str = "http://127.0.0.1:8091/v1", key: Optional[str] = None,
                 model: str = "qwen4-35b-a3b", timeout: float = 600.0):
        self.base = base_url.rstrip("/"); self.key = _find_key(key); self.model = model; self.timeout = timeout
        self.s = requests.Session()

    def _h(self):
        h = {"Content-Type": "application/json"}
        if self.key:
            h["Authorization"] = "Bearer " + self.key
        return h

    # ---- simple endpoints -------------------------------------------------
    def health(self) -> bool:
        try:
            return requests.get(self.base.rsplit("/v1", 1)[0] + "/health", timeout=5).status_code == 200
        except requests.RequestException:
            return False

    def models(self) -> dict:
        return self.s.get(self.base + "/models", headers=self._h(), timeout=30).json()

    def props(self) -> dict:
        return self.s.get(self.base.rsplit("/v1", 1)[0] + "/props", headers=self._h(), timeout=30).json()

    # ---- messages -----------------------------------------------------------
    @staticmethod
    def user_message(prompt: str, images: Iterable = (), videos: Iterable[str] = (), max_side: Optional[int] = None) -> dict:
        parts = [image_part(i, max_side=max_side) if not (isinstance(i, dict) and "type" in i) else i for i in images]
        for v in videos:
            parts.append({"type": "video_url", "video_url": {"url": v}})
        parts.append({"type": "text", "text": prompt})
        return {"role": "user", "content": parts}

    @staticmethod
    def frames_message(prompt: str, frames, max_side: Optional[int] = None, label: str = "Frame at {t:.1f}s:") -> dict:
        """Video-by-frames request: one text label + one image per frame, order & timestamps preserved."""
        parts = []
        for t, im in frames:
            parts.append({"type": "text", "text": label.format(t=t)}); parts.append(image_part(im, max_side=max_side, fmt="JPEG"))
        parts.append({"type": "text", "text": prompt})
        return {"role": "user", "content": parts}

    # ---- chat ---------------------------------------------------------------
    def chat(self, prompt: Optional[str] = None, images: Iterable = (), *, messages: Optional[list] = None,
             system: Optional[str] = None, videos: Iterable[str] = (), thinking: bool = False, max_tokens: int = 512,
             temperature: float = 0.0, stream: bool = False, json_schema: Optional[dict] = None,
             max_side: Optional[int] = None, extra: Optional[dict] = None, timeout: Optional[float] = None) -> ChatResult:
        msgs = list(messages or [])
        if system:
            msgs.insert(0, {"role": "system", "content": system})
        if prompt is not None:
            msgs.append(self.user_message(prompt, images, videos, max_side))
        body = {"model": self.model, "messages": msgs, "max_tokens": max_tokens, "temperature": temperature,
                "chat_template_kwargs": {"enable_thinking": bool(thinking)}}
        if json_schema is not None:
            body["response_format"] = {"type": "json_schema", "json_schema": {"name": "result", "strict": True, "schema": json_schema}}
        if stream:
            body["stream"] = True; body["stream_options"] = {"include_usage": True}
        if extra:
            body.update(extra)
        t0 = time.perf_counter(); res = ChatResult()
        try:
            r = self.s.post(self.base + "/chat/completions", headers=self._h(), data=json.dumps(body), stream=stream,
                            timeout=timeout or self.timeout)
            res.http_status = r.status_code
            if r.status_code != 200:
                res.error = r.text[:500]; res.e2e_s = time.perf_counter() - t0; return res
            if not stream:
                j = r.json(); res.raw = j; m = j["choices"][0]["message"]
                res.text = m.get("content") or ""; res.reasoning = m.get("reasoning_content") or ""
                res.finish_reason = j["choices"][0].get("finish_reason"); res.usage = j.get("usage", {}); res.timings = j.get("timings", {})
            else:
                for raw_line in r.iter_lines(delimiter=b"\n"):
                    # split on b"\n" only: str.splitlines() would also split on U+2028/U+0085 etc. inside a JSON string
                    line = raw_line.decode("utf-8", errors="replace")
                    if not line or not line.startswith("data:"):
                        continue
                    d = line[5:].strip()
                    if d == "[DONE]":
                        break
                    j = json.loads(d)
                    if j.get("usage"):
                        res.usage = j["usage"]
                    if j.get("timings"):
                        res.timings = j["timings"]
                    for ch in j.get("choices", []):
                        dl = ch.get("delta", {})
                        piece = (dl.get("content") or "", dl.get("reasoning_content") or "")
                        if (piece[0] or piece[1]) and res.ttft_s is None:
                            res.ttft_s = time.perf_counter() - t0
                        res.text += piece[0]; res.reasoning += piece[1]
                        if ch.get("finish_reason"):
                            res.finish_reason = ch["finish_reason"]
        except requests.RequestException as e:
            res.error = f"{type(e).__name__}: {e}"[:300]
        res.e2e_s = time.perf_counter() - t0
        return res

    def chat_json(self, prompt: str, images: Iterable = (), schema: Optional[dict] = None, **kw) -> tuple[Optional[Any], ChatResult]:
        """Structured output; returns (parsed_json_or_None, ChatResult)."""
        r = self.chat(prompt, images, json_schema=schema, **kw)
        try:
            return json.loads(r.text), r
        except (json.JSONDecodeError, TypeError):
            return None, r


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="One-shot vision query")
    ap.add_argument("prompt"); ap.add_argument("images", nargs="*"); ap.add_argument("--url", default="http://127.0.0.1:8091/v1")
    ap.add_argument("--think", action="store_true"); ap.add_argument("--max-tokens", type=int, default=512); ap.add_argument("--stream", action="store_true")
    ap.add_argument("--max-side", type=int, default=None)
    a = ap.parse_args()
    r = VisionClient(a.url).chat(a.prompt, a.images, thinking=a.think, max_tokens=a.max_tokens, stream=a.stream, max_side=a.max_side)
    print(r.text if r.ok else f"ERROR {r.http_status}: {r.error}")
    if r.ok:
        print(f"\n[prompt_tokens={r.usage.get('prompt_tokens')} completion_tokens={r.usage.get('completion_tokens')} e2e={r.e2e_s:.2f}s"
              f"{' ttft=%.2fs' % r.ttft_s if r.ttft_s else ''}]")
