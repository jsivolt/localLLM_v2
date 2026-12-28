"""Sessions, request-token budgets and request validation.

The gateway is stateless w.r.t. conversation CONTENT: OpenAI semantics, the client sends its own history on every request. The gateway only tracks
metadata per (client, session): counts, last-seen, token totals. A session id is namespaced by client id, so a session of one client can never be read by,
or collide with, another client's session. Stateless classes (camera/printer/batch) get a fresh session id per request and `cache_prompt=false`,
so no prompt-cache prefix from another client's work can be reused for them."""
import base64, io, json, os, re, subprocess, tempfile, threading, time, uuid
from collections import OrderedDict

try:
    from PIL import Image
except Exception:       # pragma: no cover
    Image = None

FFPROBE = os.path.join(os.environ.get("FFMPEG_DIR", "/home/sihot/.local/lib/python3.10/site-packages/static_ffmpeg/bin/linux"), "ffprobe")
DATA_RE = re.compile(r"^data:([\w/+.-]+);base64,", re.I)
VALID_ROLES = {"system", "user", "assistant", "tool", "developer"}


class RequestError(Exception):
    def __init__(self, status, code, message, param=None, extra=None):
        super().__init__(message)
        self.status, self.code, self.message, self.param, self.extra = status, code, message, param, extra or {}


def _b64_payload(url):
    m = DATA_RE.match(url)
    if not m:
        return None, None
    return m.group(1).lower(), url[m.end():]


def image_tokens(url, cap=2200):
    """Estimate visual tokens of a data-URL image (w*h/1024*1.1, same relation observed in Phase L; capped). Unknown size -> cap."""
    mime, payload = _b64_payload(url)
    if payload is None or Image is None:
        return cap
    try:
        head = payload[:65536 // 4 * 4]      # image headers live in the first bytes
        raw = base64.b64decode(head)
        im = Image.open(io.BytesIO(raw)); w, h = im.size
        return int(min(cap, max(64, w * h / 1024 * 1.1)))
    except Exception:
        return cap


def video_tokens(url, fallback=8000, per_sec_cap=260):
    mime, payload = _b64_payload(url)
    if payload is None:
        return fallback
    try:
        raw = base64.b64decode(payload)
        with tempfile.NamedTemporaryFile(suffix=".bin") as f:
            f.write(raw); f.flush()
            r = subprocess.run([FFPROBE, "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height:format=duration", "-of", "json", f.name],
                               capture_output=True, text=True, timeout=5)
        j = json.loads(r.stdout); s = j["streams"][0]; dur = float(j["format"]["duration"])
        per_sec = min(per_sec_cap * 4, s["width"] * s["height"] / 1024 * 1.1)
        return int(max(256, dur * per_sec))
    except Exception:
        return fallback


def estimate_tokens(body, allow_remote=False):
    """Conservative input-token estimate for budget checks. The backend stays the authority (it returns the true count)."""
    text_bytes, imgs, vids = 0, 0, 0
    vis = 0
    msgs = body.get("messages")
    for m in msgs:
        c = m.get("content")
        if isinstance(c, str):
            text_bytes += len(c.encode())
        elif isinstance(c, list):
            for p in c:
                if not isinstance(p, dict):
                    continue
                t = p.get("type")
                if t == "text":
                    text_bytes += len((p.get("text") or "").encode())
                elif t == "image_url":
                    url = (p.get("image_url") or {}).get("url", "") if isinstance(p.get("image_url"), dict) else str(p.get("image_url"))
                    if not DATA_RE.match(url) and not allow_remote:
                        raise RequestError(400, "remote_media_not_allowed", "only data: URLs are accepted for images (remote fetching is disabled)", param="messages")
                    imgs += 1; vis += image_tokens(url)
                elif t in ("video_url", "input_video", "video"):
                    v = p.get("video_url") if isinstance(p.get("video_url"), dict) else {"url": p.get("video_url") or ""}
                    url = v.get("url", "")
                    if not DATA_RE.match(url) and not allow_remote:
                        raise RequestError(400, "remote_media_not_allowed", "only data: URLs are accepted for video (remote fetching is disabled)", param="messages")
                    vids += 1; vis += video_tokens(url)
        for key in ("tool_calls",):
            if m.get(key):
                text_bytes += len(json.dumps(m[key]))
    if body.get("tools"):
        text_bytes += len(json.dumps(body["tools"]))
    if body.get("response_format"):
        text_bytes += len(json.dumps(body["response_format"]))
    # ~3 bytes/token is conservative for English/code (typical ~4) and fair for CJK (3 bytes ~ 1-2 tokens)
    return int(text_bytes / 3) + vis + 8 * len(msgs), {"images": imgs, "videos": vids, "visual_tokens": vis, "text_bytes": text_bytes}


def validate_chat_body(body):
    if not isinstance(body, dict):
        raise RequestError(400, "invalid_request_error", "request body must be a JSON object")
    msgs = body.get("messages")
    if not isinstance(msgs, list) or not msgs:
        raise RequestError(400, "invalid_request_error", "'messages' must be a non-empty array", param="messages")
    for i, m in enumerate(msgs):
        if not isinstance(m, dict) or m.get("role") not in VALID_ROLES:
            raise RequestError(400, "invalid_request_error", f"messages[{i}].role must be one of {sorted(VALID_ROLES)}", param=f"messages[{i}].role")
        if "content" not in m and not m.get("tool_calls"):
            raise RequestError(400, "invalid_request_error", f"messages[{i}] has no content", param=f"messages[{i}].content")
    for k in ("max_tokens", "max_completion_tokens"):
        v = body.get(k)
        if v is not None and (not isinstance(v, int) or isinstance(v, bool) or v < 1):
            raise RequestError(400, "invalid_request_error", f"'{k}' must be a positive integer", param=k)
    if body.get("n") not in (None, 1):
        raise RequestError(400, "invalid_request_error", "only n=1 is supported", param="n")
    return body


def needs_of(est_info):
    n = {"text"}
    if est_info["images"]:
        n.add("vision")
    if est_info["videos"]:
        n.add("video"); n.add("vision")
    return frozenset(n)


class SessionManager:
    def __init__(self, cfg):
        self.cfg = cfg
        s = cfg["sessions"]
        self.idle_ttl = float(s["idle_ttl_s"]); self.max_per_client = int(s["max_sessions_per_client"])
        self.sessions: "OrderedDict[tuple, dict]" = OrderedDict()
        self.lock = threading.Lock()

    def resolve(self, client, class_cfg, header_session):
        """Return the effective session id. Stateless classes always get a fresh id (no continuity, no cache affinity)."""
        if class_cfg.get("stateless") or not header_session:
            sid = f"s-{uuid.uuid4().hex[:12]}"
            if not class_cfg.get("stateless"):
                pass
            return sid, True
        if not re.fullmatch(r"[A-Za-z0-9_.:-]{1,96}", header_session):
            raise RequestError(400, "invalid_session_id", "X-Session-Id must match [A-Za-z0-9_.:-]{1,96}", param="X-Session-Id")
        return header_session, False

    def touch(self, client, sid, est_tokens, ephemeral=False):
        now = time.time()
        with self.lock:
            self._gc(now)
            key = (client, sid)
            s = self.sessions.get(key)
            if s is None:
                mine = [k for k in self.sessions if k[0] == client]
                if len(mine) >= self.max_per_client:
                    del self.sessions[mine[0]]      # evict that client's least recently used session
                s = {"client": client, "session_id": sid, "created": now, "requests": 0, "est_prompt_tokens": 0, "last_seen": now, "ephemeral": ephemeral}
                self.sessions[key] = s
            s["requests"] += 1; s["est_prompt_tokens"] += est_tokens; s["last_seen"] = now
            self.sessions.move_to_end(key)
            return s

    def _gc(self, now):
        for k in [k for k, s in self.sessions.items() if now - s["last_seen"] > (60 if s["ephemeral"] else self.idle_ttl)]:
            del self.sessions[k]

    def delete(self, client, sid):
        with self.lock:
            return self.sessions.pop((client, sid), None) is not None

    def list(self, client=None):
        with self.lock:
            self._gc(time.time())
            return [dict(s) for s in self.sessions.values() if client is None or s["client"] == client]
