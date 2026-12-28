"""Smart vision task scheduling for Camera MCP / Bambu P1S style sources.

Per (client, source) state: latest-frame-wins (handled by the scheduler via the source key), frame TTL, motion gate, and consecutive-anomaly
confirmation. A confirmed anomaly queues ONE P1 'event' analysis of the latest frame and records a notification. Nothing here ever controls hardware:
the printer path produces notifications only (never pause/stop) and the model output is never the sole basis for a decision (Qwen4 warp detection
was found unreliable in Phase L10)."""
import base64, io, json, time
from collections import deque

try:
    from PIL import Image, ImageChops, ImageStat
except Exception:       # pragma: no cover
    Image = None

CAMERA_SCHEMA = {"type": "object", "properties": {
    "scene": {"type": "string"}, "person_present": {"type": "boolean"}, "objects": {"type": "array", "items": {"type": "string"}},
    "anomaly": {"type": "boolean"}, "anomaly_reason": {"type": "string"},
    "suggested_pan_tilt": {"type": "string", "enum": ["none", "left", "right", "up", "down", "center_on_target"]}},
    "required": ["scene", "person_present", "objects", "anomaly", "anomaly_reason"], "additionalProperties": False}
PRINTER_SCHEMA = {"type": "object", "properties": {
    "print_state": {"type": "string", "enum": ["printing", "idle", "finished", "unknown"]},
    "anomaly": {"type": "boolean"},
    "anomaly_type": {"type": "string", "enum": ["none", "spaghetti", "detached_model", "warping", "obstruction", "other"]},
    "evidence": {"type": "string"}},
    "required": ["print_state", "anomaly", "anomaly_type", "evidence"], "additionalProperties": False}
PROMPTS = {
    "camera": "You are a camera monitoring assistant. Analyse this camera snapshot. Answer ONLY with JSON matching the schema. Set anomaly=true only for clearly unusual or unsafe things (unexpected person, smoke, fire, water, fallen object); otherwise false.",
    "printer": "You are monitoring a desktop 3D printer (Bambu Lab P1S) from a camera snapshot. Answer ONLY with JSON matching the schema. Set anomaly=true only if you can clearly see a print failure (spaghetti, model detached from the bed, obstruction); say 'warping' only with visible evidence. If unsure use anomaly=false.",
}
SCHEMAS = {"camera": CAMERA_SCHEMA, "printer": PRINTER_SCHEMA}


class VisionScheduler:
    def __init__(self, cfg):
        self.cfg = cfg
        v = cfg["vision"]
        self.thr = float(v["motion_threshold"]); self.max_skip = float(v["motion_max_skip_s"]); self.cooldown = float(v["event_cooldown_s"])
        self.sources = {}
        self.events = deque(maxlen=200)
        self.stats = {"frames_received": 0, "skipped_no_motion": 0, "superseded_or_expired": 0, "analysed": 0, "anomaly_frames": 0, "events": 0}

    def state(self, key):
        return self.sources.setdefault(key, {"prev": None, "last_analyzed": 0.0, "last_frame": 0.0, "consec": 0, "last_event": 0.0, "last_result": None, "motion": None, "skipped": 0})

    @staticmethod
    def _thumb(raw):
        im = Image.open(io.BytesIO(raw)).convert("L").resize((64, 36))
        return im

    @staticmethod
    def valid_image(raw: bytes) -> bool:
        """Cheap header/integrity check so undecodable frames are rejected at the door instead of occupying a queue slot."""
        if not raw:
            return False
        if Image is None:
            return True
        try:
            Image.open(io.BytesIO(raw)).verify()
            return True
        except Exception:
            return False

    def motion_score(self, key, raw: bytes):
        """Mean absolute pixel difference (0..1) vs the previous frame of this source on a 64x36 thumbnail; None if no previous / Pillow missing."""
        st = self.state(key)
        if Image is None:
            return None
        try:
            cur = self._thumb(raw)
        except Exception:
            return None
        prev, st["prev"] = st["prev"], cur
        if prev is None:
            return None
        return ImageStat.Stat(ImageChops.difference(cur, prev)).mean[0] / 255.0

    def gate(self, key, raw: bytes, force=False):
        """Return (analyse: bool, reason, score)."""
        st = self.state(key); now = time.time()
        self.stats["frames_received"] += 1; st["last_frame"] = now
        score = self.motion_score(key, raw); st["motion"] = score
        if force or score is None:
            st["last_analyzed"] = now
            return True, "first_frame_or_forced", score
        if score >= self.thr:
            st["last_analyzed"] = now
            return True, "motion", score
        if now - st["last_analyzed"] >= self.max_skip:
            st["last_analyzed"] = now
            return True, "periodic_refresh", score
        st["skipped"] += 1; self.stats["skipped_no_motion"] += 1
        return False, "no_motion", score

    def note_analysis(self, key, task_type, result_json, source_ts=None):
        """Update consecutive-anomaly state. Returns True when a confirmed anomaly should create a P1 event task."""
        st = self.state(key); now = time.time()
        st["last_analyzed"] = now; st["last_result"] = result_json; self.stats["analysed"] += 1
        anomaly = bool(isinstance(result_json, dict) and result_json.get("anomaly") is True)
        if anomaly:
            st["consec"] += 1; self.stats["anomaly_frames"] += 1
        else:
            st["consec"] = 0
        need = int(self.cfg.cls(task_type)["anomaly_confirm"])
        if anomaly and st["consec"] >= need and now - st["last_event"] >= self.cooldown:
            st["last_event"] = now
            return True
        return False

    def add_event(self, key, task_type, result_json, task_id, action="notify_only"):
        ev = {"ts": time.time(), "client": key[0], "source": key[1], "type": task_type, "task_id": task_id, "result": result_json, "action": action,
              "note": "advisory only; no hardware action is ever taken by the gateway" + ("; model output is not a sole failure criterion" if task_type == "printer" else "")}
        self.events.append(ev); self.stats["events"] += 1
        return ev

    def snapshot(self):
        return {"stats": dict(self.stats), "sources": {f"{k[0]}/{k[1]}": {"consecutive_anomalies": v["consec"], "last_motion": v["motion"], "skipped": v["skipped"],
                "last_analyzed_age_s": round(time.time() - v["last_analyzed"], 1) if v["last_analyzed"] else None} for k, v in self.sources.items()},
                "events": list(self.events)[-20:]}
