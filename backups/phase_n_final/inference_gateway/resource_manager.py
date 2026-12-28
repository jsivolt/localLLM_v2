"""Resource manager: turns GPU / backend telemetry into admission decisions.
It only PAUSES BACKGROUND (P2/P3) work and reports; it never changes GPU settings, never resets a GPU and never infers that a second model fits
from low utilisation (there is no second-model admission at all: the gateway never loads models)."""
import time
from collections import deque


class ResourceManager:
    def __init__(self, cfg, monitor, registry):
        self.cfg, self.monitor, self.registry = cfg, monitor, registry
        r = cfg["resources"]
        self.min_free = int(r["min_free_vram_mib"]); self.min_free_bg = int(r["min_free_vram_mib_background"])
        self.t_warn = float(r["temp_warn_c"]); self.t_pause = float(r["temp_pause_c"])
        self.pause_on = set(r["pause_background_on"])
        self.oom_events = deque(maxlen=50)
        self.oom_hold_s = 60.0
        self.xid_hold_s = 600.0
        self.forced = {}        # test hook: reason -> expiry (monotonic); not exposed over HTTP
        self.manual = False

    OOM_MARKERS = ("out of memory", "cudaerrormemoryallocation", "cuda error", "failed to allocate", "ggml_cuda", "cublas_status_alloc")

    def note_backend_error(self, status, text):
        t = (text or "").lower()
        if any(m in t for m in self.OOM_MARKERS):
            self.oom_events.append({"ts": time.time(), "status": status, "kind": "oom_or_cuda_error"})
            return True
        return False

    def conditions(self):
        """Active conditions -> list of {condition, detail}."""
        out = []
        snap = self.monitor.last()
        for g in snap.get("gpus", []):
            i = g["index"]
            if g.get("temp_c") is not None:
                if g["temp_c"] >= self.t_pause:
                    out.append({"condition": "thermal", "severity": "critical", "detail": f"GPU{i} {g['temp_c']}C >= {self.t_pause}C"})
                elif g["temp_c"] >= self.t_warn:
                    out.append({"condition": "thermal_warning", "severity": "warning", "detail": f"GPU{i} {g['temp_c']}C >= {self.t_warn}C"})
            if g.get("mem_free_mib") is not None and g["mem_free_mib"] < self.min_free_bg:
                sev = "critical" if g["mem_free_mib"] < self.min_free else "warning"
                out.append({"condition": "low_vram", "severity": sev, "detail": f"GPU{i} free {g['mem_free_mib']} MiB (min {self.min_free_bg})"})
        for b in self.registry.backends:
            if not b.healthy:
                out.append({"condition": "backend_unhealthy", "severity": "critical", "detail": f"{b.id}: {b.last_error}"})
        now = time.time()
        if any(now - e["ts"] < self.oom_hold_s for e in self.oom_events):
            out.append({"condition": "oom", "severity": "critical", "detail": "backend reported OOM/CUDA error within the last 60s"})
        xs = snap.get("xid", {}).get("last", [])
        if any(now - e["ts"] < self.xid_hold_s for e in xs):
            out.append({"condition": "xid", "severity": "critical", "detail": "NVIDIA Xid error in last 10 min"})
        m = time.monotonic()
        for k, exp in list(self.forced.items()):
            if exp < m:
                self.forced.pop(k)
            else:
                out.append({"condition": k, "severity": "critical", "detail": "forced (test)"})
        return out

    def background_pause_reason(self):
        for c in self.conditions():
            if c["condition"] in self.pause_on and c["severity"] == "critical":
                return c["condition"]
            if c["condition"] == "low_vram" and "low_vram" in self.pause_on:
                return "low_vram"
        return None

    def admit(self, priority):
        """Admission for a new task: interactive work is only refused when no healthy backend exists; background is refused while paused."""
        if priority >= 2:
            r = self.background_pause_reason()
            if r:
                return False, r
        if not any(b.healthy for b in self.registry.backends):
            return False, "backend_unhealthy"
        return True, None

    def status(self):
        return {"healthy": not any(c["severity"] == "critical" for c in self.conditions()), "conditions": self.conditions(),
                "background_pause_reason": self.background_pause_reason(),
                "thresholds": {"min_free_vram_mib": self.min_free, "min_free_vram_mib_background": self.min_free_bg, "temp_warn_c": self.t_warn, "temp_pause_c": self.t_pause},
                "oom_events_recent": len(self.oom_events)}
