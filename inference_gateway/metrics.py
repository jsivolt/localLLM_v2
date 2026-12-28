"""Metrics: Prometheus-compatible counters/histograms plus an in-memory rolling window and a SQLite history (metadata only, never content)."""
import json, os, sqlite3, threading, time
from collections import deque
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest, CONTENT_TYPE_LATEST

BUCKETS = (0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30, 60, 120, 300, 600)


def percentile(vals, p):
    if not vals:
        return None
    s = sorted(vals); k = (len(s) - 1) * p / 100.0; f = int(k); c = min(f + 1, len(s) - 1)
    return s[f] + (s[c] - s[f]) * (k - f)


class Metrics:
    def __init__(self, cfg=None):
        self.reg = CollectorRegistry()
        self.req = Counter("gateway_requests_total", "Requests", ["client_class", "priority", "kind", "status"], registry=self.reg)
        self.lat = Histogram("gateway_request_seconds", "End-to-end latency", ["priority"], buckets=BUCKETS, registry=self.reg)
        self.qwait = Histogram("gateway_queue_wait_seconds", "Queue wait", ["priority"], buckets=BUCKETS, registry=self.reg)
        self.ttft = Histogram("gateway_ttft_seconds", "Time to first token", ["kind"], buckets=BUCKETS, registry=self.reg)
        self.overhead = Histogram("gateway_overhead_seconds", "Gateway own processing overhead", buckets=(0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1), registry=self.reg)
        self.tok_out = Counter("gateway_completion_tokens_total", "Completion tokens", registry=self.reg)
        self.tok_in = Counter("gateway_prompt_tokens_total", "Prompt tokens", registry=self.reg)
        self.rejected = Counter("gateway_rejected_total", "Rejected requests", ["reason"], registry=self.reg)
        self.qlen = Gauge("gateway_queue_length", "Queue length", registry=self.reg)
        self.running = Gauge("gateway_running", "Running tasks", registry=self.reg)
        self.gpu_util = Gauge("gateway_gpu_utilization_percent", "GPU util", ["gpu"], registry=self.reg)
        self.gpu_mem = Gauge("gateway_gpu_memory_used_mib", "GPU memory used", ["gpu"], registry=self.reg)
        self.gpu_temp = Gauge("gateway_gpu_temperature_celsius", "GPU temp", ["gpu"], registry=self.reg)
        self.gpu_pw = Gauge("gateway_gpu_power_watts", "GPU power", ["gpu"], registry=self.reg)
        self.backend_up = Gauge("gateway_backend_up", "Backend health", ["backend"], registry=self.reg)
        self.roll = deque(maxlen=5000)      # finished-task records for dashboard stats
        self.lock = threading.Lock()
        self.db = None
        if cfg:
            self._open_db(cfg)

    def _open_db(self, cfg):
        p = cfg.abspath(cfg["history"]["sqlite_path"])
        self.keep_hours = float(cfg["history"].get("keep_hours", 48))
        os.makedirs(os.path.dirname(p), exist_ok=True)
        self.db = sqlite3.connect(p, check_same_thread=False)
        self.db.execute("CREATE TABLE IF NOT EXISTS samples (ts REAL, qlen INT, running INT, rpm REAL, tg_tps REAL, util0 REAL, util1 REAL, util2 REAL, mem0 INT, mem1 INT, mem2 INT, temp_max REAL, power_sum REAL, err_rate REAL)")
        self.db.execute("CREATE TABLE IF NOT EXISTS tasks (ts REAL, client TEXT, cls TEXT, priority INT, kind TEXT, type TEXT, state TEXT, queue_wait REAL, exec_s REAL, ttft REAL, ptok INT, ctok INT, tg_tps REAL, status INT)")
        self.db.commit()

    def record_task(self, t, status_code=None):
        m = t.meta or {}
        rec = {"ts": time.time(), "client": t.client, "cls": t.cls, "priority": t.priority, "kind": t.kind, "type": t.task_type, "state": t.state,
               "queue_wait": t.queue_wait_s, "exec_s": t.exec_s, "ttft": m.get("ttft_s"), "ptok": m.get("prompt_tokens"), "ctok": m.get("completion_tokens"),
               "tg_tps": m.get("tg_tps"), "status": m.get("status", status_code), "vision": bool(set(t.needs) & {"vision", "video"})}
        with self.lock:
            self.roll.append(rec)
        p = f"P{t.priority}"
        self.req.labels(t.cls, p, t.kind, str(rec["status"] or t.state)).inc()
        if t.state == "done":
            self.lat.labels(p).observe(t.exec_s + t.queue_wait_s)
            if rec["ttft"] is not None: self.ttft.labels(t.kind).observe(rec["ttft"])
            if rec["ctok"]: self.tok_out.inc(rec["ctok"])
            if rec["ptok"]: self.tok_in.inc(rec["ptok"])
        self.qwait.labels(p).observe(t.queue_wait_s)
        if self.db:
            try:
                self.db.execute("INSERT INTO tasks VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)", (rec["ts"], t.client, t.cls, t.priority, t.kind, t.task_type, t.state, t.queue_wait_s,
                                t.exec_s, rec["ttft"], rec["ptok"], rec["ctok"], rec["tg_tps"], rec["status"] if isinstance(rec["status"], int) else None))
                self.db.commit()
            except Exception:
                pass

    def update_gauges(self, sched, gpu_snap, registry):
        self.qlen.set(len(sched.queue)); self.running.set(len(sched.running))
        for g in gpu_snap.get("gpus", []):
            i = str(g["index"])
            if g.get("util_gpu_pct") is not None: self.gpu_util.labels(i).set(g["util_gpu_pct"])
            if g.get("mem_used_mib") is not None: self.gpu_mem.labels(i).set(g["mem_used_mib"])
            if g.get("temp_c") is not None: self.gpu_temp.labels(i).set(g["temp_c"])
            if g.get("power_w") is not None: self.gpu_pw.labels(i).set(g["power_w"])
        for b in registry.backends:
            self.backend_up.labels(b.id).set(1 if b.healthy else 0)

    def summary(self, window_s=300):
        now = time.time()
        with self.lock:
            rows = [r for r in self.roll if now - r["ts"] <= window_s]
        done = [r for r in rows if r["state"] == "done"]
        lat = [r["queue_wait"] + r["exec_s"] for r in done]
        tg = [r["tg_tps"] for r in done if r.get("tg_tps")]
        errs = [r for r in rows if r["state"] == "failed"]
        return {"window_s": window_s, "requests": len(rows), "requests_per_min": round(len(rows) / (window_s / 60.0), 2),
                "text_requests": sum(1 for r in rows if not r["vision"]), "vision_requests": sum(1 for r in rows if r["vision"]),
                "avg_latency_s": round(sum(lat) / len(lat), 3) if lat else None, "p50_latency_s": percentile(lat, 50), "p95_latency_s": percentile(lat, 95),
                "avg_tg_tps": round(sum(tg) / len(tg), 2) if tg else None, "error_rate": round(len(errs) / len(rows), 4) if rows else 0.0,
                "cancelled": sum(1 for r in rows if r["state"] == "cancelled"), "expired": sum(1 for r in rows if r["state"] == "expired")}

    def sample_history(self, sched, gpu_snap):
        if not self.db:
            return
        s = self.summary(60); g = gpu_snap.get("gpus", [])
        def gv(i, k):
            return g[i].get(k) if i < len(g) else None
        temps = [x.get("temp_c") for x in g if x.get("temp_c") is not None]
        try:
            self.db.execute("INSERT INTO samples VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)", (time.time(), len(sched.queue), len(sched.running), s["requests_per_min"], s["avg_tg_tps"],
                            gv(0, "util_gpu_pct"), gv(1, "util_gpu_pct"), gv(2, "util_gpu_pct"), gv(0, "mem_used_mib"), gv(1, "mem_used_mib"), gv(2, "mem_used_mib"),
                            max(temps) if temps else None, sum((x.get("power_w") or 0) for x in g), s["error_rate"]))
            self._n_samples = getattr(self, "_n_samples", 0) + 1
            if self._n_samples % 720 == 1:      # roughly hourly at the default 5 s interval
                self.db.execute("DELETE FROM samples WHERE ts<?", (time.time() - self.keep_hours * 3600,))
            self.db.commit()
        except Exception:
            pass

    def history(self, minutes=60):
        if not self.db:
            return []
        cur = self.db.execute("SELECT ts,qlen,running,rpm,tg_tps,util0,util1,util2,mem0,mem1,mem2,temp_max,power_sum,err_rate FROM samples WHERE ts>? ORDER BY ts", (time.time() - minutes * 60,))
        cols = [c[0] for c in cur.description]
        return [dict(zip(cols, r)) for r in cur.fetchall()]

    def prometheus(self):
        return generate_latest(self.reg), CONTENT_TYPE_LATEST
