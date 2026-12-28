"""Gateway configuration: YAML file (configs/gateway.yaml) merged over defaults. Client keys are stored only as SHA-256 hashes."""
import copy, hashlib, os
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_PATH = os.path.join(ROOT, "configs", "gateway.yaml")

PRIORITY_NAMES = {0: "P0", 1: "P1", 2: "P2", 3: "P3"}

DEFAULTS = {
    "server": {"host": "127.0.0.1", "port": 8088, "max_body_mb": 256, "log_level": "info", "dashboard": True},
    "backends": [{"id": "ai06-unified", "url": "http://127.0.0.1:8091", "key_file": "configs/api_key", "capabilities": ["text", "vision", "video", "tools"],
                  "model": "qwen4-35b-a3b", "slots": None, "ctx_per_slot": None, "weight": 1}],
    "scheduler": {
        "max_queue": 64, "aging_s": {"2": 90.0, "3": 180.0}, "aging_floor": 1,   # P2/P3 gain one level per aging_s of waiting, never above P1
        "interactive_grace_s": 20.0,    # background (P2/P3 patrol/batch) is held while P0 work is running/queued or finished < grace ago
        "starvation_s": 300.0,          # a held background task older than this may run whenever no P0 is queued
        "fair_window_s": 120.0, "cancel_confirm_s": 10.0,
        "default_max_exec_s": {"0": 1800, "1": 120, "2": 60, "3": 180},
        "default_ttl_s": {"0": 600, "1": 60, "2": 10, "3": 900},
        # Phase O2 adaptive scheduling. All modes stay non-preemptive and single-slot; a "boundary slot" is a decision taken only when the slot is free.
        #   grace_s            override of interactive_grace_s while this mode is active (null = use interactive_grace_s)
        #   max_gap_s          a source (camera/printer) whose last completed analysis is older than this gets ONE boundary slot even while P0 work is queued (null = never)
        #   budget_frac        boundary slots may use at most this fraction of wall time over budget_window_s (suspect frames are exempt, but have their own cooldown)
        #   defer_p0_queue     no boundary slot while more than this many P0 requests are queued
        #   p0_wait_cap_s      no boundary slot if the oldest queued P0 request has already waited this long
        #   suspect_promote    a frame flagged by the CPU pre-processor (not by the LLM) may take a boundary slot, at most once per suspect_cooldown_s per source
        "mode": "agent",
        "modes": {
            "agent":    {"grace_s": None, "max_gap_s": 120.0, "budget_frac": 0.05, "budget_window_s": 120.0, "defer_p0_queue": 8, "p0_wait_cap_s": 8.0,
                         "suspect_promote": True, "suspect_cooldown_s": 30.0},
            "balanced": {"grace_s": None, "max_gap_s": 30.0, "budget_frac": 0.20, "budget_window_s": 120.0, "defer_p0_queue": 2, "p0_wait_cap_s": 8.0,
                         "suspect_promote": True, "suspect_cooldown_s": 15.0},
            "vision":   {"grace_s": 0.0, "max_gap_s": 10.0, "budget_frac": 0.50, "budget_window_s": 60.0, "defer_p0_queue": 64, "p0_wait_cap_s": 60.0,
                         "suspect_promote": True, "suspect_cooldown_s": 5.0},
        },
    },
    "resources": {
        "poll_interval_s": 2.0, "xid_poll_s": 30.0, "min_free_vram_mib": 600, "min_free_vram_mib_background": 1200,
        "temp_warn_c": 80, "temp_pause_c": 88, "backend_health_interval_s": 3.0, "backend_unhealthy_after": 3,
        "pause_background_on": ["thermal", "low_vram", "backend_unhealthy", "xid", "oom"],
    },
    "classes": {
        # kind -> priority is decided HERE (server side). A client can only pick a kind its class lists; it can never raise its own priority.
        "coding_agent": {"kinds": {"interactive": 0}, "default_kind": "interactive", "ctx_budget": 131072, "max_output_default": 4096, "max_output_cap": 16384,
                         "rpm": 600, "max_queued": 8, "dedupe": False, "cache_prompt": True, "stateless": False},
        "interactive_vision": {"kinds": {"interactive": 0}, "default_kind": "interactive", "ctx_budget": 32768, "max_output_default": 512, "max_output_cap": 2048,
                               "rpm": 120, "max_queued": 8, "dedupe": False, "cache_prompt": True, "stateless": False},
        "camera": {"kinds": {"event": 1, "patrol": 2}, "default_kind": "patrol", "ctx_budget": 8192, "max_output_default": 256, "max_output_cap": 512,
                   "rpm": 30, "max_queued": 4, "dedupe": True, "latest_wins": True, "ttl_s": 10, "cache_prompt": False, "stateless": True,
                   "anomaly_confirm": 2},
        "printer": {"kinds": {"event": 1, "patrol": 2}, "default_kind": "patrol", "ctx_budget": 8192, "max_output_default": 256, "max_output_cap": 512,
                    "rpm": 12, "max_queued": 4, "dedupe": True, "latest_wins": True, "ttl_s": 45, "cache_prompt": False, "stateless": True,
                    "anomaly_confirm": 3, "motion_gate": False},
        "batch": {"kinds": {"batch": 3, "video": 3}, "default_kind": "batch", "ctx_budget": 65536, "max_output_default": 1024, "max_output_cap": 2048,
                  "rpm": 12, "max_queued": 4, "dedupe": True, "ttl_s": 900, "max_exec_s": 180, "cache_prompt": False, "stateless": True},
        "admin": {"kinds": {"interactive": 0}, "default_kind": "interactive", "ctx_budget": 131072, "max_output_default": 1024, "max_output_cap": 16384,
                  "rpm": 120, "max_queued": 8, "dedupe": False, "cache_prompt": True, "stateless": False, "admin": True},
    },
    "clients_file": "configs/gateway_clients.yaml",
    "clients": {},      # client_id -> {class: ..., key_sha256: ..., max_running: 1, rpm: override, description: ...}
    "sessions": {"idle_ttl_s": 3600, "max_sessions_per_client": 64},
    "vision": {"preproc": {"enabled": False}, "motion_threshold": 0.02, "motion_max_skip_s": 60.0, "event_cooldown_s": 60.0, "analysis_timeout_s": 60.0},
    "history": {"sqlite_path": "results/phase_n/gateway_history.sqlite", "sample_interval_s": 5.0, "keep_hours": 48},
    "privacy": {"log_prompts": False},
}


def _merge(a, b):
    for k, v in (b or {}).items():
        if isinstance(v, dict) and isinstance(a.get(k), dict):
            _merge(a[k], v)
        else:
            a[k] = v
    return a


def hash_key(k: str) -> str:
    return hashlib.sha256(k.encode()).hexdigest()


class Config(dict):
    @classmethod
    def load(cls, path=None, overrides=None):
        path = path or os.environ.get("GATEWAY_CONFIG") or DEFAULT_PATH
        cfg = copy.deepcopy(DEFAULTS)
        if os.path.isfile(path):
            _merge(cfg, yaml.safe_load(open(path)) or {})
        cf = cfg.get("clients_file")
        if cf:
            cf = cf if os.path.isabs(cf) else os.path.join(ROOT, cf)
            if os.path.isfile(cf):
                cfg["clients"].update((yaml.safe_load(open(cf)) or {}).get("clients", {}))
        _merge(cfg, overrides or {})
        c = cls(cfg); c.path = path
        return c

    def cls(self, name):
        return self["classes"][name]

    def client_by_key_hash(self, h):
        for cid, c in self["clients"].items():
            if c.get("key_sha256") == h:
                return cid, c
        return None, None

    def abspath(self, p):
        return p if os.path.isabs(p) else os.path.join(ROOT, p)
