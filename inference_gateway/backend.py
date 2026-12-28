"""Backend registry: one entry per llama-server instance. Today only the local AI-06 unified server is registered;
the registry + `select()` routing hook is the extension point for AI-08 / other hosts (task needs vs. backend capabilities, load, health)."""
import asyncio, logging, time
from typing import Optional
import httpx

log = logging.getLogger("gateway.backend")


class Backend:
    def __init__(self, spec: dict, root: str):
        import os
        self.id = spec["id"]; self.url = spec["url"].rstrip("/")
        self.caps = set(spec.get("capabilities", ["text"]))
        self.model = spec.get("model", "qwen4-35b-a3b")
        self.weight = spec.get("weight", 1)
        kf = spec.get("key_file")
        self._key = None
        if kf:
            p = kf if os.path.isabs(kf) else os.path.join(root, kf)
            if os.path.isfile(p):
                self._key = open(p).read().strip()
        self.slots = spec.get("slots"); self.ctx_per_slot = spec.get("ctx_per_slot")
        self.kv_pool_tokens = spec.get("kv_pool_tokens")     # unified KV pool size (llama-server -kvu); None = no aggregate KV admission control
        self.healthy = False; self.fail_count = 0; self.last_health_ts = 0.0; self.last_error = None
        self.props = {}
        self.client = httpx.AsyncClient(base_url=self.url, timeout=httpx.Timeout(connect=5.0, read=None, write=60.0, pool=None),
                                        limits=httpx.Limits(max_connections=64, max_keepalive_connections=8))

    @property
    def headers(self):
        return {"Authorization": f"Bearer {self._key}"} if self._key else {}

    async def close(self):
        await self.client.aclose()

    async def health(self, timeout=3.0) -> bool:
        try:
            r = await self.client.get("/health", timeout=timeout)
            ok = r.status_code == 200
            self.last_error = None if ok else f"HTTP {r.status_code}"
        except Exception as e:
            ok = False; self.last_error = f"{type(e).__name__}"
        self.last_health_ts = time.time()
        self.fail_count = 0 if ok else self.fail_count + 1
        self.healthy = ok
        return ok

    async def refresh_props(self):
        try:
            r = await self.client.get("/props", headers=self.headers, timeout=5.0)
            if r.status_code == 200:
                self.props = r.json()
                self.slots = int(self.props.get("total_slots") or self.slots or 1)
                mods = self.props.get("modalities") or {}
                if mods.get("vision"): self.caps.add("vision")
                if mods.get("video"): self.caps.add("video")
        except Exception as e:
            log.warning("props refresh failed: %s", type(e).__name__)
        try:
            s = await self.slots_info()
            if s:
                self.ctx_per_slot = s[0].get("n_ctx")
        except Exception:
            pass

    async def slots_info(self) -> Optional[list]:
        r = await self.client.get("/slots", headers=self.headers, timeout=3.0)
        if r.status_code != 200:
            return None
        return r.json()

    async def busy_slots(self) -> Optional[int]:
        s = await self.slots_info()
        return None if s is None else sum(1 for x in s if x.get("is_processing"))

    async def metrics_text(self) -> Optional[str]:
        try:
            r = await self.client.get("/metrics", headers=self.headers, timeout=3.0)
            return r.text if r.status_code == 200 else None
        except Exception:
            return None

    def describe(self):
        return {"id": self.id, "url_host": self.url.split("//")[-1], "healthy": self.healthy, "slots": self.slots, "ctx_per_slot": self.ctx_per_slot,
                "capabilities": sorted(self.caps), "last_error": self.last_error, "last_health_ts": self.last_health_ts, "model": self.model}


class BackendRegistry:
    def __init__(self, cfg):
        self.cfg = cfg
        root = cfg.abspath(".")
        self.backends = [Backend(b, root) for b in cfg["backends"]]
        self._task: Optional[asyncio.Task] = None
        self.on_unhealthy = None

    def get(self, bid):
        return next((b for b in self.backends if b.id == bid), None)

    def select(self, task, running: dict) -> Optional[Backend]:
        """Routing interface: healthy + capable + free slot, least loaded first. Future: route by model capability / host load / task type."""
        best, best_load = None, None
        for b in self.backends:
            if not b.healthy or not task.needs <= b.caps:
                continue
            n = sum(1 for t in running.values() if t.backend_id == b.id)
            if n >= (b.slots or 1):
                continue
            if b.kv_pool_tokens and n:      # never overcommit the shared KV pool: a request that would not fit waits for a running one (measured: overcommit -> 1.2 tok/s stalls)
                used = sum(t.est_tokens + (t.max_tokens or 0) for t in running.values() if t.backend_id == b.id)
                if used + task.est_tokens + (task.max_tokens or 0) > b.kv_pool_tokens:
                    continue
            load = n / max(b.weight, 1)
            if best is None or load < best_load:
                best, best_load = b, load
        return best

    async def start(self):
        for b in self.backends:
            await b.health(); 
            if b.healthy:
                await b.refresh_props()
        self._task = asyncio.get_event_loop().create_task(self._loop())

    async def _loop(self):
        itv = float(self.cfg["resources"]["backend_health_interval_s"]); thr = int(self.cfg["resources"]["backend_unhealthy_after"])
        while True:
            try:
                await asyncio.sleep(itv)
                for b in self.backends:
                    was = b.healthy
                    ok = await b.health()
                    if not ok and b.fail_count < thr and was:
                        b.healthy = True    # tolerate transient failures; mark unhealthy only after `thr` consecutive failures
                    if ok and not was:
                        await b.refresh_props()
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("backend health loop")

    async def stop(self):
        if self._task:
            self._task.cancel()
        for b in self.backends:
            await b.close()
