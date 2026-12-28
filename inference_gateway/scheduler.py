"""Asynchronous priority scheduler (non-preemptive).

Priority levels P0..P3 are assigned by SERVER POLICY from the authenticated client's class (see config `classes`), never by the request.
Features: priority queue, FIFO within a level, per-client fair share, aging against starvation, max queue / per-client queue / rate limit,
TTL (stale tasks), latest-wins per source, duplicate detection, background hold while interactive work is active, max execution time,
cancellation with confirmation that the backend really stopped computing before the scheduling slot is released."""
import asyncio, hashlib, itertools, logging, time, uuid
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Optional

log = logging.getLogger("gateway.scheduler")

QUEUED, RUNNING, DONE, FAILED, CANCELLED, EXPIRED = "queued", "running", "done", "failed", "cancelled", "expired"
TERMINAL = {DONE, FAILED, CANCELLED, EXPIRED}


class AdmissionError(Exception):
    def __init__(self, status, code, message, retry_after=None, extra=None):
        super().__init__(message)
        self.status, self.code, self.message, self.retry_after, self.extra = status, code, message, retry_after, extra or {}


@dataclass(eq=False)
class Task:
    id: str
    client: str
    cls: str
    kind: str
    priority: int
    task_type: str = "chat"
    source: Optional[str] = None            # latest-wins key (e.g. camera id)
    session_id: Optional[str] = None
    request_id: str = ""
    needs: frozenset = frozenset({"text"})
    est_tokens: int = 0
    max_tokens: int = 0
    ttl_s: float = 600.0
    max_exec_s: float = 1800.0
    dedupe_key: Optional[str] = None
    suspect: bool = False                   # flagged by the CPU pre-processor (not by the LLM) as a possibly important frame
    run: Optional[Callable[["Task", Any], Awaitable[Any]]] = None
    # runtime state
    state: str = QUEUED
    created: float = field(default_factory=time.monotonic)
    created_wall: float = field(default_factory=time.time)
    started: Optional[float] = None
    finished: Optional[float] = None
    backend_id: Optional[str] = None
    cancel_reason: Optional[str] = None
    promoted: Optional[str] = None          # "overdue" / "suspect" when dispatched through a boundary slot ahead of queued P0 work
    error: Optional[dict] = None
    meta: dict = field(default_factory=dict)        # usage / timings / status filled by the runner
    result: Any = None
    started_evt: asyncio.Event = field(default_factory=asyncio.Event)
    done_evt: asyncio.Event = field(default_factory=asyncio.Event)
    _atask: Optional[asyncio.Task] = None

    @property
    def queue_wait_s(self):
        end = self.started if self.started is not None else (self.finished or time.monotonic())
        return end - self.created

    @property
    def exec_s(self):
        if self.started is None:
            return 0.0
        return (self.finished or time.monotonic()) - self.started

    def public(self, now=None):
        return {"task_id": self.id, "client": self.client, "class": self.cls, "kind": self.kind, "priority": f"P{self.priority}", "type": self.task_type,
                "source": self.source, "session_id": self.session_id, "state": self.state, "backend": self.backend_id,
                "queue_wait_s": round(self.queue_wait_s, 3), "exec_s": round(self.exec_s, 3), "est_tokens": self.est_tokens, "max_tokens": self.max_tokens,
                "cancel_reason": self.cancel_reason, "error": self.error, "created": self.created_wall, "meta": self.meta}


class RateLimiter:
    """Token bucket, `rpm` requests per minute with a burst of max(3, rpm/10)."""
    def __init__(self, clock=time.monotonic):
        self.clock = clock; self.b = {}

    def take(self, key, rpm):
        now = self.clock(); burst = max(3.0, rpm / 10.0); rate = rpm / 60.0
        tokens, last = self.b.get(key, (burst, now))
        tokens = min(burst, tokens + (now - last) * rate)
        if tokens < 1.0:
            self.b[key] = (tokens, now); return False, (1.0 - tokens) / rate
        self.b[key] = (tokens - 1.0, now); return True, 0.0


class Scheduler:
    def __init__(self, cfg, registry, resources=None, clock=time.monotonic):
        self.cfg, self.registry, self.resources, self.clock = cfg, registry, resources, clock
        sc = cfg["scheduler"]
        self.max_queue = int(sc["max_queue"]); self.aging = {int(k): float(v) for k, v in sc["aging_s"].items()}; self.aging_floor = int(sc["aging_floor"])
        self.grace = float(sc["interactive_grace_s"]); self.starvation = float(sc["starvation_s"])
        self.fair_window = float(sc["fair_window_s"]); self.cancel_confirm = float(sc["cancel_confirm_s"])
        self.queue: list = []
        self.running: dict = {}
        self.tasks: "OrderedDict[str, Task]" = OrderedDict()
        self.served = {}                        # client -> deque of start times
        self.last_p0_end = -1e9
        self.manual_pause = False
        self.mode = str(sc.get("mode", "agent")); self.modes = sc.get("modes", {})
        if self.mode not in self.modes:
            raise ValueError(f"unknown scheduler mode '{self.mode}' (configured: {sorted(self.modes)})")
        self.src_first = {}; self.src_last_done = {}; self.src_suspect_promo = {}
        self.promo_log = deque(maxlen=2000)     # [start, end|None, reason] of tasks dispatched through a boundary slot
        self.p0_gaps = deque(maxlen=64)
        self.rl = RateLimiter(clock)
        self.counters = {"submitted": 0, "completed": 0, "failed": 0, "cancelled": 0, "expired": 0, "rejected": 0, "superseded": 0, "duplicates": 0,
                         "cancel_confirmed": 0, "cancel_unconfirmed": 0, "promoted_overdue": 0, "promoted_suspect": 0}
        self.cancel_log = deque(maxlen=200)     # evidence that the backend stopped after cancellation
        self.events = deque(maxlen=500)
        self._wake = asyncio.Event()
        self._loop_task: Optional[asyncio.Task] = None
        self._counter = itertools.count(1)
        self.on_finish: Optional[Callable[[Task], None]] = None

    # ------------------------------------------------------------------ lifecycle
    def start(self):
        if self._loop_task is None:
            self._loop_task = asyncio.get_event_loop().create_task(self._loop())

    async def stop(self):
        if self._loop_task:
            self._loop_task.cancel()
            try:
                await self._loop_task
            except asyncio.CancelledError:
                pass
            self._loop_task = None
        for t in list(self.running.values()):
            if t._atask:
                t._atask.cancel()

    def new_task_id(self):
        return f"t-{int(time.time())}-{next(self._counter)}-{uuid.uuid4().hex[:6]}"

    # ------------------------------------------------------------------ admission
    def background_paused(self):
        if self.manual_pause:
            return "manual"
        return self.resources.background_pause_reason() if self.resources else None

    def class_cfg(self, task):
        return self.cfg.cls(task.cls)

    def submit(self, task: Task, rpm: Optional[float] = None, max_queued: Optional[int] = None):
        now = self.clock()
        c = self.class_cfg(task)
        rpm = rpm if rpm is not None else c.get("rpm", 60)
        ok, wait = self.rl.take(task.client, rpm)
        if not ok:
            self.counters["rejected"] += 1
            raise AdmissionError(429, "rate_limit_exceeded", f"rate limit {rpm}/min exceeded for client", retry_after=max(1, int(wait + 0.999)))
        qn = len(self.queue)
        limit = self.max_queue + (16 if task.priority == 0 else 0)
        if qn >= limit:
            self.counters["rejected"] += 1
            raise AdmissionError(429, "queue_full", f"queue is full ({qn}/{limit}); retry later", retry_after=5)
        mine = sum(1 for t in self.queue if t.client == task.client)
        mq = max_queued if max_queued is not None else c.get("max_queued", 8)
        replaces = bool(c.get("latest_wins") and task.source and any(t.client == task.client and t.source == task.source for t in self.queue))
        if mine >= mq and not replaces:          # a newer frame from an already-queued source replaces it, so it never needs a new slot; new sources are bounded
            self.counters["rejected"] += 1
            raise AdmissionError(429, "client_queue_limit", f"client already has {mine} queued requests (limit {mq})", retry_after=3)
        if task.priority >= 2:
            reason = self.background_paused()
            if reason:
                self.counters["rejected"] += 1
                raise AdmissionError(503, "background_paused", f"background work is paused ({reason})", retry_after=15)
        if task.dedupe_key and c.get("dedupe"):
            for t in list(self.queue) + list(self.running.values()):
                if t.dedupe_key == task.dedupe_key and t.client == task.client:
                    self.counters["duplicates"] += 1
                    raise AdmissionError(409, "duplicate_task", "an identical task is already queued or running", extra={"existing_task_id": t.id})
        if c.get("latest_wins") and task.source:
            for t in list(self.queue):
                if t.client == task.client and t.source == task.source:
                    self._finish_unstarted(t, CANCELLED, "superseded"); self.counters["superseded"] += 1
        task.ttl_s = float(task.ttl_s); task.created = now
        if task.source:
            self.src_first.setdefault(self._src_key(task), now)
        self.queue.append(task); self.tasks[task.id] = task
        self._trim_history()
        self.counters["submitted"] += 1
        self._event("submit", task)
        self._wake.set()
        return task

    def _trim_history(self):
        while len(self.tasks) > 3000:
            k, t = next(iter(self.tasks.items()))
            if t.state in TERMINAL:
                self.tasks.pop(k)
            else:
                break

    # ------------------------------------------------------------------ cancellation
    def cancel(self, task_id: str, reason: str = "user") -> bool:
        t = self.tasks.get(task_id)
        if not t or t.state in TERMINAL:
            return False
        if t.state == QUEUED:
            self._finish_unstarted(t, CANCELLED, reason); self.counters["cancelled"] += 1
            return True
        t.cancel_reason = reason
        if t._atask and not t._atask.done():
            t._atask.cancel()
        return True

    def _finish_unstarted(self, t: Task, state: str, reason: str):
        if t in self.queue:
            self.queue.remove(t)
        t.state = state; t.cancel_reason = reason; t.finished = self.clock()
        t.error = {"code": reason, "message": f"task {state}: {reason}"}
        t.run = None        # drop closures that may hold frame bytes
        t.started_evt.set(); t.done_evt.set()
        self._event(state, t)
        if self.on_finish:
            self.on_finish(t)

    # ------------------------------------------------------------------ selection
    def interactive_active(self, now):
        if any(t.priority == 0 for t in self.running.values()) or any(t.priority == 0 for t in self.queue):
            return True
        return (now - self.last_p0_end) < self.eff_grace()

    # ------------------------------------------------------------------ modes / boundary slots
    @property
    def policy(self):
        return self.modes[self.mode]

    def set_mode(self, name: str):
        if name not in self.modes:
            raise KeyError(name)
        self.mode = name

    def eff_grace(self):
        g = self.policy.get("grace_s")
        return self.grace if g is None else float(g)

    @staticmethod
    def _src_key(t):
        return (t.client, (t.source or "").split("#")[0])

    def source_gap(self, key, now, default=None):
        """Seconds since the last completed analysis of a source (since it was first seen if it never completed one)."""
        last = self.src_last_done.get(key, self.src_first.get(key, default))
        return None if last is None else now - last

    def _budget_used(self, now):
        w = float(self.policy["budget_window_s"]); lo = now - w; used = 0.0
        for s0, e0, _r in self.promo_log:
            e = now if e0 is None else e0
            used += max(0.0, min(e, now) - max(s0, lo))
        return used

    def _promotion(self, t: Task, now) -> Optional[str]:
        """Decide whether a queued frame may take a boundary slot ahead of queued P0 work. Never applies to anything but camera/printer frames, never while background
        work is paused (GPU health), and never to a frame that is already past its TTL (stale frames are expired before dispatch)."""
        if not t.source or t.source.endswith("#event") or t.priority < 1 or self.background_paused():
            return None
        pol = self.policy
        key = self._src_key(t)
        if t.suspect and pol.get("suspect_promote") and now - self.src_suspect_promo.get(key, -1e9) >= float(pol.get("suspect_cooldown_s", 30)):
            return "suspect"
        mg = pol.get("max_gap_s")
        if mg is None or t.priority < 2:
            return None
        if (self.source_gap(key, now, t.created) or 0) < float(mg):
            return None
        q0 = [x for x in self.queue if x.priority == 0]
        if len(q0) > int(pol["defer_p0_queue"]):
            return None
        if q0 and now - min(x.created for x in q0) > float(pol["p0_wait_cap_s"]):
            return None
        if self._budget_used(now) >= float(pol["budget_frac"]) * float(pol["budget_window_s"]):
            return None
        return "overdue"

    def eff_priority(self, t: Task, now):
        a = self.aging.get(t.priority)
        if not a:
            return t.priority
        return max(self.aging_floor, t.priority - int((now - t.created) / a))

    def _fair_count(self, client, now):
        d = self.served.get(client)
        if not d:
            return 0
        while d and now - d[0] > self.fair_window:
            d.popleft()
        return len(d)

    def _held(self, t: Task, now) -> Optional[str]:
        if t.priority < 2:
            return None
        if self.background_paused():
            return "paused"
        if self.starved(t, now):
            return None
        if self._promotion(t, now):
            return None
        if any(x.priority == 0 for x in self.queue):
            return "interactive_queued"
        if self.interactive_active(now):
            return "interactive_active"
        return None

    def starved(self, t: Task, now) -> bool:
        """Background work older than starvation_s (P2) / 2*starvation_s (P3) is released even while P0 work is queued, and is served next (bounded delay for interactive work = its max_exec_s)."""
        return t.priority >= 2 and (now - t.created) >= self.starvation * (2 if t.priority >= 3 else 1)

    def _client_running(self, client):
        return sum(1 for t in self.running.values() if t.client == client)

    def _max_running(self, t):
        cid = self.cfg["clients"].get(t.client, {})
        return int(cid.get("max_running", self.class_cfg(t).get("max_running", 1)))

    def _expire_stale(self, now):
        for t in list(self.queue):
            if now - t.created > t.ttl_s:
                self._finish_unstarted(t, EXPIRED, "stale_task"); self.counters["expired"] += 1

    def _pick(self, now):
        self._expire_stale(now)
        best, best_key = None, None
        for t in self.queue:
            if self._held(t, now):
                continue
            if self._client_running(t.client) >= self._max_running(t):
                continue
            b = self.registry.select(t, self.running)
            if b is None:
                continue
            promo = self._promotion(t, now)
            if promo == "suspect":
                key = (-3, 0, t.created)
            elif self.starved(t, now):
                key = (-2, 0, t.created)
            elif promo:
                key = (-1, -(self.source_gap(self._src_key(t), now, t.created) or 0), t.created)     # most overdue source first
            else:
                key = (self.eff_priority(t, now), self._fair_count(t.client, now), t.created)
            if best_key is None or key < best_key:
                best, best_key, bb = t, key, b
        return (best, bb) if best else (None, None)

    # ------------------------------------------------------------------ dispatch loop
    async def _loop(self):
        while True:
            try:
                wake = asyncio.ensure_future(self._wake.wait())
                try:
                    await asyncio.wait({wake}, timeout=1.0)     # not wait_for: on Python 3.10 it can swallow a cancellation
                finally:
                    wake.cancel()
                self._wake.clear()
                self._dispatch()
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("scheduler loop error")

    def _dispatch(self):
        while True:
            now = self.clock()
            t, b = self._pick(now)
            if not t:
                return
            promo = self._promotion(t, now) if t.source else None
            self.queue.remove(t)
            if promo and self.interactive_active(now):        # only counts as a boundary slot when it actually jumped interactive work or its grace period
                t.promoted = promo; self.counters["promoted_" + promo] += 1
                self.promo_log.append([now, None, promo])
                if promo == "suspect":
                    self.src_suspect_promo[self._src_key(t)] = now
            t.state = RUNNING; t.started = now; t.backend_id = b.id
            self.running[t.id] = t
            self.served.setdefault(t.client, deque()).append(now)
            t.started_evt.set()
            self._event("start", t)
            t._atask = asyncio.get_event_loop().create_task(self._execute(t, b))

    async def _execute(self, t: Task, b):
        err, timed_out = None, False
        try:
            inner = asyncio.ensure_future(t.run(t, b))
            try:
                done, _ = await asyncio.wait({inner}, timeout=t.max_exec_s)
            except asyncio.CancelledError:
                inner.cancel(); await asyncio.wait({inner}); raise
            if not done:
                inner.cancel(); await asyncio.wait({inner}); raise asyncio.TimeoutError()
            inner.result()
            t.state = DONE
        except asyncio.TimeoutError:
            timed_out = True; t.cancel_reason = "max_exec_exceeded"
            t.error = {"code": "max_exec_exceeded", "message": f"task exceeded its maximum execution time of {t.max_exec_s:.0f}s"}
        except asyncio.CancelledError:
            if not t.cancel_reason:
                t.cancel_reason = "cancelled"
            t.error = {"code": t.cancel_reason, "message": f"task cancelled: {t.cancel_reason}"}
        except Exception as e:      # runner failures are already normalised by the runner; this is a safety net
            err = e; t.error = {"code": "internal_error", "message": f"{type(e).__name__}: {e}"[:300]}
        finally:
            was_cancel = bool(t.cancel_reason)
            if was_cancel:
                t.state = CANCELLED
                await self._confirm_idle(t, b)
            elif err is not None or t.error:
                t.state = FAILED
            t.finished = self.clock()
            self.running.pop(t.id, None)
            t.run = None
            if t.priority == 0:
                if self.last_p0_end > 0 and t.started is not None:
                    self.p0_gaps.append(max(0.0, t.started - self.last_p0_end))
                self.last_p0_end = t.finished
            if t.promoted:
                for e in reversed(self.promo_log):
                    if e[1] is None and abs(e[0] - t.started) < 1e-6:
                        e[1] = t.finished; break
            if t.source and t.state == DONE and t.meta.get("status") in (None, 200):
                self.src_last_done[self._src_key(t)] = t.finished
            self.counters["completed" if t.state == DONE else "cancelled" if t.state == CANCELLED else "failed"] += 1
            self._event(t.state, t)
            t.done_evt.set()
            if self.on_finish:
                try:
                    self.on_finish(t)
                except Exception:
                    log.exception("on_finish")
            self._wake.set()

    async def _confirm_idle(self, t: Task, b):
        """Hold the scheduling slot until the backend reports that it stopped computing for this task (or the confirmation times out)."""
        t0 = self.clock()
        expected_busy = max(0, sum(1 for x in self.running.values() if x.backend_id == b.id and x is not t))
        confirmed, busy = False, None
        while self.clock() - t0 < self.cancel_confirm:
            try:
                busy = await b.busy_slots()
            except Exception:
                busy = None
            if busy is not None and busy <= expected_busy:
                confirmed = True; break
            await asyncio.sleep(0.05)
        ms = round((self.clock() - t0) * 1000)
        self.counters["cancel_confirmed" if confirmed else "cancel_unconfirmed"] += 1
        rec = {"task_id": t.id, "reason": t.cancel_reason, "backend_confirmed_idle": confirmed, "confirm_ms": ms, "busy_slots_after": busy,
               "exec_s_before_cancel": round(self.clock() - (t.started or t0) - ms / 1000, 3), "ts": time.time()}
        t.meta["cancel_confirmation"] = rec; self.cancel_log.append(rec)
        if not confirmed:
            log.warning("backend did not confirm idle after cancel of %s (%s)", t.id, rec)

    # ------------------------------------------------------------------ introspection
    def _event(self, what, t):
        self.events.append({"ts": time.time(), "event": what, "task_id": t.id, "client": t.client, "priority": f"P{t.priority}", "type": t.task_type})

    def snapshot(self, client=None):
        now = self.clock()
        def row(t):
            d = t.public(); d["eff_priority"] = f"P{self.eff_priority(t, now)}" if t.state == QUEUED else None
            d["held"] = self._held(t, now) if t.state == QUEUED else None
            d["age_s"] = round(now - t.created, 2)
            return d
        q = sorted(self.queue, key=lambda t: (self.eff_priority(t, now), t.created))
        sel = (lambda t: client is None or t.client == client)
        return {"running": [row(t) for t in self.running.values() if sel(t)], "queued": [row(t) for t in q if sel(t)],
                "queue_length": len(self.queue), "running_count": len(self.running), "max_queue": self.max_queue,
                "background_paused": self.background_paused(), "interactive_active": self.interactive_active(now),
                "mode": self.mode, "effective_grace_s": self.eff_grace(), "budget_used_s": round(self._budget_used(now), 2),
                "sources": {f"{k[0]}/{k[1]}": {"since_last_analysis_s": round(self.source_gap(k, now), 1)} for k in self.src_first},
                "counters": dict(self.counters)}
