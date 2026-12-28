"""Scheduler unit tests (pure asyncio, fake backend/registry, no GPU and no model)."""
import asyncio, time
import pytest
from inference_gateway.config import Config
from inference_gateway.scheduler import (AdmissionError, Scheduler, Task, DONE, CANCELLED, EXPIRED, FAILED, QUEUED, RUNNING)

pytestmark = pytest.mark.asyncio


class FB:
    id = "fb"
    def __init__(self, slots=1):
        self.slots = slots; self.healthy = True; self.caps = {"text", "vision", "video"}; self.busy = 0; self.stuck = False
    async def busy_slots(self):
        return 1 if self.stuck else self.busy


class FR:
    def __init__(self, b): self.b = b; self.backends = [b]
    def select(self, task, running):
        n = sum(1 for t in running.values() if t.backend_id == self.b.id)
        return self.b if n < self.b.slots and task.needs <= self.b.caps else None


def make(slots=1, **sched):
    cfg = Config.load(path="/nonexistent", overrides={"scheduler": sched, "clients": {"a": {"class": "coding_agent"}, "b": {"class": "coding_agent"}}})
    b = FB(slots); s = Scheduler(cfg, FR(b)); s.start()
    return s, b


def mk(s, client="a", prio=0, dur=0.05, name=None, cls="coding_agent", out=None, **kw):
    t = Task(id=s.new_task_id(), client=client, cls=cls, kind="interactive", priority=prio, **kw)
    async def run(task, backend):
        b = backend; b.busy += 1
        try:
            if out is not None: out.append(name or task.id)
            await asyncio.sleep(dur)
        finally:
            b.busy -= 1
    t.run = run
    return t


async def sub(s, t, **kw):
    kw.setdefault("rpm", 10**6); kw.setdefault("max_queued", 100)
    return s.submit(t, **kw)


async def test_priority_order_and_fifo():
    s, b = make()
    order = []
    blocker = await sub(s, mk(s, dur=0.2, name="blocker", out=order))
    await asyncio.sleep(0.05)
    ts = [await sub(s, mk(s, prio=p, name=n, out=order, cls="camera" if p else "coding_agent")) for n, p in [("p2a", 2), ("p0a", 0), ("p1a", 1), ("p0b", 0), ("p2b", 2)]]
    s.interactive_active = lambda now: False        # isolate pure ordering from the background hold
    s.grace = 0
    await asyncio.wait_for(asyncio.gather(*[t.done_evt.wait() for t in ts]), 5)
    assert order == ["blocker", "p0a", "p0b", "p1a", "p2a", "p2b"]
    await asyncio.wait_for(s.stop(), 5)


async def test_non_preemptive_running_task_finishes():
    s, b = make()
    bg = await sub(s, mk(s, prio=3, dur=0.4, name="bg", cls="batch"))
    await asyncio.sleep(0.1)
    hi = await sub(s, mk(s, prio=0, dur=0.05, name="hi"))
    await asyncio.wait_for(bg.done_evt.wait(), 8)
    assert bg.state == DONE and bg.finished <= (hi.started or 1e18)       # was never interrupted; interactive task started only after
    await asyncio.wait_for(hi.done_evt.wait(), 8); assert hi.state == DONE
    await asyncio.wait_for(s.stop(), 5)


async def test_background_held_while_interactive_active_then_runs():
    s, b = make(interactive_grace_s=0.3)
    order = []
    p0 = await sub(s, mk(s, prio=0, dur=0.3, name="p0", out=order))
    await asyncio.sleep(0.05)
    p2 = await sub(s, mk(s, prio=2, dur=0.05, name="p2", out=order, cls="camera"))
    p0b = await sub(s, mk(s, prio=0, dur=0.1, name="p0b", out=order))
    await asyncio.wait_for(asyncio.gather(p0.done_evt.wait(), p2.done_evt.wait(), p0b.done_evt.wait()), 8)
    assert order == ["p0", "p0b", "p2"]
    assert p2.started - p0b.finished >= 0.25        # grace period honoured
    await asyncio.wait_for(s.stop(), 5)


async def test_aging_promotes_background_but_never_to_p0():
    s, b = make(aging_s={"2": 0.05, "3": 0.05}, aging_floor=1)
    t = mk(s, prio=3, cls="batch"); t.created = time.monotonic() - 100
    assert s.eff_priority(t, time.monotonic()) == 1
    await asyncio.wait_for(s.stop(), 5)


async def test_starvation_threshold_lets_old_background_run_during_steady_interactive_load():
    s, b = make(interactive_grace_s=5, starvation_s=0.5, aging_s={"2": 1000, "3": 1000})
    order = []
    bg = await sub(s, mk(s, prio=2, dur=0.05, name="bg", out=order, cls="camera"))
    for i in range(6):          # steady stream of short interactive tasks, one queued at a time
        await sub(s, mk(s, prio=0, dur=0.12, name=f"i{i}", out=order))
        await asyncio.sleep(0.1)
    await asyncio.wait_for(bg.done_evt.wait(), 5)
    assert bg.state == DONE
    await asyncio.wait_for(s.stop(), 5)


async def test_latest_frame_wins_does_not_bypass_per_client_queue_limit_for_new_sources():
    s, b = make()
    s.cfg["clients"]["cam"] = {"class": "camera"}
    await sub(s, mk(s, dur=1.0)); await asyncio.sleep(0.05)               # occupy the single slot
    def frame(src):
        t = mk(s, client="cam", prio=2, cls="camera", source=src, ttl_s=60); return t
    for i in range(4):
        s.submit(frame(f"s{i}"), rpm=10**6, max_queued=4)
    with pytest.raises(AdmissionError) as e:
        s.submit(frame("s4"), rpm=10**6, max_queued=4)                    # 5th distinct source -> rejected
    assert e.value.code == "client_queue_limit"
    s.submit(frame("s0"), rpm=10**6, max_queued=4)                         # same source replaces the queued frame
    assert sum(1 for t in s.queue if t.client == "cam") == 4
    await s.stop()


async def test_starved_p3_task_runs_even_when_p0_is_always_queued():
    s, b = make(interactive_grace_s=5, starvation_s=0.3, aging_s={"2": 1000, "3": 1000})     # P3 is released after 2 * 0.3 s
    order = []
    bg = await sub(s, mk(s, prio=3, dur=0.05, name="video", out=order, cls="batch", ttl_s=60))
    async def feeder():
        for i in range(14):                    # two interactive tasks are always queued/running (two coding agents)
            await sub(s, mk(s, client="a" if i % 2 else "b", prio=0, dur=0.1, name=f"i{i}", out=order))
            await asyncio.sleep(0.08)
    f = asyncio.create_task(feeder())
    await asyncio.wait_for(bg.done_evt.wait(), 6)
    assert bg.state == DONE
    assert order.index("video") >= 3, order    # first held behind interactive work (P3 threshold = 0.6 s) ...
    assert len(s.queue) > 0                    # ... then served while P0 work is still waiting
    await f
    await asyncio.wait_for(s.stop(), 8)


async def test_queue_full_rate_limit_and_per_client_limit():
    s, b = make(max_queue=2)
    await sub(s, mk(s, dur=0.5)); await asyncio.sleep(0.05)
    await sub(s, mk(s)); await sub(s, mk(s, client="b"))
    with pytest.raises(AdmissionError) as e:
        await sub(s, mk(s, prio=2, cls="camera"))
    assert e.value.status == 429 and e.value.code == "queue_full" and e.value.retry_after
    s2, _ = make()
    with pytest.raises(AdmissionError) as e:
        for _ in range(100):
            s2.submit(mk(s2), rpm=60, max_queued=1000)
    assert e.value.code == "rate_limit_exceeded"
    s3, _ = make()
    await sub(s3, mk(s3, dur=0.5)); await asyncio.sleep(0.05)
    await sub(s3, mk(s3), max_queued=1)
    with pytest.raises(AdmissionError) as e:
        await sub(s3, mk(s3), max_queued=1)
    assert e.value.code == "client_queue_limit"
    for x in (s, s2, s3): await x.stop()


async def test_ttl_expires_stale_tasks_in_queue():
    s, b = make()
    await sub(s, mk(s, dur=0.6)); await asyncio.sleep(0.05)
    stale = await sub(s, mk(s, ttl_s=0.2))
    await asyncio.wait_for(stale.done_evt.wait(), 3)
    assert stale.state == EXPIRED and stale.error["code"] == "stale_task" and stale.started is None
    await asyncio.wait_for(s.stop(), 5)


async def test_duplicate_detection_and_latest_wins():
    s, b = make()
    await sub(s, mk(s, dur=0.5), ); await asyncio.sleep(0.05)
    d1 = await sub(s, mk(s, cls="camera", prio=2, dedupe_key="X"))
    with pytest.raises(AdmissionError) as e:
        await sub(s, mk(s, cls="camera", prio=2, dedupe_key="X"))
    assert e.value.code == "duplicate_task"
    f1 = await sub(s, mk(s, cls="camera", prio=2, source="cam1"))
    f2 = await sub(s, mk(s, cls="camera", prio=2, source="cam1"))
    assert f1.state == CANCELLED and f1.cancel_reason == "superseded" and f2.state == QUEUED
    assert sum(1 for t in s.queue if t.source == "cam1") == 1
    await asyncio.wait_for(s.stop(), 5)


async def test_max_exec_time_cancels_and_frees_slot():
    s, b = make()
    slow = await sub(s, mk(s, prio=3, dur=10, cls="batch", max_exec_s=0.3))
    await asyncio.sleep(0.1); assert slow.state == RUNNING
    nxt = await sub(s, mk(s, prio=0, dur=0.05))
    await asyncio.wait_for(nxt.done_evt.wait(), 5)
    assert slow.state == CANCELLED and slow.error["code"] == "max_exec_exceeded" and nxt.state == DONE
    assert slow.meta["cancel_confirmation"]["backend_confirmed_idle"]
    await asyncio.wait_for(s.stop(), 5)


async def test_cancel_running_waits_for_backend_confirmation_before_releasing_slot():
    s, b = make(cancel_confirm_s=2.0)
    long = await sub(s, mk(s, dur=10, name="long")); await asyncio.sleep(0.1)
    nxt = await sub(s, mk(s, dur=0.05, name="next"))
    b.stuck = True                                          # backend keeps 'computing' after cancel
    assert s.cancel(long.id)
    await asyncio.sleep(0.5)
    assert nxt.state == QUEUED, "slot must not be released while the backend is still busy"
    b.stuck = False
    await asyncio.wait_for(nxt.done_evt.wait(), 5)
    c = long.meta["cancel_confirmation"]
    assert long.state == CANCELLED and c["backend_confirmed_idle"] and nxt.state == DONE
    await asyncio.wait_for(s.stop(), 5)


async def test_cancel_unconfirmed_is_reported_after_timeout():
    s, b = make(cancel_confirm_s=0.4)
    long = await sub(s, mk(s, dur=10)); await asyncio.sleep(0.1)
    b.stuck = True; s.cancel(long.id)
    await asyncio.wait_for(long.done_evt.wait(), 3)
    assert long.meta["cancel_confirmation"]["backend_confirmed_idle"] is False and s.counters["cancel_unconfirmed"] == 1
    await asyncio.wait_for(s.stop(), 5)


async def test_cancel_queued_task():
    s, b = make()
    await sub(s, mk(s, dur=0.5)); await asyncio.sleep(0.05)
    q = await sub(s, mk(s)); assert s.cancel(q.id) and q.state == CANCELLED and q not in s.queue
    await asyncio.wait_for(s.stop(), 5)


async def test_fair_scheduling_between_clients_same_priority():
    s, b = make()
    order = []
    await sub(s, mk(s, dur=0.2, name="blk", client="a", out=order)); await asyncio.sleep(0.05)
    ts = [await sub(s, mk(s, client="a", name=f"a{i}", out=order, dur=0.02)) for i in range(3)]
    ts += [await sub(s, mk(s, client="b", name=f"b{i}", out=order, dur=0.02)) for i in range(3)]
    await asyncio.wait_for(asyncio.gather(*[t.done_evt.wait() for t in ts]), 8)
    assert order[1:3] != ["a0", "a1"] and "b0" in order[1:3], order     # client b (nothing recently served) is not stuck behind a's whole backlog
    await asyncio.wait_for(s.stop(), 5)


async def test_manual_pause_rejects_and_holds_background():
    s, b = make()
    s.manual_pause = True
    with pytest.raises(AdmissionError) as e:
        await sub(s, mk(s, prio=2, cls="camera"))
    assert e.value.code == "background_paused"
    hi = await sub(s, mk(s, prio=0)); await asyncio.wait_for(hi.done_evt.wait(), 3); assert hi.state == DONE
    await asyncio.wait_for(s.stop(), 5)


async def test_two_slots_run_in_parallel():
    s, b = make(slots=2)
    t1 = await sub(s, mk(s, dur=0.3)); t2 = await sub(s, mk(s, client="b", dur=0.3))
    await asyncio.wait_for(asyncio.gather(t1.done_evt.wait(), t2.done_evt.wait()), 8)
    assert abs(t1.started - t2.started) < 0.1
    await asyncio.wait_for(s.stop(), 5)


async def test_kv_pool_admission_never_overcommits_unified_kv_pool():
    from inference_gateway.backend import BackendRegistry
    cfg = Config.load(path="/nonexistent", overrides={"backends": [{"id": "x", "url": "http://127.0.0.1:1", "slots": 2, "kv_pool_tokens": 100000, "capabilities": ["text"]}]})
    reg = BackendRegistry(cfg); b = reg.backends[0]; b.healthy = True
    def task(tokens):
        return Task(id=f"t{tokens}", client="a", cls="coding_agent", kind="interactive", priority=0, est_tokens=tokens, max_tokens=100, needs=frozenset({"text"}))
    big, small, huge = task(70000), task(20000), task(40000)
    assert reg.select(big, {}) is b                                   # idle backend always accepts one request
    big.backend_id = "x"
    assert reg.select(small, {big.id: big}) is b                      # 70100 + 20100 fits the pool
    assert reg.select(huge, {big.id: big}) is None                    # 70100 + 40100 would overcommit -> waits


def test_motion_gate_does_not_refresh_while_first_frame_is_still_queued():
    import io
    from PIL import Image
    from inference_gateway.vision_scheduler import VisionScheduler
    cfg = Config.load(path="/nonexistent")
    vs = VisionScheduler(cfg)
    buf = io.BytesIO(); Image.new("RGB", (64, 36), (10, 10, 10)).save(buf, "PNG"); raw = buf.getvalue()
    key = ("cam", "front")
    assert vs.gate(key, raw)[:2] == (True, "first_frame_or_forced")
    assert vs.gate(key, raw)[:2] == (False, "no_motion")          # analysis has not finished yet: identical frame must still be skipped
