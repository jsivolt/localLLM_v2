"""Phase O2/O4 scheduler tests: operating modes, boundary slots, observation-gap promotion, budget, TTL safety (fake backend, no GPU)."""
import asyncio
import pytest
from inference_gateway.config import Config
from inference_gateway.scheduler import Scheduler, Task, DONE, EXPIRED
from test_scheduler import FB, FR, make, mk, sub

pytestmark = pytest.mark.asyncio


def frame(s, source="cam1", client="cam", dur=0.1, ttl=5.0, prio=2, suspect=False, out=None, name=None):
    t = mk(s, client=client, prio=prio, dur=dur, name=name or f"f-{source}", cls="camera", source=source, ttl_s=ttl, out=out)
    t.suspect = suspect
    return t


def sched(mode="agent", **kw):
    modes = kw.pop("modes", {})
    s, b = make(mode=mode, modes=modes, **kw)
    s.cfg["clients"]["cam"] = {"class": "camera"}
    return s, b


async def feed_p0(s, n, dur=0.1, gap=0.02, out=None):
    for i in range(n):
        await sub(s, mk(s, client="a" if i % 2 else "b", prio=0, dur=dur, name=f"p0-{i}", out=out))
        await asyncio.sleep(gap)


async def test_agent_mode_without_gap_promotion_reproduces_phase_n_hold():
    s, b = sched("agent", interactive_grace_s=5, modes={"agent": {"max_gap_s": None}})
    order = []
    f = await sub(s, frame(s, out=order, ttl=0.8))
    feeder = asyncio.create_task(feed_p0(s, 14, out=order))
    await asyncio.wait_for(f.done_evt.wait(), 6)
    assert f.state == EXPIRED and "f-cam1" not in order          # held behind P0 work until its TTL ran out
    await feeder; await s.stop()


async def test_overdue_source_takes_a_boundary_slot_without_preemption():
    s, b = sched("agent", interactive_grace_s=5, modes={"agent": {"max_gap_s": 0.3, "budget_frac": 1.0, "budget_window_s": 60, "p0_wait_cap_s": 5}})
    order = []
    feeder = asyncio.create_task(feed_p0(s, 20, dur=0.12, out=order))
    await asyncio.sleep(0.5)
    f = await sub(s, frame(s, out=order, ttl=5))
    await asyncio.wait_for(f.done_evt.wait(), 6)
    assert f.state == DONE and f.promoted == "overdue"
    i = order.index("f-cam1")
    assert 0 < i < len(order), order
    assert any(t.priority == 0 for t in s.queue) or feeder.done() is False   # it jumped while interactive work was still queued
    assert s.counters["promoted_overdue"] == 1
    await feeder; await s.stop()


async def test_recent_analysis_blocks_promotion_until_gap_is_reached():
    s, b = sched("agent", interactive_grace_s=5, modes={"agent": {"max_gap_s": 1.5, "budget_frac": 1.0, "budget_window_s": 60}})
    order = []
    f1 = await sub(s, frame(s, out=order, name="first"))                      # runs at once (nothing else active) -> source observed now
    await asyncio.wait_for(f1.done_evt.wait(), 3)
    feeder = asyncio.create_task(feed_p0(s, 20, dur=0.12, out=order))
    await asyncio.sleep(0.2)
    f2 = await sub(s, frame(s, out=order, name="second", ttl=10))
    await asyncio.sleep(0.8)
    assert f2.state == "queued"                                               # gap (~1 s) < max_gap_s
    await asyncio.wait_for(f2.done_evt.wait(), 6)
    assert f2.promoted == "overdue" and f2.started - f1.finished >= 1.4
    await feeder; await s.stop()


async def test_budget_limits_boundary_slots():
    s, b = sched("agent", interactive_grace_s=5, modes={"agent": {"max_gap_s": 0.1, "budget_frac": 0.05, "budget_window_s": 20, "p0_wait_cap_s": 5}})   # budget = 1.0 s per 20 s
    feeder = asyncio.create_task(feed_p0(s, 40, dur=0.12))
    await asyncio.sleep(0.3)
    done = []
    for i in range(5):
        t = await sub(s, frame(s, dur=0.6, ttl=0.9, name=f"f{i}"))
        done.append(t); await asyncio.sleep(1.0)
    await asyncio.gather(*[t.done_evt.wait() for t in done])
    promoted = [t for t in done if t.promoted]
    assert 1 <= len(promoted) <= 2, [(t.state, t.promoted) for t in done]     # 0.6 s each against a 1.0 s budget
    await feeder; await s.stop()


async def test_stale_frame_is_never_sent_even_when_its_source_is_overdue():
    s, b = sched("balanced", interactive_grace_s=5, modes={"balanced": {"max_gap_s": 0.05, "budget_frac": 0.0, "budget_window_s": 60}})   # budget 0: promotion impossible
    order = []
    feeder = asyncio.create_task(feed_p0(s, 14, dur=0.1, out=order))
    f = await sub(s, frame(s, ttl=0.4, out=order))
    await asyncio.wait_for(f.done_evt.wait(), 5)
    assert f.state == EXPIRED and f.started is None and "f-cam1" not in order
    await feeder; await s.stop()


async def test_p0_that_already_waited_long_is_not_delayed_further():
    s, b = sched("balanced", interactive_grace_s=5, modes={"balanced": {"max_gap_s": 0.05, "budget_frac": 1.0, "budget_window_s": 60, "p0_wait_cap_s": 0.15, "defer_p0_queue": 50}})
    blocker = await sub(s, mk(s, prio=0, dur=0.6, name="long"))
    await asyncio.sleep(0.05)
    waiting = await sub(s, mk(s, prio=0, dur=0.05, name="waiting"))
    await asyncio.sleep(0.3)                                                  # the queued P0 request has now waited > p0_wait_cap_s
    f = await sub(s, frame(s, ttl=3))
    await asyncio.wait_for(waiting.done_evt.wait(), 3)
    assert f.state == "queued" and f.promoted is None                         # frame waits behind the already-delayed request
    await s.stop()


async def test_suspect_frame_promotes_with_cooldown():
    s, b = sched("agent", interactive_grace_s=5, modes={"agent": {"max_gap_s": None, "suspect_cooldown_s": 0.8}})
    order = []
    feeder = asyncio.create_task(feed_p0(s, 25, dur=0.12, out=order))
    await asyncio.sleep(0.3)
    a = await sub(s, frame(s, prio=1, suspect=True, ttl=5, name="s1", out=order))
    await asyncio.wait_for(a.done_evt.wait(), 3)
    assert a.promoted == "suspect"
    b2 = await sub(s, frame(s, prio=1, suspect=True, ttl=5, name="s2", out=order))
    await asyncio.sleep(0.4)
    assert b2.state == "queued"                                               # cooldown: a second suspect frame of the same source waits
    await asyncio.wait_for(b2.done_evt.wait(), 5)
    assert b2.started - a.started >= 0.75
    await feeder; await s.stop()


async def test_vision_mode_has_zero_grace_and_balanced_inherits_base_grace():
    sv, _ = sched("vision", interactive_grace_s=9)
    sb, _ = sched("balanced", interactive_grace_s=9)
    assert sv.eff_grace() == 0.0 and sb.eff_grace() == 9.0
    sv.set_mode("agent"); assert sv.eff_grace() == 9.0
    with pytest.raises(KeyError):
        sv.set_mode("nope")
    with pytest.raises(ValueError):
        make(mode="nope")
    await sv.stop(); await sb.stop()


async def test_source_gap_tracking():
    s, b = sched("agent")
    f = await sub(s, frame(s, dur=0.05))
    await asyncio.wait_for(f.done_evt.wait(), 3)
    key = ("cam", "cam1")
    assert s.src_last_done[key] == f.finished
    await asyncio.sleep(0.2)
    assert 0.15 <= s.source_gap(key, s.clock()) <= 0.6
    assert "cam/cam1" in s.snapshot()["sources"]
    await s.stop()
