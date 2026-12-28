import time
import pytest
from inference_gateway.config import Config
from inference_gateway.resource_manager import ResourceManager
from inference_gateway.gpu_monitor import GpuMonitor


class FakeMon:
    def __init__(self, gpus, xid=None):
        self.snap = {"gpus": gpus, "xid": {"last": xid or []}}
    def last(self): return self.snap


class B:
    id = "b"; healthy = True; last_error = None
class Reg: backends = [B()]


def gpu(i, free=4000, temp=60):
    return {"index": i, "mem_free_mib": free, "temp_c": temp}


def rm(gpus, xid=None):
    cfg = Config.load()
    r = ResourceManager(cfg, FakeMon(gpus, xid), Reg())
    return r


def names(r): return {c["condition"] for c in r.conditions()}


def test_healthy_admits_everything():
    r = rm([gpu(0), gpu(1), gpu(2)])
    assert r.status()["healthy"] and r.admit(0)[0] and r.admit(3)[0]


def test_low_vram_warning_pauses_background_but_not_interactive():
    r = rm([gpu(0, 1000), gpu(1), gpu(2)])
    assert "low_vram" in names(r)
    assert r.admit(3) == (False, "low_vram") and r.admit(2)[0] is False
    assert r.admit(0)[0] and r.admit(1)[0]


def test_critical_low_vram_is_unhealthy():
    r = rm([gpu(0, 300), gpu(1), gpu(2)])
    assert not r.status()["healthy"]


def test_thermal_thresholds():
    r = rm([gpu(0, temp=82), gpu(1), gpu(2)])
    assert "thermal_warning" in names(r) and r.admit(2)[0]          # warning only
    r = rm([gpu(0, temp=90), gpu(1), gpu(2)])
    assert r.admit(2) == (False, "thermal") and r.admit(0)[0]


def test_oom_marker_detection_and_expiry():
    r = rm([gpu(0), gpu(1), gpu(2)])
    assert r.note_backend_error(500, "CUDA error: out of memory") is True
    assert r.note_backend_error(400, "invalid json") is False
    assert r.admit(3) == (False, "oom") and r.admit(0)[0]
    r.oom_events[-1]["ts"] -= 61
    assert "oom" not in names(r) and r.admit(3)[0]


def test_recent_xid_pauses_background():
    r = rm([gpu(0), gpu(1), gpu(2)], xid=[{"ts": time.time(), "xid": 79}])
    assert r.admit(2) == (False, "xid")
    r = rm([gpu(0), gpu(1), gpu(2)], xid=[{"ts": time.time() - 3600, "xid": 79}])
    assert r.admit(2)[0]


def test_unhealthy_backend_refuses_all():
    r = rm([gpu(0), gpu(1), gpu(2)])
    r.registry.backends[0].healthy = False
    try:
        assert r.admit(0) == (False, "backend_unhealthy")
    finally:
        r.registry.backends[0].healthy = True


def test_idle_gpu_does_not_imply_room_for_a_second_model():
    # low utilisation must not change any admission decision: there is no second-model admission path at all
    g = [dict(gpu(i, 1500), util_gpu_pct=0) for i in range(3)]
    r = rm(g)
    assert not hasattr(r, "can_load_model") and r.status()["background_pause_reason"] is None


def test_live_nvml_reports_all_gpus_readonly():
    m = GpuMonitor()
    if m.mode != "nvml":
        pytest.skip("NVML not available")
    s = m.sample()
    assert len(s["gpus"]) >= 1
    for g in s["gpus"]:
        for k in ("uuid", "mem_total_mib", "mem_free_mib", "util_gpu_pct", "temp_c", "power_w", "sm_clock_mhz", "pcie_rx_kbps", "pcie_tx_kbps", "processes"):
            assert k in g
    m.stop()
