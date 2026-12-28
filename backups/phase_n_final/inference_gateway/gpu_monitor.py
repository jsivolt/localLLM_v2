"""GPU monitor: NVML first, nvidia-smi fallback. Read-only: never changes power limits / clocks and never resets a GPU."""
import logging, subprocess, threading, time, re, shutil
from collections import deque

log = logging.getLogger("gateway.gpu")
try:
    import pynvml as nv
except Exception:       # pragma: no cover
    nv = None


class GpuMonitor:
    def __init__(self, cfg=None, poll_s=2.0):
        self.poll_s = poll_s
        self.mode = "none"
        self.handles = []
        self.xid_set = None
        self.xid_events = deque(maxlen=100)
        self.kernel_xid_seen = 0
        self._lock = threading.Lock()
        self._last = {"ts": 0, "gpus": []}
        self._stop = threading.Event()
        self._thread = None
        self.mem_temp_supported = None
        self.last_xid_check = 0.0
        self.xid_poll_s = float((cfg or {}).get("resources", {}).get("xid_poll_s", 30)) if cfg else 30.0
        self._init()

    def _init(self):
        if nv is not None:
            try:
                nv.nvmlInit()
                n = nv.nvmlDeviceGetCount()
                self.handles = [nv.nvmlDeviceGetHandleByIndex(i) for i in range(n)]
                self.mode = "nvml"
                try:
                    self.xid_set = nv.nvmlEventSetCreate()
                    for h in self.handles:
                        nv.nvmlDeviceRegisterEvents(h, nv.nvmlEventTypeXidCriticalError, self.xid_set)
                except Exception as e:
                    log.info("NVML Xid events unavailable (%s); falling back to kernel log", type(e).__name__)
                    self.xid_set = None
                return
            except Exception as e:
                log.warning("NVML init failed (%s); using nvidia-smi", type(e).__name__)
        if shutil.which("nvidia-smi"):
            self.mode = "nvidia-smi"

    @staticmethod
    def _s(v):
        return v.decode() if isinstance(v, bytes) else v

    def _sample_nvml(self):
        out = []
        for i, h in enumerate(self.handles):
            g = {"index": i}
            def tr(key, fn, default=None):
                try:
                    g[key] = fn()
                except Exception:
                    g[key] = default
            tr("uuid", lambda: self._s(nv.nvmlDeviceGetUUID(h)))
            tr("name", lambda: self._s(nv.nvmlDeviceGetName(h)))
            tr("pci_bus", lambda: self._s(nv.nvmlDeviceGetPciInfo(h).busId))
            try:
                m = nv.nvmlDeviceGetMemoryInfo(h)
                g["mem_total_mib"] = m.total // 2**20; g["mem_used_mib"] = m.used // 2**20; g["mem_free_mib"] = m.free // 2**20
            except Exception:
                g["mem_total_mib"] = g["mem_used_mib"] = g["mem_free_mib"] = None
            try:
                u = nv.nvmlDeviceGetUtilizationRates(h); g["util_gpu_pct"] = u.gpu; g["util_mem_pct"] = u.memory
            except Exception:
                g["util_gpu_pct"] = g["util_mem_pct"] = None
            tr("temp_c", lambda: nv.nvmlDeviceGetTemperature(h, nv.NVML_TEMPERATURE_GPU))
            tr("power_w", lambda: round(nv.nvmlDeviceGetPowerUsage(h) / 1000.0, 1))
            tr("power_limit_w", lambda: round(nv.nvmlDeviceGetEnforcedPowerLimit(h) / 1000.0, 1))
            tr("sm_clock_mhz", lambda: nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_SM))
            tr("mem_clock_mhz", lambda: nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_MEM))
            tr("pcie_rx_kbps", lambda: nv.nvmlDeviceGetPcieThroughput(h, nv.NVML_PCIE_UTIL_RX_BYTES))
            tr("pcie_tx_kbps", lambda: nv.nvmlDeviceGetPcieThroughput(h, nv.NVML_PCIE_UTIL_TX_BYTES))
            tr("pcie_gen", lambda: nv.nvmlDeviceGetCurrPcieLinkGeneration(h))
            tr("pcie_width", lambda: nv.nvmlDeviceGetCurrPcieLinkWidth(h))
            tr("throttle_reasons", lambda: int(nv.nvmlDeviceGetCurrentClocksThrottleReasons(h)))
            # memory temperature is not exposed on GeForce RTX 3060 (NVML InvalidArgument) - reported as null, not guessed
            g["mem_temp_c"] = None
            try:
                procs = nv.nvmlDeviceGetComputeRunningProcesses(h)
                g["processes"] = [{"pid": p.pid, "mem_mib": (p.usedGpuMemory or 0) // 2**20 if p.usedGpuMemory is not None else None} for p in procs]
            except Exception:
                g["processes"] = []
            out.append(g)
        return out

    def _sample_smi(self):
        q = "index,uuid,name,pci.bus_id,memory.total,memory.used,memory.free,utilization.gpu,utilization.memory,temperature.gpu,power.draw,clocks.sm,clocks.mem,pcie.link.gen.current,pcie.link.width.current"
        r = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10)
        out = []
        def f(x, cast=float):
            try:
                return cast(x)
            except Exception:
                return None
        for line in r.stdout.strip().splitlines():
            p = [x.strip() for x in line.split(",")]
            if len(p) < 15:
                continue
            out.append({"index": int(p[0]), "uuid": p[1], "name": p[2], "pci_bus": p[3], "mem_total_mib": f(p[4], int), "mem_used_mib": f(p[5], int),
                        "mem_free_mib": f(p[6], int), "util_gpu_pct": f(p[7], int), "util_mem_pct": f(p[8], int), "temp_c": f(p[9], int), "power_w": f(p[10]),
                        "sm_clock_mhz": f(p[11], int), "mem_clock_mhz": f(p[12], int), "pcie_gen": f(p[13], int), "pcie_width": f(p[14], int),
                        "pcie_rx_kbps": None, "pcie_tx_kbps": None, "mem_temp_c": None, "processes": [], "throttle_reasons": None, "power_limit_w": None})
        return out

    def sample(self):
        try:
            gpus = self._sample_nvml() if self.mode == "nvml" else self._sample_smi() if self.mode == "nvidia-smi" else []
        except Exception as e:
            log.warning("GPU sample failed: %s", type(e).__name__)
            gpus = []
        snap = {"ts": time.time(), "mode": self.mode, "gpus": gpus, "xid": self.xid_summary()}
        with self._lock:
            self._last = snap
        return snap

    def last(self):
        with self._lock:
            return self._last

    # ---- Xid errors: NVML event set (critical Xids) + kernel log scan when readable
    def poll_xid(self):
        new = []
        if self.xid_set is not None:
            while True:
                try:
                    ev = nv.nvmlEventSetWait_v2(self.xid_set, 0)
                except Exception:
                    break
                try:
                    idx = self.handles.index(ev.device)
                except Exception:
                    idx = None
                rec = {"ts": time.time(), "gpu": idx, "xid": int(getattr(ev, "eventData", 0)), "source": "nvml"}
                self.xid_events.append(rec); new.append(rec)
        now = time.time()
        if now - self.last_xid_check >= self.xid_poll_s:
            self.last_xid_check = now
            for line in self._kernel_xid_lines():
                key = hash(line)
                if getattr(self, "_seen", None) is None:
                    self._seen = set()
                if key in self._seen:
                    continue
                self._seen.add(key)
                m = re.search(r"Xid \(PCI:([0-9a-fA-F:.]+)\): (\d+)", line)
                rec = {"ts": now, "gpu_pci": m.group(1) if m else None, "xid": int(m.group(2)) if m else None, "source": "kernel_log"}
                self.xid_events.append(rec); new.append(rec)
        return new

    def _kernel_xid_lines(self):
        try:
            r = subprocess.run(["journalctl", "-k", "--since", "-15min", "--no-pager", "-o", "cat", "-g", "NVRM: Xid"], capture_output=True, text=True, timeout=5)
            return [l for l in r.stdout.splitlines() if "Xid" in l]
        except Exception:
            return []

    def xid_summary(self):
        return {"count": len(self.xid_events), "last": list(self.xid_events)[-3:]}

    # ---- background sampler
    def start(self):
        if self._thread:
            return
        self._thread = threading.Thread(target=self._run, daemon=True, name="gpu-monitor")
        self._thread.start()

    def _run(self):
        while not self._stop.is_set():
            self.sample()
            try:
                self.poll_xid()
            except Exception:
                pass
            self._stop.wait(self.poll_s)

    def stop(self):
        self._stop.set()
