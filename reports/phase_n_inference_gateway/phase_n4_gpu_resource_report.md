# Phase N4 — GPU Resource Manager

Code: `inference_gateway/gpu_monitor.py` (collector), `resource_manager.py` (conditions + admission). **Read-only**: no power-limit change, no clocks, no GPU reset.

## 1. Collected per GPU (NVML primary, `nvidia-smi` fallback)
UUID, PCI bus, name, utilisation (GPU/mem), memory total/used/free, temperature, **memory temperature** (RTX 3060: not exposed → reported as `null`), power draw/limit, SM/mem clock, PCIe gen/width, PCIe RX/TX KB/s (NVML throughput counter), throttle reasons, running GPU processes (pid + MiB), Xid errors (NVML Xid event set + kernel log `journalctl -k`; `dmesg` is not permitted for this user). Polled every 2 s; exposed via `/api/gpu`, `/api/status`, `/metrics` (Prometheus) and the dashboard.

## 2. Conditions and admission control
| Condition | Trigger | Effect |
|---|---|---|
| `thermal_warning` | any GPU ≥ 80 °C | reported only |
| `thermal` (critical) | ≥ 88 °C | pause background (P2/P3) |
| `low_vram` | free < 1200 MiB (warning) / < 600 MiB (critical) | pause background |
| `backend_unhealthy` | `/health` fails | refuse all (503), pause background |
| `oom` | upstream error text matches OOM/CUDA markers | pause background for 60 s; interactive work still admitted |
| `xid` | any Xid in last 10 min | pause background |
Interactive (P0/P1) requests are refused only when no healthy backend exists. The Gateway never loads models, and there is **no code path that infers "room for a second model" from low utilisation** (tested). Resume is automatic when the condition clears; manual pause/resume via the admin endpoint.

## 3. Tests
* `test_resource_manager.py`: **9/9 pass** (healthy admits all; low-VRAM warning/critical; thermal warn vs pause; OOM marker detection + 60 s expiry; recent vs old Xid; unhealthy backend; idle-GPU ≠ capacity; live NVML field check on the real 3 GPUs).
* e2e: OOM error from backend pauses background but not interactive; backend down → 503, recovers.

## 4. Live telemetry during real inference (unified server, 27,926-token prefill + 300-token generation, MTP-2) — `tools/n4_gpu_live.py`
Request: TTFT 12.4 s (≈2250 tok/s prefill), TG 69.3 tok/s. Sampler errors 0, conditions raised 0, Xid count 0 (kernel log also empty).

| GPU | PCIe link under load | util avg prefill / decode | max power | max temp | max PCIe RX (prefill) |
|---|---|---|---:|---:|---:|
| GPU0 (17:00.0) | Gen3 ×16 | 52 % / 49 % | 112 W | 62 °C | 47 MB/s |
| GPU1 (65:00.0) | Gen3 ×16 | 47 % / 13 % | 93 W | 59 °C | 889 MB/s |
| GPU2 (B3:00.0) | Gen3 ×8 | 48 % / 23 % | 114 W | 53 °C | 373 MB/s |

(idle: Gen1 link by ASPM, 10–22 W.) Max PCIe throughput is well below Gen3 ×8 (~7.9 GB/s) → the PCIe bus is not saturated by layer split. Per-GPU utilisation of ~50 % in prefill and 13–49 % in decode is the expected signature of layer-split pipelining (GPUs wait for each other); it is **not** evidence that another model could be loaded.

## 5. Notes
* VRAM figures from the monitor include ~375 MiB driver-reserved memory per GPU, so they read ~375 MiB higher than `nvidia-smi` (conservative for headroom). Free at steady state (128K, MTP-2, vision): GPU0 1659 / GPU1 3346 / GPU2 1613 MiB > 1200 MiB background threshold, so background work is admitted.
* Power/thermal stayed far below limits (170 W / 88 °C) in this test; sustained results are in N9.
* Xid detection by injection was NOT TESTED on hardware (cannot be simulated safely); the logic is unit-tested with synthetic Xid records, and the kernel-log path returned "No entries".
