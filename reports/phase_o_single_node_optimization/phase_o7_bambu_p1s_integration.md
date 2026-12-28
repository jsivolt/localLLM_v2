# Phase O7 — Bambu P1S Integration

**Status: BLOCKED.** The Bambu P1S (via the AI-05 printer MCP) could not be reached from AI-06. Nothing in this report is a real-printer result.

## 1. What was attempted (read-only probe, no credentials used)

Script: `tools/o6_o7_probe.sh`; raw output `results/phase_o/o6_o7_probe.log` (19:16 and 20:51 local, identical).

| Check | Target | Result |
|---|---|---|
| Route | 192.168.8.112 via gateway 192.168.1.1 on `eno1` | route exists |
| Printer MCP TCP connect (3 tries) | 192.168.8.112:8790 | **FAILED** ×3 (no connection) |
| ICMP | 192.168.8.112 | 100 % packet loss |
| Printer access code / MQTT / camera credentials on AI-06 | | none present |

No sending of any printer command was attempted at any point (notify-only).

## 2. Test plan item status

| Item | Status |
|---|---|
| Real-time print camera frame | BLOCKED |
| Normal print recognition | BLOCKED (SIMULATED frames: see Phase O3, the model was not asked to judge real prints) |
| Spaghetti detection | BLOCKED on real print; offline *CPU-gate* test on a synthetic spaghetti scene only (Phase O3) |
| Detached part detection | BLOCKED (synthetic only) |
| Warping / lifted-corner detection | BLOCKED. Phase N: model recognised 0/4 synthetic warp images — **not reliable**; no new evidence this phase |
| Consecutive multi-frame confirmation | Logic implemented and unit-tested (Phase N7); not exercised against a real printer |
| Anomaly notification | Gateway notification path tested with simulated frames only |

## 3. Safety statement (unchanged)

* Notify-only. The Gateway has no code path that calls any printer control endpoint (pause/stop/parameter change). The printer MCP adapter must expose a read-only snapshot/status tool only.
* The Qwen4 model must **not** be the sole print-failure detector (warp 0/4). Treat model output as a secondary signal next to the printer's own sensors / Bambu AI detection.
* The CPU pre-filter cannot filter a printer that is always moving (Phase O3: 95 % of frames pass without ROI; 25 % with a hand-set ROI, with 15.8 % false analyses). For printers use ROI + the 60 s forced keyframe, and expect most frames to be analysed.

## 4. To unblock

1. Reachability of 192.168.8.112:8790 (or the correct address) from AI-06 — the printer subnet is behind 192.168.1.1 and does not answer.
2. A read-only snapshot tool and (if needed) the printer access code, supplied by the user, not committed to the repo.
3. A running print job (ideally with a known failure sample) for the spaghetti/detach/warp tests.
