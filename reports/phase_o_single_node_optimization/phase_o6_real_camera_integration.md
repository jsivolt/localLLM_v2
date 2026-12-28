# Phase O6 — Real Camera Integration

**Status: BLOCKED.** No real camera, RTSP stream or Camera MCP server could be reached from AI-06. No result in this report comes from a real device, and no simulated test is presented as one.

## 1. What was attempted (read-only probe, no credentials used)

Script: `tools/o6_o7_probe.sh`. Raw output: `results/phase_o/o6_o7_probe.log` (probed twice, 19:16 and 20:51 local, identical outcome).

| Check | Target | Result |
|---|---|---|
| Local interface | AI-06 `eno1` 192.168.1.185/24, ZeroTier 172.30.100.6/16 | UP |
| Camera MCP TCP connect (3 tries) | 192.168.1.136:8766 (same /24 as AI-06) | **FAILED – No route to host** ×3 |
| ICMP to camera | 192.168.1.136 | 100 % packet loss |
| RTSP / camera credentials stored on AI-06 | `configs/`, home config dirs | none present (0 files) |

"No route to host" on the same /24 means the ARP request got no reply, i.e. the camera is powered off, off the LAN, or has a different address than the one in the handoff notes. I did not scan the network for other addresses and did not try to guess credentials.

## 2. Test plan item status

| Item (from Phase O spec) | Status |
|---|---|
| Real-time snapshot | BLOCKED |
| Single camera | BLOCKED |
| Two cameras | BLOCKED |
| Motion detection on real sensor noise | BLOCKED (offline SIMULATED evaluation only, see Phase O3) |
| Duplicate-frame filtering on real frames | BLOCKED (SIMULATED only, Phase O3) |
| Vision request scheduling with a real camera | BLOCKED (SIMULATED frames driven through the real Gateway, Phase O1/O4/O8 — these are *scheduler* tests, not device tests) |
| Camera disconnect / reconnect | BLOCKED |
| Coding Agent working at the same time (real camera) | BLOCKED |
| Anomaly event priority (real camera) | BLOCKED |

## 3. What *is* ready for the day the camera is reachable

* `POST /api/vision/frames` accepts a snapshot (`source`, `image`, optional `roi`, `force`) from a client of class `camera`; the CPU pre-filter (Phase O3), Latest-Frame-Wins, TTL, per-source limit, adaptive sampling hint (`suggested_next_s`) and suspect-frame promotion (Phase O2/O4) are implemented and unit-tested.
* A Camera MCP adapter only has to fetch a JPEG snapshot (read-only) and POST it with the `camera_*` client key. No PTZ or configuration call is made by the Gateway; `suggested_pan_tilt` stays advisory.
* Disconnect handling on the Gateway side (source goes silent → `last_analysis_age` grows, no queue growth) is covered by the simulated 120-minute run, but camera-side reconnect is not.

## 4. What is needed to unblock

1. A reachable camera or Camera MCP endpoint from AI-06 (confirm IP/VLAN; at the moment 192.168.1.136 does not answer ARP/ICMP).
2. Read-only snapshot access (MCP snapshot tool or RTSP URL with a read-only account), supplied by the user — it must not be stored in the repository.
3. Approval to run a 10–15 min read-only capture test next to a Coding Agent session.

## 5. Constraints honoured

No camera firmware, settings, PTZ or motor commands were issued; no credentials were used or stored.
