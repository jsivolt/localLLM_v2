# A6.3 — Performance report (camera speaker path)

Host: AI-06 (RTX 3060 GPU 0, Talker Q5_0). Camera: MJSXJ02CM at 192.168.1.137:8766 over the LAN. Raw data is in `llada-live-lab/results/a63{a_live,a_live2,b_bench,b_cancel}.json`.

| Metric | Result | Status |
|---|---|---|
| Audio conversion (24 kHz → 8 kHz A-law) | p50 2.5 / 4.4 / 10.1 / 22.8 ms for 400 / 800 / 1600 / 3200 ms clips; p95 ≤ 28 ms | measured (host) |
| HTTP upload | p50 12–28 ms, p95 37–105 ms, max 125 ms | measured |
| MCP `play_audio` request | p50 12–14 ms, p95 50–77 ms | measured |
| Stop (`stop_audio` request → idle confirmed) | 33–53 ms request plus 48–82 ms to idle; in scheduler cancel 27–99 ms plus 5–80 ms | measured (camera state) |
| Completion detection | about 210 ms (p50) and 310–330 ms (p95) after the nominal clip end | measured (camera state, not audio) |
| First-play proxy | 151 / 230 / 401 / 812 ms (p50) | measured; **audible latency NOT VERIFIED** |
| Inter-clip gap | p50 249–268 ms, p95 353–372 ms, max 557 ms | measured (upper bound on audible silence) |
| Buffer / queue depth | frame buffer ≤ 6.4 s; ready queue ≤ 2; outstanding ≤ 2 (camera limit 4) | measured |
| Capture pause/resume latency | — | **NOT VERIFIED** (mic stream was dropped by the first playback; see the A6.3B report) |
| Camera CPU / RAM | playback helper `cpu_ms` 6–36 per clip, `maxrss` 1804 kB. Whole-camera CPU/RAM is not exposed by the MCP interface. | partial; whole-camera **NOT VERIFIED** |
| Failures / dropped clips | 0 / 0 across 390 segmented clips and 20 complete clips; 0 camera restarts; `last_error` null | measured |
| Speaker-side delay, audio quality | — | **NOT VERIFIED** |

Talker generation itself is far faster than real time (RTF about 0.2, see Phase A). The bottleneck is the camera playback path: a fixed overhead of about 250 ms per clip (tail, settle and completion inference), not conversion or network.
