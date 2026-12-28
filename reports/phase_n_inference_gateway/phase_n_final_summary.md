# Phase N — Final Summary: Unified Inference Gateway & Resource Scheduling

Host AI-06 · i9-9820X · 3 × RTX 3060 12 GB · Qwen4-35B-A3B UD-Q4_K_M (unchanged) · llama.cpp 22089e2be (unchanged).
Result in one line: **one** Qwen4 llama-server (text + vision + video + tools, 128K context, MTP-2) behind a FastAPI Gateway with a non-preemptive priority scheduler, session isolation, GPU monitoring and a dashboard; stable for 60 min of mixed load; production **not** switched (awaiting approval).

Reports: `phase_n1` … `phase_n10`, `architecture.md`, `api_reference.md`, `deployment_manual.md`, `rollback_plan.md`, `optimal_gateway_config.yaml`, `benchmark_results.csv`.

## The 12 questions

1. **Do text and vision share one Qwen4 model?** Yes. One llama-server (np=1, ctx 131072, mmproj F16) served text, Coding-Agent, single/multi-image, native video, JSON-schema, streaming, tool calling and image+tool requests (N1 11/11; N2 11/11 through the Gateway; N9 B 85/85 vision).
2. **Duplicate model loading eliminated?** Yes. Exactly one llama-server process in every phase including crash/restart tests (F6/F7); the start script refuses a second Qwen4 process. Unified VRAM ≈ 10.3 / 8.5 / 10.3 GiB (incl. +1.1 GiB encoder, MTP).
3. **Gateway added latency?** Non-stream +4.1 ms median / 14.4 ms p99 (N2); stream TTFT +0.47 ms median. Over the 60-min mixed run: p50 1.9 ms, p95 2.8 ms, p99 3.1 ms, max 20 ms (target ≤50 ms met).
4. **Best concurrent session count?** **1 slot + priority queue.** np=2/np=4 raise aggregate throughput (+24 % / +50 % on bursts) but cut Coding Agent decode 20–35 % / 24–55 % when requests overlap (N6), and in a 10-min 2-agent run np=2 gave TG 46/60 vs 82/81 at np=1 with higher E2E (8.3 vs 6.9 s) and one conversation failing the code check (N10 §1). np=4 mixed scenario NOT TESTED.
5. **Text + vision concurrency penalty?** At np=1 the running request is untouched (TG −1…5 %); the second request waits (≈4.6–5.2 s queue for a camera frame behind a coding request, N6). At np≥2 coding TG drops 21–35 % with overlapping work; image/vision itself keeps ≥97 % of TG but TTFT rises (1.9 → 3.9 s).
6. **128K Coding-Agent context preserved?** Yes: ctx 131072 per session at np=1 (and with `-kvu` at np 2/4); a 122K-token request with needle was answered correctly (cold TTFT 57 s, warm follow-up 0.18 s). Gateway class budget for coding = 131072 in + 4096 default out (cap 16384). Nothing was reduced to gain concurrency.
7. **Do camera tasks affect the Coding Agent?** Not measurably: TG −1.0 % / E2E −1.8 % with one camera at 5 s (C); in the 60-min mixed run coding TG 81.9/81.4 vs 82.0/79.0 baseline, E2E −3…−5 %. **But the price is camera coverage:** while an agent works continuously, patrol frames are held and superseded (0 of 1440 camera frames, 1 of 240 printer frames analysed in 60 min). Lowering the grace to 2 s analyses 30/61 frames (30/30 correct) but costs the agent +59 % E2E and −27 % requests. Frames are correct and analysed immediately when the backend is idle (N7).
8. **MTP vs concurrent vision?** Compatible: Phase L (vision with MTP) and N6 (`mtp_vision` at np 1/2/4; draft acceptance 0.59–0.81, 0.61 in the vision mix). Per-request MTP on/off is **not supported** by this build (global setting only). MTP-2 gives +23 % solo coding TG (79.7 vs 64.9).
9. **OOM or context leak?** No OOM and no CUDA error in any run; VRAM flat (10295/8555/10293 MiB over 60 min), temps ≤66 °C, power ≤117 W/GPU. No cross-session leak: 0 leaks in all N9 coding replies and N5 live isolation 21/21. A *real* GPU OOM and Xid injection were deliberately NOT induced (NOT TESTED).
10. **Does AI-08 need to take vision tasks?** Only if continuous camera/printer coverage during active coding is required — that is the one measured conflict (see 7). For interactive vision (OCR/image/multi-image, TTFT ≈1 s, 85/85 correct) and occasional video, AI-06 alone is enough. AI-08 was not touched; the Backend registry/routing interface is in place for it.
11. **GPU upgrade needed?** No evidence for it. GPUs ran at 30 / 30 / 39 % mean utilisation (60-min E), ≤66 °C, ~2 GiB VRAM headroom per card; the constraint is single-stream decode serialisation, not memory or compute capacity. A fourth GPU is not indicated by any measurement here (NOT TESTED).
12. **Production-ready?** **Ready for a controlled switch, pending your approval.** Evidence: 60-min mixed run (728/728 coding ok, 0 errors), 15-min post-fix rerun, 50 automated tests passing, F1–F7 live failure/recovery tests plus F8 on a fake backend. Not yet proven: systemd lifecycle, real RTSP/P1S, real OOM/Xid, soak >60 min on the final code, LAN/ZeroTier exposure. Recommended first step: run it alongside as an opt-in endpoint (8088) for OpenCode before touching 8090.

## Defects found and fixed during Phase N
| Defect | Found by | Fix |
|---|---|---|
| Background video starved forever under continuous P0 load (0/4 served in 60 min) | N9 E | tasks older than `starvation_s` (P2) / 2× (P3) are released and served next; max impact on interactive = task `max_exec_s` (180 s); unit + live tests; post-fix 2/2 videos served |
| `latest_wins` sources bypassed the per-client queue limit | N9 F2 | bypass only when replacing an already-queued frame of the same source |
| Undecodable frame accepted into the queue | N9 F1 | 400 `invalid_image` at admission |
| Camera motion-gate timestamp set too late; frame requests used thinking | N7 | fixed earlier |

## Key limits and honest caveats
* Qwen4 warp/lifting detection on Bambu P1S footage is unreliable (0/4); spaghetti and detached 4/4 each. The model output must never be the only failure signal; Gateway printer path is notify-only.
* The 60-minute run used the scheduler *before* the three fixes; fix 1 was re-verified live (150 s, plus 15-min default-settings run), fixes 2–3 by tests and F1/F2.
* Gateway RSS grew 95 → 106 MB over 60 min; bounded behaviour not proven beyond that.
* `trim_oldest` context policy intentionally not implemented (requests over budget get a clear 400).
* Not tested: real RTSP, real printer, GPU OOM, Xid, systemd units, dashboard in a real browser, np=4 mixed load, grace values between 2 and 20 s.

## Decision needed from you
1. Approve switching to the Gateway as the production entry (and on which port: keep 8088 beside the old 8090 layout, or move the Gateway to 8090)?
2. Camera coverage policy: keep grace 20 s (agent first, cameras mostly idle during coding) or accept a shorter grace / offload vision to AI-08.
