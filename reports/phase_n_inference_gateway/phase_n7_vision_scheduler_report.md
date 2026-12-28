# Phase N7 — Smart Vision Task Scheduling (Camera MCP / Bambu P1S)

Backend: unified llama-server, `-np 1`, MTP-2, ctx 131072 (production-candidate config), through the Gateway on 127.0.0.1:8088.
Test assets are the synthetic Phase L scenes (`data/phase_l/images`). Nothing here controls a camera, a gimbal or the printer: the Gateway only produces advisory notifications.
Test driver: `tools/n7_vision_live.py`; raw results `results/phase_n/n7_{A,B,C,D}_*.json`, rows in `benchmark_results.csv`.

## 1. Policy as implemented

| Item | Camera | Bambu P1S |
|---|---|---|
| Client class | `camera` (budget 8K, output 256) | `printer` (budget 8K, output 256) |
| Snapshot resolution tested | 1280×720 (~950 tokens/frame) | 1280×720 |
| Default queue priority | patrol = P2, confirmed event = P1 | same |
| Pending frames per source | 1 (latest wins: older queued frame is cancelled as `superseded`) | 1 |
| Frame TTL | 10 s (configurable per frame / class) | 45 s |
| Motion gate | 64×36 grey thumbnail, threshold 0.02, forced refresh every 60 s | **off** (a static print failure would otherwise be analysed only every 60 s) |
| Anomaly confirmation | 2 consecutive anomalous frames | 3 consecutive frames |
| Event | one P1 `notify_only` re-analysis of the latest frame, 60 s cooldown | same |
| Request state | stateless: `cache_prompt=false`, fresh session per frame, duplicate-image rejection (HTTP 409) | same |
| Output | JSON schema enforced (`scene, person_present, objects, anomaly, anomaly_reason, suggested_pan_tilt` / `print_state, anomaly, anomaly_type, evidence`) | |
| Thinking | disabled for frame requests (see 4) | |

When the Coding Agent (P0) is active, patrol tasks are held (20 s grace after the last P0 task, starvation limit 300 s). P1 events are never held.

## 2. Results

### Test A — two cameras, 5 s interval, 18 frames each, idle backend (final run)

| | camera_front | camera_garage |
|---|---:|---:|
| Frames sent | 18 | 18 |
| Skipped by motion gate | 11 | 11 |
| Analysed | 7 | 7 |
| Valid JSON (all schema fields) | 7/7 | 7/7 |
| `person_present` correct (every scene contains a person) | 7/7 | 7/7 |
| Failed / expired / duplicate-rejected | 0 / 0 / 0 | 0 / 0 / 0 |
| Latency submit→done (queue + run) | mean 3.45 s, max 6.09 s | mean 5.50 s, max 6.47 s |

- 22 of 36 frames (61 %) did not use the GPU. The scene changes (A→B, B→A) scored 0.456; the frames that really were identical scored 0.0. Two small moves in the test scenes (centre/right/A, 0.0206–0.0210) were only just above the 0.02 threshold; a real camera with sensor noise needs threshold tuning (NOT TESTED on a real RTSP stream).
- Queue probe: maximum queued frames per (client, source) = **1**.
- Analysis time per frame alone is about 2.5–2.8 s (96–138 generated tokens of JSON at ~65–80 tok/s, 950 prompt tokens). The 5.5 s mean for one camera is the wait behind the other camera's frame (np=1, one request at a time).

### Test B — Coding Agent running continuously (about 12K-token prompts, 300 output tokens), 2 cameras at 5 s

| | Coding alone (8 requests) | Coding + 2 cameras (8 requests) | Δ |
|---|---:|---:|---:|
| Correct | 8/8 | 8/8 | |
| TTFT mean | 8.48 s | 8.34 s | −1.7 % |
| E2E mean | 12.07 s | 11.83 s | −2.0 % |
| TG mean | 78.05 tok/s | 77.19 tok/s | −1.1 % |
| PP mean | 2350 | 2350 | 0.0 % |

Camera frames during this test: 36 submitted, **0 analysed**, 34 superseded by a newer frame (cancelled), 2 expired after the 10 s TTL. Maximum queue length 2, maximum pending per source 1.

So the Coding Agent is not affected at all (within noise; the ≤10 % target is met), the queue does not grow, and stale frames are cleaned up. **The price is that no camera analysis happens while the Coding Agent keeps the backend busy.** Because anomaly confirmation needs analysed frames, a camera anomaly cannot become a P1 event during continuous coding either. This is a coverage gap for safety use. Options (not applied, they change policy): raise `interactive_grace_s`/starvation limits so some patrols pass during long coding sessions; give cameras a dedicated slot (np=2, costs 20–35 % Coding Agent TG when both run, see N6); or run camera analysis on AI-08. In practice a coding agent has gaps while tools run, but this was not measured as a pattern.

### Test C — anomaly confirmation (prompt override made the model flag every frame with a person)

8 anomalous frames were sent with a 5 s spacing: **exactly one** event was created (after the 2nd anomalous frame), `action = notify_only`, P1 confirmation task queue wait 0.001 s. Frames 3–8 produced no further event (60 s cooldown). The Gateway recorded no hardware action.

### Test D — Bambu P1S at 15 s interval (3 good frames, then 4 frames of a failure)

| Failure type | False positives on good frames | Failure frames flagged | Event raised (3 confirmations) | Evidence/type returned |
|---|---:|---:|---|---|
| Spaghetti | 0/3 | 4/4 | 1 × notify_only | `spaghetti` |
| Model detached | 0/3 | 4/4 | 1 × notify_only | `detached_model` |
| Warping | 0/3 | **0/4** | none | model said `anomaly=false` |

Warp detection stays unreliable, as found in Phase L10. These are clean synthetic renders, not real P1S footage (real lighting, reflections and partial occlusion NOT TESTED). The Gateway never sends a pause/stop command, and the event note says the model output must not be the only failure criterion.

## 3. Acceptance check

| Requirement | Result |
|---|---|
| Max pending frames per camera = 1 | PASS (queue probe max 1) |
| Latest frame wins | PASS (34 superseded in test B) |
| Frame TTL / stale cleanup | PASS (2 expired, none lingering) |
| Motion-triggered analysis | PASS on synthetic scenes (61 % skipped); real-camera threshold NOT TESTED |
| Coding Agent not slowed by camera load | PASS (−1.1 % TG, −2.0 % e2e) |
| Camera work deferred while Coding Agent is busy | PASS, with the coverage gap described above |
| Confirmed anomaly → P1 queue | PASS (one event, queue wait 0.001 s; P1 during a busy Coding Agent request was shown in N3) |
| Structured JSON output | PASS (14/14 camera, 21/21 printer frames valid) |
| Printer: 15 s interval, 1280×720, consecutive confirmation, notify only | PASS |
| Warp detection | NOT RELIABLE (0/4) |
| Real RTSP / real P1S feed | NOT TESTED |

## 4. Defects found and fixed during N7

1. **Reasoning consumed the 256-token frame budget.** With the model's default thinking on, every frame hit `finish_reason=length` and the JSON was truncated (`parse_error` on all frames in the first run). Frame requests now send `chat_template_kwargs: {"enable_thinking": false}` (server-side, in `inference_gateway/app.py`). After the fix all frames return valid JSON in 96–138 tokens. The first run's results were discarded and everything above comes from the re-runs.
2. **Motion gate refreshed too early.** `last_analyzed` was only set when the analysis finished, so an identical second frame submitted while the first was still queued was treated as a 60 s refresh and rejected as a duplicate (HTTP 409). The gate now stamps `last_analyzed` when it admits a frame; unit test `test_motion_gate_does_not_refresh_while_first_frame_is_still_queued` added (47 gateway tests pass). The test-A figures above are from the run after this fix.
3. The test harness now counts 409 duplicates separately from HTTP errors.

## 5. Not tested / limitations

- Real camera RTSP capture, sensor noise, day/night changes, the real P1S camera: NOT TESTED.
- Camera control suggestions (`suggested_pan_tilt`) are returned but not verified for accuracy and never executed.
- The coverage gap during continuous coding (test B) is a design decision awaiting the user's choice.
