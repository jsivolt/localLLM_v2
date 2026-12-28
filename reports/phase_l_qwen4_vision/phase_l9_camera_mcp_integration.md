# Phase L9 — Camera MCP Integration Evaluation

Scope: interface compatibility and design only. **No camera was connected, no PTZ/motor command was sent, no firmware touched.**
All frames are synthetic (`tools/l_make_testset.py`, fixed indoor-camera scene with a stick-figure person) plus the L3 camera pair.
RTSP capture (`snapshot_rtsp` in `vision_api_client.py`) is **NOT TESTED** against a real camera.

Server: 3 GPU layer split, 32K ctx, f16 KV, **MTP off**, `-ub 2048`, mmproj on CUDA0, port 8091 (loopback).
Runner: `tools/l_l910.py` → `results/phase_l/l910_results.json`, CSV rows `phase=L9`, log `logs/l910_run.log`.

## 1. Target architecture

```
Camera RTSP ──► Frame capture (ffmpeg, 1 frame / N s or on motion)
            ──► downscale to ≤1280 px wide, JPEG/PNG
            ──► Qwen4 Vision API  POST /v1/chat/completions  (JSON-schema response, key auth, LAN/loopback only)
            ──► Validator + decision logic (client side)
            ──► Camera MCP server (tools: describe_scene, detect_target, suggest_ptz, ...)
            ──► (advice only in this phase; any actuator call stays in the MCP, behind its own approval)
```

Design points supported by measurements:

* **Resolution**: 1280x720 costs 880 visual tokens, encode ≈0.28 s, request ≈2.6–3.0 s with a JSON answer (L3, this run).
  1080p costs 2040 tokens and ≈2.1 s TTFT without improving the answers here; use ≤1280 px for snapshots.
* **MTP off** for snapshot JSON: answers are short (~100 tokens), and L7 showed short answers are 5–13 % slower end to end with MTP.
* **Schema-constrained output** (`response_format` json_schema) produced parseable JSON in every L9 request (24/24 requests succeeded).
* **Do the geometry in code, not in the model.** See §2: the model's `person_x_norm` is accurate, its pan advice is not always consistent.

### Proposed MCP tool schema (design, not implemented)

| Tool | Input | Output |
|---|---|---|
| `camera_describe_scene` | `camera_id`, optional `question` | `{scene, objects[], person_present, confidence}` |
| `camera_detect_target` | `camera_id`, `target` (e.g. "person") | `{present, x_norm, y_norm?, third, confidence}` |
| `camera_suggest_ptz` | `camera_id`, `target` | `{advice: pan_left/pan_right/hold/no_target, x_norm, deadzone}` — computed client-side from `x_norm` |
| `camera_compare_frames` | `camera_id`, `t0`, `t1` | `{changes[]}` |

Guard rails to put in the MCP: rate limit (the server serves one request at a time, `-np 1`), frame age check, schema validation,
confidence threshold, a dead-zone and hysteresis on PTZ advice, and a human-approval flag before any motor command.

## 2. Measured results (7 person positions × 3 repetitions)

Ground truth: the person's horizontal centre in a 1280-px frame. `score` = fraction of 4 checks:
person present, horizontal third, pan advice, |x error| ≤ 0.1.

| Person x (px) | x_norm truth | model x error | third (model / truth) | pan (model / truth) | score |
|---|---|---|---|---|---|
| 120 | 0.094 | 0.004 | left / left | pan_left / pan_left | 1.00 |
| 320 | 0.250 | 0.000 | left / left | pan_left / pan_left | 1.00 |
| 520 | 0.406 | 0.004 | **left** / center | pan_left / pan_left | 0.75 |
| 640 | 0.500 | 0.000 | center / center | hold / hold | 1.00 |
| 760 | 0.594 | 0.004 | center / center | **hold** / pan_right | 0.75 |
| 960 | 0.750 | 0.000 | right / right | **hold** / pan_right | 0.75 |
| 1160 | 0.906 | 0.004 | right / right | pan_right / pan_right | 1.00 |

* Person presence: 21/21. **Horizontal position error ≤ 0.004 of image width in all 21 requests.**
* Third classification: 18/21 correct (the three misses are at 0.406, near the 1/3 boundary).
* Pan advice: 15/21 correct against my thresholds (pan_left if x<600, pan_right if x>680, else hold). The x=760 miss is inside a ±3 % band I defined
  and is arguable; the **x=960 miss (person at 0.75, advice "hold") is a genuine error**. The truth thresholds are my own choice, not a standard.
* Mean score 0.893 (6.25 / 7 per position).
* The 3 repetitions per position gave identical answers (the run is effectively deterministic), so they show stability, not independent variance.
* Latency per snapshot: TTFT 1.03 s mean, end to end **2.87 s mean (2.58–3.66 s)**, ≈99 completion tokens, TG ≈53 tok/s.
* VRAM during L9: max 9937 / 8050 / 8747 MiB (32K ctx, encoder on CUDA0).
* Negative frames (no person): 2/2 correct (`person_present=false`, `no_target`).
* Frame-pair change detection (light on→off, person left→right, door): score 1.00, 3.66 s for 1813 prompt tokens (single sample).
* Scene descriptions of the L3 camera frames identified the person, table, blue object, door and the position third correctly (qualitative).

## 3. Conclusions

* **Compatible**: the Qwen4 vision API returns schema-valid JSON for camera snapshots in ≈3 s; suitable for periodic (every ≥3–5 s) scene analysis, not for real-time video tracking.
* **Use the model for "is there a person and where (x_norm)"; compute the PTZ advice deterministically** from `x_norm` with a dead-zone. The model's own `suggested_ptz` was wrong in 6/21 requests under my thresholds.
* Limits of this evaluation: synthetic stick-figure frames (an easy visual case), one scene, one person, no motion blur, no IR/night frames, no real RTSP stream, no multi-person, no latency of the real camera path. Accuracy on real footage is **NOT TESTED**.
* Single-request serving: a camera MCP must serialise requests or accept queueing (4 queued requests completed in 1.0 s in L8 for tiny prompts; image-heavy queues scale linearly).
* Native video input exists (L4, ≈0.2 s per video-second) but a snapshot pipeline is cheaper and simpler for PTZ advice.

## 4. NOT TESTED
RTSP capture from a real camera; PTZ control (deliberately not attempted); real indoor/outdoor/night footage; multi-person scenes;
continuous 24 h operation; MCP server implementation.
