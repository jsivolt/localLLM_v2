# Phase L10 — 3D Printer Vision Integration Evaluation (Bambu Lab P1S)

Scope: visual analysis and interface design only. **No printer was connected; nothing was paused, stopped or controlled.**
The images are **synthetic drawings** of a P1S-style build-plate view (`tools/l_make_testset.py`), not photos of a real P1S or a real failed print.
Results therefore show the model's behaviour on cartoon-like cases and must not be read as real-world accuracy (**real-print accuracy: NOT TESTED**).

Server: 3 GPU layer split, 32K ctx, f16 KV, MTP off, `-ub 2048`, port 8091 (loopback). Runner `tools/l_l910.py`, CSV `phase=L10`, `logs/l910_run.log`.

## 1. Structured output used

```json
{ "status": "normal | spaghetti | detached | warping",
  "visible_anomalies": ["..."],
  "severity": "none | low | medium | high",
  "recommended_action": "continue | monitor | alert_user | pause_recommended",
  "confidence": 0.0 }
```
All 31 L10 requests returned schema-valid JSON.

## 2. Results (3 repetitions per cell; outputs were identical across repetitions, so they show stability, not independent variance)

| Case | 1280x720 | 1920x1080 | Typical output |
|---|---|---|---|
| normal print | **3/3** | **3/3** | severity none, `continue` |
| spaghetti | **3/3** | **3/3** | severity high, `pause_recommended` |
| detached part | **3/3** | **3/3** | severity high, `pause_recommended` (empty plate centre noted) |
| warping (corners lifted) | **0/3** | **0/3** | classified `normal`, "no visible lifting" |
| warping, exaggerated drawing (`warp_strong`) | **0/3** | – | classified `normal` |

Accuracy over the cases that were scored: normal/spaghetti/detached 18/18; warping 0/9 (including the exaggerated version).

### Warping prompt/thinking variants (single sample each, not repeated)

| Variant | warp frame | normal frame |
|---|---|---|
| prompt asking to check corners/edges lifting | still `normal` (wrong) | `normal` (right) |
| **thinking enabled** (answer after reasoning, `max_tokens` 1800) | **`warping` (right)** | `normal` (right) |

Thinking fixed the single warp sample but cost 681 completion tokens / 11.6 s for the warp frame (324 tokens / 6.1 s for the normal one)
versus about 1.6–3.6 s without thinking. One sample per cell is **not enough to claim reliability**; repeat on real frames before relying on it.
This agrees with L3/L5, where `printer_warp` also failed in every configuration (see those reports).

### Cost per frame (no thinking, MTP off)

| Resolution | Visual tokens | TTFT | End to end |
|---|---|---|---|
| 1280x720 | 880 | 0.98–0.99 s | 1.6–2.1 s |
| 1920x1080 | 2040 | 2.12–2.13 s | 3.5–3.6 s |

At 1920x1080 nothing was gained in accuracy over 1280x720 in this test; subtle defects on real prints may need the higher resolution (NOT TESTED).

## 3. Assessment

* **Gross failures are recognised reliably on these drawings**: spaghetti and a detached part, with sensible severity and a conservative "pause_recommended".
* **Early/subtle failure (warping/corner lift) is not reliably detected**, even in the exaggerated drawing; thinking mode helped once.
  Do not use this model alone as a warp detector.
* No false positive occurred on the normal frame in any of the 8 normal-frame requests (3 at 1280, 3 at 1920, corner-prompt, thinking); the risk on this synthetic set is false negatives, not false alarms.
* A 1.6–3.6 s per frame cost permits 1 check every 10–30 s without load problems.

## 4. Proposed integration design (not implemented)

```
P1S camera stream (RTSP/LAN) → snapshot every 15–30 s (1280 px) → Qwen4 Vision API (JSON schema, MTP off)
   → validator → rolling window (e.g. 3 consecutive "spaghetti/detached" results) → notification (alert_user)
```
* Act only on **consecutive agreement** (e.g. 3 of 3 frames) to reduce one-off misreads; keep `pause_recommended` as a **notification**,
  never as an automatic command. Any pause/stop call on the P1S must be a separate, human-approved action in the printer integration (out of scope here).
* Add Bambu telemetry (layer number, bed/nozzle temperatures, print-progress, AMS/HMS error codes) as structured context in the prompt
  and as an independent signal; the printer's own spaghetti detection (if enabled) is a better first line.
* Compare against a **reference frame of the same layer/plate** (change detection works, see L9: score 1.00) for warping/detach.
* Image preparation: crop to the build plate, fixed exposure/lighting; chamber glare and LEDs are untested.
* Thinking mode only as a second-opinion step when frame-to-frame results disagree (cost ≈6–12 s).

## 5. NOT TESTED
Real P1S images (any state), chamber lighting/glare/reflections, transparent or dark filaments, partial layer failures, stringing,
AMS/HMS integration, long-duration monitoring, real notification path, false-positive rate on real long prints.
