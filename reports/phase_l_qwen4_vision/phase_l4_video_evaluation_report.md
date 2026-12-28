# Phase L4 — Video Understanding Evaluation

Server: 3 × RTX 3060, layer split, f16 KV, 64K context, MTP off, mmproj on CUDA0, temperature 0, `--image-max-tokens 256`, `--video-ffmpeg-dir <static-ffmpeg>`, `--video-timestamp-interval = 1000/fps ms`. Harness: `tools/l_l4.py`; raw rows in `results/phase_l/benchmark_results.csv` (phase `L4`), log `logs/l4_run.log`. 3 repetitions per cell.

## 1. Does llama.cpp support native Qwen4 video input?

**Yes.** `/props` reports `modalities.video = true`; `/v1/chat/completions` accepts `video_url` / `input_video` content parts (base64 data URI or file). The server decodes with ffmpeg/ffprobe via libmtmd (`MTMD_VIDEO=ON`). Requirement: ffmpeg + ffprobe binaries — none installed system-wide (no sudo), so `static-ffmpeg` (user-site) was used through `--video-ffmpeg-dir`.

Observed native behaviour in this build (inferred from prompt-token counts and `mtmd_video_config_init` in the source):

* The projector `qwen3vl_merger` selects the Qwen3-VL video template: **fixed 2 fps sampling** (frame clamp 4–768), consecutive frame pairs are merged temporally, and timestamps are inserted as text.
* `--video-fps` had **no measurable effect**: the prompt-token count and results were identical for 0.5 / 1 / 2 (table below). So the requested 0.5/1/2 FPS sweep is only a real variable for the client-side path; native rows at different "fps" are the same configuration repeated and are kept only to show that.
* `--image-max-tokens` does **not** cap video frames. A 720p video costs 880 tokens/image-equivalent, so the native test videos were encoded at 640×360 (≈220 tokens per frame pair). Native cost for 5 s ≈ 1100 visual tokens (5 pairs × 220); 60 s uses a smaller per-frame size (≈190/pair, 11,400 tokens) because the frame size shrinks with the frame count.

The sampled frame count for native is **inferred** (token count ÷ per-image tokens) and not reported by the API; actual sampled fps is therefore recorded as "2 fps (inferred)".

## 2. Frame-sampling path (labelled: NOT native video inference)

PyAV samples frames at the requested rate (0.5 / 1 / 2 fps), resizes to 640 px max side, and sends them as a multi-image request with a text label `t=X.Xs` before every frame (order and timestamps preserved). This is multi-image analysis of sampled frames, not native video inference.

## 3. Test videos

Synthetic, with exact ground truth (`tools/l_make_videos.py`), 1280×720 @ 10 fps, 5/10/30/60 s: a red ball moves left → right, the background turns from light to dark at **T/2**, a blue square appears at **0.75 T**, and a burned-in clock `t=` shows time. Scoring (JSON): ball direction, background-change time, square time (tolerance 1/fps + 1 s), first event → score 0–1. Summary score: keyword checks (ball, red, left→right, dark background, square).

## 4. Results (mean of 3 reps; TTFT/E2E from the streaming client, 120-token JSON answer)

| mode | length | fps | prompt tok | visual tok | vision enc (ms) | TTFT (s) | E2E (s) | JSON score | summary score |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| native | 5 s | 0.5/1/2 (same) | 1255 | 1100 | 298 | 1.5 | 2.2 | 1.00 | 1.00 |
| native | 10 s | same | 2395 | 2200 | 585 | 2.6 | 3.3 | 1.00 | 1.00 |
| native | 30 s | same | 6975 | 6600 | 1755 | 7.2 | 8.3 | 1.00 | 1.00 |
| native | 60 s | same | 12045 | 11400 | 3050 | 12.8 | 13.6 | 1.00 | 1.00 |
| frames | 5 s | 0.5 (3 frames) | 822 | 660 | 172 | 0.9 | 1.8 | 0.75 | 1.00 |
| frames | 5 s | 1 (5 frames) | 1282 | 1100 | 286 | 1.4 | 2.2 | 1.00 | 0.80 |
| frames | 5 s | 2 (10) | 2432 | 2200 | 574 | 2.5 | 3.4 | 1.00 | 0.80 |
| frames | 10 s | 0.5 (5) | 1282 | 1100 | 287 | 1.4 | 2.2 | 1.00 | 1.00 |
| frames | 10 s | 1 (10) | 2432 | 2200 | 572 | 2.4 | 3.4 | 1.00 | 0.80 |
| frames | 10 s | 2 (20) | 4732 | 4400 | 1145 | 4.7 | 6.2 | 1.00 | 0.80 |
| frames | 30 s | 0.5 (15) | 3592 | 3300 | 859 | 3.6 | 4.8 | 1.00 | 0.80 |
| frames | 30 s | 1 (30) | 7052 | 6600 | 1717 | 6.9 | 8.7 | 1.00 | 0.80 |
| frames | 30 s | 2 (60) | 13972 | 13200 | 3441 | 13.8 | 15.6 | 1.00 | 0.80 |
| frames | 60 s | 0.5 (30) | 7057 | 6600 | 1717 | 6.9 | 8.7 | 1.00 | 0.80 |
| frames | 60 s | 1 (60) | 13982 | 13200 | 3437 | 14.0 | 16.2 | 1.00 | 0.80 |
| frames | 60 s | 2 (120) | 27832 | 26400 | 6875 | 27.6 | 30.5 | 1.00 | 0.80 |

Run-to-run variance was tiny (TTFT ±0.1 s; the vision-encode time is within ±1 %, deterministic at temperature 0).

Event localisation examples (from the log, 30 s video; truth: background 15.0 s, square 22.5 s): native 15.2 / 23.3 s, frames@1fps 15.0 / 23.0 s, frames@2fps 15.0 / 22.5 s. Ball direction was correct in every run with the final schema (right/left/none with an explicit definition). Event order: always correct.

## 5. Findings

* **Event order, object movement, environment change, summary: correct** on both paths. The only JSON failure is the 5 s / 0.5 fps frame path (3 frames; the sampling interval of 2 s is longer than the 1 s gap between the two events, so it cannot order them: 0.75 score). That is a sampling limit, not a model fault.
* **Time localisation**: 0.2–0.8 s error (native), 0–0.5 s error (frames at ≥1 fps) on a clean synthetic scene with a visible clock. Real footage was not tested (NOT TESTED).
* **Token/latency cost**: native ≈ the same as frames at 1 fps (temporal pair merge, 2 fps source) and **≈ half the cost of frames at 2 fps**; cost grows linearly with length: ~0.2 s per video second end-to-end on this host (60 s video → 13.6 s end-to-end, 12 k tokens). Frame path at 2 fps for 60 s = 27.8 k tokens, 30 s.
* **Summary score 0.8 on the frame path** is a checker artefact: the model describes the ball as a "red circle", which the keyword `ball` does not match. Native summaries say "ball" and score 1.0. I do not count this as an accuracy difference.
* Sensible default: for clips ≤ 60 s use **native video** (best accuracy/token ratio, no client dependencies besides ffmpeg on the server). Use frame sampling at 1 fps when the server has no ffmpeg or when exact frame control / own timestamps are needed; use 0.5 fps only for long clips where events are separated by > 2 s.
* Not covered: videos > 60 s, audio, real camera footage, and the effect of KV quantisation on long video (see L6 for context behaviour).
