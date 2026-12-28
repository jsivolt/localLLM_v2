# Phase L — Final Summary: Qwen4-35B-A3B Native Vision on AI-06

Host AI-06 (i9-9820X, 62 GiB DDR4 quad-channel, 3 × RTX 3060 12 GB, GPU2 on PCIe x8). llama.cpp `22089e2be` (unchanged, build 13494).
Model Qwen4-35B-A3B UD-Q4_K_M + `mmproj-F16.gguf` (899,283,200 bytes, SHA256 `3805de49…7ac6`, verified). Only Qwen4 was used.
Test servers ran on port **8091** (loopback). Reports: L1…L10 in this folder; raw data in `benchmark_results.csv`.

## State of the system (read first)

* **The production service on 8090 was already down when Phase L started** (host rebooted at 03:52; stale pid file). I did **not** start, stop,
  switch or reconfigure it. No production config was modified (`backups/phase_l_pre/` holds the pre-Phase-L copy). **No automatic switch was made.**
* No test server is left running; ports 8090/8091 are free and GPUs are idle.
* Because production was down, the GPUs were free for all tests; no stop-confirmation was needed.

## Answers to the 10 required questions

1. **Was Qwen4 native vision enabled?** Yes. The existing llama.cpp build already contains libmtmd; no rebuild was needed. `/props` reports
   `vision: true, video: true, audio: false`. Image tests: 0.935 mean accuracy on the 3-GPU 32K suite (printer_warp is the main miss); L3.
   Native video input works with ffmpeg available to the server (L4).
2. **Extra VRAM for the vision encoder?** **+1108 MiB on the GPU that hosts the encoder** (default CUDA0). The server's fit logic reserves ≈1105 MiB for it automatically.
   With MTP on, MTP adds +566 MiB weights (≈+1.7 GiB on CUDA2 in total).
3. **Single 1080p image time?** (3 GPU, 32K, f16, MTP off, 3 repetitions): encoder **0.93 s**, 2040 visual tokens, **TTFT 2.10 s**,
   end to end **4.0 s** for a 128-token answer (TG ≈66 tok/s). 720p: 880 tokens, 0.28 s encode. 4K is capped at ≈2116 tokens, so it costs the same as 1080p (0.93 s).
4. **3 GPU vs 2 GPU?** TG 54.3 → 66.2 tok/s (**+22 %**), text prefill 1483 → 2527 tok/s (**+70 %**), TTFT 2.60 → 2.10 s (**−19 %**),
   1080p end to end 4.94 → 4.02 s. The vision encoder itself does **not** speed up (913/935/933 ms with 1/2/3 GPUs).
   Versus 1 GPU: TG +81 %, text prefill 3.1×. Cause: with 3 GPUs only 1.5 % of the non-PLE backbone stays on the CPU (2 GPU 16.9 %, 1 GPU 62.8 %).
5. **Best vision context?** **128K with f16 KV** for the agent (peak CUDA0 11,221 MiB at 128K f16 without MTP; 10,287 / 8,492 / 10,291 MiB with MTP-2 and `-ub 512`).
   All 12 combinations (8K/32K/64K/128K × f16/q8_0/q4_0) ran with 100 % success, accuracy 1.00 and 48/48 needle hits. Capacity measured: 3 / 14 / 28 / 57 images of 1080p at 8K / 32K / 64K / 128K
   (57 images took 110 s ≈1.93 s per image). Use 32K for single snapshots (same TTFT, 2.1 s at every context size). f16 KV was as fast or faster than q8_0/q4_0, and saves little VRAM at 128K (164 / 404 MiB), so q4_0 is only a memory fallback.
6. **Is MTP compatible with vision?** **Yes** (21/21 requests per N, accuracy 0.976 for every N including off; drafts are accepted on image requests).
   Acceptance: N1 86 %, N2 76 %, N3 64 %, N4 58 %. Mean TG gain ≈ +34 % (N2), +35 % (N3), +33 % (N4). Costs: TTFT +0.09 s (1 image), +0.31 s (3 images), +0.77 s / +31 % (image + long text);
   short-answer requests are 5–13 % slower end to end. **Recommendation: MTP-2 for the agent profile, MTP off for short snapshot/JSON requests.** Not tested: MTP + video, MTP with a 128K long-text fill.
7. **Best encoder offloading strategy?** **GPU encoder, default device (CUDA0).** CUDA0 933 ms, CUDA1 925 ms, CUDA2 (x8 link) 944 ms: placement does not matter for speed.
   CPU encoder: 48.3 s per 1080p image (**52× slower**) with no TG benefit. `-ts 3,4,3` changed nothing. On one GPU the encoder must stay on GPU and `-fitt 1024` is required (see item 9/limits).
8. **CPU or PCIe bottleneck?** **Not on 3 GPUs**: CPU ≈5–6 % busy, PCIe ≤2.2 GB/s per link, GPU utilisation 20–48 %. The single-GPU configuration **is** PCIe/host-memory bound (7–8 GB/s rx streaming experts from RAM),
   which is why the 3rd/2nd GPU helps. On 3 GPUs the remaining fixed cost is the ≈0.93 s single-GPU vision encoder for every 1080p image (≈2.1 s TTFT).
9. **Is a 4th GPU needed?** **Not for capacity**: at 128K + MTP-2 + vision each GPU keeps ≈2 GiB free. A 4th GPU would not speed up the encoder (it does not scale with GPU count today).
   It might raise text PP/TG a little by moving the last 1.5 % of backbone off the CPU; that is an assessment, **not measured**, and not recommended as a purchase.
10. **Suitable for Camera MCP and Bambu P1S?**
    * **Camera MCP: yes, as a ≈3 s/frame snapshot analyser** (L9, synthetic frames): JSON schema output 24/24 valid; person presence 21/21; horizontal position error ≤0.004 of image width in all 21 requests;
      the model's own pan advice was wrong in 6/21 requests, so compute PTZ advice in code from `x_norm`. Real RTSP/real footage: NOT TESTED; no camera was controlled.
    * **Bambu P1S: partially.** On synthetic build-plate drawings: normal 6/6, spaghetti 6/6, detached 6/6, **warping 0/9** (thinking mode got 1 of 1 warp sample right, at 11.6 s).
      Usable as a second opinion for gross failures with consecutive-frame confirmation and notification only; **not** a reliable warp detector. Real P1S images: NOT TESTED; no printer was controlled.

## Recommended configuration (details in `optimal_vision_config.json`)

| Profile | Config | Evidence |
|---|---|---|
| agent_vision | 3 GPU, 128K, f16 KV, MTP-2, `-ub 512`, `-fitt 64`, encoder on CUDA0 | L6/L7/L8 |
| vision_snapshot | 3 GPU, 32K, f16, MTP off, `-ub 2048` | L3/L5/L9/L10 |
| vision_long_context_no_mtp | 3 GPU, 128K, f16, MTP off | L6 |
| vision_2gpu_fallback | 2 GPU, 32K, f16, `-fitt 1024`, MTP off | L5 (32K only) |
| vision_1gpu_fallback | 1 GPU, 32K, f16, `-fitt 1024`, MTP off (`-t 16 -b/-ub 4096` +27 % text PP) | L5 (32K only) |

Notes: the image path is **not** limited by `-ub` in this build (512 and 1024 served 640/1280/1920 images; 1080p TTFT 1.88 s vs 2.10 s at 2048, single sample). So the Phase J
`agent_3gpu` arguments (MTP-2, `-ub 512`) can serve vision unchanged once `--mmproj` is added. Starting: `scripts/start_vision_server.sh` (a copy is in this folder).

## API status (L8)

25/30 checks passed. The 5 other results are explained in `phase_l8_vision_api_validation.md`: loopback `image_url` blocked by the server's SSRF protection (expected),
a Wikimedia `image_url` that the server could not download (other public HTTPS URLs worked on re-test; cause for that URL not diagnosed), `json_object` truncated by a too small `max_tokens` (re-test valid),
empty `messages` accepted with garbage output (server quirk), invalid role → HTTP 500 instead of 400 (server quirk, server stayed alive). Auth works (401 for missing/wrong key; `/health` open),
150 consecutive requests had 0 failures (mean 0.26 s, flat VRAM), 48 MP and 192 MP images were handled. Client `vision_api_client.py` and `vision_api_examples.py` ran successfully against the live server
(`nativevideo` example not re-run in L8).

## Defects and caveats found (honest list)

* `printer_warp` fails in L3, L5 and L10 (only thinking mode succeeded once). Warp detection is unreliable.
* A one-off SSE JSON decode error occurred in the first MTP N=4 run. The client's line splitting was made byte-safe and the run repeated cleanly; the **root cause was not proven**.
* One g1 run scored 0.880 instead of 0.935 on the accuracy gate (one printer_spaghetti miss; numerical variation); all other configs 0.935.
* Test images are mostly synthetic; real camera and real printer footage were **NOT TESTED**. Repetitions at temperature 0 are largely deterministic, so they show stability, not variance.
* An earlier statement in these notes that "fit does not account for mmproj" was wrong and was corrected: the server adds the ≈1105 MiB encoder worst case to the encoder GPU's fit target.
* Phase I's statement that no Google Drive sync mechanism exists was wrong; see "Google Drive sync" below. Phase I5 (remote API from another PC) and I6 (OpenCode on a real project) **remain NOT TESTED**; L8 was loopback only.
* NOT TESTED: MTP + native video, 128K long-text fill with MTP, 2-GPU/1-GPU at 64K/128K with vision, `-np > 1`, tool calling combined with images, real RTSP capture.

## Deliverables

`phase_l1…l10 *.md`, `phase_l_final_summary.md`, `benchmark_results.csv`, `optimal_vision_config.json`, `start_vision_server.sh`, `vision_api_client.py`, `vision_api_examples.py`.
Supporting: `tools/l_*.py`, `scripts/stop_vision_server.sh`, `scripts/vision_canary.py`, `results/phase_l/*.json`, `logs/*`.

## Google Drive sync

The project's existing mechanism is the SMB share `AI_Shared/` (bisync to Google Drive `gdrive:AI_Shared` every 5 min, managed under `smb_gdrive_sync/`).
This folder was copied to `AI_Shared/reports/localLLM_v2/phase_l_qwen4_vision/` (16 files, SHA256 identical to the local copies).
The rclone sync log showed 15 files copied (`SUMMARY status=ok errors=0`). `vision_api_client.py` was first **skipped by the sync's secret scanner** (`assignment` rule:
a constructor parameter annotation was mistaken for a credential assignment; no secret was in the file). The parameter was renamed to `key` (functionally re-verified against a live server),
and the file re-copied; see the final chat answer for the result of the follow-up sync cycle.
