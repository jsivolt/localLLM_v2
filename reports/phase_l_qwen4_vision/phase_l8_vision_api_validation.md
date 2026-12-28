# Phase L8 — Vision API Validation

Date: Phase L session. Host AI-06. Model Qwen4-35B-A3B UD-Q4_K_M + mmproj-F16, llama.cpp 22089e2be (unchanged).

## 1. Test server

Started with `scripts/start_vision_server.sh l8`:
`CTX=131072 MTP_N=2 UB=512`, 3 GPU layer split, f16 KV, mmproj on CUDA0, `--api-key` from `configs/api_key`
(key never printed), bound to **127.0.0.1:8091** only (not LAN, not public). The startup canary passed.
The server was stopped after the test (`scripts/stop_vision_server.sh l8`; 8091 free, GPUs back to idle).
Production port 8090 was not touched (it was already down at the start of Phase L, see L1).

Harness: `tools/l_l8.py` → `results/phase_l/l8_results.json` (30 checks). Client: `vision_api_client.py`.

## 2. Result: 30 checks, 25 PASS, 5 FAIL

None of the 5 failures is a crash or data problem; each is explained below. Re-tests after the run
are listed separately and are not merged into the 25/30.

### 2.1 Passing checks

| Area | Check | Result |
|---|---|---|
| Health | `GET /health` without key | 200 `{"status":"ok"}` (health is intentionally unauthenticated) |
| Auth | `GET /v1/models` with key | 200, id `qwen4-35b-a3b` |
| Auth | `/v1/models` no key / wrong key; chat no key | 401 / 401 / 401 |
| Capabilities | `/props` modalities | vision true, video true, audio false |
| Text | text-only chat | 0.29 s |
| Image | base64 image | 1.03 s, 920 prompt tokens |
| Image | 2 images in one request | correct, 0.86 s |
| Streaming | SSE | TTFT 0.98 s, 54 chunks, usage chunk present |
| Structured | JSON-schema output | valid, correct counts |
| Dialogue | multi-turn visual conversation | 3 correct answers |
| Thinking | `reasoning_content` returned | 669 reasoning chars, correct answer |
| Errors | malformed JSON, missing `messages`, invalid base64, non-image bytes | all HTTP 400 |
| Safety | `file://` image URL | 400, refused ("not allowed unless --media-path is specified") |
| Safety | image URL to loopback | 400 "host is not a public address" |
| Large images | 8000x6000 (48 MP), 16000x12000 (192 MP) | HTTP 200, 2.7 s / 4.5 s, answer correct, server alive |
| Concurrency | 4 simultaneous image requests (`-np 1`) | all 200, queued, 1.0 s total |
| Stability | 150 consecutive mixed requests | 0 failures, mean 0.26 s, p95 0.29 s, max 2.03 s, VRAM unchanged (10289/8492/10291 MiB before and after) |

### 2.2 The five failures

| # | Check | Observation | Classification |
|---|---|---|---|
| 1 | `image_url` pointing at a local http server | 400 "host is not a public address: 127.0.0.1" | **Expected behaviour** (SSRF protection in the server). The harness check was wrongly written as a positive test. Remote image URLs must be public hosts; use base64 for anything local. |
| 2 | `image_url` to a public https URL (a Wikimedia URL) | 500 "Failed to download image" | **Harness URL problem, not a general failure.** Re-test below: two other public https URLs worked. A `curl` to the Wikimedia host returned a 301 redirect; the server's downloader did not complete the fetch for that URL. The exact cause for that URL was not diagnosed. |
| 3 | `response_format: json_object` | Output looked like JSON but did not parse | **Harness artefact.** The harness used `max_tokens=100`, which truncated the output. Re-test with `max_tokens=800`: HTTP 200, `finish_reason=stop`, valid JSON. |
| 4 | Empty `messages: []` | HTTP 200 and the model generated unrelated text until `length` | **Server quirk.** The server does not validate an empty list. Client-side guard recommended (the Python client should reject empty message lists; not implemented in this phase). |
| 5 | Invalid `role` value | HTTP 500 (Jinja chat-template error) | **Server quirk.** It should be a 400, but the server stays alive and keeps serving (next check passed). Clients should only send `system`/`user`/`assistant`/`tool`. |

### 2.3 Re-tests after the run (same server, single requests)

| Re-test | Result |
|---|---|
| `json_object`, `max_tokens=800` | 200, valid JSON, `finish_reason=stop`, 2.8 s |
| `image_url` = raw.githubusercontent.com test image | 200, correct description (newspaper "Men Walk on Moon"), 331 prompt tokens |
| `image_url` = httpbin.org PNG | 200 |

So remote public `image_url` works on this host; outbound HTTPS from the server is functional.
Re-tests are single samples, not repeated measurements.

## 3. Python client and examples

* `vision_api_client.py` — `VisionClient` (`health`, `models`, `props`, `chat` with optional streaming/thinking, `chat_json`
  with JSON schema, `user_message`, `frames_message`), helpers `image_part` (file/bytes/URL to data URI, optional downscale),
  `extract_frames` (ffmpeg/PyAV frame sampling with timestamps) and `snapshot_rtsp` (ffmpeg RTSP grab; **not tested against a real camera**).
  Key from `$VISION_API_KEY` or `configs/api_key`; base URL from `$VISION_API_URL`.
* `vision_api_examples.py` — examples `single`, `multi`, `ocr`, `video_frames`, `video_native`, `camera`, `thinking`, `all`.

`python3 vision_api_examples.py all` was run against the live server (exit 0, output in `logs/l8_examples_run.log`).
It covers `single`, `multi`, `ocr`, `video` (frame sampling), `camera`, `thinking`; all produced sensible output:
a detailed scene description, an image comparison, a full OCR of the invoice test image (line items, total, serial number),
a 10-frame / 1 fps video summary that placed the background colour change (5 s), the blue square (8 s) and the ball leaving (9 s) correctly,
a camera-snapshot JSON (person left, `suggested_pan: pan_right`), and a thinking example with reasoning returned separately.
The `nativevideo` example is not part of `all` and was **NOT run** in L8 (native video input was validated separately in L4).

### Bug found and fixed during Phase L
A streaming response once failed client-side with a JSON decode error (MTP N=4 run in L7).
`iter_lines` was splitting inside multi-byte UTF-8 sequences; both `vision_api_client.py` and `tools/l_l8.py`
now split on `b"\n"` and decode UTF-8 manually. The root cause of that single event was not proven; the fix is
defensive. No decode errors occurred in L8 (including 150 requests and streaming).

## 4. Security notes

* Test server bound to loopback only; the key is required for `/v1/*` (401 otherwise). `/health` is open by design.
* No public exposure was configured. For LAN use, the production start script's existing binding and the
  firewall rules from Phase I/H apply; remote access from another machine is still **NOT TESTED** in Phase L
  (Phase I5 remote validation remains NOT TESTED).
* Server-side image fetching is limited to public hosts and refuses `file://`.
* The API key is stored in `configs/api_key` and is not included in any report or in the synced folder.

## 5. Limits of this validation

* Single server configuration (128K, MTP-2, `-ub 512`, `-np 1`). Not repeated with `-np > 1`.
* Concurrency only tested at 4 queued requests, not true parallel decoding.
* No authentication brute-force/rate-limit testing; llama-server provides a single static key only.
* Streaming + tool-calling with images not tested in L8.
