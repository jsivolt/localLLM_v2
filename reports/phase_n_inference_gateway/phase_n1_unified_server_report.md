# Phase N1 — Unified Text & Vision Server

Date: 2026-12-27. Host AI-06. Model Qwen4-35B-A3B UD-Q4_K_M + `mmproj-F16.gguf`. llama.cpp `22089e2be` (build 13494, unchanged).

## 1. Starting state (checked before anything was started)

| Item | Result |
|---|---|
| Ports 8088 / 8090 / 8091 | all free (production 8090 was down since the 03:52 reboot of the previous day; not started by me) |
| llama-server / uvicorn processes | none |
| Model loaded | no (0 loads) |
| GPU memory | 15 / 88 / 15 MiB used, idle, 47–54 °C |
| Production config | `configs/optimal_config.json`, `optimal_config.phase_j.json` untouched; Phase L best config (`reports/phase_l_qwen4_vision/optimal_vision_config.json`, profile agent_vision): 3 GPU, 128K, f16, MTP-2, `-ub 512`, `-fitt 64` |
| Python deps | FastAPI, uvicorn, httpx, pydantic, nvidia-ml-py, prometheus-client, pytest, pytest-asyncio were **not installed**; installed with `pip install --user` (system change #1; rollback: `pip uninstall` the same packages). No root, no apt. |

## 2. Unified server

New script `scripts/start_unified_server.sh` (+ `stop_unified_server.sh`): one llama-server, loopback only, key file `configs/api_key` (internal backend key; never printed).
It refuses to start if port 8090 is requested, if the port is busy, or **if any other llama-server with the Qwen4 model is already running** (duplicate-load guard).

Effective command line (key file argument omitted):

```
llama-server -m Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf --alias qwen4-35b-a3b --device CUDA0,CUDA1,CUDA2 --split-mode layer
  -ngl auto -fitt 64 -c 131072 -t 6 -b 2048 -ub 512 --load-mode none -fa on -np 1 --cache-ram 8192
  --mmproj models/mmproj/mmproj-F16.gguf --video-ffmpeg-dir <static-ffmpeg dir> --metrics -lv 4
  --spec-type draft-mtp --spec-draft-n-max 2 --host 127.0.0.1 --port 8091 --jinja --no-webui
```

Differences from the Phase L start script: `--video-ffmpeg-dir` (native video), `--metrics`, `--cache-ram 8192` (Phase J agent value), `-lv 4` (allocation logs), duplicate-load guard.
KV type f16 (default flag), `-np 1`, `n_slots = 1`, `n_ctx_slot = 131072` (log), `kv_unified = false` for one slot.
Server start: healthy after 10–16 s (weights cached in page cache); startup canary (image → "2") PASS.

## 3. Single model instance — evidence

| Check | Result |
|---|---|
| llama-server processes holding the model | **1** (pid 44223) |
| `load_tensors: loading model tensors` in the log | **1** (mmproj loaded once inside the same process) |
| `nvidia-smi --query-compute-apps` | one pid (44223) on all three GPUs: 10222 / 8452 / 10268 MiB |
| `/slots` | 1 slot, n_ctx 131072 |
| Listening ports | only 127.0.0.1:8091 |

Allocation from the startup log (MiB): model CUDA0 7581 / CUDA1 6641 / CUDA2 8003 (incl. MTP), CUDA_Host 333, PLE `CPU_Mapped` 10,987 (lazy, as in all phases);
KV 960 / 1280 / 1280; compute 324 / 357 / 356 (+184 host); mmproj compute 248 (CUDA0) + 25 (CPU). **42/42 layers offloaded; no expert weights on the host.**
Steady-state VRAM after the test suite: 10,245 / 8,548 / 10,291 MiB (about 2 GiB free per GPU); host RAM used 6 GiB.

## 4. Functional validation (direct to the backend, `tools/n_functional.py`, results `results/phase_n/n1_functional.json`)

**11/11 passed**, every check has a machine-verifiable expected answer:

| Check | Verification | e2e |
|---|---|---|
| text | answer contains "Paris" | 0.31 s |
| coding agent | generated `is_prime` executed against 6 asserts | 1.39 s |
| single image | "2" blue squares | 1.04 s (920 prompt tokens) |
| multi image | light-on frame identified (1) | 1.76 s |
| native video | ball direction "left to right" (5 s clip) | 1.97 s (1196 tokens) |
| JSON schema + image | `{"blue_squares":2,"red_circles":3}` | 1.68 s |
| streaming | 1–5 in order, TTFT 0.26 s, usage chunk present | 0.36 s |
| tool calling (non-stream) | `get_weather(city="Paris")` | 0.65 s |
| tool calling (stream) | `get_weather(city="Tokyo")` assembled from deltas | 0.45 s |
| image + tool calling | `record_count(color="blue", count=2)` | 1.48 s |
| agent tool loop | tool result fed back, final answer names `fibonacci_checksum` | 1.56 s |

MTP-2 was active during the run (draft acceptance 78–89 % in the log lines seen, e.g. 76/98).
Thinking, 128K long-text fill and a long coding task were not part of this check; they were validated in Phases J and L on the same configuration.

## 5. Conclusions / limitations

* Text, coding agent, images, multi-image, native video, JSON schema, streaming and tool calling (including image+tool) all work on **one** llama-server process with one copy of the weights.
  This is the same process type that Phase L ran for vision; unifying only required adding `--video-ffmpeg-dir` and `--metrics`.
* This phase does not use the `-np`/`-kvu` multi-slot settings; they are measured in N6.
* The backend key is internal. Clients will use gateway-issued keys (N2).
* Production on 8090 was not touched and stays down; the unified instance is the 8091 test backend.
