# Phase L2 — Vision Encoder Deployment

## 1. Vision encoder file

| Item | Value |
|---|---|
| Source | `https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF` → `mmproj-F16.gguf` (Unsloth) |
| Local pre-check | no mmproj file existed under the project `models/` directory before download (main model **not** re-downloaded) |
| Path | `/home/sihot/localLLM_v2/models/mmproj/mmproj-F16.gguf` |
| Size | **899,283,200 bytes** (857.6 MiB model size per loader; matches the ~899 MB estimate and the Hub listing, per the download-time check in this phase) |
| SHA256 | `3805de49141d2695d7d399ec67766b9f9d9b5f7b00050c1f3e78b3793be77ac6` — **identical to the LFS oid published by the Hub** |
| GGUF | v3, 334 tensors, 28 KV, `clip`/`mmproj`, projector `qwen3vl_merger`, `general.name = Qwen4-35B-A3B`, quantized_by Unsloth, F16 (`file_type 1`) |
| Compatibility | projection_dim 2048 = LLM embedding length 2048; loads and answers correctly (below). Other precisions on the Hub (BF16 903 MB, F32 1.79 GB) were not downloaded. |

## 2. Deployment

`scripts/start_vision_server.sh [tag]` (new; also copied to this folder). It reuses the verified Phase J 3-GPU recipe and appends `--mmproj`:

```
llama-server -m …/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf --alias qwen4-35b-a3b
  --device CUDA0,CUDA1,CUDA2 --split-mode layer -ngl auto -fitt 64 -c 32768 -t 6 -b 2048 -ub 2048
  --load-mode none -fa on -np 1 --cache-ram 4096 --mmproj …/mmproj-F16.gguf
  --host 127.0.0.1 --port 8091 --api-key-file configs/api_key --jinja --no-webui
```

* Port 8091 (production 8090 refused by the script), loopback by default (`HOST=0.0.0.0` only exposes the LAN; API key always required).
* PLE untouched (still `CPU_Mapped` lazy), layer split, f16 KV (best KV in J7), **MTP off**, flash attention on.
* Every flag was checked against `llama-server --help` of this build (see L1 §2). `--load-mode none` etc. are the Phase J flags.
* Startup canary `scripts/vision_canary.py`: sends `count_shapes_640.png`, expects "2 blue squares" → **PASS** (260 prompt tokens).
* Load time 6–8 s (warm page cache). Server startup logs show the vision warm-up (`warmup with image size = 1472 x 1472`, flash attention on).

Defaults reported by the loader worth knowing:
* `image max tokens is capped to 2116 by default, the model supports up to 4096` (`--image-max-tokens`).
* `Qwen-VL models require at minimum 1024 image tokens to function correctly on grounding tasks … try --image-min-tokens 1024` (explored in L6).

## 3. Extra VRAM consumed by the vision encoder (3 GPU, 32K, f16 KV, MTP off; measured with `nvidia-smi`, `tools/l_l2.py`)

| State | GPU0 | GPU1 | GPU2 |
|---|---:|---:|---:|
| Text only (no mmproj), idle | 8739 MiB | 8018 MiB | 8715 MiB |
| + mmproj, idle | 9847 MiB | 8018 MiB | 8715 MiB |
| **Δ (idle)** | **+1108 MiB** | 0 | 0 |
| after 640×360 image | 9891 | 8038 | 8735 |
| after 1280×720 | 9931 | 8050 | 8747 |
| after 1920×1080 | 10001 | 8072 | 8769 |
| after 3840×2160 | 10005 | 8072 | 8769 |

Breakdown from the log: mmproj weights **857.6 MiB** + vision compute buffer **248.1 MiB** (sized by the 1472×1472 warm-up) + ~2 MiB CPU compute buffer (24.9 MiB host) ≈ 1.1 GiB, all on **CUDA0** (the first `--device`; `-mmdev` follows `--device` by default). Runtime peak adds ≤ ~160 MiB on GPU0 at 4K input (LLM compute-buffer growth for 2074 tokens), +50 MiB on GPU1/GPU2.

Layer allocation did **not** change (CUDA0/1/2 model buffers 7581/6640/7436 MiB with and without mmproj). This build's server does budget for the projector: with `--mmproj` the fit log shows `CUDA0 … target of 1169` MiB versus `64` MiB text-only, i.e. the server adds the projector's estimated worst-case memory (1105 MiB; source: `server-context.cpp`, "adding … MiB to fit_params_target") to the first device's fit target. At 32K there was ample room, so no layer moved; on tighter configs (1–2 GPU, large context) `-fit` will instead push layers/experts away from CUDA0 (examined in L5/L6).

## 4. Rollback

`scripts/stop_vision_server.sh <tag>` stops only the vision instance (own pid file `run/vision-<tag>.pid`). Removing `models/mmproj/` and `scripts/*vision*` reverts everything; production configs are untouched.
