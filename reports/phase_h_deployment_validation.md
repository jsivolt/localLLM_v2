# Phase H — Final Deployment and Validation

Host AI-06. All steps below were executed on the machine; outputs are from `logs/service_*.log`, the terminal sessions of this run, and `results/benchmark_results.csv` (phase `H` rows = single-GPU tuning).

## 1. Deployed service

| item | value |
|---|---|
| server | `llama.cpp/build/bin/llama-server` (commit `22089e2be17c78565b3a63f3d3a2285ff008f83e`, build 13494) |
| port | **8090** (free at deployment, checked before start; the benchmark harness used 8091) |
| bind | `0.0.0.0` (LAN 192.168.1.185 and ZeroTier 172.30.100.6); `HOST=127.0.0.1 scripts/start_inference.sh` restricts to loopback |
| default profile | `agent` (128K ctx, q4_0 KV, MTP-3, `-ub 512`, 8 GiB prompt cache) |
| model alias | `qwen4-35b-a3b` (stable name for clients; `/v1/models`) |
| auth | mandatory API key from `configs/api_key` (mode 600, generated with `secrets.token_hex`, **never printed in reports/configs**; OpenCode reads it from `LLAMA_API_KEY`) |
| state | `run/llama-server.pid`, `run/profile`; logs `logs/service_<profile>.log` |

The service is currently **running the `agent` profile**.

### Profiles (`configs/optimal_config.json`)

| profile | devices | ctx | KV | MTP | `-ub` | validated through the real scripts (canary PASS) |
|---|---|---|---|---|---|---|
| agent | CUDA0+CUDA1 layer split | 131072 | q4_0 | N=3 | 512 | decode 96.5 tok/s (short), 78 tok/s after a 118K prompt; cached 15K prefix TTFT 0.24 s |
| speed | CUDA0+CUDA1 | 16384 | f16 | N=3 | 1024 | decode **105.5 tok/s** (200-number test, draft 667/669), 15K prompt PP 1579 |
| long_context | CUDA0+CUDA1 | 131072 | q4_0 | off | 1024 | decode 62.5 tok/s short; 118K needle PP 1547, TG 52.6 (Phase G) |
| single_gpu | CUDA0 only (GPU1 stays free, 91 MiB used) | 32768 | f16 | off | 4096 (`-b 4096`) | decode 34.7 tok/s short, 15K prompt PP 1288, 28.6K needle PP 1144 / TG 32.2 |

Single-GPU tuning (32K ctx, needle@50 ×3, all correct): `-ub 512` PP 340; `-ub 1024` PP 553 (q8_0 KV the same, 560); `-ub 2048` PP 848, TG 33.4; **`-ub 4096` PP 1144, TG 32.2** — chosen (PP +35 % for −3.6 % TG). On one 12 GB card most experts run from host RAM (RSS ≈ 19.7 GiB), so larger micro-batches amortise the PCIe weight traffic.

## 2. Validation results

| check | result |
|---|---|
| Health check (`scripts/health_check.sh`) | HEALTHY: process alive, `/health` 200, model name, per-GPU VRAM (exit 0). On a killed server: NOT running / HTTP 000 / UNHEALTHY (exit 1) |
| Startup correctness canary (`scripts/canary.py`, run automatically by start; `CANARY=0` skips) | auth (wrong key → 401, no key → 401, right key → 200), arithmetic 17×23 = 391, OpenAI tool call (`read_file` with correct JSON args), ~4K-token recall of a random tag — **all PASS in every profile, every start**. A failing canary stops the service and exits 2 |
| Authentication | `/v1/*` without key: 401 on 127.0.0.1, 192.168.1.185 and 172.30.100.6; with key: 200. `/health` is deliberately unauthenticated (llama-server default; status only) |
| LAN / ZeroTier | requests to the host's own LAN and ZeroTier addresses succeed (listener `0.0.0.0:8090`). **A request from a separate remote machine was not made — NOT TESTED** (ZeroTier membership/ACLs are managed outside this host) |
| Public exposure | none configured: no public IP on the host, no port forwarding, nothing opened in any firewall by this work. Firewall state could not be inspected without root (NOT TESTED) |
| Restart validation | `stop_inference.sh` → port freed, pid file removed → `start_inference.sh agent` → healthy in ~14 s, canary PASS (done twice, plus once after a full `setup_llamacpp.sh` re-run) |
| Failure paths | double start refused ("already running"); start with port 8090 occupied refused without touching the other process; `kill -9` of the server → health reports UNHEALTHY; `stop` on a dead service exits 0 and confirms the port is free |
| OpenAI API | `/v1/models`, `/v1/chat/completions` (stream and non-stream), `tools`/`tool_calls`, Jinja template, thinking: `reasoning_content` returned separately by default (answer `156` for 12×13) |
| `reasoning_effort: "medium"` | rejected by the chat template with HTTP 400 (supported: low, high, xhigh) → not used in any config |
| Prompt cache | 14.9K-token prompt: first request 13.96 s (PP 1081), identical repeat 0.24 s (`cache_n` 14890, 4 new tokens) |
| OpenCode end-to-end | OpenCode 1.2.16 on this host: `OPENCODE_CONFIG=configs/opencode_config.json opencode run -m qwen-local/qwen4-35b-a3b "read b.txt …"` → the model called the Read tool and answered correctly (`beta`); the ~10.9K-token OpenCode system prompt was processed and cached |
| `setup_llamacpp.sh` | idempotent re-run finished with rc 0 (CUDA step skipped, same commit and flags rebuilt as build 13494, both GGUF shards SHA256-verified and reused) |

## 3. Scripts

* `scripts/start_inference.sh [agent|speed|long_context|single_gpu]` — env `PORT`, `HOST`, `CANARY`; reads the profile's `server_args` from `configs/optimal_config.json`; generates `configs/api_key` on first use.
* `scripts/stop_inference.sh` — stops only the PID in `run/llama-server.pid` after checking it is `llama-server`; waits until the port is free.
* `scripts/health_check.sh [--canary]` — exit 0 healthy / 1 unhealthy.
* `scripts/canary.py` — the correctness canary (also usable standalone: `--port`, `--key-file`).
* `scripts/setup_llamacpp.sh` — rebuilds everything in user space (CUDA 13.0 redistributables, llama.cpp at the pinned commit, model verification).

## 4. OpenCode configuration (`configs/opencode_config.json`)

Written for the **installed OpenCode 1.2.16** (`provider` / `@ai-sdk/openai-compatible` schema) and validated with `opencode debug config`, `opencode models qwen-local` and the `opencode run` test above. To use it without touching the user's own `~/.config/opencode/opencode.json`:

```
export LLAMA_API_KEY=$(cat /home/sihot/localLLM_v2/configs/api_key)
OPENCODE_CONFIG=/home/sihot/localLLM_v2/configs/opencode_config.json opencode
```

(or merge the `qwen-local` provider block into the user's config). The base URL is the ZeroTier address `http://172.30.100.6:8090/v1`; use `http://192.168.1.185:8090/v1` on the LAN, or whichever address of this host the OpenCode machine can reach.

| setting | value | basis |
|---|---|---|
| context limit | 131072 | `agent` profile tested with 118K-token needle prompts and a 115.6K-token session |
| output limit | 16384 | generation stops cleanly with `finish_reason: length` at the window end (Phase G) |
| compaction | `auto: true`, `prune: true`, `reserved: 19661` (= 15 % of 131072) | the server never shifts context; overflow returns HTTP 400, so the client must compact first |
| thinking | on (`reasoning: true`; model thinks by default, `reasoning_content` returned) | verified |
| `reasoning_effort` | not set (medium is rejected by the template) | verified |

The newer OpenCode schema (`providers`, `compaction.buffer: "15%"`) is not used because the installed 1.2.16 does not read it; the absolute `reserved` value expresses the same 15 %.

## 5. System changes and rollback

No system-level change was made (no root, no packages, no kernel/driver/BIOS/GPU settings, no systemd units, no firewall rules, no change to `~/.config/opencode`). Everything lives under `/home/sihot/localLLM_v2`.

| change | rollback |
|---|---|
| llama-server process on 0.0.0.0:8090 | `scripts/stop_inference.sh` |
| `configs/api_key` (new secret) | `rm configs/api_key` (a new one is generated at next start; update `LLAMA_API_KEY` in clients) |
| user-space CUDA 13.0, llama.cpp build, models, logs | `rm -rf tools/cuda-13.0 llama.cpp models logs run` |
| existing services | none existed (Ollama and other llama.cpp installs were absent in Phase A); nothing else used port 8090 |

No boot-time autostart is configured (needs root or a user systemd session; **NOT configured**). After a reboot run `scripts/start_inference.sh agent`.

## 6. Open items

* Remote-client test over LAN/ZeroTier and firewall review: NOT TESTED.
* The API key travels in clear text over HTTP; acceptable on a private LAN/ZeroTier network, but do not forward the port to the internet. Put a TLS reverse proxy in front if needed.
* One request slot only (`-np 1`); concurrent clients queue.
