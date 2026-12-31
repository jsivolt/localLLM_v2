# Real-Time Web Validation (Phase A4)

Official web demo (`run.py --web`), loopback only (`127.0.0.1:18884`, port verified free beforehand, Host/Origin checks in the server). GPU 0, Thinker Q4_K_M / Encoder original / Talker Q5_0, `--context 131072`.

## Method — important limitation

The host is headless (no sound card, no browser session), so **a human microphone/speaker/browser test was not performed**. Instead `scripts/ws_client.py` speaks the demo's exact WebSocket protocol (`/api/conversation`): it streams 400 ms float32 PCM frames paced in real time (digital silence between utterances), simulates the browser's playback acknowledgements at real-time 24 kHz, and sends `interrupt` controls. Speech inputs are synthetic Piper TTS clips (zh/en). Frame-capture time of a real microphone (up to 400 ms) and browser playback buffering are **not** included in the numbers below.

## Results

| Item | Result |
|---|---|
| Streaming audio input (microphone path) | Protocol path validated with paced PCM; real microphone **not tested** |
| Streaming speech output | 102 scenarios, 102/102 got first audio; `speech_finished` for every uninterrupted reply (21/21) |
| Full duplex conversation | Model decides listen/response/silence per 400 ms chunk while audio plays; replies coherent in both languages |
| User barge-in by voice (user speaks over the reply) | **41/41** cancelled (`cancel_audio`, reason `model_listen`), no stale-epoch audio after cancel |
| Manual interrupt (UI button message) | **40/40** cancelled (`manual`), 0 stale packets |
| Resumption after interruption | 81/81 follow-up questions (language switched each time) answered |
| zh ↔ en switching | Each interruption scenario asks a follow-up in the other language: 81/81 OK; first audio language auto-detected per reply |
| Delegation preview | zh and en “check flights … book … email my manager” → one `task` event `status: preview` with a read-only goal (“…仅查询，不修改预订” / “only query, do not book or change”). No agent was contacted; `delegation_mode=disabled` was used for all other tests |
| **30-minute continuous run** | **1814 s, 4534 chunks, 102 scenarios, 0 errors, 0 crashes, server log clean** |
| Deadline | per-chunk latency (queue + step) p50 56 ms, p95 88 ms, p99 98 ms, max 113 ms; **0 / 4534 over 400 ms** |
| Resources during soak (GPU0) | VRAM 8825 → 9821 MiB peak (flat after warm-up, 12288 total); GPU util mean 21 %, p95 66 %, max 96 %; server CPU ≈ 114 % mean (1 core+); RSS 1.29–1.37 GB (no growth); system RAM used ≤ 4.4 GiB |

Latencies (client-side, from send of the last user speech frame):

| Metric | p50 | p95 | max |
|---|---:|---:|---:|
| Time to first audio (all 102) | ≈ 519 ms | ≈ 637 ms | 646 ms |
| Manual interrupt → `cancel_audio` | 0.7 ms | 0.9 ms | 1.0 ms |
| Voice barge-in → `cancel_audio` | 64 ms | 460 ms | 479 ms (decision lands in the same or next 400 ms chunk) |
| Resume (new question → first audio) | 519 ms | 640 ms | 645 ms |

Interruption success: **81/81 = 100 %** (≥ 90 % over ≥ 20 required).

## Finding: default context ends a call after ~2.7 min

With the default `--context 8192` the first 30-min attempt failed after 406 chunks with `Context exhausted. Open a new session` (UI message “已达到上下文上限，请重新通话”): ≈ 20 context tokens per 400 ms chunk. That run is kept as `results/ws_soak_ctx8192.jsonl`. Re-running with `--context 131072` (max supported; KV 864 MiB) passed the 30 min with headroom (~90k tokens used of 131k → ≈ 45 min ceiling per call; a longer call needs a restart/reconnect). `run_web.sh` uses 131072.

## Not verified / open items

* Real microphone, echo/AEC, browser playback quality and audible voice quality (needs a 10-minute manual browser check, see `deployment_manual.md`).
* Voice-barge-in used a scripted “wait, stop…” utterance; backchannel (“uh-huh”) vs. real interruption discrimination was not stress-tested.

Artifacts: `results/ws_soak.jsonl`, `results/soak_res.csv`, `results/soak_analysis.json`, `results/ws_deleg.jsonl`, `logs_web_ctx128k.log`.
