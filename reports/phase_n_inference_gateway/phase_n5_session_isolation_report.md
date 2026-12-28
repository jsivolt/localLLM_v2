# Phase N5 — Context & Session Isolation

## 1. Model
* The Gateway is **content-stateless** (OpenAI semantics): each client sends its own history; the Gateway never stores, replays or merges prompts. It tracks only metadata per `(client_id, session_id)`: request count, estimated tokens, last-seen.
* IDs: **Client ID** = authenticated API-key identity; **Session ID** = `X-Session-Id` (validated `[A-Za-z0-9_.:-]{1,96}`), namespaced by client so identical strings from different clients never collide; **Request ID** = `X-Request-Id`/`X-Task-Id` returned on every response.
* Lifecycle: idle TTL 3600 s (ephemeral 60 s), max 64 sessions per client (LRU eviction of that client's oldest), `DELETE /api/sessions/{id}` (own sessions only).
* **Stateless classes (camera, printer, batch)**: a fresh session id per request and `cache_prompt=false` is forced → no prefix of their requests is ever cached or reusable, and they never inherit another client's cache/slot content.
* **Coding Agent** keeps `cache_prompt=true`; its history is whatever OpenCode sends. Camera/printer history is never appended to it (they are separate stateless requests).
* **Over budget → explicit `400 context_length_exceeded`** (error policy; no silent trimming — the client owns compaction, matching OpenCode's compaction buffer). The check counts `text + visual tokens + max output`; visual tokens are estimated from image size / video duration (cap ≈ 2200 per image, matching the encoder cap); the backend remains the authority.

| Class | Context budget | Default / max output |
|---|---:|---:|
| coding_agent | 131072 | 4096 / 16384 |
| interactive_vision (webui) | 32768 | 512 / 2048 |
| camera | 8192 | 256 / 512 |
| printer | 8192 | 256 / 512 |
| batch (video) | 65536 | 1024 / 2048 |

These are **request budgets** only; no per-task KV cache is allocated (the KV cache is the backend's single 131072-token slot at np=1).

## 2. Live tests on the real backend (`tools/n5_isolation.py`) — **21 / 21 pass** (`results/phase_n/n5_isolation.json`)
| Check | Result |
|---|---|
| Coding agent recalls a secret placed in its own history | PASS (`ZX-PINEAPPLE-7731`) |
| `opencode2`, `camera_front`, `printer_p1s`, `batch_video`, `webui` ask for that secret, even using the *same session-id string* | all answered `UNKNOWN` — PASS ×5 |
| Camera request containing a marker word → printer asks for it | `UNKNOWN` — PASS |
| Repeated identical camera request: `cache_n` | 0 and 0 (cache never reused) — PASS |
| Coding agent repeated prefix in its session: `cache_n` | 1619 (cache reused) — PASS |
| Session list shows only own sessions; other client's `DELETE` of the same id string cannot remove mine; camera sessions ephemeral and unique; camera cannot read coding task by id | PASS ×4 |
| Malformed session id (`../../etc`) | 400 — PASS |
| Single 4K image | prompt 2101 tokens (encoder-capped), fits camera 8K budget — PASS |
| Camera request with 5 × 1080p images (est. 11,011 + 256 > 8192) | 400 `context_length_exceeded` — PASS |
| Camera `max_tokens=4000` | clamped to class cap (≤512); 200 — PASS |
| Camera 720p snapshot | 907 prompt tokens, fits 8K — PASS |
| Coding agent request est. 150K + 16K | 400 `context_length_exceeded` — PASS |
| webui 32K budget; camera self-declaring `interactive` | 400 / 403 — PASS |

e2e fake-backend tests also assert task-id/session ownership (a client cannot read or cancel another client's task).

## 3. Limits / residual risks
* At np=1 the llama-server holds **one** live context; isolation of content between clients rests on (a) the stateless cache policy and (b) llama.cpp only reusing exact token prefixes. A different client can only observe a *timing* side channel (cache hit speed), not content; NOT further tested.
* The budget estimator is deliberately conservative (3 bytes/token): a long non-English or repeated-word text can be rejected before the real token count would exceed the budget (e.g. 40,000 repeated words ≈ 40K real tokens was rejected by the 32K class). Coding Agent 128K is honoured up to the estimate; clients near the limit should rely on compaction (15 % buffer).
* Conversation-history trimming is not done server-side by design (see above); NOT IMPLEMENTED: `trim_oldest` policy.
* Slot affinity for np>1 is delegated to llama.cpp's prompt-similarity matching (evaluated in N6).
