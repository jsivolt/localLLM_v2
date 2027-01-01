# A6.3A — Complete-clip playback on the MJSXJ02CM speaker

**Verdict: PARTIAL PASS.** Every interface, state-machine and safety criterion passed. Audible output, audio quality and intelligibility are **NOT VERIFIED** (no listener and no external recorder). The camera volume was unchanged at **30 %**, not the 15 % stated in the brief.

## Capability check (read-only)
- The MCP `initialize` and `tools/list` calls work. Server is `camera_mcp_server` v0.2.0. Transport is JSON-RPC over HTTP POST `/mcp` with a Bearer token. The token is read from `~/.mcp/mjsxj02cm` and never logged.
- `get_audio_capabilities`: g711a only, 8 kHz, mono, 40 ms frames. Limits: 131072 B per clip, 10 000 ms, 4 cached clips, TTL 60 s, 1 playback at a time. Completion is inferred from the clip duration, so the client must poll `get_audio_status`.
- `play_audio(clip_id)` takes a 16-hex clip id. It returns when playback has *started* and is refused while capturing. `stop_audio()` takes no arguments.
- `POST /audio/upload` takes `Content-Type: audio/PCMA` with a raw A-law body. The reply is `{clip_id, codec, sample_rate, channels, duration_ms, size_bytes, expires_in_s}`. Upload latency is about 8–60 ms.

## Implementation (`llada-live-lab/camera_audio_bridge/`)
| File | Role |
|---|---|
| `audio_codec.py` | Stateful 24 → 8 kHz resampler (161-tap Kaiser FIR, carried filter and decimation state). A-law encoder, checked exhaustively against `audioop`. Clip validation (≤128 KiB, ≤10 s). |
| `camera_mcp_client.py` | MCP and upload client. Retries only connect/timeout/5xx errors. Errors never contain the token. `close()` releases connections. |
| `camera_speaker_provider.py` | `upload_audio`, `play_audio`, `wait_playback_complete`, `stop_audio`, `get_status` (plus `stop_and_confirm`, `play_and_wait`). |
| `config.yaml` | Host, limits and policy (`volume_policy: unchanged`). |
| `tests/` | 18 unit/integration tests against a mock camera with fault injection, plus 1 skipped live test (`CAMERA_LIVE=1`). |

**Completion rule.** A clip counts as played only when `playback_state` is idle and `playback_counters.completed` (or stopped/failed) has advanced past the baseline taken just before `play_audio`. A successful `play_audio` reply alone is never treated as completion. `play_audio` is never blindly retried, because a lost reply may still have started playback; status is checked instead.

**Audio source.** The audio is real LLaDA Talker output (Q5_0, GPU 0): 10 zh and 10 en phrases (1.3–2.4 s) plus one long utterance per language (19.4 s and 16.1 s). No Piper or other TTS was used. Files are in `llada-live-lab/a63_audio/`.

## Live results (camera state machine)
| Test | Result |
|---|---|
| zh × 10 | 10/10 `completed`, 0 interface errors |
| en × 10 | 10/10 `completed`, 0 interface errors |
| Long speech, stateful resampler, 8 s clips | zh 19.4 s → 3 clips, en 16.1 s → 3 clips; all `completed`, counters consistent |
| Stop test ×3 | `stop_audio` request 33–53 ms; idle confirmed 48–82 ms later; `stopped` counter +1 each; state IDLE |
| HTTP failure: wrong credential (non-production test file) | `HTTP 401` raised, no retry; the next upload succeeded |
| HTTP failure: unreachable port | `ConnectionError`, marked retryable, retries exhausted |
| Oversize clip (11.25 s) | Rejected locally before any network I/O |
| MCP failure: unknown clip id | `isError` → `clip_not_found`; a normal playback afterwards `completed` |
| MCP failure: unreachable port | `ConnectionError`, marked retryable |

Latency (medians): conversion about 5 ms, upload 17–23 ms, `play_audio` request about 12–15 ms. Completion is detected about 210 ms after the nominal clip end (camera tail plus polling). That is the camera's own inferred completion, not sound at the speaker.

Counters went from started/completed 119/119 to 149/146 (+3 stopped, 0 failed). `last_error` was null, the helper had no restarts and `camera_mono_ms` was monotonic, so there was no camera restart. The clip cache never exceeded 4 and no upload was rejected for cache size. The camera retains 4 played clips until TTL or eviction.

## Acceptance
| Criterion | Status |
|---|---|
| LLaDA speech plays on the camera speaker | state-confirmed; **audibility NOT VERIFIED** |
| zh/en ×10 with no interface errors | PASS |
| No cache overflow | PASS |
| No camera process restart | PASS |
| Playback state correct | PASS |
| Volume unchanged | PASS (30 % before and after). **The brief said 15 %**; the user approved proceeding as-is. |
| Audio quality / intelligibility | **NOT VERIFIED** (needs a human listener) |

## Side effect on the existing microphone stream
A native mic stream owned by another client was active (`auto_pause`). After the first playback it went to `stopped`, with `playback_pauses` count 1 and resumes 0. At the end of the session it was still stopped. That is the camera's behaviour with that client; I did not start or stop the stream. See the A6.3B report.
