# A6.3B — Low-latency segmented playback

**Verdict: PARTIAL PASS.** Segmented playback is stable, bounded and cancellable. Two criteria could not be verified: microphone pause/resume, and audible latency. Continuity is limited by a fixed per-clip overhead on the camera.

## Design (`segment_scheduler.py`)
Talker 80 ms frames → bounded frame buffer (6.4 s, `push_frame` blocks or refuses = backpressure) → aggregator thread (one stateful resampler per session, A-law, cut at `aggregation_ms`, upload) → FIFO ready queue → **one** player thread (`play_audio` → completion confirmed from camera state → next clip).
- **Clip cache.** At most 2 uploaded-but-unplayed clips (`max_prefetch`), validated against the camera limit of 4.
- **TTL.** Clips older than 55 s are dropped, never played.
- **Clip IDs.** Each clip is tracked from upload to completion; a tail clip shorter than the aggregation size is flushed at the end.
- **Cancellation.** `cancel()` increments a session id under the lock that guards `play_audio`. After it returns, nothing of the old session can be submitted. Queued clips and frames are discarded and counted as stale, and a running clip gets `stop_audio`.
- **Camera state machine.** No concurrent `play_audio` (one player, guarded by the lock). Uses only the public MCP/HTTP interface.
- **Error handling.** Transient status errors keep polling. An upload failure drops only that clip. A lost `play_audio` reply is resolved from the `started` counter.

## Results: live Talker frames on GPU 0 → camera (10 trials per setting; zh and en alternating, 7.3–8.4 s each)
| Aggregation | Clips | Failed / dropped | First-play proxy p50 / p95 | Inter-clip gap p50 / p95 / max | Playout RTF p50 (max) | Extra time per utterance |
|---|---|---|---|---|---|---|
| 400 ms | 200 | 0 | 151 / 348 ms | 254 / 357 / 557 ms | 1.72 (1.83) | +5.6 s |
| **800 ms** | 105 | 0 | 230 / 287 ms | 249 / 372 / 401 ms | 1.40 (1.44) | +3.1 s |
| 1600 ms | 55 | 0 | 401 / 453 ms | 268 / 353 / 359 ms | 1.26 (1.28) | +2.1 s |
| 3200 ms | 30 | 0 | 812 / 847 ms | 252 / 353 / 367 ms | 1.21 (1.24) | +1.7 s |

- **Inter-clip gap.** It is measured on the host, from the nominal end of a clip to the moment the next `play_audio` is accepted. It is therefore an upper bound on audible silence. It is about 250 ms regardless of clip size, so it is a fixed per-clip cost (camera tail and settle, plus completion inference and polling).
- **Relative cost.** The silence fraction is about 31 % at 800 ms, 16 % at 1600 ms and 8 % at 3200 ms of audio.
- **"First-play proxy".** It is the time from the first frame pushed to the first `play_audio` accepted. Audible latency is **NOT VERIFIED**.
- **Stability.** Across 390 clips: 0 upload failures, 0 play failures, 0 dropped clips, max outstanding 2 (≤4 cache), max queue depth 2.

## Cancellation / stale audio (800 ms, 10 trials, mid-utterance)
- `cancel()` took 27–99 ms. Camera idle was confirmed 5–80 ms later.
- Leaked plays (`started` increments in the 3 s after cancel): **0/10**.
- A new session after each cancel played only its own audio (2 clips each) and never any old clips: **10/10**.
- 0 transport errors.

## Capture coordination: **NOT VERIFIED**
- The existing native mic stream was active when I started. The first `play_audio` paused it; it ended `stopped` with `playback_pauses.count=1`, `resumes=0`, `client_drops=2`. It stayed stopped for the rest of the session.
- I did not start a stream or change any stream or duplex setting, so **pause/resume correctness, repeated pause/resume and switching cost could not be measured**. I deliberately did not restart the other client's stream.
- **Follow-up.** Whoever owns that client should confirm whether the drop is a client-side reconnect issue; the camera recorded `resume_failures=0`.

## Problem found and fixed while testing
Leaking one HTTP session per scheduler made the camera answer `HTTP 503` (empty body) to MCP calls, and a playback thread then died. After I reused three long-lived connections (uploader, player, controller), no 503 occurred in 390 clips or in 10 cancellation trials. The player now survives transient status errors. **The camera tolerates only a few concurrent connections, so use one shared client pair.**

## Acceptance
| Criterion | Status |
|---|---|
| At least one stable segmented configuration | PASS (all four, 0 failures) |
| Within the camera clip-cache limit | PASS (max 2 outstanding) |
| No old-session audio in a new session | PASS (10/10) |
| No submissions after stop | PASS (0 leaks) |
| Mic pause/resume correct with mic stream enabled | **NOT VERIFIED** |
| Best aggregation length recommended | see below |

## Recommendation
- **Best measured length: 1600 ms.** It has an audible-start proxy of about 0.4 s and about 16 % silence per clip, and it is the best trade-off between start delay and continuity.
- **800 ms (the preferred experimental setting).** It has about 31 % silence, so speech will sound chopped. It is acceptable only if start latency matters most.
- **Better option (not implemented).** Use a short first clip (about 800 ms) for a fast start, then 3200 ms clips to cut the silence to about 8 %.
- **Playout RTF.** No setting reaches real-time playout: RTF is 1.2–1.7 because of the fixed overhead per clip. Only batching fewer, longer clips lowers it.
