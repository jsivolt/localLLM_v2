# A6.4A — Camera Microphone Provider Validation

**Verdict: PARTIAL PASS.** The direct microphone path works (MCP start → HTTP stream → 8→16 kHz → 400 ms blocks → LLaDA WebSocket), with zero errors and zero unexplained gaps over a 30-minute run. Human Chinese/English speech responses are **NOT VERIFIED**: nobody spoke to the camera.

## 1. Interface audit (read-only, Phase 8C-7B)

| Item | Finding |
|---|---|
| Server | `camera_mcp_server` 0.2.0, streamable-http (stateless), 21 tools, firmware 3.4.2_0062 |
| Native streaming | Enabled, `playback_policy` `auto_pause` / `reject`, half-duplex mode |
| `start_audio_stream` | `max_duration_s` 10–14400 (3600), `connect_timeout_s` 5–120 (30), `playback_policy`. Refused while a capture or playback runs. Second start → `stream_busy` |
| `stop_audio_stream` | No arguments, idempotent |
| Limits | 1 stream, 1 client (second GET → HTTP 409 `stream_busy`), ring 256 frames (10 s) |
| Ownership at audit time | No active stream (an earlier stream was in state `stopped`). No conflict, so no foreign stream was touched. The provider refuses to start if any stream is active |
| Volume | 30 % throughout and unchanged (the earlier "15 %" was already found to be 30 % in A6.3) |

**Stream format** (`X-Audio-Format: g711a;rate=8000;channels=1;frame=320;record=astream1`, chunked). There is no vendor spec on the host; the record layout below was **reverse-engineered by observing a stream this bridge owned** (headers and control payloads only; audio payload never stored). Little endian, 24-byte header + payload:

| Offset | Field |
|---|---|
| 0 | u16 magic `0x5AA5` |
| 2 | u8 type: 1 DATA (320 B = 40 ms A-law), 2 CONTROL |
| 3 | u8 flags: bit0 DISCONTINUITY, bit1 RESUME, bit2 FIRST |
| 4 | u16 epoch |
| 6 | u16 payload length |
| 8 | u32 seq (40 ms frame counter; continuous within an epoch, jumps over a pause) |
| 12 | u32 camera mono ms |
| 16 | u32 pts µs (+40000 per frame) |
| 20 | u32 aux (opaque, constant 30 on DATA) |

Control payloads: HELLO `01 01 01 00 40 1f 40 01`; PAUSED `02 03 …` (reason 3 = playback); RESUMED `03 03 <gap_frames u16> <paused_ms u32>` (matches `planned_pause_gap` / `paused_ms_total`). Network chunks are not record-aligned (32 B HELLO, 344 B records, sometimes 688 B) — the parser is chunk-independent.

**Deployed version / hash.** The camera MCP is not in git, and camera files are not accessible from the host. Only the version strings above are verifiable through MCP. **A `sha256` of the deployed binary could not be obtained** without camera-side access; I did not attempt it. Rollback target, if ever authorised: `mcp.8c6` (not `mcp.prev`).

## 2. Implementation

`audio_stream_parser.py` (incremental, resync on bad magic, 64 KiB bounded), `camera_microphone_provider.py` (`start/frames/get_status/reconnect/stop/stats`), `llada_audio_client.py` (ws client), stateful 8→16 kHz resampler in `audio_codec.py`.

Pipeline: A-law → PCM16 → stateful ×2 Kaiser FIR (constant 2.5 ms group delay, uncompensated) → float32 → 6400-sample blocks. Epoch change, sequence gap or reconnect resets the resampler and drops the partial block, so discontinuous audio is never joined. Bounded queue (20 blocks, drop-oldest with counter). Read timeout 10 s (pause gaps are up to ≈3 s). Only a stream started by the provider is stopped. Nothing is written to disk.

Unit tests: parser at arbitrary chunk sizes (1…1000 B), resync, bounded buffer, chunked vs one-shot resampling identical, block/epoch/pause handling against a mock HTTP stream, gap detection without concatenation, refusal to take over a foreign stream. All pass (28 tests in the package).

## 3. Live results — real camera mic → LLaDA, no speaker

Protocol: `start{chunk_ms:400}`, one 6400-sample float32 frame per 400 ms, `accepted` + `chunk` per frame. LLaDA Q4_K_M/original/Q5_0, context 131072, GPU 0.

| Run | Frames (camera) | Blocks | Coverage | Unexplained gaps | HTTP drops | WS errors | LLaDA chunk latency P50/P95/max |
|---|---|---|---|---|---|---|---|
| 60 s | 1500 | 150 | 99.4 % | 0 | 0 | 0 | 42 / 61 / 67 ms |
| 5 min | 7500 | 750 | 99.8 % | 0 | 0 | 0 | 43 / 45 / 53 ms |
| 30 min | 44 999 | 4499 | 99.97 % | 0 | 0 | 0 | 52 / 61 / 113 ms |

Camera-side status after each run: `coverage_percent` 100, `lost_unexpected` 0, `ring_dropped` 0, `invalid` 0. Coverage here = real audio ms ÷ listening wall time; the missing 0.03–0.6 % is stream start-up before the first frame. Sender cadence held 400 ms (tick lateness P95 ≈ 2 ms, max ≈ 3 ms). Two synthetic-silence frames per run were sent before the first mic block; they are counted separately and excluded from real coverage.

**Mic stop / restart:** 3 stop→start cycles, first block after start 0.56–1.05 s, 0 gaps, camera state `stopped`/`end_reason stopped` each time. The 5 forced HTTP disconnects (A6.4C) also recovered with the same stream.

**Protocol compatibility:** 6400 float32 LE samples at 16 kHz accepted in every run; no `error` events.

**Observation (model behaviour):** in the quiet room the model started unprompted replies — 1 in 60 s, 0 in 5 min, 3 in 30 min (scripted-sounding text such as an order-number lookup). Whether ambient speech in the room triggered them is unknown. With the speaker enabled such replies would be audible; see A6.4B.

## 4. Not verified

- Chinese / English **human** speech understanding and response through the camera mic (no human present; synthetic input was not used for A6.4A).
- Audio quality / sensitivity of the camera mic for speech.
- Camera mic 16 kHz band-limiting: 8 kHz source, so content above 4 kHz does not exist; ASR-like quality impact unknown.
