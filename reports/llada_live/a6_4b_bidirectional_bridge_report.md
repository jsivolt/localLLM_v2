# A6.4B — Bidirectional Audio Bridge Report

**Verdict: PARTIAL PASS.** The half-duplex loop (camera mic → LLaDA → SegmentScheduler → camera speaker → mic resume → LLaDA) ran for 5 minutes with 0 errors, 27/27 clips played, 0 stale submissions and one reply per prompt. All prompts were **labelled synthetic injections** (`audio/*_q*.wav`, the Phase A test speech), not a human speaking; audible quality and acoustic self-excitation were **NOT VERIFIED** (no one listened, no external recorder).

## 1. Components

New: `session_state.py`, `camera_voice_session.py`, `run_camera_voice.py`, `start_camera_voice.sh`, `stop_camera_voice.sh`. Reused unchanged except for a scheduler event hook (`on_event`: play_started / clip_done / drained): `CameraMCPClient`, `CameraSpeakerProvider`, `SegmentScheduler`, `AudioCodec`, `CameraMicrophoneProvider` (A6.4A).

State machine: `IDLE → LISTENING → RESPONDING → PLAYING → RESUMING → LISTENING`, plus `RECOVERING`, `ERROR`, `STOPPED`. Transitions are validated (illegal ones raise and are counted). In `PLAYING` and `RESUMING` captured mic blocks are discarded in memory and counted. One LLaDA WebSocket is kept for the whole session (no model reload, context retained).

## 2. Protocol timing findings (LLaDA)

1. **Reply generation is driven by input frames.** The server only generates per received 400 ms frame, so the bridge must keep a 400 ms cadence while the camera mic is paused. It sends the explicit zero frame (`b"\0"`) as **labelled synthetic silence**. It is counted as `synthetic_silence_frames` and excluded from real-audio coverage. This is not real full-duplex listening — the mic is paused, the model hears nothing.
2. **Playback window.** The LLaDA server admits speech audio only while ≤ 400 ms is un-acknowledged, and errors after 30 s without acks. With 1600 ms camera clips, acking on audible completion would deadlock. **Deviation:** the bridge acks a packet when it is accepted into the bounded scheduler buffer (blocking under backpressure). This is a buffer hand-off ack, not audible-playback evidence. Audible completion is decided independently from the camera's playback counters. Consequence: the model's idea of "what the user has heard" runs ahead of the speaker by up to the buffer (≤ 6.4 s), so a user barge-in cannot be mapped precisely to what was heard. Barge-in is not supported in half duplex anyway.
3. The server-side silence gate (−60 dB) canonicalises digital silence, so synthetic zero frames do not look like a room floor.

## 3. Multi-clip replies

A reply of N clips must not look like N new user turns. Findings:
- Scheduler prefetch keeps the next clip ready, so the camera does **not** resume the mic between back-to-back clips: a 4-clip reply produced exactly **1 pause and 1 resume** (20/20 in A6.4C; 27 clips in 8 replies here → 8 pauses, 7 resumes + 1 in flight at shutdown).
- The session state still toggles PLAYING↔RESUMING on each clip (20 such flips in the run) but stays in the discard set, so no inter-clip mic audio reaches the model.
- After the last clip: RESUMING until the mic is streaming again and an 800 ms hold-off elapsed (hold-off blocks are discarded), then LISTENING.

## 4. Closed-loop run (speaker enabled, 1600 ms aggregation, 300 s)

Prompts: zh/en alternating, every 40 s, injected in LISTENING.

| Metric | Value |
|---|---|
| Injections / replies | 8 / 8 (no repeated, no unprompted reply) |
| Clips played / failures | 27 / 0 |
| Stale audio submissions | 0 |
| WS errors / session errors | 0 / 0 |
| Mic blocks discarded during reply | 2 (mic was paused at the camera for most of the reply) |
| Real blocks sent / synthetic-silence frames / injected frames | 524 / 142 / 84 |
| Real audio coverage while listening | 100 % (0 unexplained gaps, 0 HTTP drops) |
| Camera pauses / resumes | 8 / 7 (last reply in flight at shutdown) |
| Injection end → `speech_started` | 0.47–0.87 s |
| Injection → first `play_audio` accepted | 1.55–2.64 s (median ≈ 1.8 s) |
| LLaDA chunk latency P50 / P95 / max | 44 / 60 / 81 ms |
| Sender tick lateness P95 / max | 1.8 / 2.8 ms |
| Exit state | STOPPED; camera stream stopped by the bridge (its own) |

**False turn-end / repeated reply / self-excitation:** none seen — one reply per prompt and no reply between prompts in this run. In contrast, the 30-minute quiet-room run (A6.4A) produced 3 unprompted replies, so unprompted replies are a model/ambient behaviour, independent of the speaker. Acoustic feedback from speaker to mic is mostly prevented because the camera pauses the mic during playback; the remaining risk window is the post-resume tail, covered by the 800 ms hold-off. **Not verified acoustically** (no recorder, no listener). The camera speaker is 30 % software gain (unchanged).

## 5. Resource management

- Connections: 1 MCP control client, 1 uploader, 1 player (persistent `requests.Session`s) + 1 dedicated GET for the audio stream = 4. No HTTP 503 in any test; the camera limits clients to 1 per stream.
- Bounded queues: mic 20 blocks, mic backlog 2, scheduler buffer 6.4 s, ≤ 2 prefetched clips (< camera cache 4).
- Stop (SIGTERM / `stop_camera_voice.sh`): scheduler cancel, ws `stop`, stops **only** the stream this process started. Volume is never called.

## 6. Tests

Unit: state machine, mic discard in PLAYING/RESUMING, backlog bound, ack-without-speaker, stale audio counting (3 session tests) and the mock-camera scheduler/provider tests. The live closed-loop run above is the integration test (results: `results/a64/b_closed_loop.json`).

## 7. Not verified

Human speech input; audible quality/intelligibility of replies; acoustic feedback; barge-in (disabled by design in half duplex); `delegation_mode` kept `disabled`.
