# A6.4 — Summary

| Phase | Verdict |
|---|---|
| A6.4A Camera microphone provider | **PARTIAL PASS** |
| A6.4B Bidirectional audio bridge | **PARTIAL PASS** |
| A6.4C Auto-pause / resume | **PARTIAL PASS** |

## What works
- Camera native mic stream → A-law decode → stateful 8→16 kHz → 6400-sample blocks → LLaDA WebSocket: 60 s / 5 min / 30 min, 0 WS errors, 0 unexplained gaps, ≥ 99.4 % coverage, 0 HTTP drops.
- Half-duplex loop with one persistent LLaDA session: 8 replies, 27 clips, 0 failures, 0 stale submissions, 0 HTTP 503.
- Pause/resume on an owned stream: 50/50 single, 20/20 multi-clip, 10/10 stops, 5/5 HTTP-drop recoveries, 30-minute run 27/27. 0 helper restarts, 0 exit 16, 0 camera crashes, volume 30 % unchanged.

## Why not PASS
- **Human speech NOT VERIFIED** (zh/en through the camera mic, audible quality, acoustic self-excitation, barge-in). B used labelled synthetic injected prompts.
- **Recovery ≤ 1 s: P50 932 ms met, P95 1125 ms not met** (camera helper re-attach; host adds < 1 ms). Threshold unchanged.
- Time to first audible sound, camera whole-process CPU/RAM: not measurable here. Camera binary hash: not obtainable via MCP.
- Protocol deviation: playback acks are sent on buffer hand-off, not audible completion (documented in A6.4B).

## A6.3 regression
Not reproducible by any camera- or client-side behaviour tested (short timeout, closing on PAUSED, reconnect, second client, second start). The camera always resumed. The A6.3 drop was therefore most likely the foreign owner ending its own stream (conclusion by exclusion; that client is unobservable).

## Other findings
- Camera coalesces back-to-back clips into one pause/resume.
- The model emitted unprompted replies in a quiet room (3 in 30 min).
- `env.sh` fixed for `set -u` (`LD_LIBRARY_PATH` default).

## Recommended next steps
1. Human test session: speak zh/en, listen to replies, measure with an external recorder, and test for acoustic feedback.
2. Add an input gate or prompt preset to suppress unprompted replies.
3. Ask the camera owner whether helper re-attach can be shortened (P95 1.1 s).
4. Only then consider A6.5 / native playback streaming (not started).

Code: `llada-live-lab/camera_audio_bridge/`, scripts `scripts/a64*`, `start/stop_camera_voice.sh`. Results: `llada-live-lab/results/a64/`. Nothing pushed.
