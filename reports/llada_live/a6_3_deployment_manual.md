# A6.3 — Deployment manual (camera speaker bridge)

## Prerequisites
- LLaDA lab from Phase A (`llada-live-lab/`, `. ./env.sh`, `.venv-gguf`). The venv needs `pytest` only for tests (`uv pip install pytest`).
- Camera MCP reachable at `http://192.168.1.137:8766` (LAN only).
- The Bearer token lives in `~/.mcp/mjsxj02cm` (the file is mode 664 — consider `chmod 600`; I did not change it). Never put it in the repo or in logs.

## Use
```python
from camera_audio_bridge.camera_mcp_client import CameraMCPClient
from camera_audio_bridge.camera_speaker_provider import CameraSpeakerProvider
from camera_audio_bridge.segment_scheduler import SegmentScheduler
up = CameraSpeakerProvider(CameraMCPClient(URL, "~/.mcp/mjsxj02cm"))   # one long-lived pair, NOT one per utterance
pl = CameraSpeakerProvider(CameraMCPClient(URL, "~/.mcp/mjsxj02cm"))
s = SegmentScheduler(up, pl, aggregation_ms=1600, max_prefetch=2); s.start()
for pcm in talker.synthesize_stream(iter([text]), language="chinese"):   # 1920-sample float32 at 24 kHz
    s.push_frame(pcm)
metrics = s.finish()          # s.cancel() interrupts; new frames then start a new session
```
- Whole clip: `p.speak_alaw(pcm24k_to_clip(x).alaw)`.
- Keep the ≤10 s / 128 KiB limit per clip. For longer speech use the scheduler, or cut the stateful stream yourself.

## Rules the code enforces
- Never call `set_volume` or any stream or PTZ tool. The camera volume is read only.
- One `play_audio` at a time. Clips are never retried blindly.
- ≤2 prefetched clips. Clips older than 55 s are dropped.
- Share connections: a connection leak makes the camera return 503.

## Tests
- `python -m pytest camera_audio_bridge/tests` (18 mock tests). `CAMERA_LIVE=1` enables the read-only live test.
- Live scripts: `scripts/a63_gen_talker.py`, `a63a_live.py`, `a63a_live2.py`, `a63b_bench.py`, `a63b_cancel.py`. They **play sound** on the camera at its current volume. Run them with `CUDA_VISIBLE_DEVICES=0`.

## Known limits
- Whole-camera CPU/RAM is not available via MCP, and audible latency needs an external recorder.
- Mic auto_pause/resume was not verified (see the A6.3B report).
- About 380 ms of audio may remain after `stop_audio` (camera behaviour).
