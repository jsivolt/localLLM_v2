# A6.4 — Deployment Manual (camera mic ⇄ LLaDA ⇄ camera speaker)

Host AI-06, project `~/localLLM_v2/llada-live-lab/`. Everything is loopback/LAN only; full duplex, PTZ, Pi-02, Qwen4 and separate ASR/TTS are not used.

## Prerequisites
- A6.3 setup (`.venv-gguf`, models, `~/.mcp/mjsxj02cm` token — never printed/logged).
- Camera MCP `http://192.168.1.137:8766` (Phase 8C-7B, 21 tools), no other stream active.
- LLaDA runtime on `127.0.0.1:18884`, `--context 131072`, GPU 0.

## Start
```bash
cd ~/localLLM_v2/llada-live-lab
./start_camera_voice.sh --duration 1800                 # mic + speaker, starts LLaDA if needed
./start_camera_voice.sh --duration 60 --no-speaker      # mic → LLaDA only (A6.4A)
./start_camera_voice.sh --duration 300 --inject audio/zh_q1.wav,audio/en_q1.wav --inject-every 40   # labelled synthetic test prompts
```
Options: `--aggregation-ms 1600` (default), `--hold-off-ms 800`, `--mic-read-timeout 10`, `--out results/a64/x.json` (counters only; no audio is stored).

## Stop
```bash
./stop_camera_voice.sh              # graceful; stops only the stream this process started
./stop_camera_voice.sh --with-llada # also stops the LLaDA runtime
```
If a stream you did not start is active, the bridge refuses to start (`StreamConflict`) and leaves it alone.

## Tests
```bash
. ./env.sh && python -m pytest -q camera_audio_bridge/tests        # unit tests (mock camera / mock stream)
python scripts/a64c_tests.py single --n 50 --out results/a64/c_single.json   # live; also multi | stop | disconnect | endurance --minutes 30 | owned
python scripts/a64c_regress.py results/a64/c_regress.json                    # live root-cause experiments
```
Live tests play sound on the camera and start/stop their own stream.

## Operating notes
- Keep persistent clients (4 connections total); leaked connections cause HTTP 503.
- Read timeout ≥ 10 s: a pause lasts ≈ 2.5–9 s. A client that drops during a pause can reconnect; it receives HELLO+PAUSED again and a new epoch.
- Camera deployed-version record: `camera_mcp_server` 0.2.0, firmware 3.4.2_0062, Phase 8C-7B. **No verifiable binary hash is obtainable through MCP**; rollback target if authorised: `mcp.8c6`.
- The LLaDA server must be fed a frame every 400 ms (real block or labelled synthetic silence); the bridge does this.
- Unprompted model replies in a quiet room are possible; consider a gate/prompt preset before unattended use.
- Volume is never changed by the bridge (30 %).

## Troubleshooting
`stream_busy` → another stream/client exists; do not force. `HTTP 503` → connection leak or playback transition; back off. Mic `error` event → session enters RECOVERING and restarts its own stream once, else ERROR.
