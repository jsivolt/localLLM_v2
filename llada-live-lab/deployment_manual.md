# Deployment Manual

All paths relative to `localLLM_v2/llada-live-lab` (legacy symlink `~/llada-live-lab` also works). Heavy dirs (`.venv-gguf`, `models`, `repo`, `llama.cpp-live`, `audio/voices`) are git-ignored and rebuilt per this manual. Nothing here needs root or changes the driver/CUDA.

## Rebuild from scratch

```bash
mkdir -p llada-live-lab && cd llada-live-lab
git clone https://github.com/inclusionAI/LLaDA3.0-Live.git repo && git -C repo checkout 4b77a081c4961773ef9ccb68ee59fcdae41bf46e
git clone https://github.com/ggml-org/llama.cpp.git llama.cpp-live
git -C llama.cpp-live checkout --detach cf8334daa97a30a5ec5bae9c16469afbf5999e58
uv python install 3.12 && uv venv --python 3.12 .venv-gguf
uv pip install --python .venv-gguf/bin/python -r repo/gguf/requirements.txt huggingface_hub
# env.sh (already present) exports LLAMA_CPP, PYTHONPATH, GGUF_ROOT, CUDA_HOME (repo-local nvcc), PATH, LD_LIBRARY_PATH, REVISION
. ./env.sh && export CUDA_VISIBLE_DEVICES=0
cmake -G Ninja -S repo/gguf -B repo/gguf/build -DLLAMA_CPP=$LLAMA_CPP -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DCMAKE_CUDA_COMPILER=$CUDA_HOME/bin/nvcc
cmake --build repo/gguf/build --target live -j8
hf download inclusionAI/LLaDA3.0-Live-GUFF --revision $REVISION --local-dir $GGUF_ROOT \
  LLaDA3.0-Live-Thinker-Q4_K_M.gguf thinker/audio.gguf talker/talker-Q5_0.gguf \
  thinker/config.json thinker/tokenizer.json thinker/tokenizer_config.json thinker/chat_template.jinja \
  talker/config.json talker/tokenizer.json talker/tokenizer_config.json talker/added_tokens.json talker/special_tokens_map.json
# compact fallback additionally: thinker/audio-Q8_0.gguf talker/talker-Q4_0_MTP.gguf
```

## Run

| Purpose | Command |
|---|---|
| Self-check (exit 0 = all 5 cycles ≤ 400 ms) | `CUDA_VISIBLE_DEVICES=0 python repo/gguf/run.py --model-root $GGUF_ROOT --profile Q4_K_M --audio-profile original --talker-profile Q5_0 --self-check` |
| Web demo, recommended (loopback only) | `./run_web.sh [GPU] [PORT]` → open `http://127.0.0.1:18884/` |
| Compact (experimental) | add `--audio-profile Q8_0 --talker-profile Q4_0_MTP` |
| Dual GPU split | `CUDA_VISIBLE_DEVICES=0,1 … --device CUDA0 --audio-device CUDA1` |
| Offline replay | `… --audio in.wav --output reply.wav --tail 24` |
| Stop | `kill <PID of python run.py>` (the process, not by name) |

* Always pin a GPU with `CUDA_VISIBLE_DEVICES`; use GPU 0 for the lab and keep Qwen4 / AI Camera on GPUs 1–2 (or ensure ≥ 10 GiB free on the chosen GPU).
* Keep `--context 131072` for calls over ~2.5 min (default 8192 ends the call with “Context exhausted”); calls longer than ≈ 45 min need a reconnect.
* Do not expose the port: the demo binds 127.0.0.1 and rejects foreign Host/Origin. Use SSH forwarding (`ssh -L 18884:127.0.0.1:18884 host`) to reach it from another machine. Browsers allow microphone access on `localhost` / `127.0.0.1` origins.
* Keep delegation on `preview` (default) or `disabled`; no external agent is wired up.

## Test tooling (this lab)

* `scripts/ws_client.py PORT OUT.jsonl SECS --pattern qa,barge_voice,barge_manual [--count N --qs q1,q2,q3 --delegation preview|disabled]` – paced real-time protocol client.
* `scripts/analyze.py OUT.jsonl [res.csv]`, `scripts/sampler.py`, `scripts/rtf_bench.py`, `scripts/offline_runs.py`, `scripts/bench_config.py`.
* Test clips in `audio/` (Piper TTS; voices in `audio/voices/`).

## Manual browser check still to do (~10 min)

Start `./run_web.sh`, open the page in a browser with a microphone, speak zh and en, interrupt mid-reply, and listen to voice quality. Also try headphones vs. speakers (echo).

## Troubleshooting

* `Context exhausted` → raise `--context` (≤ 131072) or reconnect.
* Missing file at start → re-run the `hf download` for that exact filename (a combined `--include` list skipped the root Thinker file).
* Self-check exit code 2 → timing overrun; use the compact profiles or free the GPU.
