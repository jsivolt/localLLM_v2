# Phase O5 — KV Cache Optimization

Status: **PASS** (real runs, no simulation). Configuration held constant: ctx 131072, NP=1, MTP-2, f16/f16 KV, FA on, mmproj F16, `-ub 512`, `-b 2048`, 3-GPU layer split. Only `--cache-ram` changed (server restarted between variants, the model loaded once per variant; never two instances). Raw: `results/phase_o/o5_cr{0,2048,8192,16384}.json`, logs `logs/o5_cr*.log`. Tool: `tools/o5_matrix.py` → `tools/o5_cache.py` (talks to the backend directly so llama.cpp `prompt_n` / `cache_n` are visible).

## Method
Real source text from `llama.cpp/` as filler (no synthetic noise). Session **A** ("Coding Agent") is built in 4 turns to **121,731 prompt tokens** (target ≥ 120K; ≈ 93 % of the window) with a needle (`PLUM-7341-HARBOR`) in document set 1. Then: 2 hot follow-ups; then 2 rounds of {vision request (1920-wide street image) → A follow-up → unrelated 17.8K-token text session B → leak probe (other client, same system prompt, asks for A's secret) → A follow-up}. One run per variant (the pattern repeats twice inside each run). Prompts/answers are not stored.

## Results

| `--cache-ram` | A follow-up after hot slot | A follow-up after a vision request | A follow-up after text session B | Reprocessed tokens (prompt_n) on return | Needle correct | Leak probe | Backend RSS max | MemAvailable min | Swap |
|---|---|---|---|---|---|---|---|---|---|
| 0 (off) | 0.44–0.50 s | **56.2 s** | **56.2 s** | 121,736–121,752 (100 %) | 6/6 | not leaked (2/2) | 8.5 GB | 57.5 GB | 0 |
| 2048 MiB | 0.44–0.50 s | **56.3 s** | **56.2–56.3 s** | 121,736–121,752 (100 %) | 6/6 | not leaked (2/2) | 9.4–9.6 GB | 56.3 GB | 0 |
| **8192 MiB (default)** | 0.45–0.51 s | **1.36 s** | **1.33 s** | **31** (cache_n 121,734) | 6/6 | not leaked (2/2) | 13.5 GB | 52.6 GB | 0 |
| 16384 MiB | 0.44–0.50 s | 1.35–1.36 s | 1.32–1.33 s | 31 (cache_n 121,734) | 6/6 | not leaked (2/2) | 14.0 GB | 52.0 GB | 0 |

Prompt Processing for the 121K build: 1,906–2,357 tok/s per turn (speed declines with depth: 2357 → 2182 → 2018 → 1906); building the whole 121.7K session took 92 s (4 × ~14–15 s). Cold full reprocess of 121.7K = **56 s** (2,175 tok/s).

* **Prefix cache hit rate**: the hot follow-up hits 100 % (cache_n 121,732 of 121,765). With cache-ram ≥ 8192 the session survives interleaved vision and other-client traffic at **99.97 % reuse** (31 new tokens); with ≤ 2048 MiB the context is lost on every switch (0 % reuse, 56 s to restore).
* **Why 2 GiB is not enough**: a full 122K-token state is ≈ 2.5 GiB KV + ≈ 0.6 GiB MTP KV + checkpoints, so the host cache needs more than 2 GiB; 8 GiB holds ≈ 2–3 full-context states.
* **Restore latency**: ≈ 0.9 s extra over a hot slot (1.33–1.36 s vs 0.45 s) for a 122K context coming back from host RAM, versus 56 s without cache-ram.
* **Text ↔ vision switching**: a vision request evicts the slot content (cache_n 13 – only the shared template prefix); the first image request costs 2,064 prompt tokens at ≈ 1,035 tok/s (2.1–4.3 s); the repeat of the same image is cached (4 tokens). The text state of A was lost only when cache-ram ≤ 2048 MiB. **Vision requests therefore cause no unacceptable text-cache loss provided `--cache-ram ≥ 8192`.**
* **No cross-client leakage**: the leak probe (same system prompt, other client, no history) never returned A's needle in any variant (8/8 probes across the four runs). The 29 `cache_n` tokens seen there are the shared system-prompt prefix only. The needle was retrieved correctly 24/24 times for A (6 per variant), including after vision and other-text sessions — session correctness preserved.
* **Memory safety**: MemAvailable never dropped below 52 GB, swap stayed 0, backend RSS rose by 5 GB from cache-ram 0 → 8192 (13.5 GB) and 5.5 GB at 16384; no host-memory exhaustion.
* Cost of default 8192 MiB vs 0: +5 GB host RAM (of 62 GB). 16384 gives no measurable benefit with a single large session; it would only matter with more simultaneous long sessions (e.g. 2 coding agents with different 120K contexts — see below).

## Limits
* **Two simultaneous 120K sessions** (two coding agents each holding a different 120K context) were not tested in O5; at 8192 MiB ≈ 2–3 states fit, but the switching pattern of O1 S2 used short sessions. If two agents with ~100K contexts alternate, the larger 16384 MiB setting is the safe option; it was not measured → **NOT TESTED**.
* Single run per variant (4 follow-up measurements per variant per type give identical values to ±0.03 s, so repeatability within a run is high).
* Cache-ram 4096 was not tested (between the failing 2048 and the passing 8192).

## Decision
Keep `--cache-ram 8192` (already the default of `scripts/start_unified_server.sh` and the Phase N best config). It preserves the 121K-token Coding Agent context across vision and other-client requests with a 1.3 s restore, no leakage, no swap.

| Check (O5 acceptance) | Status |
|---|---|
| Coding Agent long-context retention (≥ 120K) | PASS (121,731 tokens, needle 24/24) |
| No cross-client leakage | PASS (8/8 probes clean) |
| Vision does not cause unacceptable text cache loss | PASS at cache-ram ≥ 8192; FAIL (56 s restore) at ≤ 2048 |
| No host memory exhaustion / swap | PASS |
| Different cache-ram configs compared | PASS (0 / 2048 / 8192 / 16384) |
