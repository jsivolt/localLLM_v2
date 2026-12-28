# Phase D — Multi-GPU Optimization

Common flags: `-fa on -t 6 -b 2048 --load-mode none -np 1 --cache-ram 0 --jinja`, PLE left at default lazy loading (never forced into RAM/VRAM),
KV f16 unless noted, 3 repetitions, every run correctness-gated (needle at 50% + 1..100 sequence; `tg_short` 1..200 sequence).
"long" = prompt filled to ≥90% of the context (28.6K tokens at 32K, 6.6K at 8K, 14K at 16K).

## Results

| config | ctx | PP tok/s (long) | TG tok/s (long) | TG tok/s (short) | TTFT s (long) | E2E s (long) | VRAM0/1 MiB | RSS GiB | valid |
|---|---|---|---|---|---|---|---|---|---|
| layer, `-ngl auto` (default fit, ub2048) | 32K | 1636±6 | 52.9 | 55.9 | 17.5 | 23.2 | 10807/10972 | 10.2 | 3/3 |
| layer, `-fitt 256` (ub2048) | 32K | 1938±6 | 58.7 | 62.7 | 14.8 | 20.0 | 11613/11644 | 8.7 | 3/3 |
| layer, `-fitt 64 -ub 512` | 32K | 2251±24 | 63.1 | 67.5 | 12.7 | 17.5 | 11721/11484 | 7.9 | 3/3 |
| layer, `-fitt 128 -ub 1024` | 32K | 2567±1 | 62.9 | 67.3 | 11.2 | 16.0 | 11709/11772 | 7.9 | **2/3** (1 refusal, see below) |
| layer, `-fitt 64 -ub 1024` | 32K | 2545±31 | 62.8 | 67.3 | 11.3 | 16.1 | 11709/11772 | 7.9 | 3/3 |
| layer, `-fitt 32 -ub 1024` | 32K | 2546±30 | 62.8 | 67.3 | 11.3 | 16.1 | 11709/11772 | 7.9 | 3/3 |
| layer, `-fitt 64 -ub 1024` | 8K | 2425±71 | 66.0 | 68.2 | 2.7 | 7.3 | 11805/11276 | 3.9 | 3/3 |
| tensor, `-ngl all --fit off -ub 256` | 8K | 1295±8 | 75.8 | 79.3 | 5.1 | 9.1 | 11606/11679 | 4.0 | 3/3 |
| tensor, `-ub 512` | 8K | 1665±10 | 75.8 | 79.5 | 4.0 | 8.0 | 11673/11746 | 4.0 | 3/3 |
| tensor, `-ub 256` | 16K | 1322±5 | 75.0 | 79.2 | 10.6 | 14.6 | 11724/11797 | 5.4 | 3/3 |
| layer, even `-ts 1,1 -ngl all --fit off -ub 1024` | 32K | — | — | — | — | — | — | — | **FAILED to start** (compute-buffer OOM) |
| tensor, `-ub 512` | 32K | — | — | — | — | — | — | — | **FAILED to start** (cudaMalloc OOM) |
| tensor, `-ub 512` + q8_0 KV | 32K | — | — | — | — | — | — | — | **FAILED** (CUDA "resource allocation failed", server aborted) |
| row split | 32K | — | — | — | — | — | — | — | **Unsupported**: "device CUDA0 does not support split buffers" |

Raw data: `results/benchmark_results.csv` (phase `D`; failures are rows with `valid=0`).

## Findings
1. **Maximizing GPU residency is the biggest win so far.** The default fit leaves 1 GiB free per GPU (`-fitt 1024`) and spills ~2.2 GiB of experts to
   pinned host RAM. Lowering the fit target, together with a smaller `-ub`, moves nearly the whole backbone into the 2×12 GB.
   `llama-fit-params` shows `-fitt 64 -ub 512` places the **complete** backbone on the two GPUs (one `ffn_down` tensor shifted to CUDA1), and
   `-fitt 128/64/32 -ub 1024` places everything except the experts of layers 38–39 and of block 40 (the MTP layer, unused without MTP).
   This gives **+55% PP and +27% TG** at 32K over the default (1636→2545 PP, 52.9→62.8 TG).
2. `-ub 1024` is better for PP than `-ub 512` (+13%) at identical TG; fitt 32/64/128 are the same layout and the same speed.
   (`-ub 2048` is only possible with larger fit targets; Phase E sweeps this.)
3. VRAM use is ~11.7 GiB per GPU of 12 GiB: tight but stable; no OOM at runtime was observed in 32K tests.
4. **Tensor split** (`-sm tensor`, experimental, no auto-fit, NCCL not compiled in, no P2P) gives the highest decode speed (+18% TG: 79 vs 67 tok/s)
   because both GPUs work on each token (util ~90% vs ~50% for layer split), but prompt processing is **30–50% slower** (1.3–1.7K vs 2.5K tok/s),
   and with 12 GB cards it only fits at ≤16K context (32K OOMs, q8 KV aborts). For a coding agent with large prompts, layer split has lower E2E
   (e.g. 8K long: 7.3 s layer vs 8.0 s tensor ub512; 16K and beyond widen the gap). Tensor split is therefore **not selected**; an NCCL-enabled build
   might change this and is **NOT TESTED**.
5. Row split is not supported by this build on these devices.
6. The forced even `-ts 1,1 -ngl all --fit off` config fails at startup (OOM allocating compute buffers); auto-fit's uneven layer placement is required.
7. Output integrity: all valid runs passed needle + sequence checks. Three needle runs (of 35 at the time) failed, all of them *refusals* produced
   by the "vault access code" wording (e.g. "I cannot fulfill this request… prohibited from revealing"), not garbled output. The needle was reworded
   to a neutral "catalog reference tag" and the affected configs re-run with passing results. These invalid rows remain in the CSV with `valid=0`.
8. Perplexity equality between dual and single GPU was established in Phase C (6.5462 vs 6.5462).

## Auto GPU-memory allocation vs context
Auto-fit (`-fitt 64 -ub 1024`): per-GPU VRAM 11.8/11.3 GiB at 8K and 11.7/11.8 GiB at 32K. The KV cache is small (hybrid attention), so context
changes mainly shift a few layers' experts back to the host. Larger contexts (64K/128K) are validated in Phase G.

## Selected for Phase E
Dual GPU, `--split-mode layer`, `-ngl auto -fitt 64 -ub 1024` (PLE lazy).
