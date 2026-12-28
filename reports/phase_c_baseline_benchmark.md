# Phase C — Baseline Benchmark

Baseline flags (from the previous server): `--split-mode none|layer -ngl auto -t 6 -b 2048 -ub 2048 --load-mode none -fa on`, MTP disabled,
`-np 1 --cache-ram 0 --jinja`, default KV (f16), thinking disabled in the benchmark requests (`enable_thinking=false`).
GPU0-only: `--device CUDA0 --split-mode none`; GPU1-only: `--device CUDA1 --split-mode none`; dual: `--device CUDA0,CUDA1 --split-mode layer`.
Each (config, context) = 3 repetitions after one warm-up.

## Test method (correctness gate on every number)
- `pp_long+needle50`: the context is filled to 90% (minus a 900-token reserve) with real source text from the llama.cpp repo; a random
  needle is inserted at 50%; the model must return the needle value **and** the integers 1..100 in order. PP, TTFT and E2E come from this
  run; TG is measured on its ~350-token answer. Prompt size is ~14.3K tokens in the "16K" rows and ~28.6K tokens in the "32K" rows.
- `tg_short`: a 41-token prompt asking for the integers 1..200 (checked), used for clean decode speed.
- Rows that fail the correctness check are written with `valid=0` and excluded from the tables.
- Sampling: PCIe via `nvidia-smi dmon`, VRAM/util via NVML polling, RSS/CPU of the server process.

## Results (all 18/18 runs passed correctness)

| config | ctx | test | n valid/n | PP tok/s (mean±sd) | TG tok/s (mean±sd) | TTFT s | E2E s | VRAM0/1 MiB | GPU util % | RSS GiB | CPU % | PCIe rx/tx MB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gpu0 | 16384 | long | 3/3 | 835±3 | 33.60±0.21 | 16.74 | 25.8 | 10809/91 | 78/0 | 17.0 | 14 | 7952/951 |
| gpu0 | 16384 | short | 3/3 | 86±1 | 34.52±0.01 | 0.48 | 26.3 | 10809/91 | 43/0 | 16.9 | 31 | 80/73 |
| gpu0 | 32768 | long | 3/3 | 808±3 | 32.53±0.07 | 35.44 | 44.8 | 10935/91 | 87/0 | 19.9 | 11 | 8375/1261 |
| gpu0 | 32768 | short | 3/3 | 84±0 | 33.66±0.03 | 0.49 | 26.9 | 10935/91 | 42/0 | 19.8 | 31 | 174/75 |
| gpu1 | 16384 | long | 3/3 | 835±3 | 33.50±0.12 | 16.73 | 25.8 | 151/10882 | 0/78 | 17.1 | 15 | 8273/937 |
| gpu1 | 16384 | short | 3/3 | 85±0 | 34.35±0.01 | 0.48 | 26.4 | 151/10882 | 0/43 | 17.0 | 30 | 228/1234 |
| gpu1 | 32768 | long | 3/3 | 801±3 | 31.80±1.31 | 35.76 | 45.3 | 151/10836 | 0/86 | 20.2 | 11 | 8367/966 |
| gpu1 | 32768 | short | 3/3 | 82±0 | 33.68±0.04 | 0.50 | 26.9 | 151/10836 | 0/42 | 20.1 | 31 | 141/75 |
| dual_layer | 16384 | long | 3/3 | 1724±10 | 55.83±0.03 | 8.11 | 13.5 | 10885/10822 | 47/40 | 7.1 | 14 | 7721/1169 |
| dual_layer | 16384 | short | 3/3 | 178±2 | 57.86±0.11 | 0.23 | 15.6 | 10885/10822 | 36/44 | 7.1 | 26 | 45/119 |
| dual_layer | 32768 | long | 3/3 | 1638±6 | 53.15±0.06 | 17.49 | 23.2 | 10807/10972 | 52/40 | 10.2 | 11 | 7536/1771 |
| dual_layer | 32768 | short | 3/3 | 164±2 | 56.15±0.06 | 0.25 | 16.1 | 10807/10972 | 34/43 | 10.0 | 26 | 52/117 |

("long" = ~90%-full prompt: TTFT/E2E refer to the whole prompt. "short" = 41-token prompt; its PP figure is not meaningful, use its TG.)
Raw rows: `results/benchmark_results.csv` (phase `C`).

## Perplexity (wikitext-2-raw test, first 16 chunks, c=2048)
| config | PPL | ± |
|---|---|---|
| dual_layer | 6.5462 | 0.1318 |
| gpu0 | 6.5462 | 0.1318 |
| gpu1 | 6.5715 | 0.1326 |

dual_layer and gpu0 are identical chunk by chunk. gpu1 differs by 0.4%, well inside the stderr. The cause (different expert placement or
kernel numerics) was not isolated. No corruption is indicated.

## Observations
- Dual-GPU layer split with default auto-fit is about +107% PP and +66% TG over a single RTX 3060 (1724 vs 835 PP; 55.8 vs 33.6 TG at 16K).
  One 12 GB card cannot hold the ~21.5 GiB backbone, so roughly 11 GiB of expert weights are served from host RAM over PCIe
  (~8 GB/s rx during PP); two cards hold nearly all of it.
- GPU0 and GPU1 are symmetrical (±0.5%), so both cards are healthy.
- CPU utilization is low (11–15% in PP, ~30% in short decode); these runs are memory/PCIe bound, not CPU bound.
- 16K→32K costs only ~5% PP and ~5% TG, since the KV cache is small (hybrid attention).
- Host RSS is large for single GPU (17–20 GiB, non-offloaded experts) and small for dual GPU (7–10 GiB; PLE stays lazily mapped).
- Needle at 50%: found in all 18 runs. Needle depths 10% and 90% are covered in Phase G.
- Needle wording: Phase C used a "vault access code" needle. All 18 runs passed, but in Phase D 3 of 35 needle runs were model refusals
  ("I cannot fulfill this request…"), not corruption. From Phase D onward the needle wording is neutral ("catalog reference tag").
