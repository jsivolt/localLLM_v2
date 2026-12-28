# Phase E — CPU, Batch and Host-Memory Optimization

Staged screening on the Phase D winner: dual GPU, `--split-mode layer -ngl auto -fitt 64 --load-mode none -fa on`, 32K context, f16 KV, MTP off.
3 repetitions per point, every run correctness-gated (needle at 50% + 1..100 sequence). PP/TG(long) come from the 28.6K-token prompt run;
TG(short) from a 41-token prompt (decode-only). No Cartesian product: threads first (at b=2048, ub=1024), then batch sizes (at t=6), then host-memory options.

## Stage 1 — Thread count (`-t`)
| threads | PP tok/s (28.6K prompt) | TG tok/s (long) | TG tok/s (short) | CPU % |
|---|---|---|---|---|
| 4 | 2540±37 | 62.67 | 67.10 | 6 |
| 6 | 2548±33 | 62.62 | 67.12 | 6 |
| 8 | 2552±27 | 62.64 | 67.02 | 7 |
| 10 | 2554±27 | 62.72 | 67.03 | 7 |
| 16 | 2557±25 | 62.64 | 67.14 | 8 |
| 20 | 2552±23 | 62.61 | 67.01 | 8 |

All differences are ≤0.5% (within the run-to-run SD). With the backbone almost entirely on the GPUs, the CPU only runs the experts of two spilled
layers, so thread count is irrelevant. **Choice: `-t 6`** (same speed as any other, leaves 14 logical cores free for the agent/IDE/tools).

## Stage 2 — Batch / micro-batch
| -b | -ub | PP tok/s | TG long | TG short | VRAM0/1 MiB | CPU % | note |
|---|---|---|---|---|---|---|---|
| 512 | 512 | 2249±25 | 63.08 | 67.55 | 11721/11484 | 7 | |
| 1024 | 1024 | 2545±36 | 62.79 | 67.32 | 11709/11772 | 6 | |
| 2048 | 512 | 2253±23 | 63.03 | 67.45 | 11721/11484 | 7 | |
| **2048** | **1024** | **2548±32** | 62.68 | 67.14 | 11709/11772 | 6 | **best** |
| 4096 | 1024 | 2549±31 | 62.98 | 67.44 | 11709/11772 | 6 | same as above |
| 2048 | 2048 | 2040±10 | 60.48 | 64.49 | 11835/11804 | 11 | auto-fit has to spill more experts to host |
| 4096 | 2048 | 2042±9 | 60.46 | 64.51 | 11835/11804 | 10 | same |
| 4096 | 4096 | — | — | — | — | — | **CUDA OOM during prefill** (server aborted); invalid |

- `-ub` is what matters (the compute buffer competes with weights for VRAM); `-b` above `-ub` has no effect.
- `-ub 1024` gives +13% PP vs 512; `-ub 2048` loses −20% PP and −4% TG vs 1024 because ~1 GiB more weights are pushed to the host.
- `-ub 4096` fails at runtime on 12 GB cards (OOM) — NOT usable. (Note that startup succeeded and the crash happened at the first long prefill; a successful
  start does not guarantee a stable prefill at the VRAM limit, so extreme `-fitt` values were only accepted after full-context runs.)
- **Choice: `-b 2048 -ub 1024`.**

## Stage 3 — GPU layer allocation and host memory
| variant (all at t=6, b=2048, ub=1024, fitt 64) | PP tok/s | TG long | TG short |
|---|---|---|---|
| `--load-mode none` (baseline) | 2548±33 | 62.68 | 67.14 |
| `-lm mmap` | 2547±33 | 62.84 | 67.21 |
| `-lm mlock` | 2548±33 | 62.99 | 67.36 |
| `--no-host` | 2546±33 | 62.63 | 67.14 |
| `--poll 0` | 2550±32 | 63.00 | 67.43 |

No measurable effect: the ≈1 GiB of host-resident expert weights is a negligible part of each token's traffic. `-lm none` is kept; the PLE tensor
(10,986 MiB) stays under default lazy loading and host RSS is ≈ 8 GiB. `-lzm off` (forcing PLE resident) was deliberately **not** tested; it would
force 11 GiB into RAM for no benefit.
GPU layer allocation (from `llama-fit-params`): `-ngl 42 -ts 22,20` with only experts of layers 38–39 (and the unused MTP block 40) on CPU, versus the
Phase D default (≈2.2 GiB host-resident). Allocation is fully automatic (`-fitt 64`); a hand-forced even split (`-ts 1,1 -ngl all --fit off`) fails with OOM.

## Resource utilization (best config, 28.6K-token prefill)
GPU util ≈ 64%/56%, CPU ≈ 6%, RSS ≈ 7.9 GiB, VRAM 11.7/11.8 GiB of 12 GiB, PCIe traffic ≈ 0.9 GB/s (versus ≈ 8 GB/s before weights were moved into VRAM).
Layer split runs the GPUs in sequence, so each is busy ~50–65%; this is the remaining headroom (pipeline idle), which tensor split (Phase D) uses but at lower PP.

## Best configuration after Phase E
`--device CUDA0,CUDA1 --split-mode layer -ngl auto -fitt 64 -t 6 -b 2048 -ub 1024 --load-mode none -fa on`
→ 32K: PP 2548 tok/s, TG 62.7 (67.1 short-prompt), TTFT 11.3 s for a 28.6K-token prompt.
That is +56% PP and +18% TG over the Phase C baseline settings (1638 / 53.2) at the same context.
