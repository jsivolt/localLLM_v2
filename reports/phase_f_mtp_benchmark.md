# Phase F — MTP (Multi-Token Prediction) Benchmark

Base: dual GPU layer split, `-ngl auto -fitt 64 -t 6 -b 2048 -ub 1024 --load-mode none -fa on`, 32K context, f16 KV.
MTP: `--spec-type draft-mtp --spec-draft-n-max N`, N = 1..4 (the previous server's optimum was **not** assumed).
Each (workload, config): 3 repetitions; a row only counts if it passes its correctness check (invalid rows kept in the CSV with `valid=0`
and excluded below). Raw rows: `results/benchmark_results.csv` (phase `F`); failing code outputs saved in `logs/f_fail_*.txt`.

## Workloads and correctness checks
| workload | description | correctness check |
|---|---|---|
| code_gen (short prompt / long output) | 3 coding tasks (TTL-LRU cache, recursive-descent expression parser, interval utilities), ~100-token prompts, 500–1000-token outputs, temp 0.2, thinking off | generated Python is executed against unit tests |
| code_gen_think | same tasks with thinking enabled (as OpenCode runs it), up to 14K tokens | same unit tests (thinking that never terminates = fail) |
| long_prompt (long prompt / short output) | 28.6K-token real text (90% of 32K), needle at 50%, short answer (tag + 1..20) | needle value and sequence |
| tool_call (coding agent) | 2-turn exchange with 3 tool definitions: must call `read_file(src/stats.py)`, then (given the buggy source) `write_file` with a correct fix | valid JSON arguments, right function, fix content correct |

Note: the earlier trivial "count 1..200" prompt (draft acceptance 100%) was deliberately not used for the decision; it overstates MTP.

## Results (means over valid runs; acceptance = accepted/drafted tokens)
| workload | MTP | valid | PP tok/s | **TG tok/s** | TTFT s | E2E s | draft acceptance |
|---|---|---|---|---|---|---|---|
| code_gen | off | 8/9 | 504 | 66.9 | 0.27 | 12.7 | – |
| | N=1 | 7/9 | 342 | 76.9 | 0.40 | 11.1 | 94.3% |
| | N=2 | 8/9 | 336 | 86.6 | 0.40 | 9.8 | 89.8% |
| | N=3 | 7/9 | 340 | 90.1 | 0.40 | 9.3 | 84.2% |
| | N=4 | 7/9 | 338 | 91.2 | 0.40 | 9.7 | 79.8% |
| code_gen_think | off | 1/3 | 543 | 66.2 | 0.28 | 46.8 | – |
| | N=1 | 2/3 | 343 | 75.0 | 0.40 | 50.8 | 93.2% |
| | N=2 | 3/3 | 331 | 82.5 | 0.40 | 83.9 | 86.7% |
| | N=3 | 2/3 | 341 | 83.8 | 0.40 | 29.7 | 77.1% |
| | N=4 | 1/3 | 363 | 84.0 | 0.41 | 28.3 | 72.3% |
| long_prompt (28.6K tok) | off | 3/3 | **2555** | 62.0 | **11.22** | **12.5** | – |
| | N=1 | 3/3 | 1365 | 72.3 | 20.98 | 22.1 | 100% |
| | N=2 | 3/3 | 1364 | 83.5 | 20.99 | 22.0 | 98.2% |
| | N=3 | 3/3 | 1364 | 90.5 | 21.0 | 21.9 | 96.8% |
| | N=4 | 3/3 | 1363 | 95.1 | 21.0 | 21.9 | 95.1% |
| tool_call | off | 3/3 | – | 67.3 | 1.20 | 4.1 | – |
| | N=1 | 3/3 | – | 76.0 | 1.15 | 4.0 | 92.3% |
| | N=2 | 3/3 | – | 86.1 | 1.26 | 3.8 | 90.1% |
| | N=3 | 3/3 | – | 88.8 | 1.13 | 3.6 | 82.5% |
| | N=4 | 3/3 | – | 89.8 | 1.31 | 3.8 | 79.2% |

(E2E in the code_gen_think rows is dominated by how long each sample happened to think and is not comparable between configs; use TG.
The ~7/9 vs 8/9 pass rates and thinking failures come from the model itself (e.g. a `dict.move_to_end` call, parser edge cases, unterminated thinking),
they do not differ systematically between MTP off and on — MTP is a lossless speculative scheme — so they are not an MTP effect. Sample sizes are small.)

## Findings
1. **Decode speed: MTP gives +15% (N=1) to +36% (N=4)** on code generation (66.9 → 91.2 tok/s) and +32% on the tool-calling workload (67.3 → 88.8 at N=3).
   Acceptance falls with N (94% → 80%), so returns diminish: N=3 reaches 99% of N=4's speed (90.1 vs 91.2; 88.8 vs 89.8). **N=3 chosen**.
2. **Prompt processing is hurt badly: PP 2555 → 1364 tok/s (−47%)**, TTFT for a 28.6K prompt 11.2 → 21.0 s. MTP loads the extra block-40 weights and a second
   (draft) context, so ≈1.2 GiB more weights must spill to host RAM, and every prefill token also passes through the draft model.
   Tuning (Phase F2 rows `mtp3_*`): `-ub 512` recovers part of it (PP 1493, TTFT 19.2 s, TG 93.8); `-ub 768` and `--spec-draft-n-ubatch 256` are worse (PP ≈1200). The penalty is largely inherent.
3. **Break-even**: with N=3 and `-ub 512`, MTP finishes a request sooner whenever (new prompt tokens) / (output tokens) is below ≈ 11–13 (e.g. 500 output tokens: MTP wins up to ≈ 6K new prompt tokens).
   Interactive coding-agent turns normally add far fewer new tokens than that when the prompt cache is reused (Phase G verifies cache reuse with MTP), so MTP is **enabled for the agent and speed profiles**.
   A one-shot job that ingests a huge prompt and emits a few tokens (the `long_prompt` workload: E2E 12.5 s off vs 22 s on) is better served with MTP **off**;
   the single-GPU fallback keeps MTP off.
4. Correctness: all tool-calling runs (15/15 across configs) produced valid JSON arguments and the right fix; needle retrieval 15/15 + 9/9 in the tuning runs.
5. `-ub 512` with MTP also lifts short-output E2E for 16K context: TG ≈ 99–101 tok/s at 16K (`mtp3_c16k`) because more weights fit when the KV cache is smaller.
6. CPU use rises with MTP (20–25% vs 6%): drafting involves host-side work for the spilled MTP experts.

## Decision
| use | MTP |
|---|---|
| agent / speed profiles | **ON**, `--spec-type draft-mtp --spec-draft-n-max 3`, `-ub 512` |
| prefill-dominated bulk jobs / single GPU fallback | OFF |
