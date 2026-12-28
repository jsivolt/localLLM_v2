# Phase I3 — Memory Optimization Recommendation

**Advice only.** No BIOS, XMP, voltage, frequency or DIMM change has been made or will be made automatically. Any physical change pauses the workflow until you do it; afterwards I1 + I2 are re-run (label `after`) and a Before/After table is produced.

## 1. Diagnosis (from I1 + I2)

| Question | Answer | Evidence |
|---|---|---|
| Is quad-channel enabled? | **No.** Only channels C and D are populated; A and B are empty. | dmidecode slot table + ASUS manual slot map (I1 §3) |
| Is it single-channel? | **No.** Measured traffic (≈ 29 GB/s real, Triad 22.1, Copy 28.7) exceeds the 17.1 GB/s single-channel DDR4-2133 limit. | I2 §5 |
| Is memory down-clocked? | **Yes.** All four DIMMs run at **2133 MT/s**; the CPU supports 2666 and the Corsair kit is rated 3000 (XMP off, and XMP cannot be applied across the mixed kits). | I1 §2, §4 |
| Mixed / bad layout? | Mixed kits (2 × Corsair 3000, 2 × G.Skill 2133), all dual-rank, **2 DIMMs per channel**. Layout is not ASUS's recommended 4-DIMM population (A1+B1+C1+D1). | I1 §3, §4 |
| Efficiency of current config | ≈ 86 % of the 2-channel DDR4-2133 peak (34.1 GB/s): the DIMMs themselves behave normally; the limit is **channel count × speed**, not a fault. | I2 §5 |

Root cause of the ~22 GB/s ceiling: two channels at 2133 MT/s. The platform can do four channels at 2666 (85.3 GB/s theoretical, ≈ 2.5–3× more).

## 2. Options

Theoretical peak = channels × 8 B × MT/s. "Expected measured" scales the current measured Triad (22.1 GB/s at 34.1 GB/s peak = 65 %) and is an **estimate, not a measurement**; Skylake-X quad-channel parts commonly measure somewhat lower efficiency, so treat as upper-range.

| # | Option | Action | Channels × speed | Theoretical GB/s | Expected STREAM Triad (est.) | Cost | Risk |
|---|---|---|---|---:|---:|---|---|
| 0 | Current | – | 2 × 2133 | 34.1 | 22 (measured) | – | – |
| **1** | **Re-seat two DIMMs into the empty A1 and B1 slots** (recommended first step) | Move DIMM_C2 → A1 and DIMM_D2 → B1 (or any two so each of A, B, C, D has exactly one module; ASUS 4-DIMM slots = A1/B1/C1/D1) | **4 × 2133** | **68.3** | **≈ 40–44** | **$0** | Very low; 1DPC also relaxes loading; BIOS should keep 2133 |
| 2 | Option 1 + manual DDR4-2666 in BIOS | In BIOS set DRAM frequency to 2666 manually (not XMP; mixed kits, stock voltage first) — user action, not done by me | 4 × 2666 | 85.3 | ≈ 50–55 | $0 | Medium: G.Skill 2133 kit may not be stable at 2666 → test with memtest before use |
| 3 | Option 1 + XMP on the Corsair pair only | Not possible while the G.Skill modules are installed (XMP profile applies to all) | – | – | – | – | Do not pursue |
| 4 | Replace with a matched 4 × 16 GB DDR4-3000+ kit (CPU official max 2666; run 2666–3000 per QVL), in A1/B1/C1/D1 | Buy, install, enable XMP/2666 | 4 × 2666–3000 | 85.3–96 | ≈ 50–60 | Low–moderate (one new 64 GB kit, price not checked; market price needs verification) | XMP is an overclock on a non-QVL-verified combination; stability test needed |
| 5 | Keep 2 channels, raise speed only (2666 with 2DPC) | Manual BIOS frequency on current layout | 2 × 2666 | 42.7 | ≈ 27 | $0 | Higher than Option 2: 2DPC dual-rank mixed kits at 2666 are least likely to be stable |
| 6 | Populate all 8 slots | Buy 4 more DIMMs | 4 × (2DPC) | 68.3 at 2133 | no better than Option 1 | $$ | Unnecessary: capacity is not the constraint |

## 3. Recommendation

1. **Do Option 1 first** (free, reversible, 5 minutes): move two of the DIMMs so the four modules occupy **A1, B1, C1, D1**. This is the manufacturer-recommended 4-DIMM layout and, if the I1 diagnosis is right, doubles the active channels. Pair choice: keep the two Corsair modules (same kit) in C1/D1 and put the two G.Skill modules in A1/B1 (any assignment works because the kits already coexist at 2133).
2. Re-run `python3 tools/phase_i2.py after` and the I1 collector (`sudo scripts/collect_hw_info.sh`, plus optionally `sudo scripts/collect_imc_channels.sh`) to confirm channel count and measure the real gain.
3. Only if Option 1 works and you want more: consider Option 2 (manual 2666) in BIOS. Optional. Needs a memtest pass; fall back to Auto if unstable. I will not change BIOS.
4. If stability at 2666 fails or you want 3000: Option 4 is the clean solution. Not needed for correctness.
5. BIOS 3201 (2020-09) — check the ASUS support page for newer memory-compatibility updates (NOT VERIFIED) before changing memory speeds.
6. Keep XMP off with the mixed kits. Do not raise DRAM voltage.

Do **not** treat the 22 GB/s as a fault of the DIMMs; it is the expected limit of two channels at 2133.

## 4. Expected effect on LLM performance (hypotheses to test in I4, not results)

Current deployment: weights that do not fit in 2 × 12 GiB VRAM are executed from host RAM (expert overflow), so TG is bounded by host bandwidth for those experts. Existing numbers (Phase H): agent 78 tok/s at 118K with MTP-3; long_context 52.6 tok/s at 128K; single_gpu 32.2 tok/s at 32K.

| Area | Expected direction if host bandwidth goes up ~1.8–2× | Why |
|---|---|---|
| single_gpu (heavy expert offload) | **largest gain** (TG possibly +30–80 %) | most active experts read from host RAM |
| dual-GPU 128K (`-fitt 64`, q4_0 KV) | **moderate gain** (TG +10–30 %), PP small | fewer weights spilled than single GPU but still some |
| dual-GPU 16K speed profile | small gain (< 10 %) | almost fully on GPU |
| MTP | verification passes read more experts per step; higher bandwidth should raise the draft benefit | to be measured |
| CPU threads / `-ub` | threads may start to matter again once bandwidth is no longer the single bottleneck; re-tune in I4 | Phase E found no thread effect at 22 GB/s |

Estimated magnitudes are reasoning from bandwidth, not measurements. I4 will measure them with the same commit, prompts and configs. `configs/optimal_config.json` will only be changed if a measurable, correctness-verified gain appears.

## 5. What I need from you

1. Decide whether to do Option 1 (re-seat two DIMMs). It needs power-off; the llama-server on port 8090 will be down meanwhile. After boot, restart with `scripts/start_inference.sh agent`.
2. (Optional, no hardware change) run `sudo scripts/collect_imc_channels.sh` now to confirm the channel count directly before opening the case.
3. Tell me when done; I re-run I1/I2 (`after`) and produce Before/After.
4. Confirm whether to proceed to I4–I6 (and where the Mi Camera 360 project and a remote client machine are; neither was found on this host). **I4–I6 have NOT been started.**

## 6. Rollback

Option 1 is reversible by putting the modules back in C1/C2/D1/D2. No settings are changed.

---

## 7. Outcome of Option 1 (executed by the user 2026-12-25)

DIMMs now in A1/B1/C1/D1. Verified by dmidecode and IMC counters (four equally loaded channels). STREAM Triad **22.0 → 44.0 GB/s (×2.0)**, Copy 28.7 → 56.4 GB/s; my estimate was 40–44 GB/s, so the estimate held. Details: I1 §7, I2 §7.

Remaining recommendation: only **Option 2 (manual DDR4-2666)** is left, worth at most ≈ +25 % bandwidth (68.3 → 85.3 GB/s theoretical, estimate). Whether it matters depends on how much the I4 results still depend on host RAM bandwidth. Not done; BIOS untouched (requires you, plus memtest, and G.Skill 2133 modules may not hold 2666). Suggest deferring it until I4 shows how much the 2× bandwidth already gained. BIOS: if the board fails to POST after re-seating, power off and re-seat firmly; clear-CMOS only if needed.
