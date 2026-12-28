# Phase I1 — Memory Hardware Investigation

Host AI-06 · collected with `sudo scripts/collect_hw_info.sh` (run by the user; read-only). Raw output: `logs/phase_i1_hw_raw_before/`.

## 1. Platform

| Item | Value | Source |
|---|---|---|
| Board | ASUS TUF X299 MARK 2 (Rev 1.xx) | dmidecode / lshw |
| BIOS | AMI 3201, 2020-09-04 | dmidecode |
| CPU | Intel Core i9-9820X, 10C/20T, LGA2066 (Skylake-X) | lscpu |
| CPU memory controller | 4 channels DDR4, official max DDR4-2666, L3 16.5 MB | Intel ARK (i9-9820X) |
| DIMM slots | 8 (A1 A2 B1 B2 C1 C2 D1 D2) | dmidecode, ASUS manual p.1-5 |
| Installed | 4 × 16 GB = 64 GB, non-ECC | dmidecode |
| ECC | none | dmidecode |

## 2. Slot population (dmidecode type 17)

| Slot | Module | Size | Rank | Rated | **Configured** | Voltage |
|---|---|---|---|---|---|---|
| DIMM_A1 | empty | – | – | – | – | – |
| DIMM_A2 | empty | – | – | – | – | – |
| DIMM_B1 | empty | – | – | – | – | – |
| DIMM_B2 | empty | – | – | – | – | – |
| DIMM_C1 | Corsair CMD32GX4M2B3000C15 | 16 GB | 2 | 2133 (JEDEC) / 3000 XMP | **2133 MT/s** | 1.2 V |
| DIMM_C2 | G.Skill F4-2133C15-16GVR | 16 GB | 2 | 2133 | **2133 MT/s** | 1.2 V |
| DIMM_D1 | Corsair CMD32GX4M2B3000C15 | 16 GB | 2 | 2133 (JEDEC) / 3000 XMP | **2133 MT/s** | 1.2 V |
| DIMM_D2 | G.Skill F4-2133C15-16GVR | 16 GB | 2 | 2133 | **2133 MT/s** | 1.2 V |

D2 values were read from the part of the dump that is cut off after "Rank: 2"; its Part Number/Speed lines matched C2 in `dmidecode_all.txt`.

`lshw` agrees (64 GiB, 4 populated banks). EDAC: no memory controller is exposed in `/sys/devices/system/edac` (normal for non-ECC), so EDAC cannot be used to count channels. `decode-dimms`/`i2c` tools are not installed; not needed because dmidecode already gives SPD-derived data.

## 3. Slot → channel mapping (verified against the ASUS manual)

ASUS manual p.1-5 (`E12906_TUF_X299_MARK2_UM_WEB.pdf`) physical layout, left to right:

```
 [ B1* B2 A1* A2 ]   CPU   [ C2 C1* D2 D1* ]       (* = primary slot of the channel)
```

Slot letter = memory channel. Channels A, B, C, D are the CPU's four independent channels; `1`/`2` are the first/second DIMM on that channel. ASUS's recommended populations for 6-core-or-more CPUs: 1 DIMM → C1; 2 → A1+C1; **4 → A1+B1+C1+D1**; 6/8 → fill the rest.

Current population: **C1+C2 and D1+D2 → channels C and D only, two DIMMs per channel (2DPC); channels A and B have no DIMM.**

## 4. Findings

| # | Finding | Confidence |
|---|---|---|
| 1 | Layout is **2 channels × 2 DIMMs**, not quad-channel (A1/A2/B1/B2 empty). | High (DMI + board manual map) |
| 2 | It is **not single-channel** as inferred in Phase A: STREAM Copy 28.7 GB/s and Triad 22.1 GB/s exceed the single-channel DDR4-2133 peak of 17.07 GB/s (see I2). | High |
| 3 | All four DIMMs run at **2133 MT/s, below the CPU's 2666 spec and far below the Corsair kit's 3000 XMP**. XMP is not active. | High |
| 4 | Mixed kits (2 × Corsair 3000 XMP + 2 × G.Skill 2133), all dual-rank, 2DPC. The Corsair XMP profile cannot be applied across the G.Skill modules. | High |
| 5 | The 2DPC dual-rank loading also makes any speed above 2133 on the current layout less likely to be stable. | Medium (general DDR4 behaviour; not tested) |
| 6 | BIOS 3201 is from 2020-09; newer BIOS may exist. Not checked (no network lookup of the ASUS download page succeeded; verify on the ASUS support page). | NOT VERIFIED |
| 7 | dmidecode reports Total Width 72 bit / Data Width 64 bit on non-ECC modules; this is a BIOS reporting quirk and was ignored. | Low impact |
| 8 | CPU governor is `powersave` under `intel_pstate` with turbo on; during runs the busy cores held ≈3.5–3.9 GHz, so CPU frequency is not limiting the memory test. | High |

Not-found/limits: the channel count has **not** been confirmed by a hardware counter. The uncore IMC PMUs (`uncore_imc_0..5`, `cas_count_read/write`) exist but `perf_event_paranoid=4` blocks non-root. The optional direct confirmation is:

```
sudo scripts/collect_imc_channels.sh     # ~30 s, read-only; writes logs/phase_i1_hw_raw_after/imc_channels.txt (set OUT_FILE to override)
```

Expected if findings 1–2 hold: only two of the memory-controller channel groups (IMC channels) show large CAS counts during STREAM.

## 5. Physical verification guide (only if you want to double-check; power off first)

1. Power off, unplug, touch the chassis to ground.
2. With the board oriented normally, the DIMM slots are on both sides of the CPU socket. Read the silk-screen: left bank `DIMM_B1 B2 A1 A2`, right bank `DIMM_C2 C1 D2 D1` (right bank is the one with the four populated modules).
3. Confirm modules sit in **C1, C2, D1, D2** and the left four slots are empty.
4. For quad-channel with 4 DIMMs, ASUS recommends **A1, B1, C1, D1** (one module per channel, the slots marked `*`). See I3.
5. Read the module labels: two Corsair (`CMD32GX4M2B3000C15`, a 2-module kit) and two G.Skill (`F4-2133C15-16GVR`), matching dmidecode.

## 6. Erratum to earlier reports

`reports/phase_a_environment_report.md` (lines 45, 72–73) and `reports/final_optimization_report.md` (line 54) say ~22 GB/s equals one DDR4-2666 channel and suggest a "likely single-DIMM/single-channel" layout (Phase A flagged it as NOT VERIFIED). Now verified: **the modules run at 2133, and two channels (C, D) are populated with 2 DIMMs each**. The historical files are left unchanged; this report supersedes that inference.

---

## 7. AFTER re-seating (2026-12-25 ~13:10, user moved C2→A1 and D2→B1; no BIOS change)

Raw data: `logs/phase_i1_hw_raw_after/` (dmidecode, lshw, lspci, turbostat, `imc_channels.txt`). The "before" data is preserved unchanged in `logs/phase_i1_hw_raw_before/`.

| Slot | Before | After |
|---|---|---|
| A1 | empty | **G.Skill F4-2133C15-16GVR, 16 GB, 2133 MT/s** |
| A2 | empty | empty |
| B1 | empty | **G.Skill F4-2133C15-16GVR, 16 GB, 2133 MT/s** |
| B2 | empty | empty |
| C1 | Corsair CMD32GX4M2B3000C15 | Corsair CMD32GX4M2B3000C15, 2133 MT/s |
| C2 | G.Skill | empty |
| D1 | Corsair CMD32GX4M2B3000C15 | Corsair CMD32GX4M2B3000C15, 2133 MT/s |
| D2 | G.Skill | empty |

* Total memory still 62 GiB (4 × 16 GB); 1 DIMM per channel, the ASUS-recommended A1/B1/C1/D1 layout. All modules still dual-rank, configured speed **2133 MT/s** (unchanged; BIOS not touched, XMP off).
* **Direct channel confirmation (the previously NOT TESTED item): done.** `perf stat` on the uncore IMC counters during STREAM (10 threads, Triad 44.0 GB/s, validated):

| IMC channel | Read (MiB) | Write (MiB) |
|---|---:|---:|
| uncore_imc_0 | 56 445 | 25 729 |
| uncore_imc_1 | 56 444 | 25 730 |
| uncore_imc_2 | 0 | 0 |
| uncore_imc_3 | 56 411 | 25 722 |
| uncore_imc_4 | 56 422 | 25 724 |
| uncore_imc_5 | 0 | 0 |

**Four memory channels carry equal traffic (±0.1 %) → quad-channel is enabled.** IMC 2 and 5 are unused: Skylake-X exposes 6 channel counters, while the i9-9820X has 4 channels populated/enabled by hardware design. Read:write ≈ 2.2:1, consistent with STREAM kernels. (The "before" layout was not counter-measured: NOT TESTED; its two-channel state is inferred from DMI + bandwidth.)
* Idle turbostat (after): package/core ≈ 23–24 °C.
* No mixed-DIMM-per-channel loading any more. Remaining limit: speed still 2133 MT/s (CPU spec 2666).
