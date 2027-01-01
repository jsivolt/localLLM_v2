# A6.4C — Auto-Pause / Resume Validation

**Verdict: PARTIAL PASS.** Every functional criterion passed (pause/resume 50/50, stream recovery 5/5, 30-minute endurance, 0 unexplained gaps, 100 % listening coverage, 0 camera restarts). One target is **not met: playback-to-first-valid-frame recovery ≤ 1 s** — P50 is 932 ms (pass) but P95 is 1125 ms (38/50 within 1 s). The threshold was not changed. The cause is camera-side (see §4).

All tests used a stream started and owned by this bridge; no foreign stream existed (the run aborts if one does). Volume stayed 30 %. Raw data: `results/a64/c_*.json`.

## 1. Owned-stream test (10 steps)

| Step | Result |
|---|---|
| 1 start stream | OK, owned, epoch 261, client connected |
| 2 real frames | received, coverage 100 % |
| 3–4 upload real Talker clip + `play_audio` | OK (1.92 s clip) |
| 5 `paused_for_playback` | PAUSED marker + state observed |
| 6 playback end | confirmed by camera counters (`playback_state` idle) |
| 7 mic resumed | RESUMED marker (gap 75 frames, 3041 ms paused) |
| 8 new epoch | 261 → 262 |
| 9 real frames after resume | first valid frame 859 ms after confirmed completion |
| 10 LLaDA continues | yes — closed-loop run in A6.4B (8 replies, 0 errors) |

## 2. Regression analysis of the A6.3 symptom

A6.3 evidence (`results/a63a_live.json`): the foreign stream `8c4015…` was healthy for ≈ 8 min (12 074 frames, 0 lost, attach_count 1). About 1 s after the first `play_audio` it was `stopped`, `playback_pauses.count=1`, `resumes=0`, `paused_ms_total=0`, `client_drops=2`, `resume_failures=0`, helper pid 0, `unexpected_exits=0`, `restarts=0`.

Each candidate cause was reproduced on an owned stream with one real clip (`c_regress.json`; camera state at +0.1 … +7.6 s and reader log recorded):

| Hypothesis | Experiment | Result | Reproduces A6.3? |
|---|---|---|---|
| Control | reader, 10 s read timeout | pause → resume, epoch +1, 0 drops | no |
| HTTP client timeout | reader timeout 1.5 s (pause gap ≈ 2.5 s), no reconnect | reader timed out, `client_drops` 1, **stream still resumed** (`resumes` 1, state `streaming`, `client_connected` false) | no |
| Timeout + reconnect | same, reconnect after 0.3 s | drops 1, connects 2, same stream, resumed | no |
| Client ignores/ closes on PAUSED | closes connection at PAUSED, no reconnect | drops 1, **camera still resumed** the stream | no |
| Close on PAUSED, reconnect 1 s | reconnects during pause | each reconnect gets HELLO + PAUSED again, epoch +1 per connect (3 drops, 4 connects), resumed after playback | no |
| Connection exhaustion / 2nd client | 2nd GET while one client connected | HTTP 409 `stream_busy`, first client unaffected (0 drops) | no |
| Ownership conflict | `start_audio_stream` while one is active | rejected `stream_busy` (single stream owner), stream unaffected | no |
| Epoch handling | covered by all runs above and by the 100 successful cycles | new epoch handled, resampler reset | no |
| HTTP 503 | 0 across all tests (A6.3's 503s came from leaked connections, fixed by persistent clients) | — | no |

**Root cause (by elimination, evidence-based):** none of the client-side behaviours — short timeout, ignoring or reacting to the paused marker, epoch change, reconnect, second client, second start — makes the camera end the stream; in all of them the camera resumes after playback (`resumes`=1). So the A6.3 end state `stopped` with `resumes=0` was **not** produced by anything the camera does on a client drop. The remaining explanation consistent with the data is that the foreign stream's owner **ended the stream itself** (a `stop_audio_stream`, or its own session teardown) ≈ 1 s after the playback started (two drops = its own disconnects). That owner is unobservable from here, so this is a conclusion by exclusion, not a direct observation. The `stream.stopped` cause (`end_reason`) was not captured at the time. I did not stop or take over any foreign stream.

New information: the camera keeps a stream alive and resumes on its own even with no client attached; a client that drops during a pause gets HELLO+PAUSED again on reconnect.

## 3. Stress tests (owned stream, persistent connections)

| Test | Required | Result |
|---|---|---|
| Single clip pause/resume | 50 | **50/50** (pauses 50, resumes 50, drops 0, resume_failures 0) |
| Multi-clip continuous replies | 20 | **20/20** replies (4 clips each → 1 pause + 1 resume per reply; 0 failures) |
| Active stop during playback | 10 | **10/10** (stop → idle P50 38 ms, max 114 ms; mic resumed each time) |
| HTTP stream disconnect/recovery | 5 | **5/5** (same stream id, reconnect + first block 0.67–1.46 s, 0 sequence gaps, 0 lost frames) |
| Continuous run | 30 min | **PASS** 29.8 min, 27 clips (one per ≈ 60 s), 27/27 pauses+resumes, 0 drops, listening coverage 100 % |

(The first multi-clip run marked 0/20 only because my script expected one pause per clip; the camera coalesces back-to-back clips into one pause — rows unchanged, criterion corrected in the script and re-evaluated as documented here: all 20 had pauses = resumes ≥ 1, 0 drops, state streaming. The first stop-test run failed on a 154 880 B test clip (> 128 KiB camera limit), a test-script bug; clips are now cut to ≤ 8 s and the test was rerun.)

Per-test camera counters at test end (all): `client_drops` 0 (5 in the disconnect test, by design), `resume_failures` 0, helper `restarts_in_window` 0, `unexpected_exits` 0, `lost_unexpected` 0, HTTP 503 = 0. Stream-id hashes per test are in the JSON (`stream_id_hash`). **Exit 16: 0 occurrences** — playback helper `rc` was 0 for completed clips and 19 for the 10 stopped clips (the stop path); no 16 anywhere.

## 4. Recovery latency (mic first valid DATA frame after camera-confirmed playback completion)

| Test | n | P50 | P95 | Max | ≤ 1 s |
|---|---|---|---|---|---|
| Single | 50 | 932 ms | 1125 ms | 1158 ms | 38/50 |
| Multi (after last clip) | 20 | 929 ms | 1136 ms | 1157 ms | 12/20 |
| 30-min run | 27 | 1002 ms | 1135 ms | 1175 ms | 13/27 |
| Stop (after idle) | 10 | 795 ms | 1093 ms | 1096 ms | 7/10 |

Measured from the nominal clip end (start + duration) instead, single-clip P50 = 1226 ms, P95 = 1421 ms, because the camera adds ≈ 250 ms fixed playback overhead (A6.3). The camera's own `resume_latency_ms` (helper exit → receiver attached) is P50 950 / P95 1132 ms, i.e. it explains the whole gap. Conclusion: recovery ≈ 0.9–1.15 s is the camera's helper re-attach time; the host adds < 1 ms (marker and first frame arrive together). It cannot be improved from the bridge without modifying the camera firmware. **Target ≤ 1 s: P50 met, P95 not met.**

## 5. Acceptance table

| Criterion | Target | Result |
|---|---|---|
| Direct microphone input | PASS | PASS |
| 8 → 16 kHz | PASS | PASS |
| LLaDA WebSocket input | PASS | PASS |
| Pause/resume | 50/50 | 50/50 |
| Stream recovery | 5/5 | 5/5 |
| Listening coverage | ≥ 99 % | 100 % (30-min: 99.97 % of wall incl. start-up in A6.4A) |
| Unexplained sequence gaps | 0 | 0 |
| Playback→first valid frame | ≤ 1 s | P50 932 ms / P95 1125 ms — **not met at P95** |
| Camera process crashes | 0 | 0 (no helper restarts/unexpected exits) |
| Stale audio submissions | 0 | 0 |
| 30-minute endurance | PASS | PASS |
| Existing Camera MCP functionality | unchanged | unchanged (no MCP changes, volume 30 %) |

Note: in the disconnect test the provider's wall-clock coverage is 79 % because the five forced drops each cost ≈ 0.7–1.5 s of reconnect (camera reports 0 lost frames; whether the ring replayed audio during the gap was not examined).
