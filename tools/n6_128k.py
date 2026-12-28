#!/usr/bin/env python3
"""N6 extra: Coding Agent ~100K-token context on the unified server through the Gateway (np>1 with a unified KV pool).
Steps: (1) cold 100K prefill + needle, (2) warm follow-up in the same session, (3) 100K prefill with a camera snapshot arriving mid-generation,
(4) pool pressure: a second large request while the first slot holds most of the pool. Results -> results/phase_n/n6_128k_<label>.json"""
import glob, json, os, random, sys, threading, time, uuid
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from n_common import *
from n6_concurrency import GWR, mk_camera, _j

LABEL = sys.argv[1] if len(sys.argv) > 1 else "np4_kvu_mtp2"
TARGET_CHARS = int(sys.argv[2]) if len(sys.argv) > 2 else 330000
ONLY_PRESSURE = len(sys.argv) > 3 and sys.argv[3] == "pressure"


def real_text(n):
    t = ""
    files = sorted(glob.glob(f"{ROOT}/reports/**/*.md", recursive=True)) + sorted(glob.glob(f"{ROOT}/inference_gateway/**/*.py", recursive=True)) + sorted(glob.glob(f"{ROOT}/tools/*.py"))
    for f in files:
        t += f"\n=== FILE {os.path.relpath(f, ROOT)} ===\n" + open(f, errors="ignore").read()
        if len(t) >= n:
            break
    return t[:n]


def build(n, needle):
    body = real_text(n); mid = len(body) // 2
    body = body[:mid] + f"\n\n[NOTE] The deployment passphrase is {needle}.\n\n" + body[mid:]
    return [{"role": "system", "content": f"You are a coding agent. Workspace dump (id {uuid.uuid4().hex[:8]}):\n{body}"}]


def ask(msgs, sid, max_tokens=64):
    m = msgs + [{"role": "user", "content": "What is the deployment passphrase mentioned in the workspace dump? Reply with the passphrase only."}]
    return chat(GWR + "/v1", gw_key("opencode"), m, stream=True, max_tokens=max_tokens, headers={"X-Session-Id": sid}, timeout=1200)


def brief(r, needle=None):
    t = r.get("timings", {}) or {}
    return dict(ok=r["ok"], status=r["status"], ttft_s=round(r["ttft_s"], 2) if r["ttft_s"] else None, e2e_s=round(r["e2e_s"], 2), prompt_tokens=r["usage"].get("prompt_tokens"),
                cache_n=t.get("cache_n"), pp_tps=round(t["prompt_per_second"], 1) if t.get("prompt_per_second") else None, tg_tps=round(t["predicted_per_second"], 1) if t.get("predicted_per_second") else None,
                needle_ok=(needle in (r["text"] or "")) if needle else None, error=(r.get("error") or "")[:300], text=(r["text"] or "")[:80])


def main():
    out = dict(label=LABEL, target_chars=TARGET_CHARS)
    if not ONLY_PRESSURE:
        needle = f"NX-{random.randrange(1000, 9999)}"; sid = "n6x-" + uuid.uuid4().hex[:6]
        msgs = build(TARGET_CHARS, needle)
        r = ask(msgs, sid); out["cold_prefill"] = brief(r, needle); print("cold", out["cold_prefill"], flush=True)
        log_row("N6", LABEL, "ctx100k_cold", client="opencode", priority="P0", ok=out["cold_prefill"]["needle_ok"], r=r, vram=vram_mib(), notes=f"needle_ok={out['cold_prefill']['needle_ok']}")
        r = ask(msgs, sid); out["warm_followup"] = brief(r, needle); print("warm", out["warm_followup"], flush=True)
        log_row("N6", LABEL, "ctx100k_warm", client="opencode", priority="P0", ok=out["warm_followup"]["needle_ok"], r=r, vram=vram_mib())

    if not ONLY_PRESSURE:
        # (3) camera snapshot arrives while a (new) 100K prefill is running
        needle2 = f"NX-{random.randrange(1000, 9999)}"; msgs2 = build(TARGET_CHARS, needle2); res = {}
        def coding():
            res["coding"] = ask(msgs2, "n6x-" + uuid.uuid4().hex[:6], max_tokens=200)
        th = threading.Thread(target=coding); th.start(); time.sleep(20)
        spec = mk_camera()()
        t0 = time.perf_counter()
        cam = chat(GWR + "/v1", gw_key("camera_front"), spec["messages"], max_tokens=spec["max_tokens"], schema=spec["schema"] if "schema" in spec else None, headers=spec.get("headers"), stream=True)
        th.join()
        out["mid_prefill_camera"] = dict(camera=brief(cam), camera_correct=bool(spec["check"](cam)), coding=brief(res["coding"], needle2), camera_sent_at_s=20)
        print("mid camera", out["mid_prefill_camera"], flush=True)
        log_row("N6", LABEL, "ctx100k_coding_with_camera", client="opencode", priority="P0", ok=out["mid_prefill_camera"]["coding"]["needle_ok"], r=res["coding"], vram=vram_mib())

    # (4) pool pressure: coding holds ~100K tokens, a second large (60K-char) request arrives at the same time
    needle3 = f"NX-{random.randrange(1000, 9999)}"; msgs3 = build(TARGET_CHARS, needle3); res = {}
    def big2():
        res["b"] = chat(GWR + "/v1", gw_key("opencode2"), build(150000, "NX-0000") + [{"role": "user", "content": "Summarise the dump in two sentences."}], stream=True, max_tokens=96,
                        headers={"X-Session-Id": "n6x-" + uuid.uuid4().hex[:6]}, timeout=1200)
    th = threading.Thread(target=big2)
    th2 = threading.Thread(target=lambda: res.__setitem__("a", ask(msgs3, "n6x-" + uuid.uuid4().hex[:6], max_tokens=64)))
    th2.start(); time.sleep(5); th.start(); th.join(); th2.join()
    out["pool_pressure"] = dict(A_100k=brief(res["a"], needle3), B_second_client=brief(res["b"]))
    print("pressure", out["pool_pressure"], flush=True)
    log_row("N6", LABEL, "ctx100k_pool_pressure_A", client="opencode", priority="P0", ok=out["pool_pressure"]["A_100k"]["needle_ok"], r=res["a"], vram=vram_mib())
    log_row("N6", LABEL, "ctx100k_pool_pressure_B", client="opencode2", priority="P0", ok=res["b"]["ok"], r=res["b"], vram=vram_mib())
    out["vram_mib_end"] = vram_mib()
    json.dump(out, open(f"{RES_DIR}/n6_128k_{LABEL}{'_pressure_kvadmit' if ONLY_PRESSURE else ''}.json", "w"), indent=1)


main()
