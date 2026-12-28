#!/usr/bin/env python3
"""Phase L7: MTP x vision. MTP off / N=1..4, with mmproj, on the 3-GPU layer-split server.
Workloads: single image, multi image, mixed text+image, multi-turn visual conversation (prompt cache on).
Env: L7_N=0,1,2,3,4  L7_CTX=32768  L7_KV=f16  L7_UB=2048  L7_MMDEV=  L7_REPS=3"""
import json, os, random, sys, time, traceback
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from l_lib import VServer, log_row, ROOT
from l_alloc import parse_alloc
import l_tasks
from l_tasks import P, J, frac, has, obj, STR, INT
from l_l6 import Tok, txt, img, user_msg, task
import bench

NS = [int(x) for x in os.environ.get("L7_N", "0,1,2,3,4").split(",")]
CTX = int(os.environ.get("L7_CTX", "32768"))
KV = os.environ.get("L7_KV", "f16")
UB = int(os.environ.get("L7_UB", "2048"))
MMDEV = os.environ.get("L7_MMDEV") or None
REPS = int(os.environ.get("L7_REPS", "3"))
OUT = f"{ROOT}/results/phase_l/l7_results.json"


def dacc(r):
    t = r.timings or {}
    return t.get("draft_n"), t.get("draft_n_accepted")


def rec(cfg, test, rep, r, m, sc, note=""):
    n, a = dacc(r)
    m = dict(m)
    m["draft_acc"] = (a / n) if n else None
    log_row("L7", cfg, test, CTX, rep, m, score=sc, notes=f"{note} draft_n={n} accepted={a}" + ("" if r.ok else " ERR " + (r.error or "")[:100]))
    print(f"  {test:<14} rep{rep} ok={r.ok} score={sc:.2f} ttft={m['ttft_s'] and round(m['ttft_s'], 2)} tg={m['tg_tps'] and round(m['tg_tps'], 1)} "
          f"e2e={m['e2e_s'] and round(m['e2e_s'], 2)} draft={a}/{n} comp={m['completion_tokens']} vram={[m.get(f'vram{i}_mib') for i in range(3)]}", flush=True)


def run_one(n):
    cfg = f"3gpu_{CTX // 1024}k_{KV}_mtp{n}"
    out = {"n": n}
    srv = VServer(f"l7_mtp{n}", ctx=CTX, kv=KV, ub=UB, mtp=n, mmdev=MMDEV, cache_ram=2048)
    try:
        srv.start()
    except Exception as e:
        print(f"[mtp{n}] START FAILED: {str(e)[:400]}", flush=True)
        out["error"] = str(e)[:500]
        log_row("L7", cfg, "start_failed", CTX, 0, {"ok": 0}, score=0.0, notes=str(e)[:150])
        srv.stop()
        return out
    try:
        a = parse_alloc(srv.log_path)
        out.update(alloc=a, load_s=srv.load_s, idle_vram=srv.gpu_idle_mib())
        props = srv.client.props()
        out["modalities"] = props.get("modalities")
        print(f"[mtp{n}] loaded {srv.load_s:.0f}s idle={out['idle_vram']} gpu_model={a['gpu_model_mib']:.0f} cpu_mapped={a['cpu_mapped_mib']:.0f} modalities={out['modalities']} "
              f"spec={[l.strip()[:140] for l in open(srv.log_path, errors='replace') if 'spec' in l.lower() and ('mtp' in l.lower() or 'draft' in l.lower())][:4]}", flush=True)
        srv.ask("Describe this image.", [P("landscape", 640)], max_tokens=16)
        # single image: free-form description (long generation) + JSON tasks
        t = task("describe", 1920)
        for rep in range(1, REPS + 1):
            r, m = srv.ask(t["prompt"], t["images"], max_tokens=250)
            rec(cfg, "single_describe", rep, r, m, t["check"](r.text) if r.ok else 0.0)
        for name in ("ui_screenshot", "counting"):
            t = task(name, 1920)
            r, m = srv.ask(t["prompt"], t["images"], schema=t["schema"], max_tokens=t["max_tokens"])
            rec(cfg, f"single_{name}", 1, r, m, t["check"](r.text) if r.ok else 0.0)
        # multi image
        t = task("image_diff", 1280)
        for rep in range(1, REPS + 1):
            r, m = srv.ask(t["prompt"], t["images"], max_tokens=t["max_tokens"])
            rec(cfg, "multi_diff", rep, r, m, t["check"](r.text) if r.ok else 0.0)
        t = task("multi_image", 1280)
        r, m = srv.ask(t["prompt"], t["images"], schema=t["schema"], max_tokens=t["max_tokens"])
        rec(cfg, "multi_locate", 1, r, m, t["check"](r.text) if r.ok else 0.0)
        # mixed text + image: 2K-token real text with a needle, then image
        rng = random.Random(11)
        proj, code, needle = bench.make_needle(rng)
        doc = bench.insert_at(bench.build_text(Tok(), 2000)[0], 0.5, needle)
        t = task("ui_screenshot", 1920)
        schema = json.loads(json.dumps(t["schema"])); schema["properties"]["needle_tag"] = STR; schema["required"].append("needle_tag")
        msg = user_msg([txt(doc + "\n\n=== END ===\n")] + [img(i) for i in t["images"]] + [txt(t["prompt"] + f"\nAlso report needle_tag: the catalog reference tag of project {proj} in the document.")])
        for rep in range(1, REPS + 1):
            r, m = srv.ask(None, messages=[msg], schema=schema, max_tokens=170)
            j = J(r.text) if r.ok else None
            sc = (t["check"](r.text) + (1.0 if j and code.lower() in str(j.get("needle_tag", "")).lower() else 0.0)) / 2 if r.ok else 0.0
            rec(cfg, "mixed_text_image", rep, r, m, sc)
        # multi-turn visual conversation with prompt cache
        convo = [("What kinds of shapes are shown, and how many red circles are there? Answer briefly.", ["red", "3", "three"]),
                 ("How many blue squares were in that image? Answer with the number and explain how you counted.", ["2", "two"]),
                 ("Now list all four shape colours you saw in the image, then say which shape type was most numerous.", ["green", "triangle", "yellow", "red", "blue"])]
        for rep in range(1, REPS + 1):
            msgs = []
            ok_turns = []
            for ti, (q, kws) in enumerate(convo):
                if ti == 0:
                    msgs.append(user_msg([img(P("count_shapes", 1280)), txt(q)]))
                else:
                    msgs.append({"role": "user", "content": q})
                r, m = srv.ask(None, messages=list(msgs), max_tokens=160, cache_prompt=True)
                sc = (sum(1 for k in kws if has(r.text, k)) / len(kws)) if r.ok else 0.0
                if ti == 0:
                    sc = 1.0 if has(r.text, "circle") and has(r.text, "3", "three") else 0.5 if has(r.text, "circle") else 0.0
                elif ti == 1:
                    sc = 1.0 if has(r.text, "2", "two") else 0.0
                else:
                    sc = 1.0 if has(r.text, "green") and has(r.text, "triangle") and has(r.text, "yellow") else 0.5 if has(r.text, "triangle") else 0.0
                rec(cfg, f"multiturn_t{ti + 1}", rep, r, m, sc, note=f"cache_prompt=1 prompt_n={(r.timings or {}).get('prompt_n')} cache_n={(r.timings or {}).get('cache_n')}")
                msgs.append({"role": "assistant", "content": r.text})
        out["idle_vram_after"] = srv.gpu_idle_mib()
    except Exception:
        traceback.print_exc()
        out["error"] = traceback.format_exc()[-400:]
    finally:
        srv.stop()
    return out


if __name__ == "__main__":
    allres = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for n in NS:
        print(f"=== MTP N={n}", flush=True)
        allres[str(n)] = run_one(n)
        json.dump(allres, open(OUT, "w"), indent=1, default=str)
