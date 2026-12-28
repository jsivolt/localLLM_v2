#!/usr/bin/env python3
"""Phase L6: multimodal context optimisation. ctx x KV-type; single/multi image x short/long text; multi-image capacity.
Env: L6_CTX=8192,32768,... L6_KV=f16,q8_0,q4_0  L6_MMDEV=  L6_UB=2048  L6_GPUS=CUDA0,CUDA1,CUDA2  L6_LONG_REPS=2"""
import json, os, random, sys, time, traceback
import requests
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from l_lib import VServer, log_row, ROOT, PORT
from l_alloc import parse_alloc
import l_tasks
from l_tasks import P, J, frac, INT, BOOL, STR, obj
import bench

CTXS = [int(x) for x in os.environ.get("L6_CTX", "8192,32768,65536,131072").split(",")]
KVS = os.environ.get("L6_KV", "f16,q8_0,q4_0").split(",")
MMDEV = os.environ.get("L6_MMDEV") or None
UB = int(os.environ.get("L6_UB", "2048"))
GPUS = os.environ.get("L6_GPUS", "CUDA0,CUDA1,CUDA2")
FITT = os.environ.get("L6_FITT", "64")
LONG_REPS = int(os.environ.get("L6_LONG_REPS", "2"))
IMG_TOK_1080 = 2040
OUT = f"{ROOT}/results/phase_l/l6_alloc.json"


class Tok:
    def tokenize(self, text):
        return len(requests.post(f"http://127.0.0.1:{PORT}/tokenize", json={"content": text, "add_special": False}, timeout=600).json()["tokens"])


def user_msg(parts):
    return {"role": "user", "content": parts}


def txt(t):
    return {"type": "text", "text": t}


def img(path):
    from vision_api_client import image_part
    return image_part(path)


def task(name, W=1920):
    return next(t for t in l_tasks.build(W) if t["name"] == name)


def long_test(srv, ctx, t, n_img_tok, doc_cache, pos=0.5, reps=2, cfg="", test=""):
    rng = random.Random(7)
    proj, code, needle = bench.make_needle(rng)
    target = max(400, int(ctx * 0.88) - 700 - n_img_tok)
    if target not in doc_cache:
        doc_cache[target] = bench.build_text(Tok(), target)[0]
    doc = bench.insert_at(doc_cache[target], pos, needle)
    schema = json.loads(json.dumps(t["schema"]))
    schema["properties"]["needle_tag"] = STR
    schema["required"].append("needle_tag")
    q = t["prompt"] + f"\nAlso report needle_tag: the catalog reference tag of project {proj} mentioned in the document above (exact string)."
    msg = user_msg([txt(doc + "\n\n=== END OF DOCUMENT ===\n")] + [img(i) for i in t["images"]] + [txt(q)])
    outs = []
    for rep in range(1, reps + 1):
        r, m = srv.ask(None, messages=[msg], schema=schema, max_tokens=t["max_tokens"] + 40)
        j = J(r.text) if r.ok else None
        task_sc = t["check"](r.text) if r.ok else 0.0
        needle_ok = bool(j and code.lower() in str(j.get("needle_tag", "")).lower())
        sc = (task_sc + (1.0 if needle_ok else 0.0)) / 2
        log_row("L6", cfg, test, ctx, rep, m, score=sc, notes=f"task={task_sc:.2f} needle={int(needle_ok)} pos={pos}" + ("" if r.ok else " ERR " + (r.error or "")[:100]))
        print(f"    {test} rep{rep} ok={r.ok} prompt={m['prompt_tokens']} ({(m['prompt_tokens'] or 0) / ctx:.0%}) task={task_sc:.2f} needle={int(needle_ok)} "
              f"ttft={m['ttft_s'] and round(m['ttft_s'], 1)} pp={m['pp_tps'] and round(m['pp_tps'])} tg={m['tg_tps'] and round(m['tg_tps'], 1)} vram={[m.get(f'vram{i}_mib') for i in range(3)]} {'' if r.ok else (r.error or '')[:120]}", flush=True)
        outs.append((r.ok, sc))
    return outs


def capacity_test(srv, ctx, cfg):
    n = max(2, int((ctx * 0.9 - 400) // IMG_TOK_1080))
    mids = ["street", "camera_a", "camera_b", "camera_left", "printer_good", "printer_spaghetti", "ocr_invoice", "ui_screenshot", "tech_drawing", "diff_a", "diff_b", "camera_center", "camera_right"]
    paths = [P("landscape", 1920)] + [P(mids[i % len(mids)], 1920) for i in range(n - 2)] + [P("count_shapes", 1920)]
    cache = {}
    parts = []
    for i, p in enumerate(paths, 1):
        if p not in cache:
            cache[p] = img(p)
        parts += [txt(f"Image {i}:"), cache[p]]
    parts.append(txt(f"There are {n} images. Answer as JSON: does image 1 contain a house, and how many blue squares are in image {n}?"))
    schema = obj(image1_has_house=BOOL, last_image_blue_squares=INT)
    r, m = srv.ask(None, messages=[user_msg(parts)], schema=schema, max_tokens=60)
    j = J(r.text) if r.ok else None
    sc = frac([j and j.get("image1_has_house") is True, j and j.get("last_image_blue_squares") == 2])
    log_row("L6", cfg, f"capacity:{n}img", ctx, 1, m, score=sc, notes=f"n_images={n}" + ("" if r.ok else " ERR " + (r.error or "")[:100]))
    print(f"    capacity n_images={n} ok={r.ok} prompt={m['prompt_tokens']} ({(m['prompt_tokens'] or 0) / ctx:.0%}) score={sc:.2f} venc={m['vision_encode_ms'] and round(m['vision_encode_ms'])}ms "
          f"ttft={m['ttft_s'] and round(m['ttft_s'], 1)} e2e={m['e2e_s'] and round(m['e2e_s'], 1)} vram={[m.get(f'vram{i}_mib') for i in range(3)]} {'' if r.ok else (r.error or '')[:160]}", flush=True)
    return n, r.ok, sc


def run_one(ctx, kv):
    name = f"ctx{ctx // 1024}k_{kv}"
    cfg = f"3gpu_{name}"
    out = {"ctx": ctx, "kv": kv}
    srv = VServer(f"l6_{name}", gpus=GPUS, ctx=ctx, kv=kv, ub=UB, b=2048, mmdev=MMDEV, fitt=FITT)
    try:
        srv.start()
    except Exception as e:
        print(f"[{name}] START FAILED: {str(e)[:300]}", flush=True)
        out["error"] = str(e)[:400]
        try:
            out["alloc"] = parse_alloc(srv.log_path)
        except Exception:
            pass
        log_row("L6", cfg, "start_failed", ctx, 0, {"ok": 0}, score=0.0, notes=str(e)[:150])
        srv.stop()
        return out
    try:
        a = parse_alloc(srv.log_path)
        out.update(alloc=a, load_s=srv.load_s, idle_vram=srv.gpu_idle_mib())
        print(f"[{name}] loaded {srv.load_s:.0f}s idle={out['idle_vram']} gpu_model={a['gpu_model_mib']:.0f} cpu_mapped={a['cpu_mapped_mib']:.0f} host={a['host_model_mib']:.0f} "
              f"kv={a['kv']} compute={a['compute']} mtmd={a['mtmd']}", flush=True)
        srv.ask("Describe this image.", [P("landscape", 640)], max_tokens=16)
        # 1) short tests
        for tname, label in (("ui_screenshot", "single_short"), ("multi_image", "multi_short")):
            t = task(tname)
            for rep in range(1, 4):
                r, m = srv.ask(t["prompt"], t["images"], schema=t["schema"], max_tokens=t["max_tokens"])
                sc = t["check"](r.text) if r.ok else 0.0
                log_row("L6", cfg, label, ctx, rep, m, score=sc, notes="" if r.ok else (r.error or "")[:100])
                print(f"    {label} rep{rep} ok={r.ok} score={sc:.2f} prompt={m['prompt_tokens']} ttft={m['ttft_s'] and round(m['ttft_s'], 2)} tg={m['tg_tps'] and round(m['tg_tps'], 1)} vram={[m.get(f'vram{i}_mib') for i in range(3)]}", flush=True)
        # 2) long tests (~88% of context incl. images; needle in the text at 50 %)
        cache = {}
        out["long_single"] = long_test(srv, ctx, task("ui_screenshot", 1920), IMG_TOK_1080, cache, reps=LONG_REPS, cfg=cfg, test="single_long")
        t3 = task("multi_image", 1280)
        out["long_multi"] = long_test(srv, ctx, t3, 3 * 880, cache, reps=LONG_REPS, cfg=cfg, test="multi_long")
        # 3) multi-image capacity
        out["capacity"] = capacity_test(srv, ctx, cfg)
        out["idle_vram_after"] = srv.gpu_idle_mib()
        if srv.proc.poll() is not None:
            out["error"] = "server died during test"
    except Exception:
        traceback.print_exc()
        out["error"] = traceback.format_exc()[-400:]
    finally:
        srv.stop()
    return out


if __name__ == "__main__":
    allres = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for ctx in CTXS:
        for kv in KVS:
            print(f"=== ctx={ctx} kv={kv}", flush=True)
            allres[f"{ctx}_{kv}"] = run_one(ctx, kv)
            json.dump(allres, open(OUT, "w"), indent=1, default=str)
