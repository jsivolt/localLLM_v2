#!/usr/bin/env python3
"""Phase L5: multi-GPU vision benchmark. 1/2/3 GPU x vision-encoder placement (GPU0 / other GPU / CPU) x tensor split.
Same model, 32K ctx, f16 KV, MTP off, same images/prompts. Correctness gate = L3 accuracy tasks at 1920x1080.
Env: L5_ONLY=name1,name2 to run a subset."""
import json, os, sys, time, traceback
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from l_lib import VServer, log_row, ROOT
from l_alloc import parse_alloc
import l_tasks
from l_tasks import P

TEXT_SRC = f"{ROOT}/llama.cpp/docs/build.md"
# name: dict(VServer kwargs)
CONFIGS = {
    "g1_mm_gpu":      dict(gpus="CUDA0", fitt="1024"),
    "g1_mm_cpu":      dict(gpus="CUDA0", mmdev="none", fitt="1024"),
    "g1_tuned_mm_gpu": dict(gpus="CUDA0", threads=16, b=4096, ub=4096, fitt="1024"),
    "g2_mm_cuda0":    dict(gpus="CUDA0,CUDA1", fitt="1024"),
    "g2_mm_cuda1":    dict(gpus="CUDA0,CUDA1", mmdev="CUDA1", fitt="1024"),
    "g2_mm_cpu":      dict(gpus="CUDA0,CUDA1", mmdev="none", fitt="1024"),
    "g3_mm_cuda0":    dict(),
    "g3_mm_cuda1":    dict(mmdev="CUDA1"),
    "g3_mm_cuda2":    dict(mmdev="CUDA2"),
    "g3_mm_cpu":      dict(mmdev="none"),
    "g3_ts_3_4_3":    dict(ts="3,4,3"),
}
PERF = [("landscape", 1280), ("landscape", 1920)]


def text_prompt(n_chars=24000):
    s = open(TEXT_SRC, errors="replace").read()
    while len(s) < n_chars:
        s += s
    return "Summarize the following document in three sentences.\n\n" + s[:n_chars]


def run_one(name, kw):
    cfg = f"{name}_32k_f16"
    out = {"name": name}
    srv = VServer(f"l5_{name}", ctx=32768, **kw)
    try:
        srv.start()
    except Exception as e:
        print(f"[{name}] START FAILED: {str(e)[:300]}", flush=True)
        out["error"] = str(e)[:400]
        try:
            out["alloc"] = parse_alloc(srv.log_path)
        except Exception:
            pass
        log_row("L5", cfg, "start_failed", 0, 0, {"ok": 0}, score=0.0, notes=str(e)[:150])
        srv.stop()
        return out
    try:
        out["load_s"] = srv.load_s
        out["alloc"] = parse_alloc(srv.log_path)
        out["idle_vram"] = srv.gpu_idle_mib()
        out["args"] = srv.args
        print(f"[{name}] loaded {srv.load_s:.0f}s idle VRAM {out['idle_vram']} alloc gpu={out['alloc']['gpu_model_mib']:.0f} cpu_mapped={out['alloc']['cpu_mapped_mib']:.0f} "
              f"host={out['alloc']['host_model_mib']:.0f} offloaded={out['alloc']['offloaded']} mtmd={out['alloc']['mtmd']}", flush=True)
        srv.ask("Describe this image.", [P("landscape", 640)], max_tokens=16)  # warm-up (not logged)
        for im, W in PERF:
            for rep in range(1, 4):
                r, m = srv.ask("Describe this image in detail.", [P(im, W)], max_tokens=128)
                ok_ = r.ok and len(r.text) > 40
                log_row("L5", cfg, f"perf:{im}", W, rep, m, score=1.0 if ok_ else 0.0)
                print(f"  perf {W:>4} rep{rep} img_tok={m['image_tokens']} pre={m['pre_encode_ms'] and round(m['pre_encode_ms'])} venc={m['vision_encode_ms'] and round(m['vision_encode_ms'])}ms "
                      f"ttft={m['ttft_s'] and round(m['ttft_s'], 2)} pp={m['pp_tps'] and round(m['pp_tps'])} tg={m['tg_tps'] and round(m['tg_tps'], 1)} e2e={m['e2e_s'] and round(m['e2e_s'], 2)} vram={[m.get(f'vram{i}_mib') for i in range(3)]}", flush=True)
        tp = text_prompt()
        for rep in range(1, 4):
            r, m = srv.ask(tp, max_tokens=64)
            ok_ = r.ok and len(r.text) > 40
            log_row("L5", cfg, "text_prefill", 0, rep, m, score=1.0 if ok_ else 0.0)
            print(f"  text rep{rep} prompt={m['prompt_tokens']} ttft={m['ttft_s'] and round(m['ttft_s'], 2)} pp={m['pp_tps'] and round(m['pp_tps'])} tg={m['tg_tps'] and round(m['tg_tps'], 1)}", flush=True)
        scs = []
        for t in l_tasks.build(1920):
            r, m = srv.ask(t["prompt"], t["images"], schema=t["schema"], max_tokens=t["max_tokens"])
            sc = t["check"](r.text) if r.ok else 0.0
            scs.append((t["name"], sc))
            log_row("L5", cfg, "acc:" + t["name"], 1920, 1, m, score=sc)
        mean = sum(s for _, s in scs) / len(scs)
        out["acc_mean"] = mean
        out["acc_fail"] = [n for n, s in scs if s < 1.0]
        print(f"  acc@1920 mean={mean:.3f} not-perfect={out['acc_fail']}", flush=True)
        out["idle_vram_after"] = srv.gpu_idle_mib()
    except Exception:
        traceback.print_exc()
        out["error"] = traceback.format_exc()[-400:]
    finally:
        srv.stop()
    return out


if __name__ == "__main__":
    only = os.environ.get("L5_ONLY")
    names = only.split(",") if only else list(CONFIGS)
    allres = {}
    path = f"{ROOT}/results/phase_l/l5_alloc.json"
    if os.path.exists(path):
        allres = json.load(open(path))
    for n in names:
        print(f"=== {n}", flush=True)
        allres[n] = run_one(n, CONFIGS[n])
        json.dump(allres, open(path, "w"), indent=1, default=str)
