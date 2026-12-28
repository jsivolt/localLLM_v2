#!/usr/bin/env python3
"""Phase L3: image-understanding accuracy + performance on the 3-GPU vision server (32K ctx, f16 KV, MTP off, mmproj on GPU)."""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from l_lib import VServer, log_row, ROOT
import l_tasks
from l_tasks import P

RES = [640, 1280, 1920, 3840]
CFG = os.environ.get("L3_CFG", "3gpu_32k_f16_mm_gpu")


def accuracy(srv, phase="L3", cfg=CFG, res_list=RES):
    out = []
    for W in res_list:
        for t in l_tasks.build(W):
            r, m = srv.ask(t["prompt"], t["images"], schema=t["schema"], max_tokens=t["max_tokens"])
            sc = t["check"](r.text) if r.ok else 0.0
            log_row(phase, cfg, "acc:" + t["name"], W, 1, m, score=sc, notes="" if r.ok else (r.error or "")[:80])
            out.append((W, t["name"], sc, r.ok))
            print(f"  acc {W:>4} {t['name']:<22} score={sc:.2f} ok={r.ok} img_tok={m['image_tokens']} venc={m['vision_encode_ms']}", flush=True)
    t = l_tasks.real_news_task()
    r, m = srv.ask(t["prompt"], t["images"], schema=t["schema"], max_tokens=t["max_tokens"])
    sc = t["check"](r.text) if r.ok else 0.0
    log_row(phase, cfg, "acc:" + t["name"], 640, 1, m, score=sc)
    out.append((640, t["name"], sc, r.ok))
    print(f"  acc real newspaper score={sc:.2f}", flush=True)
    return out


def perf(srv, phase="L3", cfg=CFG, res_list=RES, reps=3, imgs=("landscape", "ui_screenshot")):
    for W in res_list:
        for im in imgs:
            for rep in range(1, reps + 1):
                r, m = srv.ask("Describe this image in detail.", [P(im, W)], max_tokens=128)
                ok_ = r.ok and r.finish_reason in ("length", "stop") and len(r.text) > 40
                log_row(phase, cfg, "perf:" + im, W, rep, m, score=1.0 if ok_ else 0.0)
                print(f"  perf {W:>4} {im:<14} rep{rep} img_tok={m['image_tokens']} pre={m['pre_encode_ms'] and round(m['pre_encode_ms'])}ms "
                      f"venc={m['vision_encode_ms'] and round(m['vision_encode_ms'])}ms dec={m['img_decode_ms'] and round(m['img_decode_ms'])}ms "
                      f"ttft={m['ttft_s'] and round(m['ttft_s'], 2)}s pp={m['pp_tps'] and round(m['pp_tps'])} tg={m['tg_tps'] and round(m['tg_tps'], 1)} "
                      f"e2e={round(m['e2e_s'], 2)}s", flush=True)


if __name__ == "__main__":
    with VServer("l3") as srv:
        idle = srv.gpu_idle_mib()
        print("loaded in", round(srv.load_s, 1), "s; idle VRAM", idle, flush=True)
        json.dump({"idle_vram_mib": idle, "load_s": srv.load_s, "args": srv.args}, open(f"{ROOT}/results/phase_l/l3_server.json", "w"))
        srv.ask("Describe this image.", [P("landscape", 640)], max_tokens=16)           # warm-up, not logged
        perf(srv)
        acc = accuracy(srv)
        tot = {}
        for W, n, sc, ok in acc:
            tot.setdefault(W, []).append((sc, ok))
        for W, v in tot.items():
            print(W, "mean score", round(sum(s for s, _ in v) / len(v), 3), "exact", sum(1 for s, _ in v if s == 1.0), "/", len(v), "req ok", sum(1 for _, o in v if o), "/", len(v))
