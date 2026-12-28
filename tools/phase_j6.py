#!/usr/bin/env python3
"""Phase J6: MTP draft-token sweep on 3 GPUs, realistic correctness-gated workloads (all rows executed/verified):
  code_gen:<task>   short prompt / long output, generated Python executed against unit tests (phase_f tasks)
  code_think        same with thinking enabled
  long_prompt_32k   ~90% of 32K, short answer, needle at 10/50/90%
  long_prompt_128k  ~90% of 128K, needle at 50% (1 rep)
  tool_call         3-turn coding-agent tool exchange (read_file -> write_file fix)
  multiturn_cache   growing conversation over a ~20K-token document with prompt cache on (needle asked every turn)
  tg_seq            integer-sequence generation (flagged: trivially predictable, inflates acceptance; NOT used for decisions)
usage: phase_j6.py N [UB] [CTX]     N = 0 (MTP off) .. 6"""
import sys, time, random, json
sys.path.insert(0, "/home/sihot/localLLM_v2/tools")
import phase_j
from phase_j import *
import phase_f

N = int(sys.argv[1])
UB = sys.argv[2] if len(sys.argv) > 2 else "512"
CTX = int(sys.argv[3]) if len(sys.argv) > 3 else 131072
CSV = "mtp_benchmark.csv"
name = f"mtp_n{N}" if N else "mtp_off"
args = (f"--device CUDA0,CUDA1,CUDA2 --split-mode layer -ngl auto -fitt 64 -c {CTX} -t 6 -b 2048 -ub {UB} --load-mode none -fa on "
        f"-ctk q4_0 -ctv q4_0 --cache-ram 8192 -lv 4").split()
if N:
    args += ["--spec-type", "draft-mtp", "--spec-draft-n-max", str(N)]
CACHE = {"cache_prompt": True}


def mk(r, found, ok=True):
    return {"r": r, "found": found, "seq_ok": ok, "t_from": time.time() - r["e2e"],
            "prompt_tokens": r["timings"].get("prompt_n", 0) + r["timings"].get("cache_n", 0), "text": r["text"][:200]}


def multiturn(srv):
    rng = random.Random(7)
    proj, code, needle = make_needle(rng)
    text, _ = build_text(srv, 20000)
    doc = insert_at(text, 0.4, needle)
    msgs = [{"role": "user", "content": doc + "\n\n=== END OF DOCUMENT ==="}]
    qs = [f"What is the catalog reference tag for project {proj}? Answer 'TAG: <tag>'.",
          f"Repeat that tag for project {proj} and add the word 'confirmed'.",
          f"Write the tag for {proj} backwards (character order reversed), then the original again.",
          f"Final check: tag for {proj}? Answer 'TAG: <tag>'."]
    out = []
    for i, q in enumerate(qs):
        msgs.append({"role": "user", "content": q})
        r = srv.chat_stream(msgs, 300, extra=CACHE)
        msgs.append({"role": "assistant", "content": r["text"].strip()})
        tm = r["timings"]
        found = code.lower() in r["text"].lower()
        out.append((i, r, found, tm.get("prompt_n"), tm.get("cache_n")))
    return out


def main():
    gpus = "0,1,2"
    tag = f"J6_{name}_{UB}"
    try:
        with Server(args, tag, visible=gpus, wait=1500) as srv:
            print(f"[{tag}] loaded in {srv.load_s:.0f}s", flush=True)
            arow = log_alloc(srv, "J6", name, gpus, CTX, gpu_free())
            print(f"alloc nonple_host={arow['nonple_on_host_mib']} free={gpu_free()}", flush=True)
            short_tg_test(srv, 50)
            t_bench = time.time()
            P = lambda row: print(fmtj(row), flush=True)
            tasks = list(phase_f.TASKS)
            for rep in range(1, 4):
                for t in tasks:
                    P(log_j(srv, "J6", name, gpus, rep, f"code_gen:{t}", CTX, phase_f.code_test(srv, t), CSV, f"ub={UB}"))
                P(log_j(srv, "J6", name, gpus, rep, "code_think", CTX, phase_f.code_test(srv, tasks[rep - 1], think=True), CSV, f"ub={UB}"))
                p = (0.1, 0.5, 0.9)[rep - 1]
                P(log_j(srv, "J6", name, gpus, rep, f"long_prompt_32k@{int(p*100)}", 32768, needle_test(srv, 32768, 0.9, p, max_tokens=150, n_seq=20), CSV, f"ub={UB}"))
                P(log_j(srv, "J6", name, gpus, rep, "tool_call", CTX, phase_f.tool_test(srv), CSV, f"ub={UB}"))
                P(log_j(srv, "J6", name, gpus, rep, "tg_seq", CTX, short_tg_test(srv, 200), CSV, f"ub={UB} FLAG=predictable-text"))
            P(log_j(srv, "J6", name, gpus, 1, "long_prompt_128k@50", CTX, needle_test(srv, CTX, 0.9 + 1000.0 / CTX, 0.5, max_tokens=150, n_seq=20), CSV, f"ub={UB}"))
            for i, r, found, pn, cn in multiturn(srv):
                P(log_j(srv, "J6", name, gpus, 1, f"multiturn_cache_t{i + 1}", CTX, mk(r, found), CSV, f"ub={UB} new={pn} cache_n={cn}"))
            log_power(srv, f"J6:{name}:ub{UB}", t_bench)
    except Exception as ex:
        print(f"[{tag}] FAILED: {ex}", flush=True)
        fr = {k: "" for k in FIELDS}
        fr.update({"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "phase": "J6", "config": name, "gpus": gpus, "test": "startup", "ctx": CTX,
                   "correct": 0, "valid": 0, "notes": f"FAILED: {str(ex)[:200]}", "args": " ".join(args)})
        import csv as _c
        path = f"{RES}/{CSV}"
        new = not os.path.exists(path)
        with open(path, "a", newline="") as f:
            w = _c.DictWriter(f, fieldnames=FIELDS)
            if new:
                w.writeheader()
            w.writerow(fr)


main()
