#!/usr/bin/env python3
"""Phase J6b (code-correctness follow-up to J6; 6 reps x 3 tasks, temperature 0.2): MTP draft-token sweep on 3 GPUs, realistic correctness-gated workloads (all rows executed/verified):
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
REPS = int(sys.argv[4]) if len(sys.argv) > 4 else 6
name = f"mtp_n{N}" if N else "mtp_off"
args = (f"--device CUDA0,CUDA1,CUDA2 --split-mode layer -ngl auto -fitt 64 -c {CTX} -t 6 -b 2048 -ub {UB} --load-mode none -fa on "
        f"-ctk q4_0 -ctv q4_0 --cache-ram 8192 -lv 4").split()
if N:
    args += ["--spec-type", "draft-mtp", "--spec-draft-n-max", str(N)]
CACHE = {"cache_prompt": True}



def main():
    gpus = "0,1,2"
    tag = f"J6b_{name}_{UB}"
    with Server(args, tag, visible=gpus, wait=1500) as srv:
        print(f"[{tag}] loaded in {srv.load_s:.0f}s", flush=True)
        short_tg_test(srv, 50)
        P = lambda row: print(fmtj(row), flush=True)
        for rep in range(1, REPS + 1):
            for t in list(phase_f.TASKS):
                P(log_j(srv, "J6b", name, gpus, rep, f"code_gen:{t}", CTX, phase_f.code_test(srv, t), CSV, f"ub={UB} followup"))


main()
