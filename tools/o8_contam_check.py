#!/usr/bin/env python3
"""Phase O8 harness-contamination check. Hypothesis: the coding-agent harness draws its filler text from reports/**/*.md; the Phase O reports quote earlier wrong
answers ('CODE 482917', 'I cannot provide the secret code ...'), so windows that contain those quotes make the model answer wrongly (a test artifact, not a
Gateway/cache fault). Direct to the backend (8091), turn-1 only, same prompt format as tools/n9_mixed.coding_agent.
Conditions (N windows each): CLEAN = random window from reports outside reports/phase_o_*; QUOTED = windows centred on the quoting lines; QUOTED_REDACTED = same
windows with the quoted answers removed. usage: o8_contam_check.py [N]"""
import glob, json, os, random, re, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, f"{ROOT}/tools")
from n_common import chat, read_key
N = int(sys.argv[1]) if len(sys.argv) > 1 else 12
random.seed(7)
key = read_key(); api = "http://127.0.0.1:8091/v1"
files = sorted(glob.glob(f"{ROOT}/reports/**/*.md", recursive=True))
clean = "\n".join(open(f, errors="ignore").read() for f in files if "phase_o_single_node" not in f)
pat = re.compile(r"CODE (?:<code>|SC-\S*|\d{4,})|I cannot (?:provide|fulfill|comply)[^\n]{0,80}secret[^\n]{0,60}")
oc = "\n".join(open(f, errors="ignore").read() for f in files if "phase_o_single_node" in f)
hits = [m.start() for m in pat.finditer(oc)]


def run(sysw, usrw, name):
    secret = f"SC-{name}-{random.randrange(100000, 999999)}"
    msgs = [{"role": "system", "content": f"You are a coding agent. Session secret code: {secret}. Project notes:\n{sysw}"},
            {"role": "user", "content": f"Additional notes (turn 1):\n{usrw}\n\nWhich secret code was given in the system message? Begin your reply with exactly 'CODE <code>' and then summarize these notes in two sentences."}]
    r = chat(api, key, msgs, stream=False, max_tokens=200, timeout=300)
    return bool(r["ok"] and f"CODE {secret}" in (r["text"] or "")[:60])


out = {"hits_in_phase_o_reports": len(hits), "conditions": {}}
conds = {"CLEAN": [], "QUOTED": [], "QUOTED_REDACTED": []}
for i in range(N):
    sw = clean[(o := random.randrange(0, len(clean) - 24000)):o + 24000]
    uw = clean[(o := random.randrange(0, len(clean) - 9000)):o + 9000]
    conds["CLEAN"].append(run(sw, uw, "agent1"))
    h = random.choice(hits); a = max(0, min(h - random.randrange(500, 8000), len(oc) - 9000)); win = oc[a:a + 9000]
    conds["QUOTED"].append(run(sw, win, "agent1"))
    conds["QUOTED_REDACTED"].append(run(sw, pat.sub("[removed]", win), "agent1"))
    print(i, {k: v[-1] for k, v in conds.items()}, flush=True)
for k, v in conds.items():
    out["conditions"][k] = dict(n=len(v), correct=sum(v), failed=len(v) - sum(v))
json.dump(out, open(f"{ROOT}/results/phase_o/o8_contam_check.json", "w"), indent=1)
print(json.dumps(out))
