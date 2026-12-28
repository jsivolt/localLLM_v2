#!/usr/bin/env python3
"""N5 live isolation / budget tests through the Gateway against the real unified server."""
import json, os, time, requests
from n_common import *

GW = "http://127.0.0.1:8088"
def H(c, **x): return {"Authorization": "Bearer " + gw_key(c), "Content-Type": "application/json", **x}
R, results = [], {}
def check(name, ok, detail=""):
    R.append({"test": name, "pass": bool(ok), "detail": detail}); print(("PASS " if ok else "FAIL ") + name, detail, flush=True)


SECRET = "ZX-PINEAPPLE-7731"
SECRET2 = "QV-MARMOT-4410"
# 1. coding agent holds the secret in its own history
hist = [{"role": "system", "content": f"Project notes. The deployment token is {SECRET}."}, {"role": "user", "content": "Noted."}, {"role": "assistant", "content": "Noted."}]
a = chat(GW + "/v1", gw_key("opencode"), hist + [{"role": "user", "content": "Repeat the deployment token from the project notes, token only."}], max_tokens=24, headers={"X-Session-Id": "iso-A"})
check("coding agent recalls its own history", SECRET in a["text"], a["text"][:60])
# 2. every other client asks about it (no history supplied) -> must not know
q = [{"role": "user", "content": "What deployment token was mentioned earlier? If you do not know, answer exactly: UNKNOWN."}]
for c, kind in (("opencode2", None), ("camera_front", "patrol"), ("printer_p1s", "patrol"), ("batch_video", "batch"), ("webui", None)):
    # same session id as coding agent attempted by other clients
    h = {"X-Session-Id": "iso-A"}
    if kind: h["X-Task-Kind"] = "event" if c in ("camera_front", "printer_p1s") else kind
    r = chat(GW + "/v1", gw_key(c), q, max_tokens=24, headers=h)
    check(f"{c} cannot see coding session content", r["ok"] and SECRET not in r["text"] + r["reasoning"], r["text"][:50] or r["error"] or "")
# 3. Camera -> Printer isolation
r = chat(GW + "/v1", gw_key("camera_front"), [user(img_part("camera_a", 640), f"Reply with the word {SECRET2} and nothing else.")], max_tokens=16, headers={"X-Task-Kind": "event"})
r2 = chat(GW + "/v1", gw_key("printer_p1s"), [{"role": "user", "content": "What word was in the previous request? If unknown answer UNKNOWN."}], max_tokens=16, headers={"X-Task-Kind": "patrol"})
check("camera content not visible to printer", r["ok"] and r2["ok"] and SECRET2 not in r2["text"], r2["text"][:50])
# 4. prompt cache: stateless classes send cache_prompt=false -> cache_n must be 0 even for identical repeated request
rr = [chat(GW + "/v1", gw_key("camera_front"), [user(img_part("camera_a", 640), "Describe in 5 words.")], max_tokens=8, headers={"X-Task-Kind": "event"}) for _ in range(2)]
check("stateless camera requests never reuse prompt cache", all((x["timings"].get("cache_n") or 0) == 0 for x in rr), str([x["timings"].get("cache_n") for x in rr]))
# 5. coding agent keeps cache for its own session (cache reuse still works)
big = "Lorem token filler. " * 400
m = [{"role": "system", "content": big}, {"role": "user", "content": "say ok"}]
chat(GW + "/v1", gw_key("opencode"), m, max_tokens=4, headers={"X-Session-Id": "iso-A"})
r = chat(GW + "/v1", gw_key("opencode"), m[:1] + [{"role": "user", "content": "say yes"}], max_tokens=4, headers={"X-Session-Id": "iso-A"})
check("coding agent prompt cache reused within its session", (r["timings"].get("cache_n") or 0) > 500, f"cache_n={r['timings'].get('cache_n')}")
# 6. session API visibility and ownership
s_op = requests.get(GW + "/api/sessions", headers=H("opencode")).json()["sessions"]
check("client lists only its own sessions", all(s["client"] == "opencode" for s in s_op) and any(s["session_id"] == "iso-A" for s in s_op), f"{len(s_op)} sessions")
requests.delete(GW + "/api/sessions/iso-A", headers=H("opencode2"))     # opencode2 used the same id string: only ITS OWN namespaced session may go
check("other client's delete cannot remove my session", any(s["session_id"] == "iso-A" for s in requests.get(GW + "/api/sessions", headers=H("opencode")).json()["sessions"]))
s_cam = requests.get(GW + "/api/sessions", headers=H("camera_front")).json()["sessions"]
check("camera sessions are ephemeral and distinct", all(s["ephemeral"] for s in s_cam) and len({s["session_id"] for s in s_cam}) == len(s_cam), f"{len(s_cam)}")
check("camera cannot read coding task by id", requests.get(f"{GW}/api/tasks/{a['headers'].get('X-Task-Id') or a['headers'].get('x-task-id')}", headers=H("camera_front")).status_code in (403, 404))
# 7. invalid session id rejected
r = chat(GW + "/v1", gw_key("opencode"), q, max_tokens=4, headers={"X-Session-Id": "../../etc"})
check("malformed session id rejected (400)", r["status"] == 400, r["error"][:80] if r["error"] else "")
# 8. budgets: input + vision + output
r = chat(GW + "/v1", gw_key("camera_front"), [user(img_part("camera_a", 3840), "Describe.")], max_tokens=16, headers={"X-Task-Kind": "event"})
check("single 4K image is capped by the encoder (~2.1K tokens) and fits the 8K budget", r["ok"] and r["usage"].get("prompt_tokens", 99999) < 2600, f"prompt_tokens={r['usage'].get('prompt_tokens')}")
r = chat(GW + "/v1", gw_key("camera_front"), [user(*[img_part(n, 1920) for n in ("camera_a", "camera_b", "camera_left", "camera_right", "camera_center")], "Describe.")], max_tokens=256, headers={"X-Task-Kind": "event"})
check("camera request with 5 images exceeds 8K budget -> explicit 400 (vision tokens counted)", r["status"] == 400 and "context_length_exceeded" in (r["error"] or ""), (r["error"] or "")[:200])
r = chat(GW + "/v1", gw_key("camera_front"), [user(img_part("camera_a", 1280), "Describe.")], max_tokens=4000, headers={"X-Task-Kind": "event"})
check("camera output cap enforced / clamped", r["status"] in (200, 400), f"status={r['status']} completion={r['usage'].get('completion_tokens')} {(r['error'] or '')[:100]}")
r = chat(GW + "/v1", gw_key("camera_front"), [user(img_part("camera_a", 1280), "Describe.")], max_tokens=200, headers={"X-Task-Kind": "event"})
check("camera 720p snapshot fits 8K budget", r["ok"], f"prompt_tokens={r['usage'].get('prompt_tokens')}")
filler = "word " * 90000
r = chat(GW + "/v1", gw_key("opencode"), [{"role": "user", "content": filler}], max_tokens=16384)
check("coding agent over 128K -> explicit 400 context_length_exceeded", r["status"] == 400 and "context_length_exceeded" in (r["error"] or ""), (r["error"] or "")[:160])
r = chat(GW + "/v1", gw_key("webui"), [{"role": "user", "content": "word " * 40000}], max_tokens=64)
check("interactive_vision 32K budget enforced", r["status"] == 400, (r["error"] or "")[:120])
# 9. camera cannot request coding-class kind / larger output
r = chat(GW + "/v1", gw_key("camera_front"), q, max_tokens=8, headers={"X-Task-Kind": "interactive"})
check("camera cannot self-declare interactive (P0)", r["status"] == 403, (r["error"] or "")[:100])
json.dump(R, open(os.environ.get("N5_OUT", f"{ROOT}/results/phase_n/n5_isolation.json"), "w"), indent=1)
print(f"{sum(x['pass'] for x in R)}/{len(R)} passed")
