#!/usr/bin/env python3
"""Phase L9 (camera MCP) + L10 (3D-printer vision): read-only evaluation on synthetic frames. No camera / printer is controlled.
Run against a 3-GPU vision server (tools/l_lib.VServer). Writes CSV rows (phase L9 / L10) and results/phase_l/l910_results.json."""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from l_lib import VServer, log_row, ROOT
import l_make_testset as T
from l_tasks import P, J, frac, has, obj, STR, INT, BOOL

CTX = int(os.environ.get("L910_CTX", "32768"))
KV = os.environ.get("L910_KV", "f16")
MMDEV = os.environ.get("L910_MMDEV") or None
OUT = f"{ROOT}/data/phase_l/images"
NUM = {"type": "number"}


def make_extra():
    """Extra frames with exact ground truth: person at various x, strongly-warped print."""
    xs = [120, 320, 520, 640, 760, 960, 1160]
    W = 1280
    for x in xs:
        c = T.C(W); T.camera_frame(c, person_x=x, light_on=True); c.save(f"cam_x{x}")
    c = T.C(W); T.printer(c, "warp")
    c.poly([(470, 520), (505, 470), (515, 520)], fill=(25, 25, 28)); c.poly([(730, 520), (695, 470), (685, 520)], fill=(25, 25, 28))
    c.poly([(455, 440), (520, 410), (520, 440)], fill=(235, 100, 30)); c.poly([(745, 440), (680, 410), (680, 440)], fill=(235, 100, 30))
    c.save("printer_warp_strong")
    return xs


CAM_SCHEMA = obj(scene=STR, person_present=BOOL, person_x_norm=NUM, target_position={"type": "string", "enum": ["left", "center", "right", "none"]},
                 objects={"type": "array", "items": STR}, suggested_ptz={"type": "string", "enum": ["pan_left", "pan_right", "hold", "no_target"]}, confidence=NUM)
CAM_Q = ("This is one frame from a fixed indoor security camera (1280 px wide). Report: a short scene description, whether a person is present, the person's "
         "horizontal centre as a fraction of the image width (0.0 = left edge, 1.0 = right edge), which horizontal third the person is in, the main objects visible, "
         "and which pan direction (advice only) would re-centre the person (pan_left if the person is left of centre, pan_right if right of centre, hold if centred, no_target if nobody).")
PR_SCHEMA = obj(status={"type": "string", "enum": ["normal", "spaghetti", "detached", "warping"]},
                visible_anomalies={"type": "array", "items": STR}, severity={"type": "string", "enum": ["none", "low", "medium", "high"]},
                recommended_action={"type": "string", "enum": ["continue", "monitor", "alert_user", "pause_recommended"]}, confidence=NUM)
PR_Q = ("This is the build-plate view of a Bambu Lab P1S 3D printer during a print. Classify the state: normal (clean part attached to the plate), spaghetti (tangled loose filament), "
        "detached (part fell off the plate; none where it should be), warping (corners lifting off the plate). List visible anomalies, severity, and the recommended action "
        "(advice only; nobody will act automatically).")


def main():
    xs = make_extra()
    cfgname = f"3gpu_{CTX // 1024}k_{KV}"
    allres = {"L9": [], "L10": []}
    with VServer("l910", ctx=CTX, kv=KV, mmdev=MMDEV, ub=2048) as srv:
        srv.ask("Describe this image.", [P("landscape", 640)], max_tokens=16)
        print("== L9 camera", flush=True)
        for x in xs:
            for rep in range(1, 4):
                r, m = srv.ask(CAM_Q, [f"{OUT}/cam_x{x}_1280.png"], schema=CAM_SCHEMA, max_tokens=220)
                j = J(r.text) if r.ok else None
                truth_pos = "left" if x < 427 else "right" if x > 853 else "center"
                truth_pan = "pan_left" if x < 600 else "pan_right" if x > 680 else "hold"
                err = abs(float(j["person_x_norm"]) - x / 1280) if j and isinstance(j.get("person_x_norm"), (int, float)) else None
                ok = [bool(j) and j.get("person_present") is True, bool(j) and j.get("target_position") == truth_pos, bool(j) and j.get("suggested_ptz") == truth_pan,
                      err is not None and err <= 0.1]
                sc = frac(ok)
                log_row("L9", cfgname, f"cam_person_x{x}", 1280, rep, m, score=sc, notes=f"x_err={err and round(err, 3)} pos={j and j.get('target_position')} pan={j and j.get('suggested_ptz')}")
                allres["L9"].append(dict(x=x, rep=rep, score=sc, x_err=err, pos=j and j.get("target_position"), pan=j and j.get("suggested_ptz"), e2e=m["e2e_s"], ttft=m["ttft_s"], ok=r.ok))
                print(f"  x={x} rep{rep} score={sc:.2f} err={err and round(err, 3)} pos={j and j.get('target_position')} pan={j and j.get('suggested_ptz')} e2e={m['e2e_s'] and round(m['e2e_s'], 2)}", flush=True)
        for name, truth in (("landscape_1280", False), ("count_shapes_1280", False)):
            r, m = srv.ask(CAM_Q, [f"{OUT}/{name}.png"], schema=CAM_SCHEMA, max_tokens=220)
            j = J(r.text) if r.ok else None
            sc = 1.0 if (j and j.get("person_present") is truth) else 0.0
            log_row("L9", cfgname, f"cam_negative:{name}", 1280, 1, m, score=sc, notes=f"person_present={j and j.get('person_present')}")
            allres["L9"].append(dict(neg=name, person_present=j and j.get("person_present"), score=sc))
            print(f"  negative (no person) {name}: person_present={j and j.get('person_present')} pan={j and j.get('suggested_ptz')}", flush=True)
        for name in ("camera_a", "camera_b"):
            r, m = srv.ask(CAM_Q, [f"{OUT}/{name}_1280.png"], schema=CAM_SCHEMA, max_tokens=220)
            print(f"  {name}: {r.text[:300]}", flush=True)
            allres["L9"].append(dict(sample=name, text=r.text[:400]))
        r, m = srv.ask("Compare these two consecutive camera frames (frame 1 then frame 2). Describe what changed: person movement, light, door.",
                       [f"{OUT}/camera_a_1280.png", f"{OUT}/camera_b_1280.png"], max_tokens=200)
        sc = frac([has(r.text, "light", "dark", "lit"), has(r.text, "door"), has(r.text, "left") and has(r.text, "right")]) if r.ok else 0.0
        log_row("L9", cfgname, "cam_change_detection", 1280, 1, m, score=sc)
        allres["L9"].append(dict(change_detection=sc, text=r.text[:400]))
        print(f"  change detection score={sc:.2f}: {r.text[:240]}", flush=True)
        print("== L10 printer", flush=True)
        cases = [("good", "normal"), ("spaghetti", "spaghetti"), ("detached", "detached"), ("warp", "warping"), ("warp_strong", "warping")]
        for name, truth in cases:
            for W in (1280, 1920):
                if name == "warp_strong" and W != 1280:
                    continue
                for rep in range(1, 4):
                    r, m = srv.ask(PR_Q, [f"{OUT}/printer_{name}_{W}.png"], schema=PR_SCHEMA, max_tokens=250)
                    j = J(r.text) if r.ok else None
                    ok = bool(j) and j.get("status") == truth
                    log_row("L10", cfgname, f"printer_{name}", W, rep, m, score=1.0 if ok else 0.0, notes=f"status={j and j.get('status')} sev={j and j.get('severity')} act={j and j.get('recommended_action')}")
                    allres["L10"].append(dict(case=name, W=W, rep=rep, status=j and j.get("status"), ok=ok, sev=j and j.get("severity"), act=j and j.get("recommended_action"),
                                              anomalies=j and j.get("visible_anomalies"), e2e=m["e2e_s"]))
                    print(f"  {name:<11} {W} rep{rep} status={j and j.get('status')} ok={ok} sev={j and j.get('severity')} act={j and j.get('recommended_action')} anomalies={(j or {}).get('visible_anomalies')}", flush=True)
        for label, kw, q in (("corner_prompt", {}, PR_Q + " Before deciding, check whether any corner or edge of the printed part is raised above the build plate."),
                             ("thinking", {"thinking": True}, PR_Q)):
            for name, truth in (("warp", "warping"), ("good", "normal")):
                r, m = srv.ask(q, [f"{OUT}/printer_{name}_1280.png"], schema=PR_SCHEMA, max_tokens=1800 if kw else 250, **kw)
                j = J(r.text) if r.ok else None
                ok = bool(j) and j.get("status") == truth
                log_row("L10", cfgname, f"printer_{name}:{label}", 1280, 1, m, score=1.0 if ok else 0.0, notes=f"status={j and j.get('status')}")
                allres["L10"].append(dict(case=f"{name}:{label}", status=j and j.get("status"), ok=ok))
                print(f"  {name} {label}: status={j and j.get('status')} ok={ok}", flush=True)
    json.dump(allres, open(f"{ROOT}/results/phase_l/l910_results.json", "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
