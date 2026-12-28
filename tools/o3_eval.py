#!/usr/bin/env python3
"""Phase O3: offline evaluation of the CPU frame pre-processor against the Phase N motion gate.
SIMULATED INPUT: frames are synthetic (drawn with tools/l_make_testset.py scenes + sensor noise + JPEG q85, 1280x720) because no real camera is reachable from AI-06 (see O6/O7).
No model / GPU / gateway is involved; time is injected, so a 10-minute camera sequence runs in seconds.
Output: results/phase_o/o3_preproc_eval.json"""
import io, json, os, random, sys, time, types
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "tools"))
import l_make_testset as L
from inference_gateway import frame_preproc as fp
from inference_gateway import vision_scheduler as vs

N = 120; ONSET = 40
FD = "/usr/share/fonts/truetype/dejavu/"


def jpeg(im, q=85):
    b = io.BytesIO(); im.save(b, "JPEG", quality=q); return b.getvalue()


def noisy(im, sigma, rng):
    if sigma <= 0:
        return im
    a = np.asarray(im, dtype=np.float32) + rng.normal(0, sigma, (im.height, im.width, 1)).astype(np.float32) + rng.normal(0, sigma / 2, (im.height, im.width, 3)).astype(np.float32)
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def gain(im, g, off=0.0):
    a = np.asarray(im, dtype=np.float32) * g + off
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def cam(person_x=300, **kw):
    c = L.C(1280); L.camera_frame(c, person_x=person_x, **kw); return c.im


def stamp(im, i):
    d = ImageDraw.Draw(im); d.rectangle([0, 0, 1280, 36], fill=(0, 0, 0))
    d.text((12, 6), f"CAM-01  2026-03-14 14:{22 + (i * 5) // 60:02d}:{(i * 5) % 60:02d}", fill=(255, 255, 255), font=ImageFont.truetype(FD + "DejaVuSansMono.ttf", 22))
    return im


def box(im, x, y, w, h, color=(220, 40, 40), alpha=1.0):
    ov = Image.new("RGB", im.size); ImageDraw.Draw(ov).rectangle([x, y, x + w, y + h], fill=color)
    m = Image.new("L", im.size, 0); ImageDraw.Draw(m).rectangle([x, y, x + w, y + h], fill=int(255 * alpha))
    out = im.copy(); out.paste(ov, (0, 0), m); return out


def prn(state, hx=None, grow=0):
    c = L.C(1280); L.printer(c, state)
    im = c.im
    if hx is not None and state == "good":       # normal printing: toolhead sweeps, part grows layer by layer
        d = ImageDraw.Draw(im); d.rectangle([180, 150, 1100, 170], fill=(100, 100, 110))
        d.rectangle([150, 170, 1130, 300], fill=(205, 205, 210)); d.rectangle([180, 150, 1100, 170], fill=(100, 100, 110))
        d.rectangle([hx - 40, 170, hx + 40, 230], fill=(70, 70, 80)); d.polygon([(hx - 10, 230), (hx + 10, 230), (hx, 262)], fill=(255, 140, 0))
        d.rectangle([520, 400 - grow, 680, 520], fill=(235, 100, 30))
    return im


def scenarios():
    S = {}
    S["cam_static"] = dict(kind="camera", onset=None, gen=lambda i, r: noisy(stamp(cam(), i), 2, r))
    S["cam_noise_high"] = dict(kind="camera", onset=None, gen=lambda i, r: noisy(stamp(cam(), i), 10, r))
    S["cam_person_walk"] = dict(kind="camera", onset=ONSET, gen=lambda i, r: noisy(stamp(cam(person_x=int(300 + min(1, max(0, (i - ONSET) / 20)) * 680)), i), 2, r))
    S["cam_light_gradual"] = dict(kind="camera", onset=None, gen=lambda i, r: noisy(stamp(gain(cam(), 1 - 0.45 * min(1, max(0, (i - ONSET) / 40))), i), 2, r))
    S["cam_light_sudden"] = dict(kind="camera", onset=None, gen=lambda i, r: noisy(stamp(gain(cam(), 0.6 if i >= ONSET else 1.0), i), 2, r))
    S["cam_small_object"] = dict(kind="camera", onset=ONSET, gen=lambda i, r: noisy(stamp(box(cam(), 700, 390, 50, 30) if i >= ONSET else cam(), i), 2, r))
    S["cam_tiny_object"] = dict(kind="camera", onset=ONSET, gen=lambda i, r: noisy(stamp(box(cam(), 700, 395, 24, 16) if i >= ONSET else cam(), i), 2, r))
    S["cam_fade_in"] = dict(kind="camera", onset=ONSET, gen=lambda i, r: noisy(stamp(box(cam(), 700, 390, 50, 30, alpha=min(1, max(0, (i - ONSET) / 12))) if i >= ONSET else cam(), i), 2, r))
    S["prn_normal_motion"] = dict(kind="printer", onset=None, gen=lambda i, r: noisy(prn("good", hx=int(420 + 320 * abs(np.sin(i * 0.9))), grow=min(120, i)), 2, r))
    S["prn_spaghetti"] = dict(kind="printer", onset=ONSET + 1, gen=lambda i, r: noisy(prn("spaghetti" if i >= ONSET + 1 else "good"), 2, r))
    S["prn_detached"] = dict(kind="printer", onset=ONSET + 1, gen=lambda i, r: noisy(prn("detached" if i >= ONSET + 1 else "good"), 2, r))
    S["prn_warp"] = dict(kind="printer", onset=ONSET + 1, gen=lambda i, r: noisy(prn("warp" if i >= ONSET + 1 else "good"), 2, r))
    return S


class FakeTime:
    t = 0.0
    @classmethod
    def time(cls): return cls.t


def run(name, sc, method, interval):
    rng = np.random.default_rng(11)
    frames = [jpeg(sc["gen"](i, rng)) for i in range(N)]
    cfgbase = {"max_skip_s": 60.0}
    out = []
    if method == "phase_n_gate":
        v = types.SimpleNamespace(); vs.time = FakeTime
        g = vs.VisionScheduler({"vision": {"motion_threshold": 0.02, "motion_max_skip_s": 60.0, "event_cooldown_s": 60.0, "analysis_timeout_s": 60.0}})
        for i, f in enumerate(frames):
            FakeTime.t = 1000.0 + i * interval
            t0 = time.perf_counter(); a, why, sc_ = g.gate(("c", "s"), f); ms = (time.perf_counter() - t0) * 1000
            out.append(dict(i=i, analyse=a, reason=why, suspect=False, ms=ms))
        vs.time = time
    else:
        cfg = {"max_skip_s": 60.0}
        if method == "preproc_no_ignore":
            cfg["ignore"] = []
        if method == "preproc_roi":
            cfg["roi"] = [0.35, 0.45, 0.6, 0.78]            # build-plate / part region of the printer view
        pp = fp.FramePreprocessor(cfg)
        for i, f in enumerate(frames):
            d = pp.decide(("c", "s"), f, now=1000.0 + i * interval)
            if d.analyse:
                pp.commit(("c", "s"), d.token)          # model analysed it
            out.append(dict(i=i, analyse=d.analyse, reason=d.reason, suspect=d.suspect, ms=d.proc_ms, area=d.changed_area, shift=d.light_shift))
    an = [o for o in out if o["analyse"]]
    onset = sc["onset"]
    res = {"frames": N, "analysed": len(an), "analysed_pct": round(100 * len(an) / N, 1), "interval_s": interval,
           "mean_proc_ms": round(float(np.mean([o["ms"] for o in out])), 2)}
    idx = [o["i"] for o in an]
    gaps = [(b - a) * interval for a, b in zip([0] + idx, idx + [N])] if idx else [N * interval]
    res["max_gap_between_analysed_s"] = max(gaps)
    benign = ("first_frame", "first_frame_or_forced", "periodic_keyframe", "periodic_refresh", "forced")
    pre = [o for o in out if onset is None or o["i"] < onset]
    res["false_analyse_pct"] = round(100 * sum(1 for o in pre if o["analyse"] and o["reason"] not in benign) / max(1, len(pre)), 1)
    res["reasons"] = {}
    for o in out:
        res["reasons"][o["reason"]] = res["reasons"].get(o["reason"], 0) + 1
    res["suspect_frames"] = sum(1 for o in out if o["suspect"])
    if onset is not None:
        first = next((o for o in out if o["i"] >= onset and o["analyse"]), None)
        res["detect_frame"] = first["i"] if first else None
        res["detect_latency_s"] = (first["i"] - onset) * interval if first else None
        res["detect_reason"] = first["reason"] if first else None
        res["post_onset_analysed"] = sum(1 for o in out if o["i"] >= onset and o["analyse"])
    return res


def main():
    S = scenarios(); out = {"simulated": True, "frames_per_scenario": N, "onset_frame": ONSET, "results": {}}
    for name, sc in S.items():
        interval = 5.0 if sc["kind"] == "camera" else 15.0
        out["results"][name] = {}
        methods = ["phase_n_gate", "preproc"] + (["preproc_no_ignore"] if name in ("cam_static",) else []) + (["preproc_roi"] if sc["kind"] == "printer" else [])
        for m in methods:
            r = run(name, sc, m, interval); out["results"][name][m] = r
            print(f"{name:20s} {m:18s} analysed {r['analysed']:3d}/{N} ({r['analysed_pct']:5.1f}%) false {r['false_analyse_pct']:5.1f}% maxgap {r['max_gap_between_analysed_s']:6.0f}s "
                  f"detect_lat {r.get('detect_latency_s')} ({r.get('detect_reason')}) susp {r['suspect_frames']} {r['mean_proc_ms']}ms")
    p = os.path.join(ROOT, "results", "phase_o", "o3_preproc_eval.json"); json.dump(out, open(p, "w"), indent=1); print("wrote", p)


if __name__ == "__main__":
    main()
