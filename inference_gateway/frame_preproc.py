"""CPU-only frame pre-processing for camera / printer snapshots (Phase O3). Pillow + numpy only; no model, no GPU.

For every incoming frame it decides, in a few milliseconds, whether the (expensive, single-slot) LLM should analyse it:
  * block/pixel change against the LAST ANALYSED frame (not just the previous frame), so slow movement accumulates instead of being filtered forever;
  * global lighting compensation (gain/offset fit) so day/night drift and exposure changes are not mistaken for motion;
  * perceptual dHash distance (duplicate detection) and an ignore mask (e.g. the camera's clock overlay);
  * a persistent-low-level-change counter, so a SMALL object that appears and stays (little motion) is still analysed after N frames;
  * a forced keyframe every `max_skip_s`, so nothing is ever filtered permanently.
It also flags `suspect` frames (large sudden change / persistent change). That flag is a scheduling signal produced by the CPU, independent of any LLM answer.
The reference frame only advances when the gateway reports that a frame was really analysed (commit); frames that were superseded, expired or rejected leave it untouched."""
import io, itertools, time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from PIL import Image

DEFAULTS = {
    "enabled": True,
    "thumb": [96, 54],
    "pix_thr": 24.0,          # |residual| (0..255 levels) for a pixel to count as changed
    "area_thr": 0.004,        # fraction of (unmasked) pixels changed => "motion"  (0.4 % of the frame ~ a 60x60 px object at 1280x720)
    "motion_thr": 0.02,       # legacy mean-abs-difference fraction
    "suspect_area": 0.08,     # sudden change of >= 8 % of the frame => suspect
    "motion_suspect": False,  # True: an ordinary "motion" frame is also a scheduling signal (suspect); bounded by the per-source suspect cooldown
    "light_thr": 0.06,        # |delta mean luminance| / 255 => lighting change
    "persist_pix_thr": 10.0, "persist_area": 0.0006, "persist_frames": 3,
    "dup_bits": 1,            # dHash Hamming distance <= this (and no changed pixels) => duplicate
    "max_skip_s": 60.0,       # forced keyframe
    "ignore": [[0.0, 0.0, 1.0, 0.07]],      # normalised [x0, y0, x1, y1] rectangles excluded from the comparison (timestamp / status banner)
    "roi": None,              # normalised [x0, y0, x1, y1]; when set only this region is compared
    "sample_base_s": 5.0, "sample_min_s": 2.0, "sample_max_s": 20.0,    # adaptive-sampling hint returned to clients
    "max_side": 1280,         # frames larger than this are downscaled before they reach the model (fewer visual tokens)
    "gate": True,             # false = every frame is analysed (features are still computed and reported)
}


@dataclass
class Features:
    g: np.ndarray
    dhash: int
    mean: float
    size: tuple


@dataclass
class Decision:
    analyse: bool
    reason: str
    suspect: bool = False
    score: Optional[float] = None
    changed_area: Optional[float] = None
    hash_dist: Optional[int] = None
    light_shift: Optional[float] = None
    bbox: Optional[list] = None
    suggested_next_s: Optional[float] = None
    token: Optional[int] = None
    proc_ms: float = 0.0


def extract(raw: bytes, thumb=(96, 54)) -> Features:
    im = Image.open(io.BytesIO(raw))
    size = im.size
    try:
        im.draft("L", (thumb[0] * 4, thumb[1] * 4))      # JPEG DCT down-scaling: much cheaper than a full decode
    except Exception:
        pass
    g = im.convert("L")
    t = np.asarray(g.resize(tuple(thumb), Image.BOX), dtype=np.float32)
    d = np.asarray(g.resize((9, 8), Image.BOX), dtype=np.float32)
    bits = (d[:, 1:] > d[:, :-1]).flatten()
    h = 0
    for b in bits:
        h = (h << 1) | int(b)
    return Features(t, h, float(t.mean()), size)


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def shrink(raw: bytes, max_side: int = 1280, roi_crop=None, quality: int = 90):
    """Downscale (and optionally crop to the ROI) so that the model receives at most max_side pixels on the long edge. Returns (bytes, mime, changed)."""
    try:
        im = Image.open(io.BytesIO(raw)); fmt = (im.format or "JPEG").upper()
        w, h = im.size
        if roi_crop:
            x0, y0, x1, y1 = roi_crop
            im = im.crop((int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h))); w, h = im.size
        if max(w, h) <= max_side and not roi_crop:
            return raw, "image/png" if fmt == "PNG" else "image/jpeg", False
        k = min(1.0, max_side / max(w, h))
        if k < 1.0:
            im = im.resize((max(1, round(w * k)), max(1, round(h * k))), Image.LANCZOS)
        b = io.BytesIO()
        if fmt == "PNG":
            im.save(b, "PNG"); return b.getvalue(), "image/png", True
        im.convert("RGB").save(b, "JPEG", quality=quality); return b.getvalue(), "image/jpeg", True
    except Exception:
        return raw, "image/jpeg", False


class SourceState:
    def __init__(self):
        self.ref: Optional[Features] = None
        self.ref_t = 0.0
        self.prev: Optional[Features] = None
        self.pending = {}                 # token -> (Features, t)
        self.persist = 0
        self.last_active_t = 0.0          # last frame with motion/suspect (adaptive sampling)
        self.first_t = 0.0
        self.counts = {"frames": 0, "analyse": 0, "skipped": 0, "suspect": 0}
        self.reasons = {}
        self.last: Optional[Decision] = None


class FramePreprocessor:
    def __init__(self, cfg: Optional[dict] = None):
        self.cfg = {**DEFAULTS, **(cfg or {})}
        self.sources = {}
        self._tok = itertools.count(1)
        self.proc_ms = []

    def conf(self, key=None, over=None):
        return {**self.cfg, **(over or {})}

    def state(self, key):
        return self.sources.setdefault(key, SourceState())

    def _masks(self, shape, c):
        H, W = shape
        m = np.ones(shape, dtype=bool)
        if c.get("roi"):
            x0, y0, x1, y1 = c["roi"]; m[:] = False; m[int(y0 * H):max(int(y1 * H), int(y0 * H) + 1), int(x0 * W):max(int(x1 * W), int(x0 * W) + 1)] = True
        for x0, y0, x1, y1 in c.get("ignore") or []:
            m[int(y0 * H):int(np.ceil(y1 * H)), int(x0 * W):int(np.ceil(x1 * W))] = False
        return m

    def compare(self, cur: Features, ref: Features, c):
        m = self._masks(cur.g.shape, c)
        n = max(1, int(m.sum()))
        d0 = cur.g - ref.g
        shift = float((cur.g[m].mean() - ref.g[m].mean()) / 255.0)
        comp = False
        if abs(shift) >= 0.02:               # compensate a global gain/offset change (exposure, day/night drift) before judging structure
            x, y = ref.g[m], cur.g[m]
            v = float(((x - x.mean()) ** 2).mean())
            a = float(np.clip(((x - x.mean()) * (y - y.mean())).mean() / v, 0.4, 2.5)) if v > 1e-6 else 1.0
            b = float(y.mean() - a * x.mean())
            d0 = cur.g - (a * ref.g + b); comp = True
        ad = np.abs(d0)
        area = float(((ad > c["pix_thr"]) & m).sum()) / n
        parea = float(((ad > c["persist_pix_thr"]) & m).sum()) / n
        score = float(ad[m].mean() / 255.0)
        bbox = None
        ys, xs = np.nonzero((ad > c["pix_thr"]) & m)
        if len(xs):
            H, W = ad.shape
            bbox = [round(xs.min() / W, 3), round(ys.min() / H, 3), round((xs.max() + 1) / W, 3), round((ys.max() + 1) / H, 3)]
        return dict(area=area, parea=parea, score=score, shift=shift, comp=comp, bbox=bbox, hd=hamming(cur.dhash, ref.dhash))

    def decide(self, key, raw: bytes, *, force=False, over=None, now=None) -> Decision:
        c = self.conf(key, over)
        now = time.time() if now is None else now
        t0 = time.perf_counter()
        st = self.state(key)
        st.counts["frames"] += 1
        if not st.first_t:
            st.first_t = now
        try:
            cur = extract(raw, tuple(c["thumb"]))
        except Exception:
            d = Decision(True, "undecodable_features")      # let the model path / image validation deal with it
            st.last = d; return d
        tok = next(self._tok)
        cmpr = None
        if st.ref is not None and st.ref.g.shape == cur.g.shape:
            cmpr = self.compare(cur, st.ref, c)
        if cmpr and cmpr["parea"] >= c["persist_area"] and cmpr["area"] < c["area_thr"]:
            st.persist += 1
        else:
            st.persist = 0
        reason, suspect = None, False
        if force or not c["gate"]:
            reason = "forced" if force else "gate_disabled"
        elif cmpr is None:
            reason = "first_frame"
        elif cmpr["area"] >= c["suspect_area"]:
            reason, suspect = "scene_change", True
        elif cmpr["area"] >= c["area_thr"] or cmpr["score"] >= c["motion_thr"]:
            reason, suspect = "motion", bool(c.get("motion_suspect"))
        elif st.persist >= c["persist_frames"]:
            reason, suspect = "persistent_change", True
        elif now - st.ref_t >= c["max_skip_s"]:
            reason = "periodic_keyframe"
        if reason is None:
            reason = "lighting_only" if abs(cmpr["shift"]) >= c["light_thr"] else "duplicate" if cmpr["hd"] <= c["dup_bits"] else "no_motion"
        analyse = reason not in ("lighting_only", "duplicate", "no_motion")
        d = Decision(analyse, reason, suspect, score=round(cmpr["score"], 5) if cmpr else None, changed_area=round(cmpr["area"], 5) if cmpr else None,
                     hash_dist=cmpr["hd"] if cmpr else None, light_shift=round(cmpr["shift"], 4) if cmpr else None, bbox=cmpr["bbox"] if cmpr else None)
        if reason in ("motion", "scene_change", "persistent_change"):
            st.last_active_t = now
        d.suggested_next_s = self._suggest(st, c, now, suspect)
        if analyse:
            d.token = tok; st.pending[tok] = (cur, now)
            if len(st.pending) > 8:                          # bounded: drop the oldest uncommitted candidates
                for k in sorted(st.pending)[:-8]:
                    st.pending.pop(k, None)
            st.counts["analyse"] += 1
        else:
            st.counts["skipped"] += 1
        if suspect:
            st.counts["suspect"] += 1
        st.reasons[reason] = st.reasons.get(reason, 0) + 1
        st.prev = cur; st.last = d
        d.proc_ms = round((time.perf_counter() - t0) * 1000, 2)
        self.proc_ms.append(d.proc_ms)
        if len(self.proc_ms) > 5000:
            del self.proc_ms[:2500]
        return d

    @staticmethod
    def _suggest(st, c, now, suspect):
        base, lo, hi = c["sample_base_s"], c["sample_min_s"], c["sample_max_s"]
        if suspect:
            return lo
        quiet = now - (st.last_active_t or st.first_t or now)
        if quiet >= 120:
            return min(hi, base * 4)
        if quiet >= 30:
            return min(hi, base * 2)
        return base

    def commit(self, key, token):
        """The frame with this token was really analysed: it becomes the new reference."""
        st = self.sources.get(key)
        if not st or token not in st.pending:
            return
        f, t = st.pending[token]
        if t >= st.ref_t:
            st.ref, st.ref_t = f, t
            st.persist = 0
        for k in [k for k in st.pending if k <= token]:
            st.pending.pop(k, None)

    def abort(self, key, token):
        st = self.sources.get(key)
        if st:
            st.pending.pop(token, None)

    def snapshot(self):
        pm = sorted(self.proc_ms)
        return {"sources": {f"{k[0]}/{k[1]}": {"counts": dict(v.counts), "reasons": dict(v.reasons), "persist": v.persist,
                                                 "since_ref_s": round(time.time() - v.ref_t, 1) if v.ref_t else None} for k, v in self.sources.items()},
                "proc_ms": {"n": len(pm), "p50": pm[len(pm) // 2] if pm else None, "p99": pm[min(len(pm) - 1, int(len(pm) * .99))] if pm else None}}
