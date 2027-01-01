"""A6.4C pause/resume validation rig. Usage: a64c_tests.py <owned|regress|single|multi|stop|disconnect|endurance> [N] [--out f.json]

Everything runs on a stream started (and finally stopped) by this script; a foreign stream aborts the run. Clips are real
LLaDA Talker output (a63_audio/). Audio from the microphone is parsed and discarded; nothing is stored.
The camera volume is never touched.
"""
import argparse
import json
import statistics
import sys
import threading
import time
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from camera_audio_bridge.audio_codec import pcm24k_to_clip
from camera_audio_bridge.camera_mcp_client import CameraMCPClient, CameraMCPError
from camera_audio_bridge.camera_microphone_provider import CameraMicrophoneProvider, hash_id
from camera_audio_bridge.camera_speaker_provider import CameraSpeakerProvider
from camera_audio_bridge.segment_scheduler import SegmentScheduler

URL, TOK = "http://192.168.1.137:8766", "~/.mcp/mjsxj02cm"
AUD = Path(__file__).resolve().parent.parent / "a63_audio"
SHORT = [f"zh_{i:02d}" for i in range(10)] + [f"en_{i:02d}" for i in range(10)]


def pct(xs, q):
    return round(float(np.percentile(xs, q)), 1) if xs else None


def summ(xs):
    return dict(n=len(xs), min=round(min(xs), 1) if xs else None, p50=pct(xs, 50), p95=pct(xs, 95), max=round(max(xs), 1) if xs else None)


def snap(cl):
    s = cl.call_tool("get_audio_stream_status")
    a = cl.call_tool("get_audio_status")
    hp = a.get("last_playback_helper") or {}
    return dict(stream_id_hash=hash_id(s.get("stream_id")), state=s["state"], epoch=s["epoch"], active=s["stream_active"],
                connected=s["client_connected"], connects=s["client_connects"], drops=s["client_drops"], slow_drops=s["slow_client_drops"],
                pauses=s["playback_pauses"]["count"], resumes=s["playback_pauses"]["resumes"],
                resume_failures=s["playback_pauses"]["resume_failures"], cam_resume_latency_last=s["playback_pauses"]["resume_latency_ms"]["last"],
                restarts=s["helper"]["restarts_in_window"], unexpected_exits=s["helper"]["unexpected_exits"], attach_count=s["helper"]["attach_count"],
                lost=s["frames"]["lost_unexpected"], planned_gap=s["frames"]["planned_pause_gap"], ring_dropped=s["frames"]["ring_dropped"],
                seq_regress=s["frames"]["seq_regress"], coverage=s["frames"]["coverage_percent"], received=s["frames"]["received"],
                last_error=s.get("last_error"), end_reason=s.get("end_reason"), playback_rc=hp.get("rc"), volume=(a.get("volume") or {}).get("percent"),
                playback_state=a["playback_state"], service=a["service_state"])


class Rig:
    def __init__(self, read_timeout=10.0, auto_reconnect=True):
        self.mk = lambda: CameraMCPClient(URL, TOK, connect_timeout_s=3, read_timeout_s=10, retries=2)
        self.ctl, self.upc, self.plc = self.mk(), self.mk(), self.mk()
        self.mic = CameraMicrophoneProvider(self.ctl, read_timeout_s=read_timeout, auto_reconnect=auto_reconnect)
        self.up, self.pl = CameraSpeakerProvider(self.upc), CameraSpeakerProvider(self.plc)
        self.events = []
        self.volume0 = None
        self.clips = {}

    def start(self):
        self.volume0 = snap(self.ctl)["volume"]
        self.mic.start()
        self.drain = threading.Thread(target=self._drain, daemon=True)
        self.drain.start()
        self.wait_audio(15)

    def _drain(self):
        for ev in self.mic.frames():
            if ev.kind != "audio":
                self.events.append((ev.t, ev.kind, ev.epoch, dict(ev.data)))
            else:
                self.last_audio_t = ev.t

    def wait_audio(self, timeout):
        t0, n0 = time.monotonic(), self.mic.stats()["blocks"]
        while time.monotonic() - t0 < timeout:
            if self.mic.stats()["blocks"] > n0:
                return True
            time.sleep(0.05)
        return False

    def clip(self, name):
        if name not in self.clips:
            x, _ = sf.read(AUD / f"{name}.wav", dtype="float32")
            x = x[: 24000 * 8]                       # camera limit: 10 s / 128 KiB per clip
            self.clips[name] = pcm24k_to_clip(x)
        return self.clips[name]

    def play(self, name):
        """Upload + play one real Talker clip; completion from the camera's playback counters. Returns timing dict."""
        c = self.clip(name)
        info = self.up.upload_audio(c.alaw)
        t_play = time.monotonic()
        self.pl.play_audio(info.clip_id)
        res = self.pl.wait_playback_complete(info.clip_id, expected_ms=info.duration_ms)
        return dict(t_play=t_play, t_done=time.monotonic(), dur_ms=info.duration_ms, outcome=res.outcome)

    def stop(self):
        try:
            self.mic.stop()
        finally:
            for c in (self.ctl, self.upc, self.plc):
                c.close()

    def errors_503(self):
        return sum(1 for e in (self.ctl.errors + self.upc.errors + self.plc.errors) if "503" in str(e))


def recovery_fields(rig, t_done, nresumes_before):
    """First valid DATA frame after the resume, relative to camera-confirmed completion and to the nominal clip end."""
    t0 = time.monotonic()
    while len(rig.mic.resume_log) <= nresumes_before and time.monotonic() - t0 < 20:
        time.sleep(0.02)
    if len(rig.mic.resume_log) <= nresumes_before:
        return None
    r = rig.mic.resume_log[nresumes_before]
    return r["t_first_frame"]


def one_cycle(rig, name, settle=1.2):
    s0 = snap(rig.ctl)
    st0 = rig.mic.stats()
    nres = len(rig.mic.resume_log)
    ep0 = st0["epoch"]
    r = rig.play(name)
    tf = recovery_fields(rig, r["t_done"], nres)
    time.sleep(settle)
    s1 = snap(rig.ctl)
    st1 = rig.mic.stats()
    ok_counters = (s1["pauses"] - s0["pauses"] == 1 and s1["resumes"] - s0["resumes"] == 1 and s1["resume_failures"] == s0["resume_failures"]
                   and s1["drops"] == s0["drops"] and s1["state"] == "streaming" and s1["epoch"] > s0["epoch"])
    out = dict(name=name, outcome=r["outcome"], dur_ms=r["dur_ms"], epoch_before=s0["epoch"], epoch_after=s1["epoch"],
               pauses_delta=s1["pauses"] - s0["pauses"], resumes_delta=s1["resumes"] - s0["resumes"], drops_delta=s1["drops"] - s0["drops"],
               resume_failures=s1["resume_failures"], restarts=s1["restarts"], unexpected_exits=s1["unexpected_exits"], playback_rc=s1["playback_rc"],
               cam_resume_latency_ms=s1["cam_resume_latency_last"], state_after=s1["state"], seq=st1["last_seq"],
               first_frame_after_confirmed_done_ms=None if tf is None else round((tf - r["t_done"]) * 1000, 1),
               first_frame_after_nominal_end_ms=None if tf is None else round((tf - (r["t_play"] + r["dur_ms"] / 1000)) * 1000, 1),
               epoch_reset_seen=st1["epoch_changes"] - st0["epoch_changes"] >= 1, new_frames_after_resume=st1["data_frames"] > st0["data_frames"],
               unexplained_gap_delta=st1["unexplained_gap_frames"] - st0["unexplained_gap_frames"], ok=bool(ok_counters and tf is not None and r["outcome"] == "completed"))
    return out


def aggregate(rows, rig, extra=None):
    f = [r["first_frame_after_confirmed_done_ms"] for r in rows if r.get("first_frame_after_confirmed_done_ms") is not None]
    n = [r["first_frame_after_nominal_end_ms"] for r in rows if r.get("first_frame_after_nominal_end_ms") is not None]
    st = rig.mic.stats()
    end = snap(rig.ctl)
    out = dict(cycles=len(rows), ok=sum(1 for r in rows if r.get("ok")), first_frame_after_confirmed_done_ms=summ(f),
               first_frame_after_nominal_end_ms=summ(n), within_1s_of_confirmed_done=sum(1 for x in f if x <= 1000),
               camera_end=end, provider=st, http_503=rig.errors_503(), volume_before=rig.volume0, volume_after=end["volume"])
    if extra:
        out.update(extra)
    return out


def t_owned(rig, args):
    rows = [one_cycle(rig, "zh_00")]
    return rows, {}


def t_single(rig, args):
    rows = []
    for i in range(args.n):
        rows.append(one_cycle(rig, SHORT[i % len(SHORT)]))
        print(i, rows[-1]["ok"], rows[-1]["first_frame_after_confirmed_done_ms"], flush=True)
    return rows, {}


def t_multi(rig, args):
    rows = []
    for i in range(args.n):
        s0, st0 = snap(rig.ctl), rig.mic.stats()
        nres = len(rig.mic.resume_log)
        x, _ = sf.read(AUD / ("long_ch.wav" if i % 2 == 0 else "long_en.wav"), dtype="float32")
        x = x[: 24000 * 6]                                     # first 6 s: four 1.6 s clips
        sc = SegmentScheduler(rig.up, rig.pl, aggregation_ms=1600)
        sc.start()
        t0 = time.monotonic()
        for k in range(0, len(x) - 1919, 1920):
            sc.push_frame(x[k:k + 1920], timeout=30)
        m = sc.finish()
        t_done = time.monotonic()
        time.sleep(1.5)
        s1, st1 = snap(rig.ctl), rig.mic.stats()
        clips = len(m.clips)
        tf = rig.mic.resume_log[-1]["t_first_frame"] if len(rig.mic.resume_log) > nres else None
        rows.append(dict(reply=i, clips=clips, pauses_delta=s1["pauses"] - s0["pauses"], resumes_delta=s1["resumes"] - s0["resumes"],
                         drops_delta=s1["drops"] - s0["drops"], resume_failures=s1["resume_failures"], failures=m.play_failures,
                         state_after=s1["state"], unexplained_gap_delta=st1["unexplained_gap_frames"] - st0["unexplained_gap_frames"],
                         resume_markers_seen=len(rig.mic.resume_log) - nres,
                         first_frame_after_last_done_ms=None if tf is None else round((tf - t_done) * 1000, 1),
                         ok=bool(clips >= 2 and s1["pauses"] - s0["pauses"] >= 1 and s1["resumes"] - s0["resumes"] == s1["pauses"] - s0["pauses"]
                                 and s1["drops"] == s0["drops"] and s1["state"] == "streaming" and m.play_failures == 0), total_s=round(t_done - t0, 1)))
        print(i, rows[-1], flush=True)
    return rows, {}


def t_stop(rig, args):
    rows = []
    for i in range(args.n):
        s0, st0 = snap(rig.ctl), rig.mic.stats()
        nres = len(rig.mic.resume_log)
        c = rig.clip("long_ch" if i % 2 == 0 else "long_en")
        info = rig.up.upload_audio(c.alaw)
        rig.pl.play_audio(info.clip_id)
        time.sleep(0.6)
        t_stop = time.monotonic()
        rig.pl.stop_audio()
        t0 = time.monotonic()
        while time.monotonic() - t0 < 6 and rig.pl.get_status().playing:
            time.sleep(0.05)
        t_idle = time.monotonic()
        tf = recovery_fields(rig, t_idle, nres)
        time.sleep(1.0)
        s1, st1 = snap(rig.ctl), rig.mic.stats()
        rows.append(dict(i=i, stop_to_idle_ms=round((t_idle - t_stop) * 1000, 1), pauses_delta=s1["pauses"] - s0["pauses"],
                         resumes_delta=s1["resumes"] - s0["resumes"], drops_delta=s1["drops"] - s0["drops"], state_after=s1["state"],
                         first_frame_after_idle_ms=None if tf is None else round((tf - t_idle) * 1000, 1),
                         unexplained_gap_delta=st1["unexplained_gap_frames"] - st0["unexplained_gap_frames"], playback_rc=s1["playback_rc"],
                         ok=bool(s1["pauses"] - s0["pauses"] == 1 and s1["resumes"] - s0["resumes"] == 1 and s1["state"] == "streaming" and tf is not None)))
        print(i, rows[-1], flush=True)
    return rows, {}


def t_disconnect(rig, args):
    rows = []
    for i in range(args.n):
        s0, st0 = snap(rig.ctl), rig.mic.stats()
        t0 = time.monotonic()
        rig.mic.reconnect()
        n0 = rig.mic.stats()["blocks"]
        ok = False
        while time.monotonic() - t0 < 20:
            st = rig.mic.stats()
            if st["reconnects"] > st0["reconnects"] and st["blocks"] > n0:
                ok = True
                break
            time.sleep(0.05)
        t_rec = time.monotonic() - t0
        time.sleep(2)
        s1, st1 = snap(rig.ctl), rig.mic.stats()
        rows.append(dict(i=i, recovered_block_ms=round(t_rec * 1000, 1) if ok else None, same_stream=s1["stream_id_hash"] == s0["stream_id_hash"],
                         connects_delta=s1["connects"] - s0["connects"], drops_delta=s1["drops"] - s0["drops"], state_after=s1["state"],
                         camera_lost_delta=s1["lost"] - s0["lost"], ring_dropped_delta=s1["ring_dropped"] - s0["ring_dropped"],
                         seq_gap_reported=st1["unexplained_gap_frames"] - st0["unexplained_gap_frames"], epoch=s1["epoch"], ok=bool(ok and s1["state"] == "streaming")))
        print(i, rows[-1], flush=True)
    return rows, {}


def t_endurance(rig, args):
    rows, t_end, i = [], time.monotonic() + args.minutes * 60, 0
    while time.monotonic() < t_end:
        time.sleep(min(60, max(0, t_end - time.monotonic() - 10)))
        if time.monotonic() >= t_end - 10:
            break
        rows.append(one_cycle(rig, SHORT[i % len(SHORT)]))
        i += 1
        print(i, rows[-1]["ok"], rows[-1]["first_frame_after_confirmed_done_ms"], flush=True)
    return rows, {}


EXP = dict(owned=t_owned, single=t_single, multi=t_multi, stop=t_stop, disconnect=t_disconnect, endurance=t_endurance)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("test", choices=list(EXP))
    ap.add_argument("--n", type=int, default=1)
    ap.add_argument("--minutes", type=float, default=30)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    rig = Rig()
    t0 = time.monotonic()
    err = None
    rows, extra = [], {}
    try:
        st = snap(rig.ctl)
        if st["active"]:
            sys.exit("FOREIGN STREAM ACTIVE: not touching it; aborting")
        rig.start()
        rows, extra = EXP[args.test](rig, args)
    except Exception as e:
        err = repr(e)
        print("EXC", err)
    finally:
        out = aggregate(rows, rig, extra) if rig.mic._owned or rows else {}
        out.update(test=args.test, exception=err, duration_s=round(time.monotonic() - t0, 1), rows=rows,
                   events=[(round(t, 2), k, e, d) for t, k, e, d in rig.events][:300])
        rig.stop()
        out["after_stop"] = None
        if args.out:
            Path(args.out).write_text(json.dumps(out, indent=1, default=str))
        print(json.dumps({k: out.get(k) for k in ("test", "cycles", "ok", "exception", "first_frame_after_confirmed_done_ms", "http_503")}, default=str))
