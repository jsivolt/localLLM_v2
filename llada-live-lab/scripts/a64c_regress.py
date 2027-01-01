"""A6.4C step 2: root-cause experiments for the A6.3 symptom (playback_pauses=1, resumes=0, client_drops=2, resume_failures=0,
stream ended 'stopped'). Each experiment starts its own stream, provokes ONE candidate cause, plays one real Talker clip and
records camera status before / during / after. Conclusions are drawn from these records only. Foreign streams abort the run.
Usage: a64c_regress.py OUT.json
"""
import json
import sys
import threading
import time
from pathlib import Path

import requests
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from a64c_tests import AUD, snap, URL, TOK
from camera_audio_bridge.audio_codec import pcm24k_to_clip
from camera_audio_bridge.audio_stream_parser import AStreamParser, CTL_PAUSED, TYPE_CONTROL
from camera_audio_bridge.camera_mcp_client import CameraMCPClient, CameraMCPError
from camera_audio_bridge.camera_speaker_provider import CameraSpeakerProvider

mk = lambda: CameraMCPClient(URL, TOK, connect_timeout_s=3, read_timeout_s=10, retries=2)
ctl, upc, plc = mk(), mk(), mk()
up, pl = CameraSpeakerProvider(upc), CameraSpeakerProvider(plc)
x, _ = sf.read(AUD / "zh_07.wav", dtype="float32")
CLIP = pcm24k_to_clip(x)


class Reader(threading.Thread):
    """Raw astream reader with configurable misbehaviour."""

    def __init__(self, url, *, timeout=10.0, close_on_paused=False, reconnect_after_s=None):
        super().__init__(daemon=True)
        self.url, self.timeout, self.cop, self.rca = url, timeout, close_on_paused, reconnect_after_s
        self.log, self.stop_ev, self.frames, self.status_codes = [], threading.Event(), 0, []
        self.t0 = time.monotonic()

    def note(self, what, **kw):
        self.log.append((round(time.monotonic() - self.t0, 2), what, kw))

    def run(self):
        first = True
        while not self.stop_ev.is_set():
            try:
                r = requests.get(self.url, headers=ctl.auth_headers(), stream=True, timeout=(3, self.timeout))
                self.status_codes.append(r.status_code)
                if r.status_code != 200:
                    self.note("http_status", code=r.status_code, body=r.text[:120])
                    return
                self.note("connected" if first else "reconnected")
                first = False
                p = AStreamParser()
                for ch in r.iter_content(chunk_size=None):
                    if self.stop_ev.is_set():
                        r.close()
                        return
                    for rec in p.feed(ch):
                        if rec.type == 1:
                            self.frames += 1
                        elif rec.type == TYPE_CONTROL:
                            self.note("control", kind=rec.control_kind, epoch=rec.epoch)
                            if rec.control_kind == CTL_PAUSED and self.cop:
                                self.note("client_closes_on_PAUSED")
                                r.close()
                                raise StopIteration
                self.note("eof")
            except StopIteration:
                pass
            except requests.exceptions.ReadTimeout:
                self.note("client_read_timeout", after_s=self.timeout)
            except Exception as e:
                self.note("exception", t=type(e).__name__)
            if self.rca is None:
                return
            time.sleep(self.rca)


def experiment(name, *, reader_kw, pre=None, wait_s=8):
    rec = dict(name=name, reader=reader_kw)
    if snap(ctl)["active"]:
        raise SystemExit("foreign stream active; abort")
    st = ctl.call_tool("start_audio_stream", {"max_duration_s": 120, "connect_timeout_s": 20, "playback_policy": "auto_pause"}, retries=0)
    rd = Reader(st["audio_stream_url"], **reader_kw)
    rd.start()
    time.sleep(2.5)
    rec["before"] = snap(ctl)
    try:
        if pre:
            rec["pre"] = pre(st, rd)
        info = up.upload_audio(CLIP.alaw)
        t0 = time.monotonic()
        rec["play_reply"] = "ok"
        try:
            pl.play_audio(info.clip_id)
        except CameraMCPError as e:
            rec["play_reply"] = f"error: {e}"
        samples = []
        while time.monotonic() - t0 < wait_s:
            s = snap(ctl)
            samples.append((round(time.monotonic() - t0, 1), s["state"], s["epoch"], s["connected"], s["pauses"], s["resumes"], s["drops"], s["playback_state"]))
            time.sleep(0.5)
        rec["timeline"] = samples
        time.sleep(2)
        rec["after"] = snap(ctl)
        rec["reader_frames"], rec["reader_log"], rec["reader_http"] = rd.frames, rd.log, rd.status_codes
    finally:
        rd.stop_ev.set()
        time.sleep(0.3)
        cur = snap(ctl)
        if cur["active"]:      # every stream active here was started by this script (foreign streams abort at the top)
            ctl.call_tool("stop_audio_stream")
        time.sleep(1.0)
    return rec


def h4_second_get(st, rd):
    r = requests.get(st["audio_stream_url"], headers=ctl.auth_headers(), stream=True, timeout=(3, 5))
    out = dict(status=r.status_code, body=r.text[:160] if r.status_code != 200 else "")
    r.close()
    out["status_after"] = snap(ctl)
    return out


def h5_second_start(st, rd):
    try:
        r = ctl.call_tool("start_audio_stream", {"max_duration_s": 120, "connect_timeout_s": 20, "playback_policy": "auto_pause"}, retries=0)
        return dict(result="accepted", same_stream_id=r.get("stream_id") == st["stream_id"], status_after=snap(ctl))
    except CameraMCPError as e:
        return dict(result=f"rejected: {e}", status_after=snap(ctl))


EXPS = [
    ("H0_control_reader_timeout_10s", dict(timeout=10.0), None),
    ("H1_reader_timeout_1.5s_no_reconnect", dict(timeout=1.5), None),
    ("H1b_reader_timeout_1.5s_with_reconnect_0.3s", dict(timeout=1.5, reconnect_after_s=0.3), None),
    ("H2_client_closes_on_PAUSED_no_reconnect", dict(close_on_paused=True), None),
    ("H2b_client_closes_on_PAUSED_reconnects_1s", dict(close_on_paused=True, reconnect_after_s=1.0), None),
    ("H4_second_GET_while_connected", dict(), h4_second_get),
    ("H5_second_start_while_active", dict(), h5_second_start),
]

if __name__ == "__main__":
    out = []
    for name, kw, pre in EXPS:
        print("running", name, flush=True)
        try:
            out.append(experiment(name, reader_kw=kw, pre=pre))
        except SystemExit:
            raise
        except Exception as e:
            out.append(dict(name=name, exception=repr(e)))
        time.sleep(2)
    Path(sys.argv[1]).write_text(json.dumps(dict(experiments=out, final=snap(ctl), http_503=sum("503" in str(e) for e in ctl.errors + upc.errors + plc.errors)), indent=1, default=str))
    print("done")
