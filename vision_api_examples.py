#!/usr/bin/env python3
"""Usage examples for vision_api_client.VisionClient (Qwen4-35B-A3B vision server).

    export VISION_API_URL=http://127.0.0.1:8091/v1     # default
    export VISION_API_KEY=...                           # or keep configs/api_key next to the project
    python3 vision_api_examples.py single  photo.jpg
    python3 vision_api_examples.py multi   a.png b.png
    python3 vision_api_examples.py ocr     invoice.png
    python3 vision_api_examples.py video   clip.mp4 [fps]        # client-side frame sampling (labelled, NOT native video)
    python3 vision_api_examples.py nativevideo clip.mp4          # server-side native video_url input (server needs ffmpeg)
    python3 vision_api_examples.py camera  rtsp://user:pass@cam/stream | snapshot.jpg   # camera snapshot analysis
    python3 vision_api_examples.py thinking image.png
    python3 vision_api_examples.py all                           # runs the examples on the bundled synthetic test images

The API key is never printed. Only point this at a server you control; do not expose the server to the public internet.
"""
import base64, json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vision_api_client import VisionClient, extract_frames, snapshot_rtsp

URL = os.environ.get("VISION_API_URL", "http://127.0.0.1:8091/v1")
HERE = os.path.dirname(os.path.abspath(__file__))
IMGS = os.path.join(HERE, "data", "phase_l", "images")


def client():
    return VisionClient(URL, timeout=900)


def single(path, question="Describe this image in detail."):
    r = client().chat(question, [path], max_tokens=300, stream=True)
    print(r.text if r.ok else f"ERROR {r.http_status}: {r.error}")
    print(f"[prompt_tokens={r.usage.get('prompt_tokens')} ttft={r.ttft_s and round(r.ttft_s, 2)}s e2e={r.e2e_s:.2f}s]")
    return r


def multi(paths, question="Compare these images and list the differences."):
    r = client().chat(question, paths, max_tokens=400)
    print(r.text if r.ok else f"ERROR {r.http_status}: {r.error}")
    return r


def ocr(path):
    """Structured OCR: JSON-schema constrained decoding returns machine-readable output."""
    schema = {"type": "object", "properties": {"lines": {"type": "array", "items": {"type": "string"}},
                                               "numbers": {"type": "array", "items": {"type": "string"}}},
              "required": ["lines", "numbers"], "additionalProperties": False}
    j, r = client().chat_json("Transcribe every line of text in the image exactly, and list every number/amount separately.", [path], schema=schema, max_tokens=600)
    print(json.dumps(j, indent=1, ensure_ascii=False) if j else f"ERROR {r.http_status}: {r.error} {r.text[:200]}")
    return j


def video_frames(path, fps=1.0, max_frames=60, question="Summarize what happens in this video and when each event occurs (use the timestamps)."):
    """Frame-sampling video analysis (PyAV): one labelled image per sampled frame. Multi-image analysis, not native video."""
    frames = extract_frames(path, fps=fps, max_frames=max_frames, max_side=640)
    print(f"sampled {len(frames)} frames at {fps} fps ({frames[0][0]}s .. {frames[-1][0]}s)")
    c = client()
    r = c.chat(None, messages=[c.frames_message(question, frames)], max_tokens=300)
    print(r.text if r.ok else f"ERROR {r.http_status}: {r.error}")
    return r


def video_native(path, question="Summarize what happens in this video."):
    """Native video input (server needs ffmpeg/ffprobe: --video-ffmpeg-dir). Use short clips; cost is about 0.2 s per video second."""
    b64 = base64.b64encode(open(path, "rb").read()).decode()
    r = client().chat(question, videos=["data:video/mp4;base64," + b64], max_tokens=300)
    print(r.text if r.ok else f"ERROR {r.http_status}: {r.error}")
    return r


def camera(source, question=None):
    """Camera snapshot analysis -> structured result. `source` = RTSP/HTTP URL (PyAV; NOT TESTED against a real camera) or an image file."""
    im = snapshot_rtsp(source) if "://" in source else source
    schema = {"type": "object", "properties": {
        "scene": {"type": "string"}, "person_present": {"type": "boolean"},
        "person_position": {"type": "string", "enum": ["left", "center", "right", "none"]},
        "objects": {"type": "array", "items": {"type": "string"}},
        "suggested_pan": {"type": "string", "enum": ["pan_left", "pan_right", "hold"]}},
        "required": ["scene", "person_present", "person_position", "objects", "suggested_pan"], "additionalProperties": False}
    j, r = client().chat_json(question or "Analyse this fixed-camera frame. If a person is off-centre, suggest the pan direction that re-centres them (advice only).",
                              [im], schema=schema, max_tokens=250, max_side=1280)
    print(json.dumps(j, indent=1) if j else f"ERROR {r.http_status}: {r.error}")
    return j


def thinking(path):
    """Thinking mode (chat_template_kwargs.enable_thinking): reasoning in r.reasoning, answer in r.text."""
    r = client().chat("How many blue squares are in the image? Reason carefully.", [path], thinking=True, max_tokens=1500)
    print("reasoning chars:", len(r.reasoning), "| answer:", r.text[:200])
    return r


if __name__ == "__main__":
    a = sys.argv[1:] or ["all"]
    cmd = a[0]
    if cmd == "single": single(a[1])
    elif cmd == "multi": multi(a[1:])
    elif cmd == "ocr": ocr(a[1])
    elif cmd == "video": video_frames(a[1], float(a[2]) if len(a) > 2 else 1.0)
    elif cmd == "nativevideo": video_native(a[1])
    elif cmd == "camera": camera(a[1])
    elif cmd == "thinking": thinking(a[1])
    elif cmd == "all":
        print("== single"); single(f"{IMGS}/landscape_1280.png")
        print("== multi"); multi([f"{IMGS}/diff_a_1280.png", f"{IMGS}/diff_b_1280.png"])
        print("== ocr"); ocr(f"{IMGS}/ocr_invoice_1280.png")
        vid = os.path.join(HERE, "data", "phase_l", "videos", "event_10s_360p.mp4")
        print("== video (frame sampling)"); video_frames(vid, 1.0)
        print("== camera snapshot"); camera(f"{IMGS}/camera_a_1280.png")
        print("== thinking"); thinking(f"{IMGS}/count_shapes_1280.png")
    else:
        print(__doc__)
