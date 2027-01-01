"""In-process mock of the camera MCP + /audio/upload with a simplified audio state machine and fault injection."""
import json, threading, time, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

TOKEN = "test-token"


class MockCamera:
    def __init__(self, speed=50.0):
        self.speed = speed  # playback runs `speed`x faster than real time
        self.clips = {}
        self.state = "idle"
        self.counters = dict(started=0, completed=0, failed=0, stopped=0)
        self.end_at = 0.0
        self.play_calls = 0
        self.fail_upload = 0      # next N uploads -> 500
        self.fail_mcp = 0         # next N tools/call -> 500
        self.drop_play_reply = False
        self.volume = 30
        self.lock = threading.Lock()

    def _tick(self):
        if self.state == "playing" and time.monotonic() >= self.end_at:
            self.state = "idle"; self.counters["completed"] += 1

    def status(self):
        self._tick()
        return {"service_state": "PLAYING" if self.state == "playing" else "IDLE", "playback_state": self.state,
                "playback_counters": dict(self.counters), "volume": {"percent": self.volume},
                "clips": {"count": len(self.clips), "reserved": 0, "max_clips": 4, "ttl_s": 60}, "last_error": None}

    def tool(self, name, args):
        with self.lock:
            if name == "get_audio_status": return self.status()
            if name == "get_volume": return {"volume_percent": self.volume}
            if name == "play_audio":
                self._tick(); self.play_calls += 1
                if self.state == "playing": raise ValueError("busy")
                if args["clip_id"] not in self.clips: raise ValueError("unknown clip")
                dur = len(self.clips[args["clip_id"]]) / 8.0 / 1000
                self.state = "playing"; self.counters["started"] += 1; self.end_at = time.monotonic() + dur / self.speed
                if self.drop_play_reply:
                    self.drop_play_reply = False; raise ConnectionAbortedError
                return {"ok": True}
            if name == "stop_audio":
                if self.state == "playing": self.state = "idle"; self.counters["stopped"] += 1
                return {"ok": True}
        raise ValueError("unknown tool")


def start(cam):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def _auth(self):
            if self.headers.get("Authorization") != "Bearer " + TOKEN:
                self.send_response(401); self.end_headers(); return False
            return True
        def _json(self, code, obj):
            b = json.dumps(obj).encode(); self.send_response(code)
            self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(b)))
            self.end_headers(); self.wfile.write(b)
        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0)); body = self.rfile.read(n)
            if not self._auth(): return
            if self.path == "/audio/upload":
                if cam.fail_upload > 0:
                    cam.fail_upload -= 1; return self._json(500, {"error": "boom"})
                while len(cam.clips) >= 4: cam.clips.pop(next(iter(cam.clips)))  # oldest evicted (as observed on the real camera)
                cid = uuid.uuid4().hex[:16]; cam.clips[cid] = body
                return self._json(200, {"clip_id": cid, "codec": "g711a", "sample_rate": 8000, "channels": 1,
                                        "duration_ms": len(body) / 8, "size_bytes": len(body)})
            req = json.loads(body); m = req["method"]
            if m == "initialize": r = {"serverInfo": {"name": "mock"}}
            elif m == "tools/list": r = {"tools": [{"name": "play_audio"}]}
            else:
                if cam.fail_mcp > 0:
                    cam.fail_mcp -= 1; return self._json(500, {})
                try: payload, err = cam.tool(req["params"]["name"], req["params"]["arguments"]), False
                except ConnectionAbortedError:
                    self.connection.close(); return
                except ValueError as e: payload, err = {"error": str(e)}, True
                r = {"content": [{"type": "text", "text": json.dumps(payload)}], "isError": err}
            self._json(200, {"jsonrpc": "2.0", "id": req["id"], "result": r})
    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"
