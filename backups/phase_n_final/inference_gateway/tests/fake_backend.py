"""Fake llama-server for gateway tests: honours 'SLEEP:<s>' in the last user message, streams tokens, detects client disconnects like llama-server does."""
import asyncio, json, threading, time
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse


class FakeBackend:
    def __init__(self, slots=1, port=0):
        self.slots = slots
        self.active = 0
        self.started, self.finished, self.cancelled = [], [], []
        self.bodies = []
        self.anomaly = False
        self.stuck_busy = False     # simulate a backend that keeps computing after the client left
        self.app = FastAPI()
        self.server = None
        self.thread = None
        self.port = port
        a = self.app

        @a.get("/health")
        async def health():
            return {"status": "ok"}

        @a.get("/props")
        async def props():
            return {"total_slots": self.slots, "modalities": {"vision": True, "video": True}}

        @a.get("/slots")
        async def slots():
            busy = self.active
            return [{"id": i, "n_ctx": 131072, "is_processing": (i < busy) or self.stuck_busy} for i in range(self.slots)]

        @a.post("/v1/chat/completions")
        async def chat(request: Request):
            body = await request.json()
            self.bodies.append(body)
            text = json.dumps(body["messages"][-1])
            tag = body["messages"][-1].get("content")
            tag = tag if isinstance(tag, str) else json.dumps(tag)
            sleep = 0.0
            if "SLEEP:" in tag:
                sleep = float(tag.split("SLEEP:")[1].split()[0].strip('"}\\'))
            name = tag.split("NAME:")[1].split()[0].strip('"}\\') if "NAME:" in tag else tag[:20]
            if "CTXERR" in tag:
                return JSONResponse({"error": {"message": "request (200000 tokens) exceeds the available context size", "type": "exceed_context_size_error", "code": 400}}, status_code=400)
            if "OOM" in tag:
                return JSONResponse({"error": {"message": "CUDA error: out of memory", "code": 500}}, status_code=500)
            self.active += 1; self.started.append(name)
            try:
                if body.get("stream"):
                    async def gen():
                        try:
                            yield b'data: {"choices":[{"delta":{"role":"assistant","content":null}}]}\n\n'
                            n = max(1, int(sleep / 0.1)) if sleep else 3
                            for i in range(n):
                                await asyncio.sleep(0.1 if sleep else 0.01)
                                yield b'data: {"choices":[{"delta":{"content":"tok"}}]}\n\n'
                            yield b'data: {"choices":[],"usage":{"prompt_tokens":10,"completion_tokens":%d},"timings":{"predicted_per_second":50.0,"prompt_per_second":900.0}}\n\n' % n
                            yield b"data: [DONE]\n\n"
                            self.finished.append(name)
                        except (asyncio.CancelledError, GeneratorExit):
                            self.cancelled.append(name); raise
                        finally:
                            self.active -= 1
                    self.active += 1  # balanced by gen's finally; the outer finally below decrements the extra one
                    return StreamingResponse(gen(), media_type="text/event-stream")
                end = time.time() + sleep
                while time.time() < end:
                    await asyncio.sleep(0.05)
                    if await request.is_disconnected():
                        self.cancelled.append(name)
                        return JSONResponse({"error": "client gone"}, status_code=499)
                self.finished.append(name)
                content = "ok " + name
                if body.get("response_format"):
                    content = json.dumps({"scene": "room", "person_present": False, "objects": [], "anomaly": self.anomaly, "anomaly_reason": "x" if self.anomaly else ""})
                return JSONResponse({"choices": [{"message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
                                     "usage": {"prompt_tokens": 10, "completion_tokens": 2}, "timings": {"predicted_per_second": 50.0, "prompt_per_second": 900.0}})
            finally:
                self.active -= 1

    def start(self):
        import socket
        s = socket.socket(); s.bind(("127.0.0.1", 0)); self.port = s.getsockname()[1]; s.close()
        self.server = uvicorn.Server(uvicorn.Config(self.app, host="127.0.0.1", port=self.port, log_level="error"))
        self.thread = threading.Thread(target=self.server.run, daemon=True); self.thread.start()
        for _ in range(100):
            if self.server.started:
                return self
            time.sleep(0.05)
        raise RuntimeError("fake backend did not start")

    def stop(self):
        self.server.should_exit = True; self.thread.join(5)

    @property
    def url(self):
        return f"http://127.0.0.1:{self.port}"
