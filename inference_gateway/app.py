"""Inference Gateway: OpenAI-compatible front end -> priority scheduler -> shared Qwen4 llama-server. The gateway never loads a model."""
import asyncio, base64, contextlib, hashlib, hmac, json, logging, os, re, time, uuid
from collections import deque
from typing import Optional

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse

from .backend import BackendRegistry
from .config import Config, hash_key
from .gpu_monitor import GpuMonitor
from .metrics import Metrics, percentile
from .resource_manager import ResourceManager
from .scheduler import AdmissionError, Scheduler, Task, DONE, FAILED, CANCELLED, EXPIRED, QUEUED, RUNNING, TERMINAL
from .schemas import AdminParams, FrameRequest
from .session_manager import RequestError, SessionManager, estimate_tokens, needs_of, validate_chat_body, DATA_RE
from .frame_preproc import FramePreprocessor, shrink
from .vision_scheduler import PROMPTS, SCHEMAS, VisionScheduler

log = logging.getLogger("gateway")
access = logging.getLogger("gateway.access")
STRIP_FIELDS = ("id_slot", "slot_id", "lora", "cache_reuse_slot")      # fields a client must not use to reach into other clients' slots / change the model
THINK_RE = re.compile(rb'"(?:content|reasoning_content)":"[^"]|"tool_calls"')


def err_body(status, code, message, typ=None, **extra):
    e = {"message": message, "type": typ or ("invalid_request_error" if status < 500 else "server_error"), "code": code}
    e.update({k: v for k, v in extra.items() if v is not None})
    return {"error": e}


def err(status, code, message, headers=None, **extra):
    return JSONResponse(err_body(status, code, message, **extra), status_code=status, headers=headers)


class Gateway:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.registry = BackendRegistry(cfg)
        self.monitor = GpuMonitor(cfg, poll_s=cfg["resources"]["poll_interval_s"])
        self.resources = ResourceManager(cfg, self.monitor, self.registry)
        self.scheduler = Scheduler(cfg, self.registry, self.resources)
        self.sessions = SessionManager(cfg)
        self.vision = VisionScheduler(cfg)
        self.preproc = FramePreprocessor(cfg["vision"].get("preproc"))
        self.metrics = Metrics(cfg)
        self.overheads = deque(maxlen=5000)     # ms of gateway-only processing per request
        self.auth_fail = {}
        self.scheduler.on_finish = self._on_finish
        self.started = time.time()
        self._bg = []
        self.max_body = int(cfg["server"]["max_body_mb"]) * 2**20

    # ---------------------------------------------------------------- auth
    def authenticate(self, request: Request):
        ip = request.client.host if request.client else "?"
        now = time.time()
        hist = [x for x in self.auth_fail.get(ip, []) if now - x < 60]
        if len(hist) >= 20:
            raise AdmissionError(429, "too_many_auth_failures", "too many failed authentication attempts", retry_after=30)
        h = request.headers.get("authorization", "")
        key = h[7:].strip() if h.lower().startswith("bearer ") else request.headers.get("x-api-key", "").strip()
        if key:
            digest = hash_key(key)
            for cid, c in self.cfg["clients"].items():
                if hmac.compare_digest(c.get("key_sha256", ""), digest):
                    return cid, c, self.cfg.cls(c["class"])
        hist.append(now); self.auth_fail[ip] = hist
        raise RequestError(401, "invalid_api_key", "missing or invalid API key")

    # ---------------------------------------------------------------- bookkeeping
    def _on_finish(self, t: Task):
        self.metrics.record_task(t)
        m = t.meta
        tok = m.get("pp_token")
        if tok is not None:
            if t.state == DONE and m.get("status") in (None, 200):
                self.preproc.commit(m["pp_key"], tok)
            else:
                self.preproc.abort(m["pp_key"], tok)
        access.info("task=%s client=%s class=%s prio=P%d kind=%s type=%s state=%s status=%s ptok=%s ctok=%s ttft=%s queue_s=%.3f exec_s=%.3f err=%s",
                    t.id, t.client, t.cls, t.priority, t.kind, t.task_type, t.state, m.get("status"), m.get("prompt_tokens"), m.get("completion_tokens"),
                    m.get("ttft_s"), t.queue_wait_s, t.exec_s, (t.error or {}).get("code"))

    async def housekeeping(self):
        itv = float(self.cfg["history"]["sample_interval_s"])
        while True:
            try:
                await asyncio.sleep(itv)
                snap = self.monitor.last()
                self.metrics.update_gauges(self.scheduler, snap, self.registry)
                self.metrics.sample_history(self.scheduler, snap)
                self.scheduler._wake.set()
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("housekeeping")

    async def start(self):
        await self.registry.start()
        self.monitor.start(); self.scheduler.start()
        self._bg.append(asyncio.get_event_loop().create_task(self.housekeeping()))

    async def stop(self):
        for t in self._bg:
            t.cancel()
        await self.scheduler.stop(); self.monitor.stop(); await self.registry.stop()

    # ---------------------------------------------------------------- backend execution
    def make_runner(self, body: dict, stream: bool, q: Optional[asyncio.Queue]):
        gw = self
        payload = json.dumps(body).encode()

        async def run(task: Task, backend):
            task.meta["t_send"] = time.perf_counter()
            task.meta["dispatch_ms"] = round((time.monotonic() - task.started) * 1000, 2)
            headers = {**backend.headers, "Content-Type": "application/json"}
            try:
                if not stream:
                    r = await backend.client.post("/v1/chat/completions", content=payload, headers=headers)
                    gw._absorb_response(task, r.status_code, r.content)
                    task.result = {"status": r.status_code, "content": r.content, "ctype": r.headers.get("content-type", "application/json")}
                else:
                    await gw._run_stream(task, backend, payload, headers, q)
            except httpx.HTTPError as e:
                code = "backend_timeout" if isinstance(e, httpx.TimeoutException) else "backend_unavailable"
                task.error = {"code": code, "message": f"upstream connection failed: {type(e).__name__}", "http_status": 504 if code == "backend_timeout" else 502}
                task.meta["status"] = task.error["http_status"]
                if q is not None and not task.meta.get("head_sent"):
                    q.put_nowait(("head", task.error["http_status"], "application/json", json.dumps(err_body(task.error["http_status"], code, task.error["message"])).encode()))
                    task.meta["head_sent"] = True
            finally:
                if q is not None:
                    q.put_nowait(("end",))
        return run

    def _absorb_response(self, task, status, content):
        task.meta["status"] = status
        try:
            j = json.loads(content)
        except Exception:
            j = None
        if status >= 400:
            text = content[:600].decode("utf8", "replace")
            self.resources.note_backend_error(status, text)
            task.error = {"code": "upstream_error", "message": "backend returned an error", "http_status": status, "upstream": _clip(j if j is not None else text)}
            return
        if isinstance(j, dict):
            self._meta_from(task, j)
            task.meta["_json"] = j if task.meta.get("keep_json") else None

    def _meta_from(self, task, j):
        u, tm = j.get("usage") or {}, j.get("timings") or {}
        task.meta.update({"prompt_tokens": u.get("prompt_tokens", tm.get("prompt_n")), "completion_tokens": u.get("completion_tokens", tm.get("predicted_n")),
                          "pp_tps": tm.get("prompt_per_second"), "tg_tps": tm.get("predicted_per_second")})
        if tm.get("draft_n"):
            task.meta["draft_acc"] = round(tm.get("draft_n_accepted", 0) / tm["draft_n"], 3)
        ch = (j.get("choices") or [{}])[0]
        task.meta["finish"] = ch.get("finish_reason")

    async def _run_stream(self, task, backend, payload, headers, q):
        t0 = task.meta["t_send"]
        tail = b""
        async with backend.client.stream("POST", "/v1/chat/completions", content=payload, headers=headers) as r:
            ctype = r.headers.get("content-type", "text/event-stream")
            if r.status_code != 200:
                data = await r.aread()
                self._absorb_response(task, r.status_code, data)
                q.put_nowait(("head", r.status_code, ctype, data)); task.meta["head_sent"] = True
                return
            task.meta["status"] = 200
            q.put_nowait(("head", 200, ctype, None)); task.meta["head_sent"] = True
            async for chunk in r.aiter_raw():
                if "ttft_s" not in task.meta and THINK_RE.search(chunk):
                    task.meta["ttft_s"] = round(time.perf_counter() - t0, 4)
                tail = (tail + chunk)[-24000:]
                q.put_nowait(("chunk", chunk))
        for line in reversed(tail.split(b"\n")):
            if line.startswith(b"data:") and (b'"timings"' in line or b'"usage"' in line):
                try:
                    self._meta_from(task, json.loads(line[5:].strip()))
                    break
                except Exception:
                    continue

    # ---------------------------------------------------------------- common request prep
    def resolve_priority(self, cid, c, ccfg, kind_hdr):
        kinds = ccfg["kinds"]
        kind = (kind_hdr or ccfg["default_kind"]).lower()
        if kind not in kinds:
            raise RequestError(403, "kind_not_permitted", f"client class '{c['class']}' may not use task kind '{kind}' (allowed: {sorted(kinds)})")
        return kind, int(kinds[kind])

    def prepare_body(self, body, ccfg, cid):
        b = dict(body)
        for f in STRIP_FIELDS:
            b.pop(f, None)
        cap, dflt = int(ccfg["max_output_cap"]), int(ccfg["max_output_default"])
        req = b.get("max_completion_tokens") or b.get("max_tokens")
        clamped = False
        if req is None:
            mt = dflt
        elif req > cap:
            mt, clamped = cap, True
        else:
            mt = req
        b["max_tokens"] = mt; b.pop("max_completion_tokens", None)
        if not ccfg.get("cache_prompt", True):
            b["cache_prompt"] = False
        if b.get("stream"):
            so = dict(b.get("stream_options") or {}); so.setdefault("include_usage", True); b["stream_options"] = so
        return b, mt, clamped


MODE_PARAM_RANGES = {"max_gap_s": (1, 3600), "budget_frac": (0.0, 1.0), "budget_window_s": (10, 3600), "defer_p0_queue": (0, 256), "p0_wait_cap_s": (0, 3600),
                     "grace_s": (0, 300), "suspect_cooldown_s": (0, 3600)}


def _clip(o, n=800):
    s = json.dumps(o) if not isinstance(o, str) else o
    return o if len(s) <= n else s[:n] + "...(truncated)"


def create_app(cfg: Optional[Config] = None, overrides=None) -> FastAPI:
    cfg = cfg or Config.load(overrides=overrides)
    gw = Gateway(cfg)

    @contextlib.asynccontextmanager
    async def lifespan(app):
        await gw.start()
        yield
        await gw.stop()

    app = FastAPI(title="Qwen4 Inference Gateway", version="1.0", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.gw = gw

    @app.exception_handler(RequestError)
    async def _re(request, e: RequestError):
        return err(e.status, e.code, e.message, param=e.param, **e.extra)

    @app.exception_handler(AdmissionError)
    async def _ae(request, e: AdmissionError):
        gw.metrics.rejected.labels(e.code).inc()
        h = {"Retry-After": str(e.retry_after)} if e.retry_after else None
        return err(e.status, e.code, e.message, headers=h, **e.extra)

    # ------------------------------------------------------------ open + OpenAI endpoints
    @app.get("/health")
    async def health():
        ok = any(b.healthy for b in gw.registry.backends)
        return JSONResponse({"status": "ok" if ok else "backend_unavailable"}, status_code=200 if ok else 503)

    @app.get("/v1/models")
    async def models(request: Request):
        gw.authenticate(request)
        now = int(gw.started)
        return {"object": "list", "data": [{"id": b.model, "object": "model", "created": now, "owned_by": "local", "meta": {"capabilities": sorted(b.caps)}} for b in gw.registry.backends]}

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        t0 = time.perf_counter()
        cid, c, ccfg = gw.authenticate(request)
        cl = request.headers.get("content-length")
        if cl and int(cl) > gw.max_body:
            raise RequestError(413, "payload_too_large", f"request body exceeds {gw.max_body // 2**20} MiB")
        raw = await request.body()
        if len(raw) > gw.max_body:
            raise RequestError(413, "payload_too_large", f"request body exceeds {gw.max_body // 2**20} MiB")
        try:
            body = json.loads(raw)
        except Exception:
            raise RequestError(400, "invalid_json", "request body is not valid JSON")
        validate_chat_body(body)
        kind, prio = gw.resolve_priority(cid, c, ccfg, request.headers.get("x-task-kind"))
        if len(raw) > 200_000:
            est, info = await asyncio.to_thread(estimate_tokens, body)
        else:
            est, info = estimate_tokens(body)
        stream = bool(body.get("stream"))
        pbody, max_out, clamped = gw.prepare_body(body, ccfg, cid)
        budget = int(ccfg["ctx_budget"])
        if est + max_out > budget:
            raise RequestError(400, "context_length_exceeded",
                               f"request needs ~{est} input + {max_out} output tokens which exceeds the {budget}-token budget of client class '{c['class']}'",
                               extra={"estimated_input_tokens": est, "max_output_tokens": max_out, "budget": budget, "images": info["images"], "videos": info["videos"]})
        sid, ephemeral = gw.sessions.resolve(cid, ccfg, request.headers.get("x-session-id"))
        gw.sessions.touch(cid, sid, est, ephemeral)
        rid = request.headers.get("x-request-id") or f"req-{uuid.uuid4().hex[:12]}"
        if not re.fullmatch(r"[A-Za-z0-9_.:-]{1,96}", rid):
            rid = f"req-{uuid.uuid4().hex[:12]}"
        ok, why = gw.resources.admit(prio)
        if not ok:
            raise AdmissionError(503, why, f"request not admitted: {why}", retry_after=10)
        needs = needs_of(info)
        q = asyncio.Queue() if stream else None
        task = Task(id=gw.scheduler.new_task_id(), client=cid, cls=c["class"], kind=kind, priority=prio, task_type="vision" if "vision" in needs else "text", session_id=sid,
                    request_id=rid, needs=needs, est_tokens=est, max_tokens=max_out,
                    ttl_s=float(ccfg.get("ttl_s", cfg["scheduler"]["default_ttl_s"][str(prio)])),
                    max_exec_s=float(ccfg.get("max_exec_s", cfg["scheduler"]["default_max_exec_s"][str(prio)])),
                    source=request.headers.get("x-source-id") if ccfg.get("latest_wins") else None,
                    dedupe_key=hashlib.sha1(cid.encode() + raw).hexdigest() if ccfg.get("dedupe") else None)
        task.run = gw.make_runner(pbody, stream, q)
        cc = gw.cfg["clients"][cid]
        gw.scheduler.submit(task, rpm=cc.get("rpm"), max_queued=cc.get("max_queued"))
        pre_ms = (time.perf_counter() - t0) * 1000
        task.meta["pre_ms"] = round(pre_ms, 2)
        hdr = {"X-Task-Id": task.id, "X-Request-Id": rid, "X-Priority": f"P{prio}", "X-Session-Id": sid}
        if clamped:
            hdr["X-Gateway-Max-Tokens-Clamped"] = str(max_out)

        async def watch_disconnect_until(awaitable_done):
            """Wait until `awaitable_done()` is true, polling for client disconnect."""
            while not awaitable_done():
                try:
                    await asyncio.wait_for(task.done_evt.wait(), timeout=0.5)
                except asyncio.TimeoutError:
                    pass
                if await request.is_disconnected():
                    gw.scheduler.cancel(task.id, "client_disconnect")
                    with contextlib.suppress(Exception):
                        await asyncio.wait_for(task.done_evt.wait(), timeout=cfg["scheduler"]["cancel_confirm_s"] + 5)
                    return False
            return True

        def finish_meta(resp_headers):
            t = task
            gw_ms = (t.meta.get("pre_ms") or 0) + (t.meta.get("dispatch_ms") or 0)
            t.meta["gateway_overhead_ms"] = round(gw_ms, 2)
            gw.overheads.append(gw_ms); gw.metrics.overhead.observe(gw_ms / 1000)
            resp_headers["X-Gateway-Overhead-Ms"] = f"{gw_ms:.1f}"
            resp_headers["X-Gateway-Queue-Ms"] = f"{t.queue_wait_s * 1000:.0f}"

        try:
            if not stream:
                alive = await watch_disconnect_until(lambda: task.done_evt.is_set())
                if not alive:
                    return Response(status_code=499, headers=hdr)
                if task.state == DONE and task.result:
                    finish_meta(hdr)
                    return Response(content=task.result["content"], status_code=task.result["status"], media_type=task.result["ctype"], headers=hdr)
                return _task_error_response(task, hdr)
            # streaming: wait for the head item (or task end) before committing the status line
            first = None
            while first is None:
                getter = asyncio.ensure_future(q.get())
                done, _ = await asyncio.wait({getter, asyncio.ensure_future(task.done_evt.wait())}, timeout=0.5, return_when=asyncio.FIRST_COMPLETED)
                if getter in done:
                    first = getter.result()
                else:
                    getter.cancel()
                    if task.done_evt.is_set() and q.empty():
                        return _task_error_response(task, hdr)
                    if await request.is_disconnected():
                        gw.scheduler.cancel(task.id, "client_disconnect")
                        return Response(status_code=499, headers=hdr)
            if first[0] != "head":
                return _task_error_response(task, hdr)
            _, status, ctype, data = first
            if status != 200:
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(task.done_evt.wait(), 5)
                return _upstream_error_response(task, status, data, hdr)
            finish_meta(hdr)
            hdr["Cache-Control"] = "no-cache"; hdr["X-Accel-Buffering"] = "no"

            async def gen():
                try:
                    while True:
                        item = await q.get()
                        if item[0] == "chunk":
                            yield item[1]
                        elif item[0] == "end":
                            break
                    with contextlib.suppress(Exception):
                        await asyncio.wait_for(task.done_evt.wait(), 12)
                    if task.error and task.state != DONE:
                        e = err_body(task.error.get("http_status", 500), task.error["code"], task.error["message"], upstream=task.error.get("upstream"))
                        yield b"data: " + json.dumps(e).encode() + b"\n\ndata: [DONE]\n\n"
                finally:
                    if not task.done_evt.is_set():
                        gw.scheduler.cancel(task.id, "client_disconnect")
            return StreamingResponse(gen(), status_code=200, media_type="text/event-stream", headers=hdr)
        except asyncio.CancelledError:
            gw.scheduler.cancel(task.id, "client_disconnect")
            raise

    def _upstream_error_response(task, status, data, hdr):
        try:
            up = json.loads(data) if data else None
        except Exception:
            up = (data or b"")[:600].decode("utf8", "replace")
        code = "context_length_exceeded" if (isinstance(up, dict) and "context" in json.dumps(up).lower() and status == 400) else "upstream_error"
        out = status if status < 500 else 502
        return err(out, code, "the inference backend rejected or failed the request", headers=hdr, upstream_status=status, upstream=_clip(up))

    def _task_error_response(task, hdr):
        e = task.error or {"code": "unknown", "message": "task did not complete"}
        if task.result and task.result.get("status", 200) >= 400:
            try:
                up = json.loads(task.result["content"])
            except Exception:
                up = task.result["content"][:600].decode("utf8", "replace")
            return _upstream_error_response(task, task.result["status"], task.result["content"], hdr)
        status = {"stale_task": 408, "max_exec_exceeded": 504, "backend_timeout": 504, "backend_unavailable": 502, "superseded": 409,
                  "user": 499, "admin": 499, "client_disconnect": 499}.get(e["code"], e.get("http_status", 500))
        return err(status, e["code"], e["message"], headers=hdr, task_state=task.state)

    # ------------------------------------------------------------ async vision frames (camera / printer)
    @app.post("/api/vision/frames")
    async def frames(request: Request):
        cid, c, ccfg = gw.authenticate(request)
        raw = await request.body()
        if len(raw) > gw.max_body:
            raise RequestError(413, "payload_too_large", "request body too large")
        try:
            fr = FrameRequest.model_validate_json(raw)
        except Exception as e:
            raise RequestError(422, "invalid_request_error", "invalid frame request: " + str(e)[:300])
        ttype = fr.task_type or (c["class"] if c["class"] in ("camera", "printer") else None)
        if ttype not in ("camera", "printer") or (c["class"] not in ("camera", "printer") and not ccfg.get("admin")):
            raise RequestError(403, "class_not_permitted", "frame submission requires a camera or printer client")
        tcfg = cfg.cls(ttype)
        img = fr.image if DATA_RE.match(fr.image) else "data:image/jpeg;base64," + fr.image
        try:
            imgraw = base64.b64decode(img.split(",", 1)[1], validate=False)
        except Exception:
            raise RequestError(400, "invalid_image", "image is not valid base64")
        if not gw.vision.valid_image(imgraw):
            raise RequestError(400, "invalid_image", "image is not a decodable JPEG/PNG")
        kind = fr.kind or ccfg["default_kind"]
        if kind not in ccfg["kinds"]:
            raise RequestError(403, "kind_not_permitted", f"kind '{kind}' not permitted for this client (allowed: {sorted(ccfg['kinds'])})")
        prio = int(ccfg["kinds"][kind])
        key = (cid, fr.source_id)
        pp = gw.cfg["vision"].get("preproc") or {}
        dec = None
        if pp.get("enabled"):
            gw.vision.stats["frames_received"] += 1
            over = {"roi": fr.roi} if fr.roi else None
            dec = gw.preproc.decide(key, imgraw, force=fr.force or not tcfg.get("motion_gate", True), over=over)
            analyse, reason, score = dec.analyse, dec.reason, dec.score
            if not analyse:
                gw.vision.stats["skipped_no_motion"] += 1
                return JSONResponse({"status": "skipped", "reason": reason, "motion_score": score, "changed_area": dec.changed_area, "hash_dist": dec.hash_dist,
                                     "suggested_next_s": dec.suggested_next_s, "proc_ms": dec.proc_ms}, status_code=200)
            nb, mime, changed = shrink(imgraw, int(pp.get("max_side", 1280)))
            if changed:
                imgraw = nb; img = f"data:{mime};base64," + base64.b64encode(nb).decode()
        else:
            analyse, reason, score = gw.vision.gate(key, imgraw, force=fr.force or not tcfg.get("motion_gate", True))
            if not analyse:
                return JSONResponse({"status": "skipped", "reason": reason, "motion_score": round(score, 5) if score is not None else None}, status_code=200)
        body = {"messages": [{"role": "user", "content": [{"type": "text", "text": fr.prompt or PROMPTS[ttype]}, {"type": "image_url", "image_url": {"url": img}}]}],
                "max_tokens": fr.max_tokens or tcfg["max_output_default"], "temperature": 0,
                "chat_template_kwargs": {"enable_thinking": False},  # structured 256-token reports: reasoning would consume the whole budget
                "response_format": {"type": "json_schema", "json_schema": {"name": f"{ttype}_report", "strict": True, "schema": SCHEMAS[ttype]}}}
        est, info = estimate_tokens(body)
        if est + body["max_tokens"] > ccfg["ctx_budget"]:
            raise RequestError(400, "context_length_exceeded", f"frame needs ~{est} tokens, budget {ccfg['ctx_budget']}")
        pbody, max_out, _ = gw.prepare_body(body, ccfg, cid)
        sid, ephemeral = gw.sessions.resolve(cid, ccfg, None); gw.sessions.touch(cid, sid, est, True)
        ok, why = gw.resources.admit(prio)
        if not ok:
            raise AdmissionError(503, why, f"frame not admitted: {why}", retry_after=10)
        task = _make_frame_task(cid, c, ccfg, kind, prio, fr.source_id, ttype, pbody, est, max_out, sid, fr.ttl_s, key, event=False,
                                dedupe=hashlib.sha1(imgraw).hexdigest())
        cc = gw.cfg["clients"][cid]
        if dec is not None:
            task.suspect = bool(dec.suspect)
            task.meta["pp_key"], task.meta["pp_token"] = key, dec.token
        try:
            gw.scheduler.submit(task, rpm=cc.get("rpm"), max_queued=cc.get("max_queued"))
        except Exception:
            if dec is not None:
                gw.preproc.abort(key, dec.token)
            raise
        return JSONResponse({"status": "queued", "task_id": task.id, "priority": f"P{prio}", "reason": reason, "motion_score": round(score, 5) if score is not None else None,
                             "ttl_s": task.ttl_s, "suspect": bool(dec.suspect) if dec else False, "suggested_next_s": dec.suggested_next_s if dec else None,
                             "bbox": dec.bbox if dec else None}, status_code=202)

    def _make_frame_task(cid, c, ccfg, kind, prio, source, ttype, pbody, est, max_out, sid, ttl, key, event, dedupe=None):
        task = Task(id=gw.scheduler.new_task_id(), client=cid, cls=c["class"], kind=kind, priority=prio, task_type=("event" if event else ttype), session_id=sid,
                    request_id="", needs=frozenset({"text", "vision"}), est_tokens=est, max_tokens=max_out, source=(f"{source}#event" if event else source),
                    ttl_s=float(ttl or ccfg.get("ttl_s", 10)), max_exec_s=float(ccfg.get("max_exec_s", cfg["scheduler"]["default_max_exec_s"][str(prio)])),
                    dedupe_key=dedupe)
        task.meta["keep_json"] = True
        task.meta["source"] = source
        inner = gw.make_runner(pbody, False, None)

        async def run(t, b):
            await inner(t, b)
            res = None
            if t.result and t.result["status"] == 200:
                try:
                    msg = json.loads(t.result["content"])["choices"][0]["message"]["content"]
                    res = json.loads(msg)
                except Exception:
                    res = {"parse_error": True}
            t.meta["result"] = res
            if event:
                gw.vision.add_event(key, ttype, res, t.id)
            elif res is not None and not res.get("parse_error"):
                if gw.vision.note_analysis(key, ttype, res):
                    ev_body = dict(pbody)
                    ev_body["messages"] = [{"role": "user", "content": [{"type": "text", "text": PROMPTS[ttype] + " An anomaly was flagged on consecutive frames: describe precisely what you see and where."},
                                                                         pbody["messages"][0]["content"][1]]}]
                    et = _make_frame_task(cid, c, ccfg, "event", 1, source, ttype, ev_body, est, max_out, sid, 60, key, event=True)
                    try:
                        gw.scheduler.submit(et, rpm=10**6, max_queued=10**6)
                        t.meta["event_task_id"] = et.id
                    except AdmissionError as e:
                        gw.vision.add_event(key, ttype, res, t.id, action=f"notify_only (confirmation analysis not queued: {e.code})")
            t.meta.pop("_json", None)
        task.run = run
        return task

    # ------------------------------------------------------------ status / admin
    def require_admin(request):
        cid, c, ccfg = gw.authenticate(request)
        if not ccfg.get("admin"):
            raise RequestError(403, "admin_required", "this endpoint requires an admin client")
        return cid

    @app.get("/api/status")
    async def status(request: Request):
        gw.authenticate(request)
        s = gw.scheduler.snapshot(client=None)
        return {"uptime_s": round(time.time() - gw.started, 1), "backends": [b.describe() for b in gw.registry.backends],
                "scheduler": {k: s[k] for k in ("queue_length", "running_count", "max_queue", "background_paused", "interactive_active", "counters", "mode", "effective_grace_s", "budget_used_s", "sources")},
                "resources": gw.resources.status(), "gpu_mode": gw.monitor.mode, "vision": gw.vision.snapshot()["stats"], "preproc": gw.preproc.snapshot(),
                "running": [{"task_id": t["task_id"], "priority": t["priority"], "type": t["type"], "state": t["state"], "exec_s": t["exec_s"]} for t in s["running"]]}

    @app.get("/api/queue")
    async def queue(request: Request):
        cid, c, ccfg = gw.authenticate(request)
        return gw.scheduler.snapshot(client=None if ccfg.get("admin") else cid)

    @app.get("/api/metrics")
    async def metrics(request: Request, window_s: int = 300):
        gw.authenticate(request)
        ov = list(gw.overheads)
        return {"summary": gw.metrics.summary(min(max(window_s, 10), 86400)), "counters": gw.scheduler.counters,
                "gateway_overhead_ms": {"n": len(ov), "p50": percentile(ov, 50), "p95": percentile(ov, 95), "p99": percentile(ov, 99), "max": max(ov) if ov else None},
                "cancel_confirmations": list(gw.scheduler.cancel_log)[-20:]}

    @app.get("/api/metrics/prometheus")
    @app.get("/metrics")
    async def prom(request: Request):
        gw.authenticate(request)
        gw.metrics.update_gauges(gw.scheduler, gw.monitor.last(), gw.registry)
        data, ct = gw.metrics.prometheus()
        return Response(content=data, media_type=ct)

    @app.get("/api/gpu")
    async def gpu(request: Request):
        gw.authenticate(request)
        return gw.monitor.last() if gw.monitor.last()["gpus"] else gw.monitor.sample()

    @app.get("/api/history")
    async def history(request: Request, minutes: int = 60):
        gw.authenticate(request)
        return {"samples": gw.metrics.history(min(max(minutes, 1), 2880))}

    def _find_task(request, task_id):
        cid, c, ccfg = gw.authenticate(request)
        t = gw.scheduler.tasks.get(task_id)
        if t is None:
            t = next((x for x in gw.scheduler.tasks.values() if x.request_id == task_id and x.client == cid), None)
        if t is None or (t.client != cid and not ccfg.get("admin")):
            raise RequestError(404, "task_not_found", "no such task")
        return t, cid, ccfg

    @app.get("/api/tasks/{task_id}")
    async def get_task(task_id: str, request: Request):
        t, _, _ = _find_task(request, task_id)
        d = t.public()
        d["meta"] = {k: v for k, v in t.meta.items() if not k.startswith("_") and k not in ("t_send", "keep_json")}
        return d

    @app.post("/api/tasks/{task_id}/cancel")
    async def cancel_task(task_id: str, request: Request, wait: bool = True):
        t, cid, _ = _find_task(request, task_id)
        was = t.state
        ok = gw.scheduler.cancel(t.id, "user" if t.client == cid else "admin")
        if ok and wait:
            with contextlib.suppress(Exception):
                await asyncio.wait_for(t.done_evt.wait(), cfg["scheduler"]["cancel_confirm_s"] + 5)
        return {"task_id": t.id, "cancel_requested": ok, "previous_state": was, "state": t.state, "backend_stop": t.meta.get("cancel_confirmation")}

    @app.get("/api/events")
    async def events(request: Request):
        cid, c, ccfg = gw.authenticate(request)
        ev = [e for e in gw.vision.events if ccfg.get("admin") or e["client"] == cid]
        return {"events": ev[-100:], "sources": gw.vision.snapshot()["sources"] if ccfg.get("admin") else {}}

    @app.get("/api/sessions")
    async def sessions(request: Request):
        cid, c, ccfg = gw.authenticate(request)
        return {"sessions": gw.sessions.list(None if ccfg.get("admin") else cid)}

    @app.delete("/api/sessions/{sid}")
    async def del_session(sid: str, request: Request):
        cid, c, ccfg = gw.authenticate(request)
        return {"deleted": gw.sessions.delete(cid, sid)}

    @app.post("/api/admin/background/{action}")
    async def bg(action: str, request: Request):
        cid = require_admin(request)
        if action not in ("pause", "resume"):
            raise RequestError(404, "not_found", "unknown action")
        gw.scheduler.manual_pause = action == "pause"
        if action == "pause":      # drop queued background work immediately
            for t in [x for x in gw.scheduler.queue if x.priority >= 2]:
                gw.scheduler.cancel(t.id, "background_paused")
        return {"background_paused": gw.scheduler.background_paused()}

    @app.patch("/api/admin/params")
    async def params(request: Request):
        require_admin(request)
        try:
            p = AdminParams.model_validate_json(await request.body())
        except Exception as e:
            raise RequestError(422, "invalid_request_error", str(e)[:300])
        s = gw.scheduler; changed = {}
        if p.max_queue is not None: s.max_queue = p.max_queue; changed["max_queue"] = p.max_queue
        if p.interactive_grace_s is not None: s.grace = p.interactive_grace_s; changed["interactive_grace_s"] = p.interactive_grace_s
        if p.starvation_s is not None: s.starvation = p.starvation_s; changed["starvation_s"] = p.starvation_s
        if p.mode is not None:
            gw.scheduler.set_mode(p.mode); changed["mode"] = p.mode
        for mname, kv in (p.mode_params or {}).items():
            if mname not in gw.scheduler.modes:
                raise RequestError(404, "unknown_mode", f"unknown mode '{mname}'")
            for k, v in kv.items():
                if k not in MODE_PARAM_RANGES:
                    raise RequestError(422, "out_of_range", f"unknown mode parameter '{k}'")
                lo, hi = MODE_PARAM_RANGES[k]
                if not lo <= v <= hi:
                    raise RequestError(422, "out_of_range", f"{k} must be {lo}..{hi}")
                gw.scheduler.modes[mname][k] = v; changed[f"mode_params.{mname}.{k}"] = v
        if p.aging_p2_s is not None: s.aging[2] = p.aging_p2_s; changed["aging_p2_s"] = p.aging_p2_s
        if p.aging_p3_s is not None: s.aging[3] = p.aging_p3_s; changed["aging_p3_s"] = p.aging_p3_s
        for field, lo, hi, key in (("client_rpm", 1, 600, "rpm"), ("client_max_queued", 1, 32, "max_queued")):
            for k, v in (getattr(p, field) or {}).items():
                if k not in cfg["clients"]:
                    raise RequestError(404, "unknown_client", f"unknown client '{k}'")
                if not lo <= v <= hi:
                    raise RequestError(422, "out_of_range", f"{field}[{k}] must be {lo}..{hi}")
                cfg["clients"][k][key] = v; changed[f"{field}.{k}"] = v
        return {"changed": changed}   # runtime-only; never written to disk and never touches hardware or the start-up configuration

    @app.get("/api/config")
    async def get_config(request: Request):
        require_admin(request)
        s = gw.scheduler       # live values: runtime parameter changes are applied to the scheduler, not to the loaded file
        live = dict(cfg["scheduler"], mode=s.mode, modes=s.modes, max_queue=s.max_queue, interactive_grace_s=s.grace, starvation_s=s.starvation, aging_s={**cfg["scheduler"]["aging_s"], **{str(k): v for k, v in s.aging.items()}})
        return {"clients": {k: {kk: vv for kk, vv in v.items() if kk != "key_sha256"} for k, v in cfg["clients"].items()},
                "classes": cfg["classes"], "scheduler": live, "resources": cfg["resources"], "backends": [b.describe() for b in gw.registry.backends]}

    if cfg["server"].get("dashboard", True):
        dash = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dashboard", "index.html")

        @app.get("/dashboard", response_class=HTMLResponse)
        async def dashboard():
            return HTMLResponse(open(dash).read(), headers={"Cache-Control": "no-store", "Content-Security-Policy": "default-src 'self' 'unsafe-inline'; connect-src 'self'"})

    return app


def factory() -> FastAPI:
    """uvicorn --factory entry point (config path from $GATEWAY_CONFIG)."""
    return create_app()
