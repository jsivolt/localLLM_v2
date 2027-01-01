"""Minimal client for the camera's native MCP server (JSON-RPC over HTTP) and its /audio/upload endpoint.

The bearer token is read from a file outside the repository and is never logged,
printed or included in exceptions / repr.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import requests


class CameraMCPError(RuntimeError):
    """Transport, HTTP or tool-level failure. `retryable` hints at transient errors."""

    def __init__(self, message: str, *, retryable: bool = False, status: int | None = None):
        super().__init__(message)
        self.retryable = retryable
        self.status = status


@dataclass
class CallRecord:
    kind: str            # "mcp:<tool>" or "upload"
    ms: float
    ok: bool


@dataclass
class CameraMCPClient:
    base_url: str
    token_file: str | None = None
    connect_timeout_s: float = 3.0
    read_timeout_s: float = 10.0
    retries: int = 2
    backoff_s: float = 0.3
    records: list[CallRecord] = field(default_factory=list)
    errors: list = field(default_factory=list)   # (monotonic_s, path, message) for every failed attempt
    _session: Any = field(default=None, repr=False)
    _token: str | None = field(default=None, repr=False)
    _rid: int = field(default=0, repr=False)

    def __post_init__(self):
        self.base_url = self.base_url.rstrip("/")
        if self._session is None:
            self._session = requests.Session()

    def __repr__(self) -> str:
        return f"CameraMCPClient({self.base_url})"

    def close(self) -> None:
        """Release the keep-alive connection (the camera serves few concurrent connections)."""
        self._session.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # -- auth ---------------------------------------------------------------
    def _headers(self, content_type: str) -> dict:
        if self._token is None:
            if not self.token_file:
                raise CameraMCPError("no token_file configured")
            self._token = Path(os.path.expanduser(self.token_file)).read_text().strip()
        return {"Authorization": "Bearer " + self._token, "Content-Type": content_type,
                "Accept": "application/json, text/event-stream"}

    def auth_headers(self) -> dict:
        """Authorization header for a separate persistent connection (e.g. the audio stream GET)."""
        return {"Authorization": self._headers("application/json")["Authorization"]}

    def _timeout(self):
        return (self.connect_timeout_s, self.read_timeout_s)

    # -- transport ----------------------------------------------------------
    def _post(self, path: str, *, content_type: str, data: bytes, retries: int) -> requests.Response:
        last: Exception | None = None
        for attempt in range(retries + 1):
            try:
                r = self._session.post(self.base_url + path, headers=self._headers(content_type),
                                       data=data, timeout=self._timeout())
                if r.status_code in (401, 403):
                    raise CameraMCPError(f"HTTP {r.status_code} (auth rejected)", status=r.status_code)
                if r.status_code >= 500:
                    raise CameraMCPError(f"HTTP {r.status_code}: {r.text[:160]}", retryable=True, status=r.status_code)
                return r
            except (requests.ConnectionError, requests.Timeout) as e:
                last = CameraMCPError(f"{type(e).__name__} on {path}", retryable=True)
                self.errors.append((time.monotonic(), path, str(last)))
            except CameraMCPError as e:
                self.errors.append((time.monotonic(), path, str(e)))
                if not e.retryable:
                    raise
                last = e
            if attempt < retries:
                time.sleep(self.backoff_s * (2 ** attempt))
        assert last is not None
        raise last

    def _record(self, kind: str, t0: float, ok: bool) -> float:
        ms = (time.perf_counter() - t0) * 1000
        self.records.append(CallRecord(kind, ms, ok))
        return ms

    # -- MCP ----------------------------------------------------------------
    def rpc(self, method: str, params: dict | None = None, *, retries: int | None = None, kind: str | None = None) -> dict:
        self._rid += 1
        body = json.dumps({"jsonrpc": "2.0", "id": self._rid, "method": method, "params": params or {}}).encode()
        t0 = time.perf_counter()
        ok = False
        try:
            r = self._post("/mcp", content_type="application/json", data=body,
                           retries=self.retries if retries is None else retries)
            if r.status_code != 200:
                raise CameraMCPError(f"HTTP {r.status_code}", status=r.status_code)
            try:
                msg = r.json()
            except ValueError as e:
                raise CameraMCPError("invalid JSON from MCP server", retryable=True) from e
            if "error" in msg:
                raise CameraMCPError(f"MCP error {msg['error'].get('code')}: {msg['error'].get('message')}")
            ok = True
            return msg["result"]
        finally:
            self._record(kind or f"mcp:{method}", t0, ok)

    def initialize(self) -> dict:
        return self.rpc("initialize", {"protocolVersion": "2025-03-26", "capabilities": {},
                                       "clientInfo": {"name": "llada-camera-audio-bridge", "version": "0.1"}})

    def list_tools(self) -> list[dict]:
        return self.rpc("tools/list")["tools"]

    def call_tool(self, name: str, arguments: dict | None = None, *, retries: int | None = None) -> dict:
        """Call a tool and return its parsed JSON payload. Tool-level isError raises CameraMCPError."""
        res = self.rpc("tools/call", {"name": name, "arguments": arguments or {}}, retries=retries, kind=f"mcp:{name}")
        text = "".join(c.get("text", "") for c in res.get("content", []) if c.get("type") == "text")
        try:
            payload = json.loads(text) if text else {}
        except ValueError:
            payload = {"text": text}
        if res.get("isError"):
            raise CameraMCPError(f"{name} failed: {json.dumps(payload)[:300]}")
        return payload

    # -- HTTP upload ----------------------------------------------------------
    def upload(self, alaw: bytes, *, retries: int | None = None) -> dict:
        """POST raw G.711 A-law (8 kHz mono) to /audio/upload. Returns the JSON incl. clip_id."""
        t0 = time.perf_counter()
        ok = False
        try:
            r = self._post("/audio/upload", content_type="audio/PCMA", data=alaw,
                           retries=self.retries if retries is None else retries)
            if r.status_code != 200:
                raise CameraMCPError(f"upload HTTP {r.status_code}: {r.text[:200]}", status=r.status_code,
                                     retryable=r.status_code in (408, 429))
            info = r.json()
            if "clip_id" not in info:
                raise CameraMCPError("upload response without clip_id")
            ok = True
            return info
        finally:
            self._record("upload", t0, ok)
