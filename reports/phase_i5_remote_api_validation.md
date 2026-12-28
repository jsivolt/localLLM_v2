# Phase I5 — Remote API Validation

Status: **NOT TESTED (skipped by user; no remote client provided).**

| Item | Result |
|---|---|
| API key auth (remote) | NOT TESTED |
| Model discovery / chat / streaming / tool calling / thinking / long context (remote) | NOT TESTED |
| Connection timeout / recovery | NOT TESTED |
| LAN vs ZeroTier latency and stability | NOT TESTED |
| Firewall state (needs root) | NOT TESTED |

## Local checks performed (host side only, not a substitute for remote validation)

* `ss -ltn`: 8090 listens on `0.0.0.0`; the host has only `eno1` 192.168.1.185/24 (LAN) and `ztk4jlvcpe` 172.30.100.6/16 (ZeroTier) — no public-IP interface. Public exposure additionally depends on router port-forwarding (not checked).
* Without key: HTTP 401; with key: HTTP 200 on `/v1/models`; `/health`: 200. (Key not printed.)

To run later: `tools/api_probe.py` can be run from a client against either endpoint.
