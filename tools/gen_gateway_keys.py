#!/usr/bin/env python3
"""Generate gateway client API keys. Plaintext keys -> configs/gateway_client_keys.json (mode 600, never printed);
SHA-256 hashes + classes -> configs/gateway_clients.yaml (mode 600). Existing files are NOT overwritten unless --force."""
import hashlib, json, os, secrets, sys, yaml
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KEYS, CLIENTS = os.path.join(ROOT, "configs/gateway_client_keys.json"), os.path.join(ROOT, "configs/gateway_clients.yaml")
SPEC = {
    "opencode": {"class": "coding_agent", "description": "OpenCode Coding Agent (primary)"},
    "opencode2": {"class": "coding_agent", "description": "second Coding Agent client"},
    "webui": {"class": "interactive_vision", "description": "interactive image / video analysis"},
    "camera_front": {"class": "camera", "description": "Camera MCP - camera 1"},
    "camera_garage": {"class": "camera", "description": "Camera MCP - camera 2"},
    "printer_p1s": {"class": "printer", "description": "Printer MCP - Bambu P1S"},
    "batch_video": {"class": "batch", "description": "background video / batch recognition"},
    "admin": {"class": "admin", "description": "dashboard / operations"},
}
if (os.path.exists(KEYS) or os.path.exists(CLIENTS)) and "--force" not in sys.argv:
    print("keys already exist; use --force to regenerate"); sys.exit(0)
keys, clients = {}, {}
for cid, spec in SPEC.items():
    k = "gw-" + secrets.token_urlsafe(32)
    keys[cid] = k
    clients[cid] = {**spec, "key_sha256": hashlib.sha256(k.encode()).hexdigest()}
for path, data in ((KEYS, keys), (CLIENTS, {"clients": clients})):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(data, f, indent=1) if path.endswith(".json") else yaml.safe_dump(data, f)
    os.chmod(path, 0o600)
print(f"generated {len(keys)} client keys -> configs/gateway_client_keys.json (600), hashes -> configs/gateway_clients.yaml (600)")
