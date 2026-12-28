# Rollback Plan — Phase O

Phase O changed nothing in production. Rollback has two parts: (A) removing the test stack and (B) reverting a future production switch, if approved.

## A. Reference state
* Port 8090 (legacy text-only llama-server, `scripts/start_inference.sh`): DOWN since a host reboot before Phase N; never started by Phase N/O.
* Unchanged: llama.cpp build (commit 22089e2be), models and mmproj (no re-download), `configs/optimal_config*.json`, `configs/opencode_config.json`, `scripts/start_inference.sh`, `scripts/health_check.sh`, Phase L `scripts/start_vision_server.sh`, `configs/gateway.yaml` (Phase N best).
* Frozen Phase N copy of code/config: `backups/phase_n_final/` (restore target for Gateway code).
* Existing user service `openclaw-gateway.service` was never touched.

## B. Stop the test stack
```bash
cd /home/sihot/localLLM_v2
scripts/stop_gateway.sh && scripts/stop_unified_server.sh
ss -ltn | grep -E ':(8088|8089|8090|8091)\b'         # expect nothing (unless you started 8090)
nvidia-smi --query-gpu=memory.used --format=csv     # ≈15 / 215 / 15 MiB when idle
```
Additive files from Phase O (safe to delete for a clean tree): `inference_gateway/` changes (restore from `backups/phase_n_final/`), `configs/gateway_o_*.yaml`, `deploy/systemd/phase_o/`, `deploy/logrotate/`, `tools/o*.py`, `results/phase_o/`, `reports/phase_o_single_node_optimization/`, `logs/o*`. Patched Phase N tools (`tools/n9_failure.py`, `n5_isolation.py`, `n6_concurrency.py`) keep default behaviour; originals are in the backup.

## C. Revert a production switch (only if approved and applied later)
Triggers: canary fails, solo coding TG < 70 tok/s, any OOM / Xid, client regression, or preference.
1. `systemctl --user stop qwen4-gateway qwen4-unified`; if enabled: `systemctl --user disable qwen4-gateway qwen4-unified qwen4-logrotate.timer`; `rm ~/.config/systemd/user/qwen4-*.service ~/.config/systemd/user/qwen4-logrotate.*`; `systemctl --user daemon-reload`.
2. Start the legacy service: `scripts/start_inference.sh` and check `scripts/health_check.sh`.
3. Point OpenCode back to `configs/opencode_config.json` (baseURL :8090).
4. Vision on demand: `scripts/start_vision_server.sh` (stop 8090 first).
5. If the Gateway was bound to LAN/ZeroTier: remove `GW_HOST`, verify with `ss -ltn`.
6. Gateway code rollback: copy `backups/phase_n_final/inference_gateway` back and use `configs/gateway.yaml`.

## D. Verification
`ss -ltn | grep -E ':(8088|8089|8090|8091)\b'`, `ps aux | grep '[l]lama-server'` (exactly one when something is running), `nvidia-smi`, `scripts/health_check.sh` for 8090, `systemctl --user list-unit-files 'qwen4*'`.

## E. Data
History SQLite and result JSON contain no prompts, images or keys. Delete `results/phase_o/gateway_history.sqlite*` to discard. Keys: delete `configs/gateway_client_keys.json` and `configs/gateway_clients.yaml` (regenerate with `tools/gen_gateway_keys.py`).
