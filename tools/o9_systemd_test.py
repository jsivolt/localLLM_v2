#!/usr/bin/env python3
"""Phase O9: isolated systemd (user-level) validation of the Phase O units. Copies the units to ~/.config/systemd/user with a '-o9test' suffix,
NEVER enables them, runs the checks, then removes them. Requires the test stack (8088/8091) to be stopped first. Never touches 8090.
Writes results/phase_o/o9_systemd.json. Prints no keys."""
import json, os, re, shutil, subprocess, sys, time, urllib.request
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = f"{ROOT}/deploy/systemd/phase_o"; UD = os.path.expanduser("~/.config/systemd/user"); SFX = "-o9test"
U, G = f"qwen4-unified{SFX}.service", f"qwen4-gateway{SFX}.service"
res = []; t00 = time.time()

def sh(cmd, timeout=600):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, cwd=ROOT)
    return p.returncode, (p.stdout + p.stderr).strip()

def http(url, key=None, timeout=3):
    try:
        r = urllib.request.Request(url, headers={"Authorization": "Bearer " + key} if key else {})
        return urllib.request.urlopen(r, timeout=timeout).status
    except urllib.error.HTTPError as e:
        return e.code
    except Exception:
        return 0

def wait(fn, to, step=2):
    t = time.time()
    while time.time() - t < to:
        if fn():
            return round(time.time() - t, 1)
        time.sleep(step)
    return None

def llama_pids():
    rc, o = sh("pgrep -f '[l]lama-server .*Qwen4-35B-A3B' || true"); return [int(x) for x in o.split()] if o else []

def vram():
    rc, o = sh("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits"); return [int(x) for x in o.split()]

def ports():
    rc, o = sh("ss -ltn | awk '{print $4}'"); return [p for p in (":8088", ":8091", ":8090") if any(l.endswith(p) for l in o.splitlines())]

def rec(name, ok, **kw):
    res.append(dict(test=name, result="PASS" if ok else "FAIL", **kw)); print(res[-1], flush=True)

def prop(unit, p):
    return sh(f"systemctl --user show {unit} -p {p} --value")[1]

def backend_ok():
    return http("http://127.0.0.1:8091/health") == 200

def gw_ok():
    return http("http://127.0.0.1:8088/health") == 200

try:
    assert not llama_pids() and not ports(), "stack not stopped"
    os.makedirs(UD, exist_ok=True)
    for f in ("qwen4-unified.service", "qwen4-gateway.service"):
        t = open(f"{SRC}/{f}").read().replace("qwen4-unified.service", U)
        open(f"{UD}/{f.replace('.service', SFX + '.service')}", "w").write(t)
    sh("systemctl --user daemon-reload")
    rc, o = sh(f"systemd-analyze --user verify {UD}/{U} {UD}/{G}")
    rec("unit_verify", rc == 0, detail=o[-300:] or "clean")
    # 1. start the Gateway unit only: Wants= must pull the backend in, backend first
    t0 = time.time(); rc, o = sh(f"systemctl --user start {G}", 1000)
    up_t = wait(backend_ok, 900); gw_t = wait(gw_ok, 60)
    ordering = prop(U, "ActiveEnterTimestampMonotonic"), prop(G, "ActiveEnterTimestampMonotonic")
    rec("start_gateway_pulls_backend", rc == 0 and up_t is not None and gw_t is not None, start_rc=rc, backend_ready_s=round(time.time() - t0, 1),
        backend_active=prop(U, "ActiveState"), gateway_active=prop(G, "ActiveState"), backend_entered_before_gateway=int(ordering[0] or 0) < int(ordering[1] or 0))
    one = llama_pids(); rec("single_model_instance", len(one) == 1, llama_server_pids=len(one), vram_mib=vram())
    rc, o = sh("scripts/gateway_health_check.sh"); rec("health_check_script", rc == 0, rc=rc, out=o[-300:])
    # 2. duplicate load prevention
    rc, o = sh("PORT=8099 CANARY=0 TAG=dup scripts/start_unified_server.sh"); rec("duplicate_load_refused", rc != 0 and len(llama_pids()) == 1, rc=rc, msg=o[-160:])
    # 3. canary through the Gateway (admin key never printed)
    sys.path.insert(0, f"{ROOT}/tools"); from n_common import gw_key
    k = gw_key("admin")
    body = json.dumps({"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "Reply with the single word: pong"}], "max_tokens": 12}).encode()
    r = urllib.request.Request("http://127.0.0.1:8088/v1/chat/completions", data=body, headers={"Authorization": "Bearer " + k, "Content-Type": "application/json"})
    try:
        out = json.load(urllib.request.urlopen(r, timeout=60)); ok = bool(out["choices"][0]["message"].get("content") or out["choices"][0]["message"].get("reasoning_content"))
    except Exception as e:
        ok = False
    rec("chat_through_gateway", ok)
    # 4. backend crash (kill -9) -> systemd restarts it; gateway stays up and recovers
    pid0 = llama_pids()[0]; gpid0 = prop(G, "MainPID"); os.kill(pid0, 9); t0 = time.time()
    down = wait(lambda: not backend_ok(), 20, 1); rec_t = wait(lambda: backend_ok() and llama_pids() and llama_pids()[0] != pid0, 900)
    gw_kept = prop(G, "MainPID") == gpid0 and prop(G, "ActiveState") == "active" and prop(G, "NRestarts") == "0"
    gh = wait(lambda: sh("scripts/gateway_health_check.sh")[0] == 0, 120)
    rec("backend_crash_recovery", rec_t is not None and len(llama_pids()) == 1, recovery_s=rec_t, gateway_pid_unchanged=gw_kept, gateway_reports_healthy_after_s=gh,
        restart_count=prop(U, "NRestarts"), vram_mib=vram())
    # 5. gateway crash (kill -9) -> restarts
    gp = int(prop(G, "MainPID")); os.kill(gp, 9); t0 = time.time(); g_t = wait(lambda: gw_ok() and int(prop(G, "MainPID") or 0) not in (0, gp), 120, 1)
    rec("gateway_crash_recovery", g_t is not None, recovery_s=g_t, backend_untouched=backend_ok() and len(llama_pids()) == 1)
    # 6. orderly restart of each unit
    t0 = time.time(); sh(f"systemctl --user restart {G}", 200); rg = wait(gw_ok, 60, 1)
    rec("gateway_restart", rg is not None, seconds=round(time.time() - t0, 1), backend_unchanged=len(llama_pids()) == 1)
    t0 = time.time(); sh(f"systemctl --user restart {U}", 1000); rb = wait(backend_ok, 900)
    gh = wait(lambda: sh("scripts/gateway_health_check.sh")[0] == 0, 120)
    rec("backend_restart", rb is not None and len(llama_pids()) == 1, seconds=round(time.time() - t0, 1), single_instance=len(llama_pids()) == 1, gateway_healthy_after_s=gh)
    # 7. stop: graceful, ports closed, GPU memory released
    t0 = time.time(); rc1, _ = sh(f"systemctl --user stop {G}", 120); t_g = round(time.time() - t0, 1)
    t0 = time.time(); rc2, _ = sh(f"systemctl --user stop {U}", 200); t_u = round(time.time() - t0, 1); time.sleep(5)
    mem = vram()
    rec("stop_and_gpu_release", not llama_pids() and not ports() and max(mem) < 600, gateway_stop_s=t_g, backend_stop_s=t_u, vram_mib_after=mem, listening=ports(), llama_pids=len(llama_pids()),
        unit_states=[prop(G, "ActiveState"), prop(U, "ActiveState")])
    # 8. enabling is NOT done
    rc, o = sh(f"systemctl --user is-enabled {G} {U}"); rec("not_enabled_for_autostart", "enabled" not in o.replace("disabled", ""), is_enabled=o.replace("\n", ","))
    # 9. restart after stop starts exactly one model again (re-check from cold)
    sh(f"systemctl --user start {U}", 1000); w = wait(backend_ok, 900); rec("cold_start_after_stop", w is not None and len(llama_pids()) == 1, seconds=w)
    sh(f"systemctl --user stop {U}", 200); time.sleep(5)
except AssertionError as e:
    rec("precondition", False, detail=str(e))
except Exception as e:
    rec("harness_error", False, detail=repr(e))
finally:
    for u in (G, U):
        sh(f"systemctl --user stop {u}", 200)
    for f in os.listdir(UD):
        if SFX in f:
            os.remove(f"{UD}/{f}")
    sh("systemctl --user daemon-reload"); sh("systemctl --user reset-failed")
    json.dump(dict(finished=time.strftime("%F %T"), wall_s=round(time.time() - t00), results=res, leftover_llama=len(llama_pids()), listening=ports()), open(f"{ROOT}/results/phase_o/o9_systemd.json", "w"), indent=1)
    print("units removed; leftover llama-server:", len(llama_pids()), "listening:", ports())
