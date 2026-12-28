#!/usr/bin/env python3
"""Startup correctness canary (stdlib only): auth, arithmetic, tool call, long-ish recall. Exit 0 = all pass."""
import argparse, http.client, json, random, sys, time

ap = argparse.ArgumentParser()
ap.add_argument("--host", default="127.0.0.1")
ap.add_argument("--port", type=int, default=8090)
ap.add_argument("--key-file", required=True)
a = ap.parse_args()
KEY = open(a.key_file).read().strip()


def req(path, body=None, key=KEY, timeout=300):
    c = http.client.HTTPConnection(a.host, a.port, timeout=timeout)
    h = {"Content-Type": "application/json"}
    if key:
        h["Authorization"] = "Bearer " + key
    c.request("POST" if body is not None else "GET", path, json.dumps(body) if body is not None else None, h)
    r = c.getresponse()
    return r.status, r.read()


def chat(messages, **kw):
    body = {"messages": messages, "temperature": 0, "max_tokens": 200, "chat_template_kwargs": {"enable_thinking": False}}
    body.update(kw)
    s, d = req("/v1/chat/completions", body)
    if s != 200:
        raise RuntimeError(f"HTTP {s}: {d[:200]!r}")
    return json.loads(d)


results = []


def check(name, fn):
    t = time.time()
    try:
        ok, info = fn()
    except Exception as e:
        ok, info = False, repr(e)
    results.append(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name} ({time.time()-t:.1f}s) {info}")


def t_auth():
    s_bad, _ = req("/v1/models", key="wrong-key")
    s_none, _ = req("/v1/models", key=None)
    s_ok, _ = req("/v1/models")
    return (s_bad in (401, 403) and s_none in (401, 403) and s_ok == 200), f"bad={s_bad} none={s_none} ok={s_ok}"


def t_math():
    j = chat([{"role": "user", "content": "What is 17 * 23? Reply with only the number."}])
    out = j["choices"][0]["message"]["content"]
    return "391" in out, repr(out[:40])


def t_tool():
    tools = [{"type": "function", "function": {"name": "read_file", "description": "Read a file",
              "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}]
    j = chat([{"role": "user", "content": "Open the file src/main.py"}], tools=tools)
    tc = (j["choices"][0]["message"].get("tool_calls") or [{}])[0].get("function", {})
    try:
        args = json.loads(tc.get("arguments", "{}"))
    except Exception:
        args = {}
    return tc.get("name") == "read_file" and "main.py" in str(args.get("path")), f"{tc}"[:80]


def t_recall():
    rng = random.Random()
    code = "%s-%04d" % (rng.choice(["amber", "cobalt", "violet", "saffron"]), rng.randint(0, 9999))
    filler = " ".join("The quick brown fox number %d jumps over the lazy dog." % i for i in range(300))
    doc = filler[: len(filler) // 2] + f" [NOTE] The catalog reference tag for project ORCHID-7 is {code}. " + filler[len(filler) // 2:]
    j = chat([{"role": "user", "content": doc + "\n\nWhat is the catalog reference tag for project ORCHID-7? Reply with only the tag."}])
    out = j["choices"][0]["message"]["content"]
    return code in out, f"expected {code} got {out[:40]!r}"


print("Startup canary:")
check("auth (bad/no key rejected, good key accepted)", t_auth)
check("arithmetic", t_math)
check("tool call", t_tool)
check("context recall (~4K tokens)", t_recall)
sys.exit(0 if all(results) else 1)
