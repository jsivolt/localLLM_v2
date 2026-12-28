#!/usr/bin/env python3
"""Phase H probe against the running service: authenticated 'count 1..200' decode test and a ~8K-token cached-prefix test."""
import http.client, json, re, sys, time

port = int(sys.argv[1]) if len(sys.argv) > 1 else 8090
key = open("/home/sihot/localLLM_v2/configs/api_key").read().strip()
host = sys.argv[2] if len(sys.argv) > 2 else "127.0.0.1"


def chat(msgs, max_tokens, **kw):
    c = http.client.HTTPConnection(host, port, timeout=1200)
    body = {"model": "qwen4-35b-a3b", "messages": msgs, "max_tokens": max_tokens, "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False}, "cache_prompt": True}
    body.update(kw)
    t0 = time.time()
    c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    d = json.loads(c.getresponse().read())
    return d, time.time() - t0


d, t = chat([{"role": "user", "content": "Write the integers from 1 to 200 separated by commas, nothing else."}], 1000)
nums = [int(x) for x in re.findall(r"\d+", d["choices"][0]["message"]["content"])]
tm = d["timings"]
print(f"decode test: correct={nums == list(range(1, 201))} TG={tm['predicted_per_second']:.1f} tok/s draft={tm.get('draft_n_accepted', '-')}/{tm.get('draft_n', '-')}")

words = "The quick brown fox jumps over the lazy dog near the river bank while the sun sets. "
doc = "".join(f"Paragraph {i}: {words * 6}\n" for i in range(130))
code = "violet-harbor-4821"
doc = doc[: len(doc) // 2] + f"\nSECRET: the reference tag is {code}.\n" + doc[len(doc) // 2:]
for i in range(2):
    d, t = chat([{"role": "user", "content": doc + "\nWhat is the reference tag? Answer with the tag only."}], 40)
    tm = d["timings"]
    print(f"prefix test #{i}: found={code in d['choices'][0]['message']['content']} prompt={tm['prompt_n']} cached={tm.get('cache_n', 0)} wall={t:.2f}s PP={tm['prompt_per_second']:.0f}")
