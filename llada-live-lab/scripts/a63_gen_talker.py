"""Generate real LLaDA Talker speech (24 kHz) for A6.3 tests. Text comes from LLaDA Thinker replies / fixed prompts."""
import json, sys, time
from pathlib import Path
import numpy as np, soundfile as sf
LAB = Path("/home/sihot/localLLM_v2/llada-live-lab")
sys.path[:0] = [str(LAB / "repo/gguf"), str(LAB / "repo/hf")]
from speech import Talker
ZH = ["你好，我是LLaDA-Live。", "今天天气很好。", "我可以帮您查询航班。", "请问您想去哪里？", "好的，马上为您处理。",
      "现在是下午三点整。", "很高兴见到您。", "请稍等一下。", "订票已经完成了。", "祝您旅途愉快！"]
EN = ["Hello, I am LLaDA Live.", "The weather is nice today.", "I can help you check flights.", "Where would you like to go?",
      "Okay, I will handle it now.", "It is three o'clock in the afternoon.", "Nice to meet you.", "Please wait a moment.",
      "Your booking is complete.", "Have a pleasant trip!"]
LONG = {"chinese": "我是LLaDA-Live，您好！我是您的出行助手。今天可以帮您查询航班、订票和行程安排。如果您需要改签或者退票，也可以随时告诉我。我会一步一步为您确认信息，确保每一个细节都准确无误，让您的旅程轻松愉快。",
        "english": "Hello, I am LLaDA Live, your travel assistant. Today I can help you look up flights, book tickets and plan your itinerary. If you need to change or cancel a booking, just tell me. I will confirm every detail step by step, so your trip is smooth and easy."}
t = Talker(LAB / "models/LLaDA3.0-Live-GGUF", "CUDA0", 6, "Q5_0", 256); t.prewarm()
out = LAB / "a63_audio"; meta = {}
def gen(name, text, lang):
    t0 = time.perf_counter(); pk = list(t.synthesize_stream(iter([text]), language=lang))
    pcm = np.concatenate(pk).astype(np.float32)
    sf.write(out / f"{name}.wav", pcm, 24000, subtype="PCM_16")
    meta[name] = dict(text=text, lang=lang, frames=len(pk), audio_s=round(len(pcm) / 24000, 2), wall_s=round(time.perf_counter() - t0, 2))
    print(name, meta[name], flush=True)
for i, x in enumerate(ZH): gen(f"zh_{i:02d}", x, "chinese")
for i, x in enumerate(EN): gen(f"en_{i:02d}", x, "english")
for l, x in LONG.items(): gen(f"long_{l[:2]}", x, l)
json.dump(meta, open(out / "meta.json", "w"), ensure_ascii=False, indent=1)
