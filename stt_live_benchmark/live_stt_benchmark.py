import os
import time
import numpy as np
import sounddevice as sd
import pandas as pd
import httpx

from dotenv import load_dotenv
from faster_whisper import WhisperModel

# =======================
# LOAD ENV
# =======================
load_dotenv()

DEEPGRAM_API_KEY = os.getenv("DEEPGRAM_API_KEY")

SAMPLE_RATE = int(os.getenv("SAMPLE_RATE", 16000))
DURATION_SEC = int(os.getenv("CHUNK_DURATION", 5))
RUNS = int(os.getenv("RUNS", 3))

ENABLE_WHISPER = os.getenv("ENABLE_WHISPER", "true").lower() == "true"
ENABLE_DEEPGRAM = os.getenv("ENABLE_DEEPGRAM", "true").lower() == "true"

if ENABLE_DEEPGRAM and not DEEPGRAM_API_KEY:
    raise ValueError("❌ DEEPGRAM_API_KEY missing in .env")

# =======================
# AUDIO RECORDING
# =======================
def record_audio():
    print(f"\n🎙️ Recording {DURATION_SEC} seconds... Speak now!")
    audio = sd.rec(
        int(DURATION_SEC * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32"
    )
    sd.wait()
    return audio.flatten()

# =======================
# WHISPER SETUP
# =======================
if ENABLE_WHISPER:
    whisper_model = WhisperModel(
        "tiny",
        device="cpu",
        compute_type="int8"
    )

def whisper_stt(audio):
    start = time.perf_counter()

    segments, _ = whisper_model.transcribe(
        audio,
        beam_size=1,
        vad_filter=True
    )

    text = " ".join(seg.text for seg in segments)
    end = time.perf_counter()

    return text.strip(), end - start

# =======================
# DEEPGRAM REST (RAW PCM – CORRECT)
# =======================
def deepgram_stt(audio):
    # Convert float32 [-1,1] → int16 PCM
    pcm16 = (audio * 32767).astype(np.int16).tobytes()

    headers = {
        "Authorization": f"Token {DEEPGRAM_API_KEY}",
        "Content-Type": "audio/raw"
    }

    params = {
        "model": "nova-2",
        "encoding": "linear16",
        "sample_rate": SAMPLE_RATE,
        "channels": 1,
        "smart_format": "true",
        "language": "en"
    }

    start = time.perf_counter()

    response = httpx.post(
        "https://api.deepgram.com/v1/listen",
        headers=headers,
        params=params,
        content=pcm16,
        timeout=60
    )

    end = time.perf_counter()

    response.raise_for_status()
    data = response.json()

    text = data["results"]["channels"][0]["alternatives"][0]["transcript"]
    return text.strip(), end - start

# =======================
# BENCHMARK LOOP
# =======================
results = []

for run in range(1, RUNS + 1):
    print(f"\n================ RUN {run}/{RUNS} ================")

    audio = record_audio()

    if ENABLE_WHISPER:
        text, latency = whisper_stt(audio)
        results.append({
            "engine": "whisper_tiny",
            "latency_ms": latency * 1000,
            "rtf": latency / DURATION_SEC,
            "words": len(text.split()),
            "cost_usd": 0.0
        })
        print("🟢 Whisper Tiny:", text)

    if ENABLE_DEEPGRAM:
        text, latency = deepgram_stt(audio)
        cost_estimate = (DURATION_SEC / 60) * 0.0043
        results.append({
            "engine": "deepgram",
            "latency_ms": latency * 1000,
            "rtf": latency / DURATION_SEC,
            "words": len(text.split()),
            "cost_usd": cost_estimate
        })
        print("🔵 Deepgram:", text)

# =======================
# SAVE RESULTS
# =======================
df = pd.DataFrame(results)
df.to_csv("live_benchmark.csv", index=False)

print("\n📊 AVERAGE METRICS")
print(df.groupby("engine").mean())
print("\n✅ Results saved to live_benchmark.csv")
