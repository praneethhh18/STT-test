import time
import queue
import numpy as np
import sounddevice as sd
import soundfile as sf
import requests
from difflib import SequenceMatcher
from faster_whisper import WhisperModel

# ================= CONFIG =================
SAMPLE_RATE = 16000
SILENCE_THRESHOLD = 0.001
MAX_SILENCE_SEC = 1.2
AUDIO_FILE = "live_benchmark.wav"

ASR_MODELS = {
    "Whisper-tiny": "tiny",
    "Whisper-base": "base",
    "Whisper-small": "small",
}

OLLAMA_MODEL = "llama3.2:1b"
OLLAMA_URL = "http://localhost:11434/api/generate"
# ==========================================

audio_q = queue.Queue()
recording = []
last_voice_time = None

def callback(indata, frames, time_info, status):
    audio_q.put(indata.copy())

def energy(audio):
    return np.mean(np.abs(audio))

def audio_duration(samples):
    return len(samples) / SAMPLE_RATE

def similarity(a, b):
    return SequenceMatcher(None, a, b).ratio()

print("\n🎙️ LIVE ASR BENCHMARK")
print("Speak naturally. Pause to finish.\n")

# ================= RECORD =================
with sd.InputStream(
    samplerate=SAMPLE_RATE,
    channels=1,
    callback=callback
):
    while True:
        chunk = audio_q.get().flatten()
        recording.extend(chunk)

        if energy(chunk) > SILENCE_THRESHOLD:
            last_voice_time = time.time()

        if last_voice_time and time.time() - last_voice_time > MAX_SILENCE_SEC:
            break

audio = np.array(recording, dtype=np.float32)
sf.write(AUDIO_FILE, audio, SAMPLE_RATE)

dur = audio_duration(audio)
print(f"✅ Recording complete ({dur:.2f}s)\n")

# ================= BENCHMARK =================
results = []

for name, model_size in ASR_MODELS.items():
    print(f"🔍 Testing {name}...")

    model = WhisperModel(model_size, compute_type="int8")

    # -------- ASR PASS 1 --------
    t0 = time.time()
    first_token_time = None
    text1 = ""

    segments, _ = model.transcribe(AUDIO_FILE, language="en", beam_size=5)
    for s in segments:
        if first_token_time is None:
            first_token_time = time.time() - t0
        text1 += " " + s.text

    asr_time = time.time() - t0
    text1 = text1.strip()

    # -------- ASR PASS 2 (stability) --------
    segments2, _ = model.transcribe(AUDIO_FILE, language="en", beam_size=5)
    text2 = " ".join(s.text for s in segments2).strip()

    stability = similarity(text1, text2)

    # -------- RTF --------
    rtf = asr_time / dur

    # -------- LLM TTFT --------
    llm_start = time.time()
    first_llm_token = None
    reply = ""

    r = requests.post(
        OLLAMA_URL,
        json={
            "model": OLLAMA_MODEL,
            "prompt": text1,
            "stream": True,
            "options": {"num_predict": 80}
        },
        stream=True,
        timeout=60
    )

    for line in r.iter_lines():
        if line:
            data = line.decode()
            if first_llm_token is None:
                first_llm_token = time.time() - llm_start
            if '"response"' in data:
                reply += data
            if '"done":true' in data:
                break

    llm_time = time.time() - llm_start

    results.append((
        name,
        asr_time,
        first_token_time,
        rtf,
        stability,
        llm_time,
        first_llm_token,
        text1
    ))

# ================= RESULTS =================
print("\n📊 LIVE BENCHMARK RESULTS\n")
print(f"{'MODEL':<14} {'ASR':<6} {'TTFT':<6} {'RTF':<5} {'STAB':<6} {'LLM':<6} {'LLM-TTFT':<9} TEXT")
print("-" * 120)

for r in results:
    print(
        f"{r[0]:<14} "
        f"{r[1]:<6.2f} "
        f"{r[2]:<6.2f} "
        f"{r[3]:<5.2f} "
        f"{r[4]:<6.2f} "
        f"{r[5]:<6.2f} "
        f"{r[6]:<9.2f} "
        f"{r[7]}"
    )

print("\n🏁 Done.")
