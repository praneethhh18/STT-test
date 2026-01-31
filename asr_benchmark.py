import time
import json
import requests
import wave
from faster_whisper import WhisperModel
from vosk import Model as VoskModel, KaldiRecognizer

AUDIO_FILE = "test.wav"
OLLAMA_URL = "http://localhost:11434/api/generate"
LLM_MODEL = "qwen2.5:0.5b"

results = []

# ---------------- LLM ----------------
def ask_llm(prompt):
    start = time.time()
    r = requests.post(
        OLLAMA_URL,
        json={
            "model": LLM_MODEL,
            "prompt": prompt,
            "stream": False
        }
    )
    return r.json()["response"].strip(), time.time() - start

# ---------------- WHISPER ----------------
def test_whisper(size):
    model = WhisperModel(size, device="cpu", compute_type="int8")
    start = time.time()
    segments, _ = model.transcribe(AUDIO_FILE)
    text = " ".join(seg.text for seg in segments).strip()
    return text, time.time() - start

# ---------------- VOSK ----------------
def test_vosk():
    wf = wave.open(AUDIO_FILE, "rb")
    model = VoskModel("vosk-model-small-en-us-0.15")
    rec = KaldiRecognizer(model, wf.getframerate())

    start = time.time()
    text = ""
    while True:
        data = wf.readframes(4000)
        if len(data) == 0:
            break
        if rec.AcceptWaveform(data):
            text += " " + json.loads(rec.Result()).get("text", "")
    return text.strip(), time.time() - start

# ================= RUN =================

print("\n🔍 Running ASR benchmark...\n")

for size in ["tiny", "base"]:
    text, asr_lat = test_whisper(size)
    reply, llm_lat = ask_llm(text)
    results.append((f"Whisper-{size}", asr_lat, llm_lat, text))

text, asr_lat = test_vosk()
reply, llm_lat = ask_llm(text)
results.append(("Vosk", asr_lat, llm_lat, text))

# ================= RESULTS =================

print("\n📊 RESULTS\n")
print(f"{'MODEL':<15} {'ASR(s)':<10} {'LLM(s)':<10} TEXT")
print("-" * 70)

for r in results:
    print(f"{r[0]:<15} {r[1]:<10.2f} {r[2]:<10.2f} {r[3]}")
