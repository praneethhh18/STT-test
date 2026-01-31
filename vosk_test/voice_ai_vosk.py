import sounddevice as sd
import queue
import json
import requests
import time
from vosk import Model, KaldiRecognizer

# ================= CONFIG =================
SAMPLE_RATE = 16000
BLOCK_SIZE = 4000

MODEL_PATH = "vosk_model"   # folder path
OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "qwen2.5:1.5b"

LLM_TIMEOUT = 6  # seconds (IMPORTANT)
MIN_WORDS = 4    # ignore junk speech

# =========================================

print("🔄 Loading VOSK model...")
model = Model(MODEL_PATH)
rec = KaldiRecognizer(model, SAMPLE_RATE)
rec.SetWords(False)
print("✅ VOSK loaded")

audio_q = queue.Queue()

def audio_callback(indata, frames, time_info, status):
    audio_q.put(bytes(indata))

def clean_text(text):
    text = text.strip().lower()
    bad = ("uh", "um", "hmm", "shit", "yeah", "ok", "okay")
    words = text.split()
    if len(words) < MIN_WORDS:
        return None
    if all(w in bad for w in words):
        return None
    return text

def ask_llm(prompt):
    try:
        r = requests.post(
            OLLAMA_URL,
            json={
                "model": OLLAMA_MODEL,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": 0.2,
                    "num_predict": 64,
                    "top_p": 0.8
                }
            },
            timeout=LLM_TIMEOUT
        )
        return r.json().get("response", "").strip()
    except requests.exceptions.Timeout:
        return "⚠️ Took too long. Please ask again."
    except Exception:
        return "⚠️ Error talking to the AI."

print("\n🎙️ Listening… speak naturally (pause to get reply)\n")

with sd.RawInputStream(
    samplerate=SAMPLE_RATE,
    blocksize=BLOCK_SIZE,
    dtype="int16",
    channels=1,
    callback=audio_callback
):
    while True:
        try:
            data = audio_q.get()
        except KeyboardInterrupt:
            print("\n🛑 Stopped")
            break

        if rec.AcceptWaveform(data):
            result = json.loads(rec.Result())
            text = result.get("text", "")

            clean = clean_text(text)
            if not clean:
                continue

            print(f"📝 YOU: {clean}")
            print("⚡ AI thinking...")

            reply = ask_llm(clean)
            print(f"🤖 AI: {reply}\n")

            # reset recognizer to avoid sentence bleed
            rec.Reset()
