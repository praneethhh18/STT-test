import sounddevice as sd
import soundfile as sf
import numpy as np
import tempfile
import requests
from faster_whisper import WhisperModel

# ================= CONFIG =================
MAX_RECORD_SEC = 15
OLLAMA_URL = "http://localhost:11434/api/generate"
LLM_MODEL = "qwen2.5:0.5b"

# ================= LOAD WHISPER =================
print("Loading Whisper-tiny...")
asr = WhisperModel(
    "tiny",
    device="cpu",
    compute_type="int8"
)
print("Whisper loaded ✅")

# ================= MIC INFO =================
device_info = sd.query_devices(None, "input")
SAMPLE_RATE = int(device_info["default_samplerate"])
print(f"🎤 Mic sample rate: {SAMPLE_RATE}")

# ================= LOOP =================
while True:
    input("\n🎙️ Press ENTER and speak...")
    print("🎤 Recording... press ENTER to stop")

    audio = sd.rec(
        int(MAX_RECORD_SEC * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32"
    )

    input()
    sd.stop()

    audio = audio.flatten()

    if np.max(np.abs(audio)) < 0.01:
        print("❌ No speech detected.")
        continue

    # save temp wav
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        sf.write(f.name, audio, SAMPLE_RATE)
        wav_path = f.name

    # ================= ASR =================
    print("🧠 Transcribing...")
    segments, _ = asr.transcribe(wav_path)
    text = " ".join(seg.text for seg in segments).strip()

    if not text:
        print("❌ Couldn't understand.")
        continue

    print(f"📝 YOU: {text}")

    # ================= LLM =================
    print("⚡ AI thinking...")
    r = requests.post(
        OLLAMA_URL,
        json={
            "model": LLM_MODEL,
            "prompt": f"Answer briefly and clearly:\n{text}",
            "stream": False
        },
        timeout=30
    )

    reply = r.json().get("response", "").strip()
    print(f"🤖 AI: {reply}")
