import sounddevice as sd
import numpy as np
import queue
import time
import soundfile as sf
import librosa
import requests
from faster_whisper import WhisperModel

#CONFIG 
ASR_MODEL = "small"              #TESTING 
OLLAMA_MODEL = "qwen2.5:1.5b"
OLLAMA_URL = "http://localhost:11434/api/generate"

MIC_DEVICE_ID = 9                # WASAPI mic
TARGET_SR = 16000

ENERGY_THRESHOLD = 0.002
END_SILENCE_SEC = 0.8            # faster than before
MIN_AUDIO_SEC = 1.5

print("Loading Whisper-small...")
asr = WhisperModel(ASR_MODEL, compute_type="int8")
print("Whisper-small loaded \n")

q = queue.Queue()

def callback(indata, frames, time_info, status):
    if status:
        print("⚠️", status)
    q.put(indata.copy())

def energy(x):
    return np.mean(np.abs(x))

def ask_llm(text):
    r = requests.post(
        OLLAMA_URL,
        json={
            "model": OLLAMA_MODEL,
            "prompt": text,
            "stream": False
        },
        timeout=30
    )
    return r.json()["response"].strip()

#mic info 
device = sd.query_devices(MIC_DEVICE_ID, "input")
MIC_SR = int(device["default_samplerate"])
print(f"Using mic: {device['name']}")
print(f"Mic sample rate: {MIC_SR}\n")

print("Listening… speak naturally (pause to get reply)\n")

with sd.InputStream(
    device=MIC_DEVICE_ID,
    samplerate=MIC_SR,
    channels=1,
    dtype="float32",
    callback=callback,
):
    recording = []
    speaking = False
    last_voice_time = None

    while True:
        chunk = q.get()
        chunk = chunk[:, 0]   # mono

        e = energy(chunk)
        print(f"energy={e:.5f}", end="\r")

        now = time.time()

        if e > ENERGY_THRESHOLD:
            speaking = True
            recording.append(chunk)
            last_voice_time = now

        else:
            if speaking and last_voice_time:
                if now - last_voice_time > END_SILENCE_SEC:
                    audio = np.concatenate(recording)
                    duration = len(audio) / MIC_SR

                    recording = []
                    speaking = False
                    last_voice_time = None
                    print()

                    if duration < MIN_AUDIO_SEC:
                        print("Too short, ignored\n")
                        continue

                    print("Transcribing...")

                    audio = librosa.resample(
                        audio, orig_sr=MIC_SR, target_sr=TARGET_SR
                    )
                    sf.write("temp.wav", audio, TARGET_SR)

                    segments, _ = asr.transcribe(
                        "temp.wav",
                        beam_size=5,
                        language="en"
                    )
                    text = " ".join(s.text for s in segments).strip()

                    if len(text.split()) < 3:
                        print("⏳ Ignored:", repr(text), "\n")
                        continue

                    print("YOU:", text)
                    print("AI thinking...")
                    reply = ask_llm(text)
                    print("AI:", reply)
                    print("\nListening...\n")
