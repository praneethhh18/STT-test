import sounddevice as sd
import numpy as np
import soundfile as sf
import tempfile
import requests
import time
from faster_whisper import WhisperModel

#CONFIG 
SAMPLE_RATE = 16000
CHUNK_DURATION = 0.2

SILENCE_THRESHOLD = 0.01
END_SILENCE_SEC = 2.0          # wait longer before finalizing
MIN_WORDS = 4                  # ignore short fragments

OLLAMA_URL = "http://localhost:11434/api/generate"
LLM_MODEL = "qwen2.5:0.5b"

#LOAD ASR 
print("Loading Whisper-tiny...")
asr = WhisperModel("tiny", device="cpu", compute_type="int8")
print("Whisper loaded ")

#STATE 
audio_chunks = []
last_voice_time = None
listening = False

#CALLBACK 
def audio_callback(indata, frames, time_info, status):
    global audio_chunks, last_voice_time, listening

    audio = indata[:, 0]
    energy = np.mean(np.abs(audio))

    if energy > SILENCE_THRESHOLD:
        listening = True
        last_voice_time = time.time()
        audio_chunks.append(audio.copy())
    elif listening:
        audio_chunks.append(audio.copy())

#MIC 
print("\n🎙️ Listening… speak naturally (pause to get reply)\n")

with sd.InputStream(
    samplerate=SAMPLE_RATE,
    channels=1,
    blocksize=int(SAMPLE_RATE * CHUNK_DURATION),
    callback=audio_callback
):
    while True:
        try:
            if listening and last_voice_time:
                if time.time() - last_voice_time > END_SILENCE_SEC:
                    listening = False

                    audio_data = np.concatenate(audio_chunks)
                    audio_chunks.clear()

                    if np.max(np.abs(audio_data)) < SILENCE_THRESHOLD:
                        continue

                    # save temp wav
                    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                        sf.write(f.name, audio_data, SAMPLE_RATE)
                        wav_path = f.name

                    #ASR 
                    print("Transcribing...")
                    segments, _ = asr.transcribe(wav_path)
                    text = " ".join(seg.text for seg in segments).strip()

                    if not text:
                        continue

                    #FILTER SHORT / INCOMPLETE 
                    if len(text.split()) < MIN_WORDS:
                        print(f"Waiting for more input: '{text}'\n")
                        continue

                    print(f"📝 YOU: {text}")

                    #LLM 
                    print("AI thinking...")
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
                    print(f"AI Reply: {reply}\n")

        except KeyboardInterrupt:
            print("\nStopped.")
            break
