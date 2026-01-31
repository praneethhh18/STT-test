import sounddevice as sd
import numpy as np
import sherpa_onnx
import queue
import time

# ================= CONFIG =================
MODEL_DIR = "model"

ENCODER = f"{MODEL_DIR}/encoder-epoch-99-avg-1-chunk-16-left-64.int8.onnx"
DECODER = f"{MODEL_DIR}/decoder-epoch-99-avg-1-chunk-16-left-64.int8.onnx"
JOINER  = f"{MODEL_DIR}/joiner-epoch-99-avg-1-chunk-16-left-64.int8.onnx"
TOKENS  = f"{MODEL_DIR}/tokens.txt"

SAMPLE_RATE = 16000
BLOCK_SIZE = 3200   # 0.2 sec
SILENCE_GAP = 0.8
# ==========================================

print("🔄 Loading sherpa-onnx streaming model...")

recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
    encoder=ENCODER,
    decoder=DECODER,
    joiner=JOINER,
    tokens=TOKENS,
    num_threads=4,
    decoding_method="greedy_search",
)

stream = recognizer.create_stream()
print("✅ Sherpa model loaded\n")

audio_q = queue.Queue()
last_voice_time = time.time()
last_text = ""

def audio_callback(indata, frames, time_info, status):
    if status:
        print(status)
    audio_q.put(indata.copy())

print("🎙️ Listening… speak naturally (pause to get reply)\n")

with sd.InputStream(
    samplerate=SAMPLE_RATE,
    blocksize=BLOCK_SIZE,
    dtype="float32",
    channels=1,
    callback=audio_callback,
):
    while True:
        samples = audio_q.get().reshape(-1)

        # ✅ CORRECT API
        stream.accept_waveform(SAMPLE_RATE, samples)

        if recognizer.is_ready(stream):
            recognizer.decode_stream(stream)

        text = recognizer.get_result(stream).strip()

        if text and text != last_text:
            print(f"📝 YOU: {text}")
            last_text = text
            last_voice_time = time.time()

        # Pause detection → reset stream
        if time.time() - last_voice_time > SILENCE_GAP and last_text:
            print()
            stream = recognizer.create_stream()
            last_text = ""
            last_voice_time = time.time()
