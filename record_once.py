import sounddevice as sd
import soundfile as sf

SAMPLE_RATE = 16000
DURATION = 6  # seconds

print("🎙️ Speak clearly now...")
audio = sd.rec(
    int(DURATION * SAMPLE_RATE),
    samplerate=SAMPLE_RATE,
    channels=1,
    dtype="float32"
)
sd.wait()

sf.write("test.wav", audio, SAMPLE_RATE)
print("✅ Saved test.wav")
