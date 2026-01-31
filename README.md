Speech-to-Text (STT) comparesion with their performance in terms of latency, real-time factor (RTF), and cost.

## Models Tested

- **Whisper Tiny** - OpenAI's tiny model
- **Whisper Small** - OpenAI's small model
- **Whisper Base** - OpenAI's base model
- **Deepgram** - Cloud-based STT service
- **Vosk** - Offline speech recognition
- **Sherpa** - Real-time speech recognition

## Benchmark Results

![Deepgram vs Whisper Tiny](image.png)

### Performance Metrics

| Engine | Avg Latency (ms) | Avg RTF | Avg Cost (USD) |
|--------|------------------|---------|----------------|
| **Whisper Tiny** | 1,533.77 | 0.0521 | $0.00 |
| **Deepgram** | 3,729.45 | 0.1177 | $0.0065 |

### Metrics Explanation

- **Latency (ms)**: Response time from audio input to text output (lower is better)
- **RTF**: Real-Time Factor - processing time divided by audio duration (lower is better)
- **Cost (USD)**: Price per API call or test run (lower is better)

## Running Tests

### Setup
```bash
# Activate virtual environment
.\venv310\Scripts\Activate.ps1

# Install dependencies
pip install -r stt_live_benchmark/requirements.txt
```

### Test Whisper Tiny
```bash
python whisper_tiny.py
```

This will test Whisper Tiny model locally on your machine for quick STT conversion with low latency. better version to compete with Deepgram

### Run Full Benchmark (Both Engines)
```bash
python stt_live_benchmark/live_stt_benchmark.py
```

The test records 5-second audio clips and benchmarks both Whisper Tiny and Deepgram engines. Results are saved to `stt_live_benchmark/live_benchmark.csv`.

### Benchmark Again
To run the benchmark multiple times and collect more data:

1. Edit `.env` file and set `RUNS=N` (where N is number of test runs)
2. Run:
```bash
python stt_live_benchmark/live_stt_benchmark.py
```

Each run will append new results to the CSV file, allowing you to gather more metrics and compare performance over multiple iterations.
