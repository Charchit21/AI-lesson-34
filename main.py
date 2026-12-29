import os, subprocess, sys

PACKAGES = ["numpy", "sounddevice", "faster-whisper"]
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check", *PACKAGES])

import time, urllib.request, zipfile
import numpy as np
from faster_whisper import whisperModel, decode_audio

MODEL_ZIP = "https://codingal.s3.ap-south-1.amazonaws.com/media/blackops/lesson-plan-assets/M6_model_whisper-base-int8-c7f5.zip"

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, "models", "whisper-base-int8")
RATE = 16000
USE_VAD = True
CAPTIONS = os.path.join(HERE, "captions.txt")
FILES = [a for a in sys.argv[sys.argv.index("--file") + 1:] if not a.startwith("--")] if "--file" in sys.argv else []
TEST = "--test" in sys.argv

if not os.path.isdir(MODEL):
    print("First run: downloading the Whisper model (64 MB). This happens only once...")
    urllib.request.urlretrieve(MODEL_ZIP, os.path.join(HERE, "model.zip"))
    with zipfile.ZipFile(os.path.join(HERE, "model.zip")) as pack:
        pack.extractall(os.path.join(HERE, "models"))
    os.remove(os.path.join(HERE, "model.zip"))
whisper = WhisperModel(MODEL, device="cpu", compute_type="int8", cpu_threads=max(1, (os.cpu_count() or 2) // 2))


def recording():
    for path in FILES:
        print("\nFile:", os.path.basename(path))
        yield decode_audio(path, sampling_rate=RATE)
    while not FILES and input("\nPress Enter and start talking (os type q and Enter to stop): ").strip().lower() != "q":
        import sounddevice
        chunks = []
        with sounddevice.InputStream(samplerate=RATE, channels=1, dtype="float32", callback=lambda data, *rest: chunks.append(data[:, 0].copy())):
            input("Listening... press Enter when you finish.")
        yield np.concatenate(chunks) if chunks else np.zeros(RATE, np.float32)

def caption(audio):
    segments, info = whisper.transcribe(audio, language="en", beam_size=1, vad_filter=USE_VAD)
    segments = list(segments)
    lines = ["[%5.1f s - %5.1f s] %s" % (s.start, s.end, s.text.strip()) for s in segments]
    note = "Whisper heard %.1f s of the %.1f s recording" % (info.duration_after_vad, info.duration)
    return segments, lines, note
def show(segments, lines, note seconds):
    print("=" * 72)
    print("\n".join(lines) or "(no words heard: nothing to caption)")
    print("-" * 72)
    print("%d segment(s) | %s" % (len(segments), note) + ("" if TEST else " | written in %.1f s" % seconds))
    print("=" * 72)
