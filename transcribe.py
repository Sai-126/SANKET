import sounddevice as sd
import soundfile as sf
import numpy as np
from faster_whisper import WhisperModel
from datetime import datetime
import json
import os

# ── Settings ──────────────────────────────────────────
DURATION    = 7
SAMPLE_RATE = 16000
OUTPUT_FILE = "recorded.wav"
MODEL_SIZE  = "small"
MIC_DEVICE  = 1
LOG_FILE    = "session_transcript.json"
# ──────────────────────────────────────────────────────

print("Loading Whisper model...")
model = WhisperModel(MODEL_SIZE, device="cpu", compute_type="int8")
print("Model ready!")

# ── Load existing session or start new one ────────────
if os.path.exists(LOG_FILE):
    with open(LOG_FILE, "r", encoding="utf-8") as f:
        session = json.load(f)
else:
    session = {
        "session_id"  : datetime.now().strftime("%Y%m%d_%H%M%S"),
        "started_at"  : datetime.now().isoformat(),
        "transcript"  : []
    }

def save_session():
    with open(LOG_FILE, "w", encoding="utf-8") as f:
        json.dump(session, f, ensure_ascii=False, indent=2)

def record_audio():
    print(f"\n🎙️  Recording for {DURATION} seconds... SPEAK NOW")
    print("    (speak clearly, normal volume, close to laptop)")

    audio = sd.rec(
        int(DURATION * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32",
        device=MIC_DEVICE
    )
    sd.wait()

    volume = np.sqrt(np.mean(audio**2))
    print(f"    Mic volume level: {round(volume * 1000, 2)}")

    if volume < 2.0:
        print("⚠️  Too quiet! Please speak louder next time.")
    else:
        print("✅  Good volume!")

    sf.write(OUTPUT_FILE, audio, SAMPLE_RATE)

def transcribe_audio():
    print("\nTranscribing...")

    segments, info = model.transcribe(
        OUTPUT_FILE,
        beam_size=5,
        language=None,
        vad_filter=True,
        vad_parameters=dict(min_silence_duration_ms=300)
    )

    text = " ".join([s.text for s in segments]).strip()

    print(f"\n✅ Language  : {info.language.upper()}")
    print(f"   Confidence: {round(info.language_probability * 100, 1)}%")
    print(f"\n--- Transcript ---")

    if text:
        print(f"   {text}")
    else:
        print("   ❌ Nothing heard. Try again.")

    return text, info.language, round(info.language_probability * 100, 1)

def log_entry(text, language, confidence):
    entry = {
        "timestamp"  : datetime.now().isoformat(),
        "speaker"    : "subject",
        "language"   : language,
        "confidence" : confidence,
        "text"       : text
    }
    session["transcript"].append(entry)
    save_session()
    print(f"\n💾 Saved to {LOG_FILE}")

# ── Main Loop ─────────────────────────────────────────
if __name__ == "__main__":
    print("\n=== SANKET — Speech Transcription Module ===")
    print(f"Session ID : {session['session_id']}")
    print(f"Log File   : {LOG_FILE}")
    print("Speak Hindi, English, or mix both!\n")

    try:
        while True:
            input("Press ENTER to start recording...")
            record_audio()
            text, lang, conf = transcribe_audio()
            if text:
                log_entry(text, lang, conf)
                print(f"\n📝 Full Text: {text}")
            print("-" * 40)

    except KeyboardInterrupt:
        print(f"\n\nSession ended. Transcript saved to {LOG_FILE}")
        print(f"Total entries: {len(session['transcript'])}")