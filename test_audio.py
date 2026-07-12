import pyaudio
import numpy as np
import time
import threading
from scipy.signal import butter, sosfilt
from datetime import datetime

# ── Audio config ─────────────────────────────────────────────────────────────
RATE       = 16000   # 16kHz — standard for speech
CHUNK      = 1024    # frames per buffer
CHANNELS   = 1       # mono
FORMAT     = pyaudio.paInt16

# ── Feature state ─────────────────────────────────────────────────────────────
audio_buffer      = []
baseline_energy   = None
baseline_ready    = False
BASELINE_SECONDS  = 10
start_time        = time.time()

# Live metrics (shared between threads)
current_metrics = {
    "energy_db"     : 0.0,
    "pitch_hz"      : 0.0,
    "is_speaking"   : False,
    "speech_rate"   : 0.0,
    "pause_count"   : 0,
    "deviation"     : 0.0,
}

speech_segments   = []
current_segment   = None
pause_count       = 0
lock              = threading.Lock()

# ── DSP helpers ───────────────────────────────────────────────────────────────
def rms_energy(data):
    """Root mean square energy → convert to dB"""
    samples = np.frombuffer(data, dtype=np.int16).astype(np.float32)
    rms = np.sqrt(np.mean(samples ** 2) + 1e-9)
    return 20 * np.log10(rms / 32768.0)

def estimate_pitch(data, rate=RATE):
    """
    Simple autocorrelation pitch estimator
    Returns Hz or 0 if no clear pitch found
    """
    samples = np.frombuffer(data, dtype=np.int16).astype(np.float32)

    # Bandpass filter 80–400 Hz (human voice range)
    sos     = butter(4, [80, 400], btype='bandpass',
                     fs=rate, output='sos')
    filtered = sosfilt(sos, samples)

    # Autocorrelation
    corr    = np.correlate(filtered, filtered, mode='full')
    corr    = corr[len(corr) // 2:]

    # Find first peak after min lag (80 Hz = 200 samples at 16kHz)
    min_lag = int(rate / 400)
    max_lag = int(rate / 80)

    if max_lag >= len(corr):
        return 0.0

    segment = corr[min_lag:max_lag]
    if len(segment) == 0:
        return 0.0

    peak_idx = np.argmax(segment) + min_lag
    if corr[peak_idx] < 0.1 * corr[0]:
        return 0.0   # weak periodicity — noise

    return rate / peak_idx

def energy_to_bar(value, min_val=-60, max_val=-10, width=30):
    """Convert dB value to ASCII bar"""
    ratio  = (value - min_val) / (max_val - min_val)
    filled = int(np.clip(ratio, 0, 1) * width)
    return "[" + "█" * filled + "░" * (width - filled) + "]"

# ── Audio callback ────────────────────────────────────────────────────────────
def audio_callback(in_data, frame_count, time_info, status):
    global baseline_energy, baseline_ready, pause_count, current_segment

    now     = time.time()
    elapsed = now - start_time

    energy  = rms_energy(in_data)
    pitch   = estimate_pitch(in_data)

    SPEECH_THRESHOLD = -40  # dB — above this = speaking

    is_speaking = energy > SPEECH_THRESHOLD

    with lock:
        audio_buffer.append({
            "time"       : round(elapsed, 2),
            "energy_db"  : round(energy, 2),
            "pitch_hz"   : round(pitch, 2),
            "is_speaking": is_speaking,
        })

        # Keep only last 5 seconds in buffer
        cutoff = elapsed - 5.0
        while audio_buffer and audio_buffer[0]["time"] < cutoff:
            audio_buffer.pop(0)

        # Baseline collection
        if not baseline_ready:
            if elapsed >= BASELINE_SECONDS:
                energies = [x["energy_db"] for x in audio_buffer]
                baseline_energy = float(np.mean(energies)) if energies else -50.0
                baseline_ready  = True
                print("Audio baseline captured! Baseline energy: " + str(round(baseline_energy, 2)) + " dB")

        # Speech segment tracking
        if is_speaking:
            if current_segment is None:
                current_segment = {"start": elapsed, "pitches": []}
            if pitch > 0:
                current_segment["pitches"].append(pitch)
        else:
            if current_segment is not None:
                duration = elapsed - current_segment["start"]
                if duration > 0.3:  # ignore < 300ms blips
                    speech_segments.append({
                        "start"    : current_segment["start"],
                        "duration" : round(duration, 2),
                        "avg_pitch": round(float(np.mean(current_segment["pitches"])), 2)
                                     if current_segment["pitches"] else 0.0
                    })
                    pause_count += 1
                current_segment = None

        # Compute deviation from baseline
        deviation = 0.0
        if baseline_ready and baseline_energy is not None:
            deviation = energy - baseline_energy

        current_metrics["energy_db"]   = round(energy,    2)
        current_metrics["pitch_hz"]    = round(pitch,     2)
        current_metrics["is_speaking"] = is_speaking
        current_metrics["pause_count"] = pause_count
        current_metrics["deviation"]   = round(deviation, 2)

        # Speech rate: words/min estimate (segments per minute * avg words per segment)
        if len(speech_segments) > 1:
            total_time = elapsed - BASELINE_SECONDS
            if total_time > 0:
                current_metrics["speech_rate"] = round(
                    len(speech_segments) / total_time * 60, 1)

    return (in_data, pyaudio.paContinue)

# ── Main ──────────────────────────────────────────────────────────────────────
print("Starting SANKET Audio Pipeline...")
print("Baseline phase: " + str(BASELINE_SECONDS) + " seconds — stay quiet\n")

pa     = pyaudio.PyAudio()

# Find input device
print("Available audio input devices:")
for i in range(pa.get_device_count()):
    info = pa.get_device_info_by_index(i)
    if info["maxInputChannels"] > 0:
        print("  [" + str(i) + "] " + info["name"])

stream = pa.open(
    format              = FORMAT,
    channels            = CHANNELS,
    rate                = RATE,
    input               = True,
    frames_per_buffer   = CHUNK,
    stream_callback     = audio_callback
)

stream.start_stream()
print("\nListening... Press Ctrl+C to stop\n")

try:
    while stream.is_active():
        time.sleep(0.3)
        now     = time.time()
        elapsed = now - start_time

        with lock:
            m = current_metrics.copy()

        # Clear terminal line
        print("\033[H\033[J", end="")

        print("=" * 50)
        print("  SANKET Audio Pipeline")
        print("  " + datetime.now().strftime("%H:%M:%S") +
              "  |  Elapsed: " + str(round(elapsed, 1)) + "s")
        print("=" * 50)

        if not baseline_ready:
            remaining = int(BASELINE_SECONDS - elapsed) + 1
            print("  BASELINE PHASE — stay quiet: " + str(remaining) + "s remaining")
        else:
            print("  LIVE ANALYSIS")

        print()
        print("  Energy : " + str(m["energy_db"]) + " dB  " +
              energy_to_bar(m["energy_db"]))

        print("  Pitch  : " + str(m["pitch_hz"]) + " Hz" +
              ("  (speaking)" if m["is_speaking"] else "  (silent)"))

        if baseline_ready and baseline_energy is not None:
            dev = m["deviation"]
            dev_label = "ELEVATED" if dev > 10 else ("LOW" if dev < -10 else "NORMAL")
            print("  Deviation from baseline: " + str(dev) + " dB  [" + dev_label + "]")

        print()
        print("  Pauses/Segments : " + str(m["pause_count"]))
        print("  Speech segments : " + str(len(speech_segments)))
        print("  Est. speech rate: " + str(m["speech_rate"]) + " seg/min")

        if baseline_ready:
            print()
            print("  Status: " + ("🎤 SPEAKING" if m["is_speaking"] else "🔇 SILENT"))

        print()
        print("  Press Ctrl+C to stop and see summary")

except KeyboardInterrupt:
    print("\nStopping...")

finally:
    stream.stop_stream()
    stream.close()
    pa.terminate()

    print("\n========== AUDIO SESSION SUMMARY ==========")
    print("Total speech segments : " + str(len(speech_segments)))
    print("Total pauses          : " + str(pause_count))
    print("Baseline energy       : " + str(round(baseline_energy, 2) if baseline_energy else "N/A") + " dB")

    if speech_segments:
        durations = [s["duration"] for s in speech_segments]
        pitches   = [s["avg_pitch"] for s in speech_segments if s["avg_pitch"] > 0]
        print("Avg segment duration  : " + str(round(float(np.mean(durations)), 2)) + "s")
        print("Avg pitch             : " + str(round(float(np.mean(pitches)),   2)) + " Hz" if pitches else "Avg pitch: N/A")

    print("============================================")