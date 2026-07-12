import cv2
import mediapipe as mp
import numpy as np
import pyaudio
import threading
import time
import os
import json
from datetime import datetime
from scipy.signal import butter, sosfilt

# ── Config ───────────────────────────────────────────────────────────────────
MODEL_PATH       = "face_landmarker.task"
RATE             = 16000
CHUNK            = 1024
BASELINE_SECONDS = 15
FRAME_W          = 640
FRAME_H          = 480

# ── Iris / Eye indices ────────────────────────────────────────────────────────
LEFT_IRIS       = [474, 475, 476, 477]
RIGHT_IRIS      = [469, 470, 471, 472]
LEFT_EYE_INNER  = 133
LEFT_EYE_OUTER  = 33
RIGHT_EYE_INNER = 362
RIGHT_EYE_OUTER = 263
LEFT_EYE_TOP    = 159
LEFT_EYE_BOTTOM = 145

# ── MediaPipe setup ───────────────────────────────────────────────────────────
BaseOptions           = mp.tasks.BaseOptions
FaceLandmarker        = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
VisionRunningMode     = mp.tasks.vision.RunningMode

options = FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=VisionRunningMode.IMAGE,
    num_faces=1,
    min_face_detection_confidence=0.5,
    min_face_presence_confidence=0.5,
    min_tracking_confidence=0.5,
    output_face_blendshapes=True,
    output_facial_transformation_matrixes=True
)

# ── Shared state ──────────────────────────────────────────────────────────────
lock = threading.Lock()

audio_state = {
    "energy_db"   : -60.0,
    "pitch_hz"    : 0.0,
    "is_speaking" : False,
    "deviation"   : 0.0,
    "pause_count" : 0,
    "speech_segs" : 0,
}

baseline = {
    "ready"       : False,
    "energy"      : -50.0,
    "blink"       : 0.1,
    "jaw"         : 0.05,
    "pitch_head"  : 0.0,
    "yaw_head"    : 0.0,
    "blink_data"  : [],
    "jaw_data"    : [],
    "pitch_data"  : [],
    "yaw_data"    : [],
    "energy_data" : [],
}

counters = {
    "gaze_aversions" : 0,
    "nods"           : 0,
    "shakes"         : 0,
    "blinks"         : 0,
    "pauses"         : 0,
}

flags = {
    "aversion_active" : False,
    "nod_active"      : False,
    "shake_active"    : False,
    "blink_active"    : False,
}

session_log   = []
start_time    = time.time()
speech_segs   = []
current_seg   = None

# ── DSP helpers ───────────────────────────────────────────────────────────────
def rms_db(data):
    s = np.frombuffer(data, dtype=np.int16).astype(np.float32)
    return 20 * np.log10(np.sqrt(np.mean(s**2) + 1e-9) / 32768.0)

def estimate_pitch(data):
    s   = np.frombuffer(data, dtype=np.int16).astype(np.float32)
    sos = butter(4, [80, 400], btype='bandpass', fs=RATE, output='sos')
    f   = sosfilt(sos, s)
    c   = np.correlate(f, f, mode='full')[len(f)-1:]
    mn  = int(RATE / 400)
    mx  = int(RATE / 80)
    if mx >= len(c):
        return 0.0
    seg = c[mn:mx]
    if not len(seg):
        return 0.0
    pk  = np.argmax(seg) + mn
    return RATE / pk if c[pk] > 0.1 * c[0] else 0.0

# ── Audio globals for ASR buffer ──────────────────────────────────────────────
audio_buffer   = []
last_asr_push  = time.time()

# ── Audio callback ────────────────────────────────────────────────────────────
def audio_callback(in_data, frame_count, time_info, status):
    global current_seg, audio_buffer, last_asr_push
    now     = time.time()
    elapsed = now - start_time
    energy  = rms_db(in_data)
    pitch   = estimate_pitch(in_data)
    speaking = energy > -40

    with lock:
        if not baseline["ready"]:
            baseline["energy_data"].append(energy)
            if elapsed >= BASELINE_SECONDS:
                baseline["energy"] = float(np.mean(baseline["energy_data"])) \
                                     if baseline["energy_data"] else -50.0
        else:
            dev = energy - baseline["energy"]

            if speaking:
                if current_seg is None:
                    current_seg = {"start": elapsed, "pitches": []}
                if pitch > 0:
                    current_seg["pitches"].append(pitch)
            else:
                if current_seg is not None:
                    dur = elapsed - current_seg["start"]
                    if dur > 0.3:
                        speech_segs.append({
                            "start"    : current_seg["start"],
                            "duration" : round(dur, 2),
                            "avg_pitch": round(float(np.mean(current_seg["pitches"])), 2)
                                         if current_seg["pitches"] else 0.0
                        })
                        counters["pauses"] += 1
                    current_seg = None

            audio_state["energy_db"]   = round(energy,  2)
            audio_state["pitch_hz"]    = round(pitch,   2)
            audio_state["is_speaking"] = speaking
            audio_state["deviation"]   = round(energy - baseline["energy"], 2)
            audio_state["speech_segs"] = len(speech_segs)
            audio_state["pause_count"] = counters["pauses"]

    # Accumulate for ASR
    audio_buffer.append(np.frombuffer(in_data, dtype=np.int16).copy())

    return (in_data, pyaudio.paContinue)

# ── Vision helpers ────────────────────────────────────────────────────────────
def iris_center(lm, indices, w, h):
    pts = [(int(lm[i].x*w), int(lm[i].y*h)) for i in indices]
    return (int(np.mean([p[0] for p in pts])),
            int(np.mean([p[1] for p in pts])))

def gaze(lm, w, h):
    lo = (int(lm[LEFT_EYE_OUTER].x*w),  int(lm[LEFT_EYE_OUTER].y*h))
    li = (int(lm[LEFT_EYE_INNER].x*w),  int(lm[LEFT_EYE_INNER].y*h))
    lt = (int(lm[LEFT_EYE_TOP].x*w),    int(lm[LEFT_EYE_TOP].y*h))
    lb = (int(lm[LEFT_EYE_BOTTOM].x*w), int(lm[LEFT_EYE_BOTTOM].y*h))
    ic = iris_center(lm, LEFT_IRIS, w, h)
    ew = li[0] - lo[0]
    eh = lb[1] - lt[1]
    hr = (ic[0]-lo[0])/ew if ew else 0.5
    vr = (ic[1]-lt[1])/eh if eh else 0.5
    return hr, vr

def head_pose(mat):
    R  = np.array(mat.data).reshape(4,4)[:3,:3]
    sy = np.sqrt(R[0,0]**2 + R[1,0]**2)
    if sy > 1e-6:
        p = np.degrees(np.arctan2( R[2,1], R[2,2]))
        y = np.degrees(np.arctan2(-R[2,0], sy))
        r = np.degrees(np.arctan2( R[1,0], R[0,0]))
    else:
        p = np.degrees(np.arctan2(-R[1,2], R[1,1]))
        y = np.degrees(np.arctan2(-R[2,0], sy))
        r = 0.0
    return p, y, r

def draw_bar(frame, x, y, val, maxv, label, col, width=100):
    filled = min(int(abs(val)/maxv*width), width)
    cv2.rectangle(frame, (x, y), (x+width, y+10), (40,40,40), -1)
    cv2.rectangle(frame, (x, y), (x+filled, y+10), col,       -1)
    cv2.putText(frame, label+":"+str(round(val,1)),
                (x, y-3), cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1)

def energy_bar(val, width=20):
    ratio  = np.clip((val+60)/50, 0, 1)
    filled = int(ratio * width)
    return "[" + "█"*filled + "░"*(width-filled) + "]"

# ── Consent Screen ────────────────────────────────────────────────────────────
def show_consent_screen():
    consent_frame = np.zeros((400, 750, 3), dtype=np.uint8)
    lines = [
        ("SANKET - AI ASSISTED INTERVIEW OBSERVATION", (255,200,0), 0.7),
        ("", (255,255,255), 0.5),
        ("This system surfaces behavioral cues to assist officers.", (200,200,200), 0.52),
        ("All outputs are ASSISTIVE ONLY - NOT EVIDENCE.", (0,200,255), 0.55),
        ("Inadmissible per Selvi v. State of Karnataka (2010).", (0,200,255), 0.52),
        ("Data stays on-premises. No cloud processing.", (200,200,200), 0.52),
        ("", (255,255,255), 0.5),
        ("Press Y - Consent given, begin session.", (0,255,0), 0.6),
        ("Press N - No consent, officer notes only.", (0,165,255), 0.55),
        ("Press Q - Quit.", (100,100,100), 0.5),
    ]
    for i, (text, col, scale) in enumerate(lines):
        cv2.putText(consent_frame, text,
                    (20, 40 + i*38),
                    cv2.FONT_HERSHEY_SIMPLEX, scale, col, 1)
    cv2.imshow("SANKET Consent", consent_frame)
    while True:
        key = cv2.waitKey(0) & 0xFF
        if key == ord('y'):
            cv2.destroyWindow("SANKET Consent")
            return "consent_given"
        elif key == ord('n'):
            cv2.destroyWindow("SANKET Consent")
            return "consent_absent"
        elif key == ord('q'):
            cv2.destroyWindow("SANKET Consent")
            return "quit"

# ── rPPG heart rate ───────────────────────────────────────────────────────────
from collections import deque
green_buffer = deque(maxlen=300)
hr_estimate  = 0.0

def extract_forehead_roi(frame, landmarks, w, h):
    pts = [10, 338, 297, 332, 284]
    xs  = [int(landmarks[i].x * w) for i in pts]
    ys  = [int(landmarks[i].y * h) for i in pts]
    x1  = max(min(xs)-10, 0)
    y1  = max(min(ys)-10, 0)
    x2  = min(max(xs)+10, w)
    y2  = min(max(ys)+10, h)
    return frame[y1:y2, x1:x2]

def update_rppg(frame, landmarks, w, h, fps=30):
    global hr_estimate
    roi = extract_forehead_roi(frame, landmarks, w, h)
    if roi.size == 0:
        return hr_estimate
    green_mean = np.mean(roi[:, :, 1])
    green_buffer.append(green_mean)
    if len(green_buffer) >= 150:
        signal = np.array(green_buffer)
        signal = (signal - np.mean(signal)) / (np.std(signal) + 1e-9)
        fft    = np.abs(np.fft.rfft(signal))
        freqs  = np.fft.rfftfreq(len(signal), d=1.0/fps)
        mask   = (freqs >= 0.7) & (freqs <= 3.5)
        if mask.any():
            peak_freq   = freqs[mask][np.argmax(fft[mask])]
            hr_estimate = round(peak_freq * 60, 1)
    return hr_estimate

# ── Start audio ───────────────────────────────────────────────────────────────
pa     = pyaudio.PyAudio()
stream = pa.open(format=pyaudio.paInt16, channels=1, rate=RATE,
                 input=True, frames_per_buffer=CHUNK,
                 stream_callback=audio_callback)
stream.start_stream()
print("Audio started!")

# ── Consent ───────────────────────────────────────────────────────────────────
consent_status = show_consent_screen()
if consent_status == "quit":
    stream.stop_stream()
    stream.close()
    pa.terminate()
    exit()
print("Consent status:", consent_status)

# ── Camera ────────────────────────────────────────────────────────────────────
print("Opening camera...")
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH,  FRAME_W)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
for _ in range(10):
    cap.read()
print("Camera ready!")
print("BASELINE: Sit naturally, speak normally for " +
      str(BASELINE_SECONDS) + " seconds...\n")

# ── Transcript store ──────────────────────────────────────────────────────────
transcript = []

# ── Main loop ─────────────────────────────────────────────────────────────────
with FaceLandmarker.create_from_options(options) as landmarker:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret or frame is None:
            continue

        frame   = cv2.flip(frame, 1)
        h, w    = frame.shape[:2]
        elapsed = time.time() - start_time

        rgb      = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result   = landmarker.detect(mp_image)

        # ── Panels ───────────────────────────────────────────────────────────
        cv2.rectangle(frame, (0, 0),      (230, h),  (15,15,15), -1)
        cv2.rectangle(frame, (w-210, 0),  (w, h),    (15,15,15), -1)
        cv2.rectangle(frame, (230, h-90), (w-210,h), (20,20,20), -1)

        # Header
        cv2.putText(frame, "SANKET v0.2",
                    (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,200,0), 2)
        cv2.putText(frame, datetime.now().strftime("%H:%M:%S"),
                    (12, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160,160,160), 1)

        # Consent badge
        if consent_status == "consent_given":
            cv2.putText(frame, "CONSENT: YES",
                        (12, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0,255,0), 1)
        else:
            cv2.putText(frame, "CONSENT: NO (notes only)",
                        (12, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0,165,255), 1)

        with lock:
            b_ready = baseline["ready"]
            bv      = dict(baseline)
            as_     = dict(audio_state)
            ct      = dict(counters)

        # ── Baseline phase ────────────────────────────────────────────────────
        if not b_ready:
            remaining = max(0, int(BASELINE_SECONDS - elapsed) + 1)
            cv2.putText(frame, "BASELINE: " + str(remaining) + "s",
                        (12, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0,200,255), 2)
            cv2.putText(frame, "Sit & speak naturally",
                        (12, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160,160,160), 1)

            if result.face_landmarks and result.face_blendshapes:
                shapes = result.face_blendshapes[0]
                bl = next((s.score for s in shapes if s.category_name=="eyeBlinkLeft"),  0)
                jo = next((s.score for s in shapes if s.category_name=="jawOpen"),        0)
                with lock:
                    baseline["blink_data"].append(bl)
                    baseline["jaw_data"].append(jo)
                    if result.facial_transformation_matrixes:
                        p,y,r = head_pose(result.facial_transformation_matrixes[0])
                        baseline["pitch_data"].append(p)
                        baseline["yaw_data"].append(y)
                    if elapsed >= BASELINE_SECONDS and not baseline["ready"]:
                        baseline["blink"]      = float(np.mean(baseline["blink_data"]))  if baseline["blink_data"]  else 0.1
                        baseline["jaw"]        = float(np.mean(baseline["jaw_data"]))    if baseline["jaw_data"]    else 0.05
                        baseline["pitch_head"] = float(np.mean(baseline["pitch_data"])) if baseline["pitch_data"]  else 0.0
                        baseline["yaw_head"]   = float(np.mean(baseline["yaw_data"]))   if baseline["yaw_data"]    else 0.0
                        baseline["ready"]      = True
                        print("Baseline captured!")

        # ── Live analysis ─────────────────────────────────────────────────────
        else:
            session_time = elapsed - BASELINE_SECONDS

            if result.face_landmarks and consent_status == "consent_given":
                lm     = result.face_landmarks[0]
                shapes = result.face_blendshapes[0] if result.face_blendshapes else []

                # Blendshapes
                bl  = next((s.score for s in shapes if s.category_name=="eyeBlinkLeft"),   0)
                br  = next((s.score for s in shapes if s.category_name=="eyeBlinkRight"),  0)
                jaw = next((s.score for s in shapes if s.category_name=="jawOpen"),         0)
                sm  = next((s.score for s in shapes if s.category_name=="mouthSmileLeft"),  0)

                avg_blink = (bl+br)/2
                if avg_blink > 0.35 and not flags["blink_active"]:
                    counters["blinks"] += 1
                    flags["blink_active"] = True
                elif avg_blink < 0.2:
                    flags["blink_active"] = False

                # Gaze
                hr, vr = gaze(lm, w, h)
                gh = "LEFT" if hr<0.35 else ("RIGHT" if hr>0.65 else "CENTER")
                gv = "UP"   if vr<0.35 else ("DOWN"  if vr>0.65 else "CENTER")
                gc = (0,165,255) if gh!="CENTER" else (0,255,0)

                is_av = gh!="CENTER" or gv=="UP"
                if is_av and not flags["aversion_active"]:
                    counters["gaze_aversions"] += 1
                    flags["aversion_active"] = True
                elif not is_av:
                    flags["aversion_active"] = False

                # Draw iris
                lic = iris_center(lm, LEFT_IRIS,  w, h)
                ric = iris_center(lm, RIGHT_IRIS, w, h)
                cv2.circle(frame, lic, 4, (0,255,255), -1)
                cv2.circle(frame, ric, 4, (0,255,255), -1)

                # Head pose
                pitch, yaw, roll = 0.0, 0.0, 0.0
                if result.facial_transformation_matrixes:
                    pitch, yaw, roll = head_pose(
                        result.facial_transformation_matrixes[0])
                    dp = pitch - bv["pitch_head"]
                    dy = yaw   - bv["yaw_head"]

                    if abs(dp)>15 and not flags["nod_active"]:
                        counters["nods"] += 1
                        flags["nod_active"] = True
                    elif abs(dp)<=15:
                        flags["nod_active"] = False

                    if abs(dy)>15 and not flags["shake_active"]:
                        counters["shakes"] += 1
                        flags["shake_active"] = True
                    elif abs(dy)<=15:
                        flags["shake_active"] = False

                # rPPG
                hr_bpm = update_rppg(frame, lm, w, h)

                # Nose-chin line
                nx=int(lm[1].x*w);   ny=int(lm[1].y*h)
                cx=int(lm[152].x*w); cy=int(lm[152].y*h)
                cv2.line(frame,(nx,ny),(cx,cy),(255,255,0),2)

                # ── LEFT PANEL ────────────────────────────────────────────────
                y0 = 70
                cv2.putText(frame,"-- GAZE --",
                            (10,y0),cv2.FONT_HERSHEY_SIMPLEX,0.45,(180,180,180),1)
                cv2.putText(frame,"H: "+gh,
                            (10,y0+16),cv2.FONT_HERSHEY_SIMPLEX,0.5,gc,1)
                cv2.putText(frame,"V: "+gv,
                            (10,y0+32),cv2.FONT_HERSHEY_SIMPLEX,0.5,(180,180,180),1)
                cv2.putText(frame,"Aversions: "+str(ct["gaze_aversions"]),
                            (10,y0+48),cv2.FONT_HERSHEY_SIMPLEX,0.45,(0,200,255),1)

                y1 = y0+70
                cv2.putText(frame,"-- HEAD --",
                            (10,y1),cv2.FONT_HERSHEY_SIMPLEX,0.45,(180,180,180),1)
                draw_bar(frame,10,y1+14, pitch,45,"P",(0,200,255))
                draw_bar(frame,10,y1+34, yaw,  45,"Y",(0,200,255))
                draw_bar(frame,10,y1+54, roll, 45,"R",(0,200,255))
                cv2.putText(frame,"Nods:"+str(ct["nods"])+" Shakes:"+str(ct["shakes"]),
                            (10,y1+74),cv2.FONT_HERSHEY_SIMPLEX,0.42,(0,200,255),1)

                y2 = y1+95
                cv2.putText(frame,"-- FACE --",
                            (10,y2),cv2.FONT_HERSHEY_SIMPLEX,0.45,(180,180,180),1)
                cv2.putText(frame,"BL:"+str(round(bl,2))+" BR:"+str(round(br,2)),
                            (10,y2+16),cv2.FONT_HERSHEY_SIMPLEX,0.45,(0,255,0),1)
                cv2.putText(frame,"Jaw:"+str(round(jaw,2))+" Smile:"+str(round(sm,2)),
                            (10,y2+32),cv2.FONT_HERSHEY_SIMPLEX,0.45,(255,255,0),1)
                cv2.putText(frame,"Blinks: "+str(ct["blinks"]),
                            (10,y2+48),cv2.FONT_HERSHEY_SIMPLEX,0.45,(0,255,0),1)

                y3 = y2+70
                cv2.putText(frame,"-- VOICE --",
                            (10,y3),cv2.FONT_HERSHEY_SIMPLEX,0.45,(180,180,180),1)
                ecol = (0,255,0) if as_["is_speaking"] else (100,100,100)
                cv2.putText(frame,str(as_["energy_db"])+"dB",
                            (10,y3+16),cv2.FONT_HERSHEY_SIMPLEX,0.45,ecol,1)
                cv2.putText(frame,"Pitch:"+str(as_["pitch_hz"])+"Hz",
                            (10,y3+32),cv2.FONT_HERSHEY_SIMPLEX,0.45,(200,200,255),1)
                cv2.putText(frame,"Segs:"+str(as_["speech_segs"]),
                            (10,y3+48),cv2.FONT_HERSHEY_SIMPLEX,0.45,(200,200,255),1)

                y4 = y3+70
                cv2.putText(frame,"-- PHYSIO --",
                            (10,y4),cv2.FONT_HERSHEY_SIMPLEX,0.45,(180,180,180),1)
                hr_col = (0,200,255) if hr_bpm > 0 else (100,100,100)
                cv2.putText(frame,"HR: "+str(hr_bpm)+" bpm",
                            (10,y4+16),cv2.FONT_HERSHEY_SIMPLEX,0.45,hr_col,1)
                cv2.putText(frame,"(arousal proxy)",
                            (10,y4+32),cv2.FONT_HERSHEY_SIMPLEX,0.38,(100,100,100),1)

                # ── RIGHT PANEL: Alerts ───────────────────────────────────────
                rx  = w-205
                ay  = 25
                cv2.putText(frame,"-- ALERTS --",
                            (rx,ay),cv2.FONT_HERSHEY_SIMPLEX,0.5,(200,200,200),1)
                ay += 25
                alert_shown = False

                if is_av:
                    cv2.putText(frame,"GAZE AVERSION",
                                (rx,ay),cv2.FONT_HERSHEY_SIMPLEX,0.48,(0,0,255),2)
                    ay += 22; alert_shown = True

                if result.facial_transformation_matrixes:
                    dp = pitch - bv["pitch_head"]
                    dy = yaw   - bv["yaw_head"]
                    if abs(dp)>15:
                        cv2.putText(frame,"HEAD NOD",
                                    (rx,ay),cv2.FONT_HERSHEY_SIMPLEX,0.48,(0,165,255),2)
                        ay += 22; alert_shown = True
                    if abs(dy)>15:
                        cv2.putText(frame,"HEAD SHAKE",
                                    (rx,ay),cv2.FONT_HERSHEY_SIMPLEX,0.48,(0,165,255),2)
                        ay += 22; alert_shown = True

                if as_["deviation"] > 12:
                    cv2.putText(frame,"VOICE ELEVATED",
                                (rx,ay),cv2.FONT_HERSHEY_SIMPLEX,0.48,(255,100,0),2)
                    ay += 22; alert_shown = True

                if as_["is_speaking"]:
                    cv2.putText(frame,"SPEAKING",
                                (rx,ay),cv2.FONT_HERSHEY_SIMPLEX,0.48,(0,255,0),1)
                    ay += 20; alert_shown = True

                if not alert_shown:
                    cv2.putText(frame,"All Normal",
                                (rx,ay),cv2.FONT_HERSHEY_SIMPLEX,0.48,(0,255,0),1)

                # Inadmissibility reminder on right panel bottom
                cv2.putText(frame,"NOT EVIDENCE",
                            (rx, h-110),cv2.FONT_HERSHEY_SIMPLEX,0.4,(0,0,180),1)
                cv2.putText(frame,"ASSISTIVE ONLY",
                            (rx, h-95),cv2.FONT_HERSHEY_SIMPLEX,0.4,(0,0,180),1)

                # ── Bottom bar ────────────────────────────────────────────────
                bx = 235
                by = h-75
                cv2.putText(frame,"TIMELINE",
                            (bx,by),cv2.FONT_HERSHEY_SIMPLEX,0.45,(180,180,180),1)
                cv2.putText(frame,"Time: "+str(round(session_time,1))+"s",
                            (bx,by+18),cv2.FONT_HERSHEY_SIMPLEX,0.45,(180,180,180),1)
                cv2.putText(frame,
                    "Avert:"+str(ct["gaze_aversions"])+
                    " Nods:"+str(ct["nods"])+
                    " Shakes:"+str(ct["shakes"])+
                    " Blinks:"+str(ct["blinks"])+
                    " Pauses:"+str(ct["pauses"]),
                    (bx,by+36),cv2.FONT_HERSHEY_SIMPLEX,0.42,(0,200,255),1)

                en_bar = energy_bar(as_["energy_db"])
                cv2.putText(frame,"Vol: "+en_bar,
                            (bx,by+54),cv2.FONT_HERSHEY_SIMPLEX,0.4,(0,255,0),1)

                # Log
                session_log.append({
                    "time"           : round(session_time, 2),
                    "gaze_h"         : gh,
                    "gaze_v"         : gv,
                    "pitch"          : round(pitch, 2),
                    "yaw"            : round(yaw,   2),
                    "blink_l"        : round(bl,    2),
                    "jaw"            : round(jaw,   2),
                    "energy_db"      : as_["energy_db"],
                    "pitch_hz"       : as_["pitch_hz"],
                    "is_speaking"    : as_["is_speaking"],
                    "hr_bpm"         : hr_bpm,
                    "gaze_aversions" : ct["gaze_aversions"],
                    "nods"           : ct["nods"],
                    "shakes"         : ct["shakes"],
                })

            elif consent_status == "consent_absent":
                cv2.putText(frame,"Consent absent - observation only",
                            (240, h//2), cv2.FONT_HERSHEY_SIMPLEX,
                            0.55, (0,165,255), 1)

            else:
                cv2.putText(frame,"No Face Detected",
                            (240, h//2),cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,0,255),2)

        cv2.putText(frame,"Q to quit",
                    (10,h-12),cv2.FONT_HERSHEY_SIMPLEX,0.4,(120,120,120),1)

        cv2.namedWindow("SANKET v0.2", cv2.WINDOW_NORMAL)
        cv2.moveWindow("SANKET v0.2", 50, 50)
        cv2.imshow("SANKET v0.2", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

# ── Cleanup ───────────────────────────────────────────────────────────────────
cap.release()
cv2.destroyAllWindows()
stream.stop_stream()
stream.close()
pa.terminate()

# ── Session summary ───────────────────────────────────────────────────────────
print("\n========== SANKET SESSION SUMMARY ==========")
print("Consent status   : " + consent_status)
print("Frames logged    : " + str(len(session_log)))
print("Gaze aversions   : " + str(counters["gaze_aversions"]))
print("Nods             : " + str(counters["nods"]))
print("Shakes           : " + str(counters["shakes"]))
print("Blinks           : " + str(counters["blinks"]))
print("Speech segments  : " + str(len(speech_segs)))
print("Pauses           : " + str(counters["pauses"]))
print("=============================================")

# ── Save JSON ─────────────────────────────────────────────────────────────────
session_out = {
    "session_id"  : datetime.now().strftime("%Y%m%d_%H%M%S"),
    "consent"     : consent_status,
    "baseline"    : {
        "energy_db"  : baseline["energy"],
        "blink"      : baseline["blink"],
        "jaw"        : baseline["jaw"],
        "pitch_head" : baseline["pitch_head"],
        "yaw_head"   : baseline["yaw_head"],
    },
    "counters"    : counters,
    "speech_segs" : speech_segs,
    "transcript"  : transcript,
    "frames"      : session_log,
}

os.makedirs("sessions", exist_ok=True)
fname = "sessions/session_" + session_out["session_id"] + ".json"
with open(fname, "w") as f:
    json.dump(session_out, f, indent=2)
print("Session saved to: " + fname)