import cv2
import mediapipe as mp
import numpy as np
import time
import os
from datetime import datetime

MODEL_PATH = "face_landmarker.task"

# ── Iris / Eye landmark indices ──────────────────────────────────────────────
LEFT_IRIS       = [474, 475, 476, 477]
RIGHT_IRIS      = [469, 470, 471, 472]
LEFT_EYE_INNER  = 133
LEFT_EYE_OUTER  = 33
RIGHT_EYE_INNER = 362
RIGHT_EYE_OUTER = 263
LEFT_EYE_TOP    = 159
LEFT_EYE_BOTTOM = 145

# ── MediaPipe setup ──────────────────────────────────────────────────────────
BaseOptions       = mp.tasks.BaseOptions
FaceLandmarker    = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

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

# ── Helper functions ─────────────────────────────────────────────────────────
def get_iris_center(landmarks, indices, w, h):
    points = [(int(landmarks[i].x * w), int(landmarks[i].y * h)) for i in indices]
    return (int(np.mean([p[0] for p in points])),
            int(np.mean([p[1] for p in points])))

def get_gaze(landmarks, w, h):
    lo = (int(landmarks[LEFT_EYE_OUTER].x  * w), int(landmarks[LEFT_EYE_OUTER].y  * h))
    li = (int(landmarks[LEFT_EYE_INNER].x  * w), int(landmarks[LEFT_EYE_INNER].y  * h))
    lt = (int(landmarks[LEFT_EYE_TOP].x    * w), int(landmarks[LEFT_EYE_TOP].y    * h))
    lb = (int(landmarks[LEFT_EYE_BOTTOM].x * w), int(landmarks[LEFT_EYE_BOTTOM].y * h))
    ic = get_iris_center(landmarks, LEFT_IRIS, w, h)

    ew = li[0] - lo[0]
    eh = lb[1] - lt[1]
    hr = (ic[0] - lo[0]) / ew  if ew != 0 else 0.5
    vr = (ic[1] - lt[1]) / eh  if eh != 0 else 0.5
    return hr, vr, ic

def get_head_pose(matrix_data):
    R  = np.array(matrix_data.data).reshape(4, 4)[:3, :3]
    sy = np.sqrt(R[0,0]**2 + R[1,0]**2)
    if sy > 1e-6:
        pitch = np.degrees(np.arctan2( R[2,1], R[2,2]))
        yaw   = np.degrees(np.arctan2(-R[2,0], sy))
        roll  = np.degrees(np.arctan2( R[1,0], R[0,0]))
    else:
        pitch = np.degrees(np.arctan2(-R[1,2], R[1,1]))
        yaw   = np.degrees(np.arctan2(-R[2,0], sy))
        roll  = 0.0
    return pitch, yaw, roll

def draw_bar(frame, x, y, value, max_val, label, color):
    bw = 120
    bh = 10
    filled = min(int(abs(value) / max_val * bw), bw)
    cv2.rectangle(frame, (x, y), (x + bw, y + bh), (40, 40, 40), -1)
    cv2.rectangle(frame, (x, y), (x + filled, y + bh), color, -1)
    cv2.putText(frame, label + ":" + str(round(value, 1)),
                (x, y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1)

# ── Baseline & session state ─────────────────────────────────────────────────
BASELINE_SECONDS  = 10       # seconds to collect baseline
SESSION_LOG       = []       # per-frame log
baseline_data     = {"blink": [], "jaw": [], "pitch": [], "yaw": []}
baseline_ready    = False
baseline_values   = {}

# Counters
gaze_aversions  = 0
nod_count       = 0
shake_count     = 0
blink_count     = 0
aversion_active = False
nod_active      = False
shake_active    = False
blink_active    = False

start_time      = time.time()

print("Opening camera...")
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
for _ in range(10):
    cap.read()
print("Camera ready!")
print("BASELINE PHASE: Sit naturally for " + str(BASELINE_SECONDS) + " seconds...")

# ── Main loop ────────────────────────────────────────────────────────────────
with FaceLandmarker.create_from_options(options) as landmarker:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret or frame is None:
            continue

        frame    = cv2.flip(frame, 1)
        h, w     = frame.shape[:2]
        now      = time.time()
        elapsed  = now - start_time

        rgb      = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result   = landmarker.detect(mp_image)

        # ── Overlay panels ───────────────────────────────────────────────────
        # Left panel
        cv2.rectangle(frame, (0, 0), (220, h), (15, 15, 15), -1)
        # Right panel
        cv2.rectangle(frame, (w - 200, 0), (w, h), (15, 15, 15), -1)

        cv2.putText(frame, "SANKET v0.1",
                    (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 200, 0), 2)
        cv2.putText(frame, datetime.now().strftime("%H:%M:%S"),
                    (10, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)

        # ── Baseline phase ───────────────────────────────────────────────────
        if not baseline_ready:
            remaining = int(BASELINE_SECONDS - elapsed) + 1
            cv2.putText(frame, "BASELINE: " + str(remaining) + "s",
                        (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)
            cv2.putText(frame, "Sit naturally...",
                        (10, 92), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)

            # Collect baseline values
            if result.face_landmarks and result.face_blendshapes:
                shapes = result.face_blendshapes[0]
                bl = next((s.score for s in shapes if s.category_name == "eyeBlinkLeft"),  0)
                jo = next((s.score for s in shapes if s.category_name == "jawOpen"),        0)
                baseline_data["blink"].append(bl)
                baseline_data["jaw"].append(jo)

                if result.facial_transformation_matrixes:
                    p, y, r = get_head_pose(result.facial_transformation_matrixes[0])
                    baseline_data["pitch"].append(p)
                    baseline_data["yaw"].append(y)

            if elapsed >= BASELINE_SECONDS:
                baseline_values = {
                    "blink" : float(np.mean(baseline_data["blink"]))  if baseline_data["blink"]  else 0.1,
                    "jaw"   : float(np.mean(baseline_data["jaw"]))    if baseline_data["jaw"]    else 0.05,
                    "pitch" : float(np.mean(baseline_data["pitch"]))  if baseline_data["pitch"]  else 0.0,
                    "yaw"   : float(np.mean(baseline_data["yaw"]))    if baseline_data["yaw"]    else 0.0,
                }
                baseline_ready = True
                print("Baseline captured!")
                print(baseline_values)

        # ── Live analysis phase ───────────────────────────────────────────────
        else:
            if result.face_landmarks:
                lm     = result.face_landmarks[0]
                shapes = result.face_blendshapes[0] if result.face_blendshapes else []

                # ── Blendshapes ───────────────────────────────────────────────
                blink_l = next((s.score for s in shapes if s.category_name == "eyeBlinkLeft"),   0)
                blink_r = next((s.score for s in shapes if s.category_name == "eyeBlinkRight"),  0)
                jaw     = next((s.score for s in shapes if s.category_name == "jawOpen"),         0)
                smile   = next((s.score for s in shapes if s.category_name == "mouthSmileLeft"),  0)

                # Blink detection
                avg_blink = (blink_l + blink_r) / 2
                if avg_blink > 0.35 and not blink_active:
                    blink_count  += 1
                    blink_active  = True
                elif avg_blink < 0.2:
                    blink_active  = False

                # ── Gaze ─────────────────────────────────────────────────────
                hr, vr, ic = get_gaze(lm, w, h)

                if hr < 0.35:
                    gaze_h = "LEFT"
                    gc     = (0, 165, 255)
                elif hr > 0.65:
                    gaze_h = "RIGHT"
                    gc     = (0, 165, 255)
                else:
                    gaze_h = "CENTER"
                    gc     = (0, 255, 0)

                vl = "UP" if vr < 0.35 else ("DOWN" if vr > 0.65 else "CENTER")

                is_averting = gaze_h != "CENTER" or vl == "UP"
                if is_averting and not aversion_active:
                    gaze_aversions += 1
                    aversion_active = True
                elif not is_averting:
                    aversion_active = False

                # Draw iris
                lic = get_iris_center(lm, LEFT_IRIS,  w, h)
                ric = get_iris_center(lm, RIGHT_IRIS, w, h)
                cv2.circle(frame, lic, 4, (0, 255, 255), -1)
                cv2.circle(frame, ric, 4, (0, 255, 255), -1)

                # ── Head pose ─────────────────────────────────────────────────
                pitch, yaw, roll = 0.0, 0.0, 0.0
                if result.facial_transformation_matrixes:
                    pitch, yaw, roll = get_head_pose(
                        result.facial_transformation_matrixes[0])

                    # Delta from baseline
                    d_pitch = pitch - baseline_values["pitch"]
                    d_yaw   = yaw   - baseline_values["yaw"]

                    if abs(d_pitch) > 15 and not nod_active:
                        nod_count  += 1
                        nod_active  = True
                    elif abs(d_pitch) <= 15:
                        nod_active  = False

                    if abs(d_yaw) > 15 and not shake_active:
                        shake_count  += 1
                        shake_active  = True
                    elif abs(d_yaw) <= 15:
                        shake_active  = False

                # ── Draw nose-chin axis ───────────────────────────────────────
                nx = int(lm[1].x   * w); ny = int(lm[1].y   * h)
                cx = int(lm[152].x * w); cy = int(lm[152].y * h)
                cv2.line(frame, (nx, ny), (cx, cy), (255, 255, 0), 2)

                # ── LEFT PANEL: Cue display ───────────────────────────────────
                y0 = 65
                cv2.putText(frame, "-- GAZE --",
                            (10, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
                cv2.putText(frame, "H: " + gaze_h,
                            (10, y0 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, gc, 1)
                cv2.putText(frame, "V: " + vl,
                            (10, y0 + 35), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)
                cv2.putText(frame, "Aversions: " + str(gaze_aversions),
                            (10, y0 + 52), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1)

                y1 = y0 + 80
                cv2.putText(frame, "-- HEAD POSE --",
                            (10, y1), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
                draw_bar(frame, 10, y1 + 14, pitch, 45, "P", (0, 200, 255))
                draw_bar(frame, 10, y1 + 36, yaw,   45, "Y", (0, 200, 255))
                draw_bar(frame, 10, y1 + 58, roll,  45, "R", (0, 200, 255))
                cv2.putText(frame, "Nods:" + str(nod_count) + " Shakes:" + str(shake_count),
                            (10, y1 + 80), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 200, 255), 1)

                y2 = y1 + 105
                cv2.putText(frame, "-- FACE --",
                            (10, y2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
                cv2.putText(frame, "BlinkL:" + str(round(blink_l, 2)),
                            (10, y2 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 0), 1)
                cv2.putText(frame, "BlinkR:" + str(round(blink_r, 2)),
                            (10, y2 + 35), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 0), 1)
                cv2.putText(frame, "Jaw:   " + str(round(jaw, 2)),
                            (10, y2 + 52), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 0), 1)
                cv2.putText(frame, "Smile: " + str(round(smile, 2)),
                            (10, y2 + 69), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 165, 0), 1)
                cv2.putText(frame, "Blinks:" + str(blink_count),
                            (10, y2 + 86), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 0), 1)

                # ── RIGHT PANEL: Alert zone ───────────────────────────────────
                rx = w - 195
                cv2.putText(frame, "-- ALERTS --",
                            (rx, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

                alert_y = 50
                if is_averting:
                    cv2.putText(frame, "GAZE AVERSION",
                                (rx, alert_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
                    alert_y += 22

                if abs(pitch - baseline_values.get("pitch", 0)) > 15:
                    cv2.putText(frame, "HEAD NOD",
                                (rx, alert_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 2)
                    alert_y += 22

                if abs(yaw - baseline_values.get("yaw", 0)) > 15:
                    cv2.putText(frame, "HEAD SHAKE",
                                (rx, alert_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 2)
                    alert_y += 22

                if jaw > baseline_values.get("jaw", 0.05) + 0.3:
                    cv2.putText(frame, "MOUTH OPEN",
                                (rx, alert_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
                    alert_y += 22

                if alert_y == 50:
                    cv2.putText(frame, "All Normal",
                                (rx, alert_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

                # Session time
                cv2.putText(frame, "Time: " + str(int(elapsed - BASELINE_SECONDS)) + "s",
                            (rx, h - 35), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)

                # Log frame data
                SESSION_LOG.append({
                    "time"          : round(elapsed - BASELINE_SECONDS, 2),
                    "gaze_h"        : gaze_h,
                    "gaze_v"        : vl,
                    "pitch"         : round(pitch, 2),
                    "yaw"           : round(yaw, 2),
                    "blink_l"       : round(blink_l, 2),
                    "blink_r"       : round(blink_r, 2),
                    "jaw"           : round(jaw, 2),
                    "gaze_aversions": gaze_aversions,
                    "nods"          : nod_count,
                    "shakes"        : shake_count,
                })

            else:
                cv2.putText(frame, "No Face",
                            (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        cv2.putText(frame, "Q to quit",
                    (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 150, 150), 1)

        cv2.namedWindow("SANKET v0.1", cv2.WINDOW_NORMAL)
        cv2.moveWindow("SANKET v0.1", 50, 50)
        cv2.imshow("SANKET v0.1", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()

# ── Session summary ───────────────────────────────────────────────────────────
print("\n========== SANKET SESSION SUMMARY ==========")
print("Total frames logged : " + str(len(SESSION_LOG)))
print("Gaze aversions      : " + str(gaze_aversions))
print("Nods detected       : " + str(nod_count))
print("Shakes detected     : " + str(shake_count))
print("Blinks detected     : " + str(blink_count))
print("Baseline values     : " + str(baseline_values))
print("=============================================")