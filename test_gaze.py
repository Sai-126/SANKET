import cv2
import mediapipe as mp
import numpy as np
import os

MODEL_PATH = "face_landmarker.task"

LEFT_IRIS  = [474, 475, 476, 477]
RIGHT_IRIS = [469, 470, 471, 472]

LEFT_EYE_INNER  = 133
LEFT_EYE_OUTER  = 33
RIGHT_EYE_INNER = 362
RIGHT_EYE_OUTER = 263
LEFT_EYE_TOP    = 159
LEFT_EYE_BOTTOM = 145

BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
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

def get_iris_center(landmarks, indices, w, h):
    points = []
    for idx in indices:
        x = int(landmarks[idx].x * w)
        y = int(landmarks[idx].y * h)
        points.append((x, y))
    cx = int(np.mean([p[0] for p in points]))
    cy = int(np.mean([p[1] for p in points]))
    return (cx, cy)

def get_gaze_direction(landmarks, w, h):
    left_outer  = (int(landmarks[LEFT_EYE_OUTER].x  * w), int(landmarks[LEFT_EYE_OUTER].y  * h))
    left_inner  = (int(landmarks[LEFT_EYE_INNER].x  * w), int(landmarks[LEFT_EYE_INNER].y  * h))
    left_top    = (int(landmarks[LEFT_EYE_TOP].x    * w), int(landmarks[LEFT_EYE_TOP].y    * h))
    left_bottom = (int(landmarks[LEFT_EYE_BOTTOM].x * w), int(landmarks[LEFT_EYE_BOTTOM].y * h))

    iris_center = get_iris_center(landmarks, LEFT_IRIS, w, h)

    eye_width = left_inner[0] - left_outer[0]
    if eye_width == 0:
        return 0.5, 0.5, iris_center

    horiz_ratio = (iris_center[0] - left_outer[0]) / eye_width

    eye_height = left_bottom[1] - left_top[1]
    if eye_height == 0:
        return horiz_ratio, 0.5, iris_center

    vert_ratio = (iris_center[1] - left_top[1]) / eye_height

    return horiz_ratio, vert_ratio, iris_center

print("Opening camera...")
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
for _ in range(10):
    cap.read()
print("Camera ready! Click window then press Q to quit")

gaze_aversion_count = 0
aversion_active     = False
frame_count         = 0

with FaceLandmarker.create_from_options(options) as landmarker:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret or frame is None:
            continue

        frame = cv2.flip(frame, 1)
        h, w  = frame.shape[:2]
        frame_count += 1

        rgb      = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result   = landmarker.detect(mp_image)

        if result.face_landmarks:
            lm = result.face_landmarks[0]

            left_iris_center  = get_iris_center(lm, LEFT_IRIS,  w, h)
            right_iris_center = get_iris_center(lm, RIGHT_IRIS, w, h)
            cv2.circle(frame, left_iris_center,  4, (0, 255, 255), -1)
            cv2.circle(frame, right_iris_center, 4, (0, 255, 255), -1)

            for idx in [LEFT_EYE_OUTER, LEFT_EYE_INNER,
                        RIGHT_EYE_OUTER, RIGHT_EYE_INNER]:
                x = int(lm[idx].x * w)
                y = int(lm[idx].y * h)
                cv2.circle(frame, (x, y), 3, (255, 0, 0), -1)

            horiz_ratio, vert_ratio, iris_c = get_gaze_direction(lm, w, h)

            if horiz_ratio < 0.35:
                horiz_label = "LEFT"
                horiz_color = (0, 165, 255)
            elif horiz_ratio > 0.65:
                horiz_label = "RIGHT"
                horiz_color = (0, 165, 255)
            else:
                horiz_label = "CENTER"
                horiz_color = (0, 255, 0)

            if vert_ratio < 0.35:
                vert_label = "UP"
            elif vert_ratio > 0.65:
                vert_label = "DOWN"
            else:
                vert_label = "CENTER"

            is_averting = horiz_label != "CENTER" or vert_label == "UP"
            if is_averting and not aversion_active:
                gaze_aversion_count += 1
                aversion_active = True
            elif not is_averting:
                aversion_active = False

            cv2.rectangle(frame, (0, 0), (320, 180), (0, 0, 0), -1)

            cv2.putText(frame, "SANKET - Gaze Tracker",
                        (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

            cv2.putText(frame, "Horiz: " + horiz_label + " (" + str(round(horiz_ratio, 2)) + ")",
                        (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.6, horiz_color, 2)

            cv2.putText(frame, "Vert:  " + vert_label + " (" + str(round(vert_ratio, 2)) + ")",
                        (10, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)

            cv2.putText(frame, "Gaze Aversions: " + str(gaze_aversion_count),
                        (10, 109), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)

            if is_averting:
                cv2.putText(frame, "GAZE AVERSION",
                            (10, 136), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)
            else:
                cv2.putText(frame, "Gaze: Normal",
                            (10, 136), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)

            nose_x = int(lm[1].x * w)
            nose_y = int(lm[1].y * h)
            arrow_x = int(nose_x + (horiz_ratio - 0.5) * 200)
            arrow_y = int(nose_y + (vert_ratio  - 0.5) * 200)
            cv2.arrowedLine(frame, (nose_x, nose_y),
                            (arrow_x, arrow_y), (0, 255, 255), 2)

        else:
            cv2.putText(frame, "No Face Detected",
                        (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        cv2.putText(frame, "Press Q to quit",
                    (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        cv2.namedWindow("SANKET - Gaze Tracker", cv2.WINDOW_NORMAL)
        cv2.moveWindow("SANKET - Gaze Tracker", 100, 100)
        cv2.imshow("SANKET - Gaze Tracker", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
print("Total gaze aversions: " + str(gaze_aversion_count))
print("Done!")