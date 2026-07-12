import cv2
import mediapipe as mp
import numpy as np

MODEL_PATH = "face_landmarker.task"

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

def get_head_pose(transformation_matrix):
    """
    Extract pitch, yaw, roll from MediaPipe transformation matrix
    pitch = nodding up/down
    yaw   = shaking left/right
    roll  = tilting head side to side
    """
    matrix = np.array(transformation_matrix.data).reshape(4, 4)
    
    # Extract rotation matrix (top-left 3x3)
    R = matrix[:3, :3]
    
    # Convert to euler angles
    sy = np.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)
    singular = sy < 1e-6

    if not singular:
        pitch = np.arctan2( R[2, 1], R[2, 2])
        yaw   = np.arctan2(-R[2, 0], sy)
        roll  = np.arctan2( R[1, 0], R[0, 0])
    else:
        pitch = np.arctan2(-R[1, 2], R[1, 1])
        yaw   = np.arctan2(-R[2, 0], sy)
        roll  = 0

    # Convert to degrees
    pitch = np.degrees(pitch)
    yaw   = np.degrees(yaw)
    roll  = np.degrees(roll)

    return pitch, yaw, roll

def draw_pose_bar(frame, x, y, value, max_val, label, color):
    """Draw a visual bar for pitch/yaw/roll"""
    bar_w = 150
    bar_h = 12
    filled = int(abs(value) / max_val * bar_w)
    filled = min(filled, bar_w)

    cv2.rectangle(frame, (x, y), (x + bar_w, y + bar_h), (50, 50, 50), -1)
    cv2.rectangle(frame, (x, y), (x + filled, y + bar_h), color, -1)
    cv2.putText(frame, label + ": " + str(round(value, 1)) + "deg",
                (x, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

print("Opening camera...")
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
for _ in range(10):
    cap.read()
print("Camera ready! Click window then press Q to quit")

# Nod and shake counters (SANKET spec §B.1)
nod_count      = 0
shake_count     = 0
nod_active      = False
shake_active    = False

# Thresholds in degrees
NOD_THRESHOLD   = 15
SHAKE_THRESHOLD = 15

with FaceLandmarker.create_from_options(options) as landmarker:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret or frame is None:
            continue

        frame = cv2.flip(frame, 1)
        h, w  = frame.shape[:2]

        rgb      = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result   = landmarker.detect(mp_image)

        if result.face_landmarks and result.facial_transformation_matrixes:
            lm = result.face_landmarks[0]

            # Get head pose angles
            pitch, yaw, roll = get_head_pose(
                result.facial_transformation_matrixes[0]
            )

            # Detect nod (pitch) and shake (yaw)
            is_nodding = abs(pitch) > NOD_THRESHOLD
            is_shaking = abs(yaw)   > SHAKE_THRESHOLD

            if is_nodding and not nod_active:
                nod_count  += 1
                nod_active  = True
            elif not is_nodding:
                nod_active  = False

            if is_shaking and not shake_active:
                shake_count  += 1
                shake_active  = True
            elif not is_shaking:
                shake_active  = False

            # Classify pose
            if pitch > NOD_THRESHOLD:
                pitch_label = "NODDING DOWN"
                pitch_color = (0, 165, 255)
            elif pitch < -NOD_THRESHOLD:
                pitch_label = "NODDING UP"
                pitch_color = (0, 165, 255)
            else:
                pitch_label = "LEVEL"
                pitch_color = (0, 255, 0)

            if yaw > SHAKE_THRESHOLD:
                yaw_label = "TURNING RIGHT"
                yaw_color = (0, 165, 255)
            elif yaw < -SHAKE_THRESHOLD:
                yaw_label = "TURNING LEFT"
                yaw_color = (0, 165, 255)
            else:
                yaw_label = "FORWARD"
                yaw_color = (0, 255, 0)

            if abs(roll) > 15:
                roll_label = "TILTED"
                roll_color = (0, 165, 255)
            else:
                roll_label = "STRAIGHT"
                roll_color = (0, 255, 0)

            # Draw nose landmark
            nose_x = int(lm[1].x * w)
            nose_y = int(lm[1].y * h)
            cv2.circle(frame, (nose_x, nose_y), 5, (0, 0, 255), -1)

            # Draw chin landmark
            chin_x = int(lm[152].x * w)
            chin_y = int(lm[152].y * h)
            cv2.circle(frame, (chin_x, chin_y), 5, (255, 0, 0), -1)

            # Draw axis line nose to chin
            cv2.line(frame, (nose_x, nose_y),
                     (chin_x, chin_y), (255, 255, 0), 2)

            # Info panel background
            cv2.rectangle(frame, (0, 0), (340, 230), (0, 0, 0), -1)

            cv2.putText(frame, "SANKET - Head Pose",
                        (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

            # Bars
            draw_pose_bar(frame, 10,  50, pitch, 45, "Pitch", pitch_color)
            draw_pose_bar(frame, 10,  85, yaw,   45, "Yaw  ", yaw_color)
            draw_pose_bar(frame, 10, 120, roll,  45, "Roll ", roll_color)

            cv2.putText(frame, pitch_label,
                        (10, 155), cv2.FONT_HERSHEY_SIMPLEX, 0.6, pitch_color, 2)
            cv2.putText(frame, yaw_label,
                        (10, 178), cv2.FONT_HERSHEY_SIMPLEX, 0.6, yaw_color, 2)

            cv2.putText(frame, "Nods: "   + str(nod_count),
                        (10, 205), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)
            cv2.putText(frame, "Shakes: " + str(shake_count),
                        (180, 205), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)

        else:
            cv2.putText(frame, "No Face Detected",
                        (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        cv2.putText(frame, "Press Q to quit",
                    (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        cv2.namedWindow("SANKET - Head Pose", cv2.WINDOW_NORMAL)
        cv2.moveWindow("SANKET - Head Pose", 100, 100)
        cv2.imshow("SANKET - Head Pose", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
print("Total nods: "   + str(nod_count))
print("Total shakes: " + str(shake_count))
print("Done!")