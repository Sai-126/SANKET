import cv2
import mediapipe as mp
import os
import urllib.request

MODEL_PATH = "face_landmarker.task"

# Download model if not present
if not os.path.exists(MODEL_PATH):
    print("Downloading face landmarker model (~30MB)...")
    url = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
    urllib.request.urlretrieve(url, MODEL_PATH)
    print("Model downloaded!")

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

print("Opening camera...")
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
for _ in range(10):
    cap.read()
print("Camera ready! Press Q to quit")

with FaceLandmarker.create_from_options(options) as landmarker:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret or frame is None:
            continue

        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]

        # Convert for MediaPipe
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        # Run detection
        result = landmarker.detect(mp_image)

        if result.face_landmarks:
            lm = result.face_landmarks[0]

            # Draw all 478 landmark dots
            for landmark in lm:
                x = int(landmark.x * w)
                y = int(landmark.y * h)
                cv2.circle(frame, (x, y), 1, (0, 255, 0), -1)

            # Highlight nose tip in red
            nose_x = int(lm[1].x * w)
            nose_y = int(lm[1].y * h)
            cv2.circle(frame, (nose_x, nose_y), 5, (0, 0, 255), -1)

            # Blendshape scores
            if result.face_blendshapes:
                shapes = result.face_blendshapes[0]

                blink_left  = next((s.score for s in shapes if s.category_name == "eyeBlinkLeft"),  0)
                blink_right = next((s.score for s in shapes if s.category_name == "eyeBlinkRight"), 0)
                jaw_open    = next((s.score for s in shapes if s.category_name == "jawOpen"),       0)
                smile_left  = next((s.score for s in shapes if s.category_name == "mouthSmileLeft"),0)

                # Display scores on frame
                cv2.putText(frame, "SANKET - MediaPipe Face Mesh",
                            (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

                cv2.putText(frame, "Blink L: " + str(round(blink_left, 2)),
                            (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

                cv2.putText(frame, "Blink R: " + str(round(blink_right, 2)),
                            (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

                cv2.putText(frame, "Jaw Open: " + str(round(jaw_open, 2)),
                            (10, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

                cv2.putText(frame, "Smile L: " + str(round(smile_left, 2)),
                            (10, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 165, 0), 2)

                cv2.putText(frame, "Landmarks: " + str(len(lm)),
                            (10, 155), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)

            # Green status
            cv2.putText(frame, "Face Detected",
                        (w - 180, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        else:
            cv2.putText(frame, "No Face Detected",
                        (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        cv2.putText(frame, "Press Q to quit",
                    (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        cv2.namedWindow("SANKET - MediaPipe Face Mesh", cv2.WINDOW_NORMAL)
        cv2.imshow("SANKET - MediaPipe Face Mesh", frame)

        # Click on the window then press Q to quit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
print("Done!")