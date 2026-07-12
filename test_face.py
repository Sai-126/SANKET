import cv2
import time

# Load OpenCV's built-in face detector
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)
eye_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_eye.xml"
)

print("Opening camera... please wait")
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

# Set camera properties
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 30)

# Warmup — read and discard first 10 frames
print("Warming up camera...")
for i in range(10):
    cap.read()
    time.sleep(0.1)

print("Camera ready!")
print("Press Q to quit\n")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret or frame is None:
        print("Frame empty, retrying...")
        time.sleep(0.1)
        continue

    # Check if frame is black
    if frame.mean() < 5:
        cv2.putText(frame, "Camera warming up...",
                   (10, 40), cv2.FONT_HERSHEY_SIMPLEX,
                   0.8, (255, 255, 255), 2)
        cv2.imshow("SANKET - Face Detection", frame)
        cv2.waitKey(100)
        continue

    # Flip like a mirror
    frame = cv2.flip(frame, 1)
    gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    h, w  = frame.shape[:2]

    # Improve contrast for better detection
    gray = cv2.equalizeHist(gray)

    # Detect face
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor  = 1.1,
        minNeighbors = 4,
        minSize      = (60, 60)
    )

    if len(faces) > 0:
        for (x, y, fw, fh) in faces:
            cv2.rectangle(frame, (x, y),
                         (x+fw, y+fh), (0, 255, 0), 2)
            cv2.putText(frame, "FACE",
                       (x, y-10),
                       cv2.FONT_HERSHEY_SIMPLEX,
                       0.6, (0, 255, 0), 2)

            # Eyes
            face_gray  = gray[y:y+fh, x:x+fw]
            face_color = frame[y:y+fh, x:x+fw]
            eyes = eye_cascade.detectMultiScale(face_gray)
            for (ex, ey, ew, eh) in eyes:
                cv2.rectangle(face_color,
                             (ex, ey), (ex+ew, ey+eh),
                             (255, 0, 0), 2)

        cv2.putText(frame, "✅ Face Found",
                   (10, 40), cv2.FONT_HERSHEY_SIMPLEX,
                   0.8, (0, 255, 0), 2)
    else:
        cv2.putText(frame, "❌ No Face Detected",
                   (10, 40), cv2.FONT_HERSHEY_SIMPLEX,
                   0.8, (0, 0, 255), 2)

    cv2.putText(frame, f"Faces: {len(faces)}",
               (10, 75), cv2.FONT_HERSHEY_SIMPLEX,
               0.7, (255, 255, 0), 2)
    cv2.putText(frame, "Press Q to quit",
               (10, h-20), cv2.FONT_HERSHEY_SIMPLEX,
               0.5, (200, 200, 200), 1)

    cv2.imshow("SANKET - Face Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("Done!")