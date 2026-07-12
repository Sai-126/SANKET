import cv2

print("Opening webcam...")
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("❌ Webcam not found!")
else:
    print("✅ Webcam found! You should see a window open.")
    print("Press Q to close it.")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("❌ Cannot read from webcam")
        break

    cv2.imshow("SANKET - Webcam Test", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("Webcam closed.")