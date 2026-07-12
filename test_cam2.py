import cv2

# Try different camera indexes
for index in [0, 1, 2]:
    print(f"Trying camera index {index}...")
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)  # CAP_DSHOW = DirectShow (better for Windows)
    
    if cap.isOpened():
        ret, frame = cap.read()
        if ret:
            print(f"✅ Camera {index} works!")
            cv2.imshow(f"Camera {index}", frame)
            cv2.waitKey(2000)  # show for 2 seconds
            cv2.destroyAllWindows()
        else:
            print(f"❌ Camera {index} opened but can't read")
        cap.release()
    else:
        print(f"❌ Camera {index} not found")

print("Done testing!")