import cv2
import os

print("Starting EduVerify Face Detection Test...")

# Model location
MODEL_PATH = "face_models/face_detection_yunet_2023mar.onnx"

# Check model
if not os.path.exists(MODEL_PATH):
    print("ERROR: Face detection model not found!")
    print("Expected:")
    print(os.path.abspath(MODEL_PATH))
    input("Press Enter to exit...")
    exit()

print("Face detection model found.")

# Create YuNet detector
detector = cv2.FaceDetectorYN.create(
    MODEL_PATH,
    "",
    (320, 320),
    0.6,
    0.3,
    5000
)

print("Face detector loaded.")

# Open laptop camera
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ERROR: Camera could not be opened.")
    print("Trying camera 1...")

    cap = cv2.VideoCapture(1)

if not cap.isOpened():
    print("ERROR: No camera available.")
    input("Press Enter to exit...")
    exit()

print("Camera opened successfully!")
print("Put your face in front of the camera.")
print("Press Q to close the camera.")

while True:

    ret, frame = cap.read()

    if not ret:
        print("ERROR: Could not read camera frame.")
        break

    # Flip image like a mirror
    frame = cv2.flip(frame, 1)

    height, width = frame.shape[:2]

    # Tell detector the current image size
    detector.setInputSize((width, height))

    # Detect faces
    _, faces = detector.detect(frame)

    if faces is not None:

        for face in faces:

            # Face bounding box
            x, y, w, h = face[:4].astype(int)

            # Draw green rectangle
            cv2.rectangle(
                frame,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                3
            )

            # Face confidence
            confidence = face[-1]

            cv2.putText(
                frame,
                f"FACE DETECTED {confidence:.2f}",
                (x, max(y - 10, 30)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

    else:

        cv2.putText(
            frame,
            "NO FACE DETECTED",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            2
        )

    # Display
    cv2.imshow(
        "EduVerify - Face Detection Test",
        frame
    )

    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()

print("Face detection test closed.")