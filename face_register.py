import cv2
import os
import json
import numpy as np

# ============================================================
# EduVerify - Face Registration
# ============================================================

DETECTOR_MODEL = "face_models/face_detection_yunet_2023mar.onnx"
RECOGNIZER_MODEL = "face_models/face_recognition_sface_2021dec.onnx"

SAVE_FOLDER = "face_data"

os.makedirs(SAVE_FOLDER, exist_ok=True)

# ------------------------------------------------------------
# Check models
# ------------------------------------------------------------

if not os.path.exists(DETECTOR_MODEL):
    print("ERROR: YuNet model not found.")
    exit()

if not os.path.exists(RECOGNIZER_MODEL):
    print("ERROR: SFace model not found.")
    exit()

# ------------------------------------------------------------
# Student details
# ------------------------------------------------------------

print("\n======================================")
print("       EDUVERIFY FACE REGISTRATION")
print("======================================\n")

reg_no = input("Enter student registration number: ").strip()
name = input("Enter student name: ").strip()

if not reg_no or not name:
    print("Registration number and name are required.")
    exit()

# Create safe filename
safe_reg = (
    reg_no
    .replace("/", "_")
    .replace("\\", "_")
    .replace(" ", "_")
)

save_file = os.path.join(
    SAVE_FOLDER,
    safe_reg + ".json"
)

# ------------------------------------------------------------
# Create detector and recognizer
# ------------------------------------------------------------

detector = cv2.FaceDetectorYN.create(
    DETECTOR_MODEL,
    "",
    (320, 320),
    0.6,
    0.3,
    5000
)

recognizer = cv2.FaceRecognizerSF.create(
    RECOGNIZER_MODEL,
    ""
)

# ------------------------------------------------------------
# Camera
# ------------------------------------------------------------

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Camera 0 failed. Trying camera 1...")
    cap = cv2.VideoCapture(1)

if not cap.isOpened():
    print("ERROR: Camera could not be opened.")
    exit()

print("\nCamera started.")
print("Look directly at the camera.")
print("Move your head slightly during capture.")
print("Press Q to cancel.\n")

features = []

TARGET_SAMPLES = 5

while len(features) < TARGET_SAMPLES:

    ret, frame = cap.read()

    if not ret:
        continue

    frame = cv2.flip(frame, 1)

    height, width = frame.shape[:2]

    detector.setInputSize((width, height))

    _, faces = detector.detect(frame)

    if faces is not None and len(faces) > 0:

        # Use the largest detected face
        face = max(
            faces,
            key=lambda f: f[2] * f[3]
        )

        x, y, w, h = face[:4].astype(int)

        # Draw box
        cv2.rectangle(
            frame,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            3
        )

        # Align face for SFace
        aligned = recognizer.alignCrop(
            frame,
            face
        )

        # Extract face feature
        feature = recognizer.feature(
            aligned
        )

        # Save sample when SPACE is pressed
        cv2.putText(
            frame,
            f"Samples: {len(features)}/{TARGET_SAMPLES}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            "Press SPACE to capture",
            (20, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        if cv2.waitKey(1) & 0xFF == 32:

            features.append(
                feature.flatten().tolist()
            )

            print(
                f"Face sample {len(features)}/{TARGET_SAMPLES} captured."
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

        cv2.putText(
            frame,
            "Show your face clearly",
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2
        )

        cv2.waitKey(1)

    cv2.imshow(
        "EduVerify - Register Face",
        frame
    )

    # Q = cancel
    if cv2.waitKey(1) & 0xFF == ord("q"):
        print("Registration cancelled.")
        cap.release()
        cv2.destroyAllWindows()
        exit()

cap.release()
cv2.destroyAllWindows()

# ------------------------------------------------------------
# Average the captured features
# ------------------------------------------------------------

feature_array = np.array(features, dtype=np.float32)

average_feature = np.mean(
    feature_array,
    axis=0
)

# Normalize
norm = np.linalg.norm(average_feature)

if norm > 0:
    average_feature = average_feature / norm

# ------------------------------------------------------------
# Save
# ------------------------------------------------------------

data = {
    "registration_number": reg_no,
    "name": name,
    "feature": average_feature.tolist()
}

with open(save_file, "w", encoding="utf-8") as f:
    json.dump(data, f)

print("\n======================================")
print("FACE REGISTRATION SUCCESSFUL ✅")
print("======================================")
print(f"Name: {name}")
print(f"Registration: {reg_no}")
print(f"Saved: {save_file}")
print("======================================")