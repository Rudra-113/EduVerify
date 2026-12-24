import cv2
import os
import json
import numpy as np

# --------------------------------------------------
# SETTINGS
# --------------------------------------------------

FACE_DATA_FOLDER = "face_data"
THRESHOLD = 0.55

# --------------------------------------------------
# LOAD FACE RECOGNITION MODEL
# --------------------------------------------------

MODEL_PATH = os.path.join(
    "face_models",
    "face_recognition_sface_2021dec.onnx"
)

if not os.path.exists(MODEL_PATH):
    print("ERROR: Face recognition model not found.")
    print(MODEL_PATH)
    exit()

recognizer = cv2.FaceRecognizerSF.create(
    MODEL_PATH,
    ""
)

print("Face recognition model loaded.")


# --------------------------------------------------
# LOAD REGISTERED FACES
# --------------------------------------------------

registered_faces = []

if not os.path.exists(FACE_DATA_FOLDER):
    print("ERROR: face_data folder not found.")
    exit()

for filename in os.listdir(FACE_DATA_FOLDER):

    if not filename.endswith(".json"):
        continue

    filepath = os.path.join(FACE_DATA_FOLDER, filename)

    try:
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)

        feature = np.array(
            data["feature"],
            dtype=np.float32
        )

        registered_faces.append({
    "name": data["name"],
    "registration": data.get("reg_no", data.get("registration", "")),
    "feature": feature
})
        

        print(
            f"Loaded: {data['name']} "
            f"({data['reg_no']})"
        )

    except Exception as e:
        print(f"Could not load {filename}: {e}")


if len(registered_faces) == 0:
    print("ERROR: No registered faces found.")
    exit()

print(
    f"\nTotal registered faces: "
    f"{len(registered_faces)}"
)


# --------------------------------------------------
# LOAD FACE DETECTION MODEL
# --------------------------------------------------

DETECTOR_PATH = os.path.join(
    "face_models",
    "face_detection_yunet_2023mar.onnx"
)

if not os.path.exists(DETECTOR_PATH):
    print("ERROR: Face detection model not found.")
    print(DETECTOR_PATH)
    exit()

detector = cv2.FaceDetectorYN.create(
    DETECTOR_PATH,
    "",
    (320, 320),
    0.7,
    0.3,
    5000
)

print("Face detector loaded.")


# --------------------------------------------------
# OPEN CAMERA
# --------------------------------------------------

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("ERROR: Camera could not be opened.")
    exit()

print("Camera opened successfully.")
print("\nFACE RECOGNITION STARTED")
print("Look at the camera.")
print("Press Q to quit.\n")


# --------------------------------------------------
# RECOGNITION LOOP
# --------------------------------------------------

while True:

    success, frame = camera.read()

    if not success:
        print("Could not read camera.")
        break

    height, width = frame.shape[:2]

    detector.setInputSize((width, height))

    _, faces = detector.detect(frame)

    if faces is not None:

        for face in faces:

            # Face bounding box
            x, y, w, h = face[:4].astype(int)

            # Extract aligned face
            aligned_face = recognizer.alignCrop(
                frame,
                face
            )

            # Generate face feature
            feature = recognizer.feature(
                aligned_face
            )

            best_name = "UNKNOWN"
            best_registration = ""
            best_score = -1

            # Compare with every registered student
            for student in registered_faces:

                score = recognizer.match(
                    feature,
                    student["feature"],
                    cv2.FaceRecognizerSF_FR_COSINE
                )

                if score > best_score:

                    best_score = score
                    best_name = student["name"]
                    best_registration = student["registration"]

            # --------------------------------------------------
            # MATCH RESULT
            # --------------------------------------------------

            if best_score >= THRESHOLD:

                label = (
                    f"{best_name} "
                    f"({best_score:.2f})"
                )

                status = "MATCH"

                print(
                    f"MATCH: {best_name} | "
                    f"{best_registration} | "
                    f"Score: {best_score:.3f}"
                )

            else:

                label = (
                    f"UNKNOWN "
                    f"({best_score:.2f})"
                )

                status = "UNKNOWN"

            # Draw rectangle
            cv2.rectangle(
                frame,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                2
            )

            # Draw result
            cv2.putText(
                frame,
                label,
                (x, max(y - 10, 30)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

    # Show camera
    cv2.imshow(
        "Student Face Recognition",
        frame
    )

    # Q = quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


# --------------------------------------------------
# CLEANUP
# --------------------------------------------------

camera.release()
cv2.destroyAllWindows()

print("\nFace recognition stopped.")