import sys
import os
import cv2


# ============================================================
# PROJECT PATH
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)


# ============================================================
# ADD PROJECT ROOT TO PYTHON PATH
# ============================================================

if BASE_DIR not in sys.path:

    sys.path.append(BASE_DIR)


# ============================================================
# DATABASE IMPORT
# ============================================================

from database.database import (
    create_database,
    mark_attendance
)


# ============================================================
# INITIALIZE DATABASE
# ============================================================

create_database()


# ============================================================
# MODEL PATH
# ============================================================

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "face_model.yml"
)


# ============================================================
# CHECK MODEL
# ============================================================

if not os.path.exists(MODEL_PATH):

    print("ERROR: Face recognition model not found.")

    print("Expected location:")
    print(MODEL_PATH)

    print("\nPlease run train_model.py first.")

    sys.exit()


# ============================================================
# LOAD FACE RECOGNITION MODEL
# ============================================================

recognizer = cv2.face.LBPHFaceRecognizer_create()

recognizer.read(MODEL_PATH)

print("Face recognition model loaded successfully.")


# ============================================================
# LOAD FACE DETECTOR
# ============================================================

CASCADE_PATH = os.path.join(
    BASE_DIR,
    "models",
    "haarcascade_frontalface_default.xml"
)

face_detector = cv2.CascadeClassifier(CASCADE_PATH)

print("Face detector loaded successfully.")


# ============================================================
# STUDENT LABELS
# ============================================================

import json

LABELS_PATH = os.path.join(
    BASE_DIR,
    "models",
    "labels.json"
)

if not os.path.exists(LABELS_PATH):
    print("ERROR: Labels file not found. Run train_model.py first.")
    sys.exit()

with open(LABELS_PATH, "r") as f:
    labels_raw = json.load(f)

labels = {
    int(k): v
    for k, v in labels_raw.items()
}

print(f"Student labels loaded: {labels}")


# ============================================================
# OPEN CAMERA
# ============================================================

camera = cv2.VideoCapture(0)


if not camera.isOpened():

    print("ERROR: Cannot open camera.")

    sys.exit()


print("Camera started.")

print("Press Q to exit.")


# ============================================================
# MAIN LOOP
# ============================================================

while True:

    # --------------------------------------------------------
    # Capture frame
    # --------------------------------------------------------

    success, frame = camera.read()


    if not success:

        print("ERROR: Failed to capture frame.")

        break


    # --------------------------------------------------------
    # Convert to grayscale
    # --------------------------------------------------------

    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )


    # --------------------------------------------------------
    # Detect faces
    # --------------------------------------------------------

    faces = face_detector.detectMultiScale(

        gray,

        scaleFactor=1.1,

        minNeighbors=5,

        minSize=(50, 50)

    )


    # --------------------------------------------------------
    # Process every detected face
    # --------------------------------------------------------

    for (x, y, w, h) in faces:


        # ----------------------------------------------------
        # Crop face
        # ----------------------------------------------------

        face = gray[
            y:y + h,
            x:x + w
        ]


        # ----------------------------------------------------
        # Predict identity
        # ----------------------------------------------------

        face_resized = cv2.resize(face, (200, 200))

        label, confidence = recognizer.predict(face_resized)


        # ----------------------------------------------------
        # Known person
        # ----------------------------------------------------

        if confidence < 70:


            # Get name safely
            name = labels.get(
                label,
                "Unknown"
            )


            # Green
            color = (
                0,
                255,
                0
            )


            # ------------------------------------------------
            # Mark attendance
            # ------------------------------------------------

            attendance_marked = mark_attendance(
                name
            )


            if attendance_marked:

                status = "Attendance Marked"

                print(
                    f"[ATTENDANCE] {name} marked Present."
                )

            else:

                status = "Already Marked"


        # ----------------------------------------------------
        # Unknown person
        # ----------------------------------------------------

        else:

            name = "Unknown"

            color = (
                0,
                0,
                255
            )

            status = "Unknown Person"


        # ----------------------------------------------------
        # Draw face rectangle
        # ----------------------------------------------------

        cv2.rectangle(

            frame,

            (x, y),

            (x + w, y + h),

            color,

            2

        )


        # ----------------------------------------------------
        # Display name
        # ----------------------------------------------------

        cv2.putText(

            frame,

            name,

            (x, y - 10),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.8,

            color,

            2

        )


        # ----------------------------------------------------
        # Display attendance status
        # ----------------------------------------------------

        cv2.putText(

            frame,

            status,

            (x, y + h + 25),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.6,

            color,

            2

        )


    # ========================================================
    # DISPLAY CAMERA
    # ========================================================

    cv2.imshow(

        "VisionTrack - Face Recognition",

        frame

    )


    # ========================================================
    # EXIT
    # ========================================================

    if cv2.waitKey(1) & 0xFF == ord("q"):

        break


# ============================================================
# RELEASE CAMERA
# ============================================================

camera.release()

cv2.destroyAllWindows()

print("Camera stopped.")
