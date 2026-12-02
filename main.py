import cv2
import os
import sys
import time


# ============================================================
# PROJECT PATH
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

if BASE_DIR not in sys.path:
    sys.path.append(BASE_DIR)


# ============================================================
# DATABASE
# ============================================================

from database.database import (
    create_database,
    mark_attendance,
    update_attention,
    save_attention
)


# ============================================================
# ATTENTION ENGINE
# ============================================================

from attention.engine import AttentionEngine


# ============================================================
# INITIALIZE DATABASE
# ============================================================

create_database()


# ============================================================
# FACE RECOGNITION MODEL
# ============================================================

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "face_model.yml"
)


if not os.path.exists(MODEL_PATH):

    print("ERROR: Face recognition model not found.")

    print(MODEL_PATH)

    print("\nRun train_model.py first.")

    sys.exit()


recognizer = cv2.face.LBPHFaceRecognizer_create()

recognizer.read(MODEL_PATH)

print("Face recognition model loaded.")


# ============================================================
# FACE DETECTOR
# ============================================================

CASCADE_PATH = os.path.join(
    BASE_DIR,
    "models",
    "haarcascade_frontalface_default.xml"
)


if not os.path.exists(CASCADE_PATH):

    print("ERROR: Haar Cascade file not found.")

    print("Expected location:")
    print(CASCADE_PATH)

    sys.exit()


face_detector = cv2.CascadeClassifier(
    CASCADE_PATH
)


if face_detector.empty():

    print("ERROR: Face detector could not be loaded.")

    print("Cascade path:")
    print(CASCADE_PATH)

    sys.exit()


print("Face detector loaded successfully.")

if face_detector.empty():

    print("ERROR: Face detector could not be loaded.")

    sys.exit()


print("Face detector loaded.")


import json

LABELS_PATH = os.path.join(
    BASE_DIR,
    "models",
    "labels.json"
)


if not os.path.exists(LABELS_PATH):

    print("ERROR: Labels file not found.")

    print(LABELS_PATH)

    print("\nRun train_model.py first.")

    sys.exit()


with open(LABELS_PATH, "r") as f:
    labels_raw = json.load(f)

# JSON keys are strings, convert to int
labels = {
    int(k): v
    for k, v in labels_raw.items()
}

print(f"Student labels loaded: {labels}")


# ============================================================
# ATTENTION ENGINE
# ============================================================

attention_engine = AttentionEngine()


# ============================================================
# CAMERA
# ============================================================

# camera = PHONE_CAMERA_URL = "http://10.136.36.185:8080/video"  # Replace with your phone camera URL


camera = cv2.VideoCapture(0)
success, test_frame = camera.read()



if not camera.isOpened():

    print("ERROR: Cannot open camera.")

    sys.exit()


print("Camera started.")
print("Press Q to exit.")



# ============================================================
# ATTENTION HISTORY TIMER
# ============================================================

last_attention_save = {}

ATTENTION_SAVE_INTERVAL = 5
# ============================================================
# MAIN LOOP
# ============================================================

while True:

    # --------------------------------------------------------
    # Capture frame
    # --------------------------------------------------------

    success, frame = camera.read()


    if not success:

        print("ERROR: Could not read frame.")

        break


    # --------------------------------------------------------
    # Mirror camera
    # --------------------------------------------------------

    frame = cv2.flip(
        frame,
        1
    )


    # --------------------------------------------------------
    # Grayscale for LBPH
    # --------------------------------------------------------

    gray = cv2.cvtColor(

        frame,

        cv2.COLOR_BGR2GRAY

    )


    # ========================================================
    # FACE DETECTION
    # ========================================================

    faces = face_detector.detectMultiScale(

        gray,

        scaleFactor=1.1,

        minNeighbors=5,

        minSize=(50, 50)

    )


    # ========================================================
    # ATTENTION ANALYSIS
    # ========================================================

    attention_results = attention_engine.process(
        frame
    )


    # ========================================================
    # PROCESS EACH RECOGNIZED FACE
    # ========================================================

    for (x, y, w, h) in faces:


        # ----------------------------------------------------
        # Crop face
        # ----------------------------------------------------

        face = gray[

            y:y + h,

            x:x + w

        ]

        face_resized = cv2.resize(face, (200, 200))


        # ----------------------------------------------------
        # Recognize
        # ----------------------------------------------------

        label, confidence = recognizer.predict(
            face_resized
        )


        # ----------------------------------------------------
        # Known person
        # ----------------------------------------------------

        if confidence < 70:

            name = labels.get(

                label,

                "Unknown"

            )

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

                attendance_status = "PRESENT"

                print(
                    f"[ATTENDANCE] "
                    f"{name} marked Present."
                )

            else:

                attendance_status = "PRESENT"


        # ----------------------------------------------------
        # Unknown
        # ----------------------------------------------------

        else:

            name = "Unknown"

            color = (
                0,
                0,
                255
            )

            attendance_status = "NOT REGISTERED"


        # ====================================================
        # FIND ATTENTION FOR THIS FACE
        # ====================================================

        attention_data = (
            attention_engine.match_face(
                x,
                y,
                w,
                h,
                attention_results
            )
        )


        if attention_data is not None:

            attention_score = attention_data[
                "score"
            ]

            attention_status = attention_data[
                "status"
            ]

        else:

            attention_score = 0

            attention_status = "NO DATA"


                # ====================================================
        # SAVE ATTENTION
        # ====================================================

        if name != "Unknown":

            # ------------------------------------------------
            # Update the latest attention value
            # ------------------------------------------------

            update_attention(
                name,
                attention_score,
                attention_status
            )

            # ------------------------------------------------
            # Save attention history every 5 seconds
            # ------------------------------------------------

            current_time = time.time()

            if name not in last_attention_save:
                last_attention_save[name] = 0

            if (
                current_time
                - last_attention_save[name]
                >= ATTENTION_SAVE_INTERVAL
            ):

                save_attention(
                    name,
                    attention_score,
                    attention_status
                )

                last_attention_save[name] = current_time

                print(
                    f"[ATTENTION] "
                    f"{name}: "
                    f"{attention_score:.1f}% "
                    f"| {attention_status}"
                )

        # ====================================================
        # FACE BOX
        # ====================================================

        cv2.rectangle(

            frame,

            (x, y),

            (x + w, y + h),

            color,

            2

        )


        # ====================================================
        # NAME
        # ====================================================

        cv2.putText(

            frame,

            name,

            (x, y - 35),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.8,

            color,

            2

        )


        # ====================================================
        # ATTENDANCE
        # ====================================================

        cv2.putText(

            frame,

            f"Attendance: {attendance_status}",

            (x, y + h + 25),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.55,

            color,

            2

        )


        # ====================================================
        # ATTENTION
        # ====================================================

        cv2.putText(

            frame,

            f"Attention: {attention_score:.1f}%",

            (x, y + h + 50),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.55,

            color,

            2

        )


        # ====================================================
        # ATTENTION STATUS
        # ====================================================

        cv2.putText(

            frame,

            attention_status,

            (x, y + h + 75),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.55,

            color,

            2

        )


    # ========================================================
    # DISPLAY
    # ========================================================

    cv2.imshow(

        "VisionTrack",

        frame

    )


    # ========================================================
    # EXIT
    # ========================================================

    if cv2.waitKey(1) & 0xFF == ord("q"):

        break


# ============================================================
# CLEANUP
# ============================================================

camera.release()

cv2.destroyAllWindows()

attention_engine.close()

print("VisionTrack stopped.")
