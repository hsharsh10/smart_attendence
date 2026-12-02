import cv2
import mediapipe as mp
import os
import math


# ============================================================
# PROJECT PATH
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "face_landmarker.task"
)


# ============================================================
# MEDIAPIPE
# ============================================================

BaseOptions = mp.tasks.BaseOptions

VisionRunningMode = (
    mp.tasks.vision.RunningMode
)

FaceLandmarker = (
    mp.tasks.vision.FaceLandmarker
)

FaceLandmarkerOptions = (
    mp.tasks.vision.FaceLandmarkerOptions
)


# ============================================================
# FACE LANDMARKER
# ============================================================

options = FaceLandmarkerOptions(

    base_options=BaseOptions(
        model_asset_path=MODEL_PATH
    ),

    running_mode=VisionRunningMode.VIDEO,

    num_faces=5,

    min_face_detection_confidence=0.5,

    min_face_presence_confidence=0.5,

    min_tracking_confidence=0.5
)


landmarker = FaceLandmarker.create_from_options(
    options
)


# ============================================================
# DISTANCE FUNCTION
# ============================================================

def distance(p1, p2):

    return math.sqrt(

        (p1.x - p2.x) ** 2
        +
        (p1.y - p2.y) ** 2

    )


# ============================================================
# EAR FUNCTION
# ============================================================

def calculate_ear(landmarks):

    # --------------------------------------------------------
    # LEFT EYE
    # --------------------------------------------------------

    left_horizontal = distance(
        landmarks[33],
        landmarks[133]
    )

    left_vertical_1 = distance(
        landmarks[159],
        landmarks[145]
    )

    left_vertical_2 = distance(
        landmarks[158],
        landmarks[153]
    )

    left_ear = (
        left_vertical_1 +
        left_vertical_2
    ) / (
        2 * left_horizontal
    )


    # --------------------------------------------------------
    # RIGHT EYE
    # --------------------------------------------------------

    right_horizontal = distance(
        landmarks[362],
        landmarks[263]
    )

    right_vertical_1 = distance(
        landmarks[386],
        landmarks[374]
    )

    right_vertical_2 = distance(
        landmarks[385],
        landmarks[380]
    )

    right_ear = (
        right_vertical_1 +
        right_vertical_2
    ) / (
        2 * right_horizontal
    )


    # --------------------------------------------------------
    # BOTH EYES
    # --------------------------------------------------------

    ear = (
        left_ear +
        right_ear
    ) / 2


    return ear


# ============================================================
# CAMERA
# ============================================================

camera = cv2.VideoCapture(0)

if not camera.isOpened():

    print("ERROR: Camera cannot be opened.")

    exit()


print("Eye analysis started.")
print("Press Q to exit.")


# ============================================================
# VIDEO LOOP
# ============================================================

timestamp = 0


while True:

    success, frame = camera.read()

    if not success:
        break


    frame = cv2.flip(
        frame,
        1
    )


    # --------------------------------------------------------
    # BGR → RGB
    # --------------------------------------------------------

    rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )


    # --------------------------------------------------------
    # MediaPipe Image
    # --------------------------------------------------------

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )


    timestamp += 33


    # --------------------------------------------------------
    # Detect faces
    # --------------------------------------------------------

    results = landmarker.detect_for_video(
        mp_image,
        timestamp
    )


    # ========================================================
    # PROCESS FACES
    # ========================================================

    if results.face_landmarks:

        for face_index, landmarks in enumerate(
            results.face_landmarks
        ):


            # ------------------------------------------------
            # Calculate EAR
            # ------------------------------------------------

            ear = calculate_ear(
                landmarks
            )


            # ------------------------------------------------
            # Eye state
            # ------------------------------------------------

            if ear > 0.20:

                eye_state = "OPEN"

                color = (
                    0,
                    255,
                    0
                )

            else:

                eye_state = "CLOSED"

                color = (
                    0,
                    0,
                    255
                )


            # ------------------------------------------------
            # Display
            # ------------------------------------------------

            y_position = (
                40 +
                face_index * 80
            )


            cv2.putText(

                frame,

                f"Face {face_index + 1}",

                (20, y_position),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.7,

                (255, 255, 255),

                2

            )


            cv2.putText(

                frame,

                f"EAR: {ear:.3f}",

                (20, y_position + 30),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.7,

                color,

                2

            )


            cv2.putText(

                frame,

                f"Eyes: {eye_state}",

                (20, y_position + 60),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.7,

                color,

                2

            )


    # ========================================================
    # DISPLAY
    # ========================================================

    cv2.imshow(

        "VisionTrack - Eye Analysis",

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

landmarker.close()
