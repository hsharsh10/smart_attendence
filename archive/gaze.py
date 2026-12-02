import cv2
import mediapipe as mp
import os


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
# CAMERA
# ============================================================

camera = cv2.VideoCapture(0)

if not camera.isOpened():

    print("ERROR: Camera cannot be opened.")

    exit()


print("Gaze estimation started.")
print("Press Q to exit.")


# ============================================================
# LANDMARKS
# ============================================================

# Left eye
LEFT_IRIS = 468
LEFT_EYE_LEFT = 33
LEFT_EYE_RIGHT = 133

# Right eye
RIGHT_IRIS = 473
RIGHT_EYE_LEFT = 362
RIGHT_EYE_RIGHT = 263


# ============================================================
# TIMESTAMP
# ============================================================

timestamp = 0


# ============================================================
# MAIN LOOP
# ============================================================

while True:

    success, frame = camera.read()

    if not success:

        break


    frame = cv2.flip(
        frame,
        1
    )


    height, width, _ = frame.shape


    # --------------------------------------------------------
    # BGR → RGB
    # --------------------------------------------------------

    rgb_frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )


    # --------------------------------------------------------
    # MediaPipe image
    # --------------------------------------------------------

    mp_image = mp.Image(

        image_format=mp.ImageFormat.SRGB,

        data=rgb_frame

    )


    timestamp += 33


    # --------------------------------------------------------
    # Detect face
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


            # =================================================
            # LEFT IRIS
            # =================================================

            iris_left = landmarks[LEFT_IRIS]

            eye_left = landmarks[LEFT_EYE_LEFT]

            eye_right = landmarks[LEFT_EYE_RIGHT]


            # Normalized iris position
            left_ratio = (

                iris_left.x - eye_left.x

            ) / (

                eye_right.x - eye_left.x

            )


            # =================================================
            # RIGHT IRIS
            # =================================================

            iris_right = landmarks[RIGHT_IRIS]

            eye_left_r = landmarks[RIGHT_EYE_LEFT]

            eye_right_r = landmarks[RIGHT_EYE_RIGHT]


            right_ratio = (

                iris_right.x - eye_left_r.x

            ) / (

                eye_right_r.x - eye_left_r.x

            )


            # =================================================
            # AVERAGE
            # =================================================

            gaze_ratio = (

                left_ratio +

                right_ratio

            ) / 2


            # =================================================
            # CLASSIFY GAZE
            # =================================================

            if gaze_ratio < 0.35:

                gaze = "LOOKING LEFT"

                color = (
                    0,
                    165,
                    255
                )


            elif gaze_ratio > 0.65:

                gaze = "LOOKING RIGHT"

                color = (
                    0,
                    165,
                    255
                )


            else:

                gaze = "LOOKING CENTER"

                color = (
                    0,
                    255,
                    0
                )


            # =================================================
            # DRAW IRIS
            # =================================================

            iris_x = int(
                iris_left.x * width
            )

            iris_y = int(
                iris_left.y * height
            )


            cv2.circle(

                frame,

                (
                    iris_x,
                    iris_y
                ),

                4,

                (
                    255,
                    0,
                    255
                ),

                -1

            )


            iris_x = int(
                iris_right.x * width
            )

            iris_y = int(
                iris_right.y * height
            )


            cv2.circle(

                frame,

                (
                    iris_x,
                    iris_y
                ),

                4,

                (
                    255,
                    0,
                    255
                ),

                -1

            )


            # =================================================
            # DISPLAY
            # =================================================

            y = 40 + face_index * 70


            cv2.putText(

                frame,

                f"Face {face_index + 1}",

                (20, y),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.7,

                (255, 255, 255),

                2

            )


            cv2.putText(

                frame,

                f"Gaze: {gaze}",

                (20, y + 30),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.65,

                color,

                2

            )


            cv2.putText(

                frame,

                f"Ratio: {gaze_ratio:.2f}",

                (20, y + 55),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.6,

                color,

                2

            )


    # ========================================================
    # SHOW
    # ========================================================

    cv2.imshow(

        "VisionTrack - Gaze Analysis",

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

print("Gaze estimation stopped.")
