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
# CHECK MODEL
# ============================================================

if not os.path.exists(MODEL_PATH):

    print("ERROR: Face Landmarker model not found.")

    print("Expected location:")
    print(MODEL_PATH)

    exit()


# ============================================================
# MEDIAPIPE TASKS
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
# FACE LANDMARKER CONFIGURATION
# ============================================================

options = FaceLandmarkerOptions(

    base_options=BaseOptions(
        model_asset_path=MODEL_PATH
    ),

    running_mode=VisionRunningMode.VIDEO,

    num_faces=5,

    min_face_detection_confidence=0.5,

    min_face_presence_confidence=0.5,

    min_tracking_confidence=0.5,

    output_face_blendshapes=True,

    output_facial_transformation_matrixes=True
)


# ============================================================
# CREATE FACE LANDMARKER
# ============================================================

landmarker = FaceLandmarker.create_from_options(
    options
)


# ============================================================
# CAMERA
# ============================================================

camera = cv2.VideoCapture(0)

if not camera.isOpened():

    print("ERROR: Cannot open camera.")

    exit()


print("Face Landmarker started.")
print("Press Q to exit.")


# ============================================================
# VIDEO LOOP
# ============================================================

frame_timestamp = 0


while True:

    success, frame = camera.read()

    if not success:

        print("Failed to capture frame.")

        break


    # Mirror camera
    frame = cv2.flip(frame, 1)


    # --------------------------------------------------------
    # Convert OpenCV BGR → RGB
    # --------------------------------------------------------

    rgb_frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )


    # --------------------------------------------------------
    # Convert to MediaPipe Image
    # --------------------------------------------------------

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_frame
    )


    # --------------------------------------------------------
    # Timestamp
    # --------------------------------------------------------

    frame_timestamp += 33


    # --------------------------------------------------------
    # Detect landmarks
    # --------------------------------------------------------

    results = landmarker.detect_for_video(
        mp_image,
        frame_timestamp
    )


    # ========================================================
    # PROCESS DETECTED FACES
    # ========================================================

    if results.face_landmarks:

        for face_index, face_landmarks in enumerate(
            results.face_landmarks
        ):

            print(
                f"Face {face_index + 1}: "
                f"{len(face_landmarks)} landmarks"
            )


            # ------------------------------------------------
            # Draw landmark points
            # ------------------------------------------------

            h, w, _ = frame.shape

            for landmark in face_landmarks:

                x = int(
                    landmark.x * w
                )

                y = int(
                    landmark.y * h
                )

                if (
                    0 <= x < w
                    and
                    0 <= y < h
                ):

                    cv2.circle(
                        frame,
                        (x, y),
                        1,
                        (0, 255, 0),
                        -1
                    )


        # ----------------------------------------------------
        # Display detection status
        # ----------------------------------------------------

        cv2.putText(
            frame,
            f"Faces Detected: {len(results.face_landmarks)}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )


    else:

        cv2.putText(
            frame,
            "No Face Detected",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2
        )


    # ========================================================
    # SHOW CAMERA
    # ========================================================

    cv2.imshow(
        "VisionTrack - Face Landmarks",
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

print("Face Landmarker stopped.")
