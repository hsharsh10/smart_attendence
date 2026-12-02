import cv2
import mediapipe as mp
import os
import numpy as np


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


# ============================================================
# 3D FACE MODEL POINTS
# ============================================================

# Approximate 3D coordinates of facial features.
#
# Coordinate system:
#
# X = left / right
# Y = up / down
# Z = depth

model_points = np.array([
    
    (0.0, 0.0, 0.0),          # Nose tip
    (0.0, -330.0, -65.0),     # Chin
    (-225.0, 170.0, -135.0),  # Left eye
    (225.0, 170.0, -135.0),   # Right eye
    (-150.0, -150.0, -125.0), # Left mouth
    (150.0, -150.0, -125.0)   # Right mouth

], dtype=np.float64)


# ============================================================
# CAMERA MATRIX
# ============================================================

# We'll estimate the camera parameters from the webcam frame.

focal_length = 1.0

center = (0, 0)

camera_matrix = None

dist_coeffs = np.zeros(
    (4, 1)
)


# ============================================================
# MEDIAPIPE LANDMARK INDICES
# ============================================================

NOSE = 1
CHIN = 152
LEFT_EYE = 33
RIGHT_EYE = 263
LEFT_MOUTH = 61
RIGHT_MOUTH = 291


# ============================================================
# CAMERA LOOP
# ============================================================

timestamp = 0


while True:

    success, frame = camera.read()

    if not success:

        print("Failed to capture frame.")

        break


    # Mirror image
    frame = cv2.flip(
        frame,
        1
    )


    height, width, _ = frame.shape


    # --------------------------------------------------------
    # Create camera matrix
    # --------------------------------------------------------

    focal_length = width

    center = (
        width / 2,
        height / 2
    )

    camera_matrix = np.array([

        [
            focal_length,
            0,
            center[0]
        ],

        [
            0,
            focal_length,
            center[1]
        ],

        [
            0,
            0,
            1
        ]

    ], dtype=np.float64)


    # --------------------------------------------------------
    # BGR → RGB
    # --------------------------------------------------------

    rgb_frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )


    # --------------------------------------------------------
    # MediaPipe Image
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


            # ------------------------------------------------
            # Get 2D facial points
            # ------------------------------------------------

            image_points = np.array([

                (
                    landmarks[NOSE].x * width,
                    landmarks[NOSE].y * height
                ),

                (
                    landmarks[CHIN].x * width,
                    landmarks[CHIN].y * height
                ),

                (
                    landmarks[LEFT_EYE].x * width,
                    landmarks[LEFT_EYE].y * height
                ),

                (
                    landmarks[RIGHT_EYE].x * width,
                    landmarks[RIGHT_EYE].y * height
                ),

                (
                    landmarks[LEFT_MOUTH].x * width,
                    landmarks[LEFT_MOUTH].y * height
                ),

                (
                    landmarks[RIGHT_MOUTH].x * width,
                    landmarks[RIGHT_MOUTH].y * height
                )

            ], dtype=np.float64)


            # ------------------------------------------------
            # Solve head pose
            # ------------------------------------------------

            success, rotation_vector, translation_vector = (
                cv2.solvePnP(
                    model_points,
                    image_points,
                    camera_matrix,
                    dist_coeffs,
                    flags=cv2.SOLVEPNP_ITERATIVE
                )
            )


            if not success:
                continue


            # ------------------------------------------------
            # Rotation vector → Rotation matrix
            # ------------------------------------------------

            rotation_matrix, _ = cv2.Rodrigues(
                rotation_vector
            )


            # ------------------------------------------------
            # Calculate Euler angles
            # ------------------------------------------------

            angles = cv2.RQDecomp3x3(
                rotation_matrix
            )

            pitch = -angles[0][0]
            yaw = -angles[0][1]
            roll = angles[0][2]


            # ------------------------------------------------
            # Determine direction
            # ------------------------------------------------

            if yaw < -15:

                direction = "LOOKING LEFT"

            elif yaw > 15:

                direction = "LOOKING RIGHT"

            elif pitch < -15:

                direction = "LOOKING UP"

            elif pitch > 15:

                direction = "LOOKING DOWN"

            else:

                direction = "LOOKING FORWARD"


            # ------------------------------------------------
            # Color
            # ------------------------------------------------

            if direction == "LOOKING FORWARD":

                color = (
                    0,
                    255,
                    0
                )

            else:

                color = (
                    0,
                    165,
                    255
                )


            # ------------------------------------------------
            # Display Face Number
            # ------------------------------------------------

            cv2.putText(

                frame,

                f"Face {face_index + 1}",

                (20, 40 + face_index * 110),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.7,

                (255, 255, 255),

                2

            )


            # ------------------------------------------------
            # Display YAW
            # ------------------------------------------------

            cv2.putText(

                frame,

                f"Yaw: {yaw:.1f}",

                (20, 70 + face_index * 110),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.65,

                color,

                2

            )


            # ------------------------------------------------
            # Display PITCH
            # ------------------------------------------------

            cv2.putText(

                frame,

                f"Pitch: {pitch:.1f}",

                (20, 95 + face_index * 110),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.65,

                color,

                2

            )


            # ------------------------------------------------
            # Display direction
            # ------------------------------------------------

            cv2.putText(

                frame,

                direction,

                (20, 125 + face_index * 110),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.65,

                color,

                2

            )


    # ========================================================
    # DISPLAY
    # ========================================================

    cv2.imshow(

        "VisionTrack - Head Pose",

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

print("Head pose analysis stopped.")
