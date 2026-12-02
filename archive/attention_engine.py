import cv2
import mediapipe as mp
import os
import math
import numpy as np
from collections import deque
import time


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
    print("Expected:")
    print(MODEL_PATH)

    exit()


# ============================================================
# MEDIAPIPE
# ============================================================

BaseOptions = mp.tasks.BaseOptions

RunningMode = mp.tasks.vision.RunningMode

FaceLandmarker = mp.tasks.vision.FaceLandmarker

FaceLandmarkerOptions = (
    mp.tasks.vision.FaceLandmarkerOptions
)


# ============================================================
# MEDIAPIPE OPTIONS
# ============================================================

options = FaceLandmarkerOptions(

    base_options=BaseOptions(
        model_asset_path=MODEL_PATH
    ),

    running_mode=RunningMode.VIDEO,

    # Classroom can contain multiple students
    num_faces=5,

    min_face_detection_confidence=0.5,

    min_face_presence_confidence=0.5,

    min_tracking_confidence=0.5
)


# ============================================================
# CREATE LANDMARKER
# ============================================================

landmarker = FaceLandmarker.create_from_options(
    options
)


# ============================================================
# DISTANCE
# ============================================================

def distance(p1, p2):

    return math.sqrt(

        (p1.x - p2.x) ** 2
        +
        (p1.y - p2.y) ** 2

    )


# ============================================================
# EYE ASPECT RATIO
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


    # Average both eyes

    return (
        left_ear +
        right_ear
    ) / 2


# ============================================================
# GAZE
# ============================================================

def calculate_gaze(landmarks):

    # --------------------------------------------------------
    # LEFT EYE
    # --------------------------------------------------------

    left_iris = landmarks[468]

    left_eye_left = landmarks[33]

    left_eye_right = landmarks[133]

    left_width = (
        left_eye_right.x -
        left_eye_left.x
    )

    if abs(left_width) < 0.0001:

        left_ratio = 0.5

    else:

        left_ratio = (

            left_iris.x -
            left_eye_left.x

        ) / left_width


    # --------------------------------------------------------
    # RIGHT EYE
    # --------------------------------------------------------

    right_iris = landmarks[473]

    right_eye_left = landmarks[362]

    right_eye_right = landmarks[263]

    right_width = (
        right_eye_right.x -
        right_eye_left.x
    )

    if abs(right_width) < 0.0001:

        right_ratio = 0.5

    else:

        right_ratio = (

            right_iris.x -
            right_eye_left.x

        ) / right_width


    # Average

    return (
        left_ratio +
        right_ratio
    ) / 2


# ============================================================
# HEAD POSE
# ============================================================

def calculate_head_pose(
    landmarks,
    width,
    height
):

    # --------------------------------------------------------
    # 3D reference face
    # --------------------------------------------------------

    model_points = np.array([

        (0.0, 0.0, 0.0),

        (0.0, -330.0, -65.0),

        (-225.0, 170.0, -135.0),

        (225.0, 170.0, -135.0),

        (-150.0, -150.0, -125.0),

        (150.0, -150.0, -125.0)

    ], dtype=np.float64)


    # --------------------------------------------------------
    # MediaPipe landmark indices
    # --------------------------------------------------------

    indices = [

        1,      # Nose

        152,    # Chin

        33,     # Left eye

        263,    # Right eye

        61,     # Left mouth

        291     # Right mouth

    ]


    # --------------------------------------------------------
    # 2D image points
    # --------------------------------------------------------

    image_points = np.array([

        (
            landmarks[i].x * width,
            landmarks[i].y * height
        )

        for i in indices

    ], dtype=np.float64)


    # --------------------------------------------------------
    # Camera matrix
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


    dist_coeffs = np.zeros(
        (4, 1)
    )


    # --------------------------------------------------------
    # Solve PnP
    # --------------------------------------------------------

    success, rotation_vector, _ = cv2.solvePnP(

        model_points,

        image_points,

        camera_matrix,

        dist_coeffs,

        flags=cv2.SOLVEPNP_ITERATIVE

    )


    if not success:

        return 0.0, 0.0, 0.0


    # --------------------------------------------------------
    # Rotation matrix
    # --------------------------------------------------------

    rotation_matrix, _ = cv2.Rodrigues(
        rotation_vector
    )


    # --------------------------------------------------------
    # Euler angles
    # --------------------------------------------------------

    angles = cv2.RQDecomp3x3(
        rotation_matrix
    )


    # These signs were corrected for your camera
    pitch = -angles[0][0]

    yaw = -angles[0][1]

    roll = angles[0][2]


    return yaw, pitch, roll


# ============================================================
# EYE SCORE
# ============================================================

def eye_score(ear):

    # Normal open eye
    if ear >= 0.25:

        return 100.0


    # Partially closed
    elif ear >= 0.18:

        score = (

            (ear - 0.18)
            /
            (0.25 - 0.18)

        ) * 100

        return score


    # Closed
    else:

        return 10.0


# ============================================================
# HEAD SCORE
# ============================================================

def head_score(yaw, pitch):

    # Horizontal movement
    yaw_penalty = min(

        abs(yaw) / 45.0 * 50.0,

        50.0

    )


    # Vertical movement
    pitch_penalty = min(

        abs(pitch) / 30.0 * 30.0,

        30.0

    )


    score = (

        100.0
        -
        yaw_penalty
        -
        pitch_penalty

    )


    return max(
        0.0,
        score
    )


# ============================================================
# GAZE SCORE
# ============================================================

def gaze_score(ratio):

    # Ideal center
    difference = abs(
        ratio - 0.5
    )


    penalty = min(

        difference * 200.0,

        100.0

    )


    return max(

        0.0,

        100.0 - penalty

    )


# ============================================================
# FINAL ATTENTION
# ============================================================

def calculate_attention(
    eye,
    head,
    gaze
):

    score = (

        eye * 0.30

        +

        head * 0.40

        +

        gaze * 0.30

    )


    return round(
        score,
        1
    )


# ============================================================
# STATUS
# ============================================================

def get_status(score):

    if score >= 80:

        return (
            "ATTENTIVE",
            (0, 255, 0)
        )


    elif score >= 60:

        return (
            "PARTIALLY ATTENTIVE",
            (0, 255, 255)
        )


    elif score >= 40:

        return (
            "DISTRACTED",
            (0, 165, 255)
        )


    else:

        return (
            "LOW ATTENTION",
            (0, 0, 255)
        )


# ============================================================
# CAMERA
# ============================================================

camera = cv2.VideoCapture(0)


if not camera.isOpened():

    print("ERROR: Camera cannot be opened.")

    landmarker.close()

    exit()


print("Attention Engine started.")
print("Press Q to exit.")


# ============================================================
# TEMPORAL DATA
# ============================================================

# One history buffer per face.
#
# Example:
#
# Face 0 → [90, 91, 89, 92...]
# Face 1 → [72, 70, 75, 73...]

score_histories = {}

# Eye closure start time for each face
eye_closed_start = {}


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

        print("ERROR: Failed to capture frame.")

        break


    # Mirror webcam
    frame = cv2.flip(
        frame,
        1
    )


    height, width, _ = frame.shape


    # ========================================================
    # BGR → RGB
    # ========================================================

    rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )


    # ========================================================
    # MEDIAPIPE IMAGE
    # ========================================================

    mp_image = mp.Image(

        image_format=mp.ImageFormat.SRGB,

        data=rgb

    )


    # ========================================================
    # TIMESTAMP
    # ========================================================

    timestamp += 33


    # ========================================================
    # DETECT
    # ========================================================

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
            # INITIALIZE FACE HISTORY
            # =================================================

            if face_index not in score_histories:

                score_histories[face_index] = deque(
                    maxlen=10
                )


            if face_index not in eye_closed_start:

                eye_closed_start[face_index] = None


            # =================================================
            # 1. EAR
            # =================================================

            ear = calculate_ear(
                landmarks
            )


            current_time = time.time()


            # =================================================
            # BLINK / EYE CLOSURE
            # =================================================

            if ear < 0.18:


                # Start closure timer
                if eye_closed_start[face_index] is None:

                    eye_closed_start[face_index] = (
                        current_time
                    )


                closed_duration = (

                    current_time
                    -
                    eye_closed_start[face_index]

                )


            else:


                closed_duration = 0.0

                eye_closed_start[face_index] = None


            # =================================================
            # EYE EVENT
            # =================================================

            if 0 < closed_duration < 0.5:

                eye_event = "BLINK"


            elif closed_duration >= 0.5:

                eye_event = "EYES CLOSED"


            else:

                eye_event = "EYES OPEN"


            # =================================================
            # EYE SCORE
            # =================================================

            eye = eye_score(
                ear
            )


            # =================================================
            # IMPORTANT:
            #
            # A short blink should NOT heavily reduce
            # attention.
            # =================================================

            if eye_event == "BLINK":

                eye = 100.0


            # =================================================
            # 2. HEAD POSE
            # =================================================

            yaw, pitch, roll = calculate_head_pose(

                landmarks,

                width,

                height

            )


            head = head_score(

                yaw,

                pitch

            )


            # =================================================
            # 3. GAZE
            # =================================================

            gaze_ratio = calculate_gaze(
                landmarks
            )


            gaze = gaze_score(
                gaze_ratio
            )


            # =================================================
            # 4. RAW ATTENTION
            # =================================================

            attention = calculate_attention(

                eye,

                head,

                gaze

            )


            # =================================================
            # 5. TEMPORAL SMOOTHING
            # =================================================

            score_histories[face_index].append(
                attention
            )


            smoothed_attention = (

                sum(
                    score_histories[face_index]
                )
                /
                len(
                    score_histories[face_index]
                )

            )


            smoothed_attention = round(

                smoothed_attention,

                1

            )


            # =================================================
            # 6. STATUS
            # =================================================

            status, color = get_status(

                smoothed_attention

            )


            # =================================================
            # DISPLAY POSITION
            # =================================================

            x_position = 20

            y_position = (

                40
                +
                face_index * 200

            )


            # =================================================
            # DISPLAY FACE
            # =================================================

            cv2.putText(

                frame,

                f"Face {face_index + 1}",

                (
                    x_position,
                    y_position
                ),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.7,

                (255, 255, 255),

                2

            )


            # =================================================
            # ATTENTION
            # =================================================

            cv2.putText(

                frame,

                f"Attention: {smoothed_attention}%",

                (
                    x_position,
                    y_position + 35
                ),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.8,

                color,

                2

            )


            # =================================================
            # RAW SCORE
            # =================================================

            cv2.putText(

                frame,

                f"Raw: {attention}%",

                (
                    x_position,
                    y_position + 65
                ),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.55,

                (180, 180, 180),

                1

            )


            # =================================================
            # EAR
            # =================================================

            cv2.putText(

                frame,

                f"EAR: {ear:.3f}",

                (
                    x_position,
                    y_position + 90
                ),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.6,

                (255, 255, 255),

                2

            )


            # =================================================
            # EYE EVENT
            # =================================================

            cv2.putText(

                frame,

                f"Eyes: {eye_event}",

                (
                    x_position,
                    y_position + 115
                ),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.6,

                (255, 255, 0),

                2

            )


            # =================================================
            # HEAD POSE
            # =================================================

            cv2.putText(

                frame,

                f"Yaw: {yaw:.1f}  Pitch: {pitch:.1f}",

                (
                    x_position,
                    y_position + 140
                ),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.6,

                (255, 255, 255),

                2

            )


            # =================================================
            # GAZE
            # =================================================

            cv2.putText(

                frame,

                f"Gaze: {gaze_ratio:.2f}",

                (
                    x_position,
                    y_position + 165
                ),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.6,

                (255, 255, 255),

                2

            )


            # =================================================
            # STATUS
            # =================================================

            cv2.putText(

                frame,

                status,

                (
                    x_position,
                    y_position + 190
                ),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.7,

                color,

                2

            )


    # ========================================================
    # NO FACE
    # ========================================================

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


        # Clear old histories
        score_histories.clear()

        eye_closed_start.clear()


    # ========================================================
    # DISPLAY
    # ========================================================

    cv2.imshow(

        "VisionTrack - Attention Engine",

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


print("Attention Engine stopped.")
