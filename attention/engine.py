import cv2
import mediapipe as mp
import os
import math
import time
import numpy as np
from collections import deque


# ============================================================
# ATTENTION ENGINE
# ============================================================

class AttentionEngine:

    def __init__(self):

        # ----------------------------------------------------
        # Project paths
        # ----------------------------------------------------

        base_dir = os.path.dirname(
            os.path.dirname(
                os.path.abspath(__file__)
            )
        )

        self.model_path = os.path.join(
            base_dir,
            "models",
            "face_landmarker.task"
        )


        # ----------------------------------------------------
        # Check MediaPipe model
        # ----------------------------------------------------

        if not os.path.exists(self.model_path):

            raise FileNotFoundError(
                f"Face Landmarker model not found:\n"
                f"{self.model_path}"
            )


        # ----------------------------------------------------
        # MediaPipe setup
        # ----------------------------------------------------

        BaseOptions = mp.tasks.BaseOptions

        RunningMode = (
            mp.tasks.vision.RunningMode
        )

        FaceLandmarker = (
            mp.tasks.vision.FaceLandmarker
        )

        FaceLandmarkerOptions = (
            mp.tasks.vision.FaceLandmarkerOptions
        )


        options = FaceLandmarkerOptions(

            base_options=BaseOptions(
                model_asset_path=self.model_path
            ),

            running_mode=RunningMode.VIDEO,

            num_faces=5,

            min_face_detection_confidence=0.5,

            min_face_presence_confidence=0.5,

            min_tracking_confidence=0.5
        )


        # ----------------------------------------------------
        # Create landmarker
        # ----------------------------------------------------

        self.landmarker = (
            FaceLandmarker.create_from_options(
                options
            )
        )


        # ----------------------------------------------------
        # Temporal data
        # ----------------------------------------------------

        self.score_histories = {}

        self.eye_closed_start = {}

        self.timestamp = 0


        print(
            "Attention Engine initialized successfully."
        )


    # ========================================================
    # DISTANCE
    # ========================================================

    @staticmethod
    def distance(p1, p2):

        return math.sqrt(

            (p1.x - p2.x) ** 2
            +
            (p1.y - p2.y) ** 2

        )


    # ========================================================
    # EAR
    # ========================================================

    def calculate_ear(self, landmarks):

        # ----------------------------------------------------
        # Left eye
        # ----------------------------------------------------

        left_horizontal = self.distance(
            landmarks[33],
            landmarks[133]
        )

        left_vertical_1 = self.distance(
            landmarks[159],
            landmarks[145]
        )

        left_vertical_2 = self.distance(
            landmarks[158],
            landmarks[153]
        )

        if left_horizontal == 0:

            left_ear = 0

        else:

            left_ear = (

                left_vertical_1 +
                left_vertical_2

            ) / (

                2 * left_horizontal

            )


        # ----------------------------------------------------
        # Right eye
        # ----------------------------------------------------

        right_horizontal = self.distance(
            landmarks[362],
            landmarks[263]
        )

        right_vertical_1 = self.distance(
            landmarks[386],
            landmarks[374]
        )

        right_vertical_2 = self.distance(
            landmarks[385],
            landmarks[380]
        )

        if right_horizontal == 0:

            right_ear = 0

        else:

            right_ear = (

                right_vertical_1 +
                right_vertical_2

            ) / (

                2 * right_horizontal

            )


        return (
            left_ear +
            right_ear
        ) / 2


    # ========================================================
    # GAZE
    # ========================================================

    def calculate_gaze(self, landmarks):

        # ----------------------------------------------------
        # Left eye
        # ----------------------------------------------------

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


        # ----------------------------------------------------
        # Right eye
        # ----------------------------------------------------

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


        # ----------------------------------------------------
        # Average
        # ----------------------------------------------------

        return (
            left_ratio +
            right_ratio
        ) / 2


    # ========================================================
    # HEAD POSE
    # ========================================================

    def calculate_head_pose(
        self,
        landmarks,
        width,
        height
    ):

        # ----------------------------------------------------
        # 3D reference points
        # ----------------------------------------------------

        model_points = np.array([

            (0.0, 0.0, 0.0),

            (0.0, -330.0, -65.0),

            (-225.0, 170.0, -135.0),

            (225.0, 170.0, -135.0),

            (-150.0, -150.0, -125.0),

            (150.0, -150.0, -125.0)

        ], dtype=np.float64)


        # ----------------------------------------------------
        # MediaPipe points
        # ----------------------------------------------------

        indices = [

            1,      # Nose
            152,    # Chin
            33,     # Left eye
            263,    # Right eye
            61,     # Left mouth
            291     # Right mouth

        ]


        image_points = np.array([

            (
                landmarks[i].x * width,
                landmarks[i].y * height
            )

            for i in indices

        ], dtype=np.float64)


        # ----------------------------------------------------
        # Camera matrix
        # ----------------------------------------------------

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


        # ----------------------------------------------------
        # Solve PnP
        # ----------------------------------------------------

        success, rotation_vector, _ = cv2.solvePnP(

            model_points,

            image_points,

            camera_matrix,

            dist_coeffs,

            flags=cv2.SOLVEPNP_ITERATIVE

        )


        if not success:

            return 0.0, 0.0, 0.0


        # ----------------------------------------------------
        # Rotation matrix
        # ----------------------------------------------------

        rotation_matrix, _ = cv2.Rodrigues(
            rotation_vector
        )


        # ----------------------------------------------------
        # Euler angles
        # ----------------------------------------------------

        angles = cv2.RQDecomp3x3(
            rotation_matrix
        )


        # These signs were corrected for your camera
        pitch = -angles[0][0]

        yaw = -angles[0][1]

        roll = angles[0][2]


        return yaw, pitch, roll


    # ========================================================
    # EYE SCORE
    # ========================================================

    @staticmethod
    def eye_score(ear):

        if ear >= 0.25:

            return 100.0


        elif ear >= 0.18:

            score = (

                (ear - 0.18)
                /
                (0.25 - 0.18)

            ) * 100

            return score


        else:

            return 10.0


    # ========================================================
    # HEAD SCORE
    # ========================================================

    @staticmethod
    def head_score(yaw, pitch):

        yaw_penalty = min(

            abs(yaw) / 45.0 * 50.0,

            50.0

        )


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


    # ========================================================
    # GAZE SCORE
    # ========================================================

    @staticmethod
    def gaze_score(ratio):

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


    # ========================================================
    # ATTENTION SCORE
    # ========================================================

    @staticmethod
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


    # ========================================================
    # STATUS
    # ========================================================

    @staticmethod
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


    # ========================================================
    # FACE BOUNDING BOX
    # ========================================================

    @staticmethod
    def get_face_box(
        landmarks,
        width,
        height
    ):

        xs = [
            landmark.x
            for landmark in landmarks
        ]

        ys = [
            landmark.y
            for landmark in landmarks
        ]


        min_x = max(
            0,
            int(min(xs) * width)
        )

        max_x = min(
            width,
            int(max(xs) * width)
        )

        min_y = max(
            0,
            int(min(ys) * height)
        )

        max_y = min(
            height,
            int(max(ys) * height)
        )


        return (

            min_x,
            min_y,

            max_x - min_x,
            max_y - min_y

        )


    # ========================================================
    # PROCESS FRAME
    # ========================================================

    def process(self, frame):

        height, width, _ = frame.shape


        # ----------------------------------------------------
        # BGR → RGB
        # ----------------------------------------------------

        rgb = cv2.cvtColor(

            frame,

            cv2.COLOR_BGR2RGB

        )


        # ----------------------------------------------------
        # MediaPipe image
        # ----------------------------------------------------

        mp_image = mp.Image(

            image_format=mp.ImageFormat.SRGB,

            data=rgb

        )


        # ----------------------------------------------------
        # Timestamp
        # ----------------------------------------------------

        self.timestamp += 33


        # ----------------------------------------------------
        # Detect faces
        # ----------------------------------------------------

        results = self.landmarker.detect_for_video(

            mp_image,

            self.timestamp

        )


        attention_results = []


        # ----------------------------------------------------
        # No faces
        # ----------------------------------------------------

        if not results.face_landmarks:

            self.score_histories.clear()

            self.eye_closed_start.clear()

            return attention_results


        # ====================================================
        # PROCESS EACH FACE
        # ====================================================

        for face_index, landmarks in enumerate(

            results.face_landmarks

        ):


            # ------------------------------------------------
            # Initialize history
            # ------------------------------------------------

            if face_index not in self.score_histories:

                self.score_histories[face_index] = deque(
                    maxlen=10
                )


            if face_index not in self.eye_closed_start:

                self.eye_closed_start[face_index] = None


            # ------------------------------------------------
            # EAR
            # ------------------------------------------------

            ear = self.calculate_ear(
                landmarks
            )


            # ------------------------------------------------
            # Blink detection
            # ------------------------------------------------

            current_time = time.time()


            if ear < 0.18:

                if (
                    self.eye_closed_start[face_index]
                    is None
                ):

                    self.eye_closed_start[face_index] = (
                        current_time
                    )


                closed_duration = (

                    current_time
                    -
                    self.eye_closed_start[face_index]

                )

            else:

                closed_duration = 0.0

                self.eye_closed_start[face_index] = None


            # ------------------------------------------------
            # Eye event
            # ------------------------------------------------

            if 0 < closed_duration < 0.5:

                eye_event = "BLINK"


            elif closed_duration >= 0.5:

                eye_event = "EYES CLOSED"


            else:

                eye_event = "EYES OPEN"


            # ------------------------------------------------
            # Eye score
            # ------------------------------------------------

            eye = self.eye_score(
                ear
            )


            # Don't punish normal blink
            if eye_event == "BLINK":

                eye = 100.0


            # ------------------------------------------------
            # Head pose
            # ------------------------------------------------

            yaw, pitch, roll = (
                self.calculate_head_pose(

                    landmarks,

                    width,

                    height

                )
            )


            head = self.head_score(
                yaw,
                pitch
            )


            # ------------------------------------------------
            # Gaze
            # ------------------------------------------------

            gaze_ratio = self.calculate_gaze(
                landmarks
            )


            gaze = self.gaze_score(
                gaze_ratio
            )


            # ------------------------------------------------
            # Raw attention
            # ------------------------------------------------

            raw_attention = (
                self.calculate_attention(

                    eye,

                    head,

                    gaze

                )
            )


            # ------------------------------------------------
            # Temporal smoothing
            # ------------------------------------------------

            self.score_histories[face_index].append(
                raw_attention
            )


            smoothed_attention = (

                sum(
                    self.score_histories[face_index]
                )
                /
                len(
                    self.score_histories[face_index]
                )

            )


            smoothed_attention = round(

                smoothed_attention,

                1

            )


            # ------------------------------------------------
            # Status
            # ------------------------------------------------

            status, color = self.get_status(

                smoothed_attention

            )


            # ------------------------------------------------
            # Face box
            # ------------------------------------------------

            box = self.get_face_box(

                landmarks,

                width,

                height

            )


            # ------------------------------------------------
            # Store result
            # ------------------------------------------------

            attention_results.append({

                "face_index":
                    face_index,

                "x":
                    box[0],

                "y":
                    box[1],

                "w":
                    box[2],

                "h":
                    box[3],

                "score":
                    smoothed_attention,

                "raw_score":
                    raw_attention,

                "status":
                    status,

                "color":
                    color,

                "ear":
                    ear,

                "eye_event":
                    eye_event,

                "yaw":
                    yaw,

                "pitch":
                    pitch,

                "roll":
                    roll,

                "gaze_ratio":
                    gaze_ratio

            })


        return attention_results


    # ========================================================
    # MATCH FACE
    # ========================================================

    def match_face(
        self,
        x,
        y,
        w,
        h,
        attention_results
    ):

        if not attention_results:

            return None


        # Center of OpenCV face
        center_x = x + w / 2

        center_y = y + h / 2


        best_result = None

        best_distance = float("inf")


        for result in attention_results:

            rx = result["x"]

            ry = result["y"]

            rw = result["w"]

            rh = result["h"]


            # Center of MediaPipe face
            result_center_x = (
                rx + rw / 2
            )

            result_center_y = (
                ry + rh / 2
            )


            distance = math.sqrt(

                (
                    center_x -
                    result_center_x
                ) ** 2

                +

                (
                    center_y -
                    result_center_y
                ) ** 2

            )


            if distance < best_distance:

                best_distance = distance

                best_result = result


        # ----------------------------------------------------
        # Don't match a completely unrelated face
        # ----------------------------------------------------

        max_allowed_distance = max(
            w,
            h
        )


        if best_distance > max_allowed_distance:

            return None


        return best_result


    # ========================================================
    # CLOSE
    # ========================================================

    def close(self):

        if self.landmarker:

            self.landmarker.close()

        print(
            "Attention Engine closed."
        )