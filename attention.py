import cv2
import mediapipe as mp
import math


# ============================================================
# MEDIAPIPE
# ============================================================

mp_face_mesh = mp.solutions.face_mesh

face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=5,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)


# ============================================================
# CAMERA
# ============================================================

camera = cv2.VideoCapture(0)


# ============================================================
# EYE DISTANCE FUNCTION
# ============================================================

def distance(p1, p2):

    return math.sqrt(
        (p1.x - p2.x) ** 2 +
        (p1.y - p2.y) ** 2
    )


# ============================================================
# MAIN LOOP
# ============================================================

while True:

    success, frame = camera.read()

    if not success:
        break

    # Mirror camera
    frame = cv2.flip(frame, 1)

    # Convert BGR → RGB
    rgb_frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    # Process face
    results = face_mesh.process(rgb_frame)


    if results.multi_face_landmarks:

        for face_landmarks in results.multi_face_landmarks:

            landmarks = face_landmarks.landmark


            # ------------------------------------------------
            # LEFT EYE
            # ------------------------------------------------

            left_top = landmarks[159]
            left_bottom = landmarks[145]

            left_eye_height = distance(
                left_top,
                left_bottom
            )


            # ------------------------------------------------
            # RIGHT EYE
            # ------------------------------------------------

            right_top = landmarks[386]
            right_bottom = landmarks[374]

            right_eye_height = distance(
                right_top,
                right_bottom
            )


            # Average eye openness
            eye_score = (
                left_eye_height +
                right_eye_height
            ) / 2


            # ------------------------------------------------
            # SIMPLE ATTENTION ESTIMATION
            # ------------------------------------------------

            if eye_score > 0.018:

                eye_status = "Eyes Open"

                eye_attention = 100

            else:

                eye_status = "Eyes Closed"

                eye_attention = 20


            # ------------------------------------------------
            # ATTENTION SCORE
            # ------------------------------------------------

            attention_score = eye_attention


            # ------------------------------------------------
            # STATUS
            # ------------------------------------------------

            if attention_score >= 70:

                status = "ATTENTIVE"

                color = (
                    0,
                    255,
                    0
                )

            elif attention_score >= 40:

                status = "DISTRACTED"

                color = (
                    0,
                    255,
                    255
                )

            else:

                status = "LOW ATTENTION"

                color = (
                    0,
                    0,
                    255
                )


            # ------------------------------------------------
            # DISPLAY
            # ------------------------------------------------

            cv2.putText(
                frame,
                f"Attention: {attention_score}%",
                (30, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                color,
                2
            )


            cv2.putText(
                frame,
                f"Status: {status}",
                (30, 75),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                color,
                2
            )


            cv2.putText(
                frame,
                eye_status,
                (30, 110),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2
            )


    else:

        cv2.putText(
            frame,
            "No Face Detected",
            (30, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2
        )


    # --------------------------------------------------------
    # SHOW CAMERA
    # --------------------------------------------------------

    cv2.imshow(
        "VisionTrack - Attention Analysis",
        frame
    )


    # --------------------------------------------------------
    # EXIT
    # --------------------------------------------------------

    if cv2.waitKey(1) & 0xFF == ord("q"):

        break


camera.release()

cv2.destroyAllWindows()
