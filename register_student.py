import cv2
import os

import json

import sys

# -----------------------------
# Student Details (User Input / CLI)
# -----------------------------

print("=" * 40)
print("  REGISTER NEW STUDENT")
print("=" * 40)

if len(sys.argv) >= 5:
    student_name = sys.argv[1].strip()
    roll_no      = sys.argv[2].strip()
    batch        = sys.argv[3].strip()
    course       = sys.argv[4].strip()
else:
    student_name = input("Enter Student Name : ").strip()
    roll_no      = input("Enter Roll No.     : ").strip()
    batch        = input("Enter Batch        : ").strip()
    course       = input("Enter Course       : ").strip()

if not student_name:
    print("ERROR: Student name cannot be empty.")
    exit()

print()
print(f"  Name   : {student_name}")
print(f"  Roll   : {roll_no}")
print(f"  Batch  : {batch}")
print(f"  Course : {course}")
print("=" * 40)
print()

# -----------------------------
# Create Folder
# -----------------------------
dataset_path = "dataset"
student_folder = os.path.join(dataset_path, student_name)

os.makedirs(student_folder, exist_ok=True)

# -----------------------------
# Save Student Info
# -----------------------------
info = {
    "name":    student_name,
    "roll_no": roll_no,
    "batch":   batch,
    "course":  course
}

info_path = os.path.join(student_folder, "info.json")

with open(info_path, "w") as f:
    json.dump(info, f, indent=4)

print(f"Student info saved to {info_path}")

# Save student to SQLite database students table
from database.database import add_student
add_student(student_name, roll_no, batch, course)

# -----------------------------
# Load Face Detector
# -----------------------------
cascade_path = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "models",
    "haarcascade_frontalface_default.xml"
)

face_cascade = cv2.CascadeClassifier(
    cascade_path
)

# -----------------------------
# Start Webcam
# -----------------------------
camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("ERROR: Cannot open camera (VideoCapture index 0). Make sure webcam is connected and not used by another application.")
    sys.exit(1)

count = 0
total_frames = 0
max_frames = 1000  # Timeout after ~35 seconds if face is not found

print(f"Starting camera capture for student '{student_name}'. Need 100 face images...")

try:
    while True:
        success, frame = camera.read()
        total_frames += 1

        if not success or frame is None:
            print("ERROR: Could not read frame from camera.")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(50, 50)
        )

        if len(faces) == 0:
            cv2.putText(
                frame,
                "No Face Detected - Please Face Camera",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2
            )
        else:
            for (x, y, w, h) in faces:
                face = frame[y:y+h, x:x+w]
                count += 1

                filename = os.path.join(
                    student_folder,
                    f"{count}.jpg"
                )

                cv2.imwrite(filename, face)

                cv2.rectangle(
                    frame,
                    (x, y),
                    (x+w, y+h),
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    f"Registering: {student_name} | Captured: {count}/100",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )

        cv2.imshow("Register Student", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("Registration stopped by user ('q' pressed).")
            break

        if count >= 100:
            print(f"Successfully captured {count} images for {student_name}!")
            break

        if total_frames >= max_frames:
            print(f"Registration timeout: Reached max frames limit ({max_frames}). Captured {count} images.")
            break

finally:
    camera.release()
    cv2.destroyAllWindows()

if count > 0:
    print(f"Dataset created successfully with {count} images!")
else:
    print("WARNING: No images captured.")

# Automatically retrain the model with the new student
try:
    print("Retraining face recognition model...")
    train_script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "train_model.py")
    os.system(f'"{sys.executable}" "{train_script}"')
    print("Model retrained successfully!")
except Exception as e:
    print(f"Error retraining model: {e}")