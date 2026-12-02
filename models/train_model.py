import cv2
import os
import numpy as np


# -----------------------------
# Dataset path
# -----------------------------

dataset_path = "dataset"


# -----------------------------
# Lists for training data
# -----------------------------

faces = []
labels = []


# -----------------------------
# Student label dictionary
# -----------------------------

label_dict = {}
current_label = 0


# -----------------------------
# Load Face Detector
# -----------------------------

face_detector = cv2.CascadeClassifier(
    "models/haarcascade_frontalface_default.xml"
)

if face_detector.empty():
    print("ERROR: Face detector XML could not be loaded.")
    exit()

print("Face detector loaded successfully.")


# -----------------------------
# Read Student Folders
# -----------------------------

for person in sorted(os.listdir(dataset_path)):

    person_folder = os.path.join(dataset_path, person)

    # Skip files
    if not os.path.isdir(person_folder):
        continue

    # Assign label to student
    label_dict[current_label] = person

    print(f"Processing student: {person} (Label: {current_label})")

    # -----------------------------
    # Read Student Images
    # -----------------------------

    sample_count = 0
    for image_name in os.listdir(person_folder):

        if not image_name.lower().endswith(('.jpg', '.jpeg', '.png')):
            continue

        image_path = os.path.join(
            person_folder,
            image_name
        )

        gray = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

        # Check if image was loaded
        if gray is None:
            print(f"Could not read: {image_path}")
            continue

        # Images saved by register_student.py are already cropped faces.
        # Resize to standard size (200, 200) for uniform training
        face_resized = cv2.resize(gray, (200, 200))

        faces.append(face_resized)
        labels.append(current_label)
        sample_count += 1

    print(f"  Loaded {sample_count} face samples for {person}")

    # Move to the next student label
    current_label += 1


# -----------------------------
# Check Training Data
# -----------------------------

if len(faces) == 0:

    print("ERROR: No faces found in dataset.")
    exit()


print(f"Total face samples: {len(faces)}")
print(f"Students: {label_dict}")


# -----------------------------
# Create LBPH Recognizer
# -----------------------------

recognizer = cv2.face.LBPHFaceRecognizer_create()


# -----------------------------
# Train Model
# -----------------------------

recognizer.train(
    faces,
    np.array(labels)
)


# -----------------------------
# Create Models Folder
# -----------------------------

os.makedirs(
    "models",
    exist_ok=True
)


# -----------------------------
# Save Model
# -----------------------------

import json

recognizer.save(
    "models/face_model.yml"
)


# -----------------------------
# Save Label Mapping
# -----------------------------

labels_path = "models/labels.json"

with open(labels_path, "w") as f:
    json.dump(label_dict, f, indent=4)


print("Model Trained Successfully!")
print("Model saved as: models/face_model.yml")
print(f"Labels saved as: {labels_path}")
print(f"Label mapping: {label_dict}")