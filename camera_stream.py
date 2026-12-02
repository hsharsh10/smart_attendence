import cv2
import os
import sys
import time
import json
import math
import threading
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.append(BASE_DIR)

from database.database import (
    create_database,
    mark_attendance,
    update_attention,
    save_attention
)

# -----------------------------
# Global Camera Manager
# -----------------------------

class CameraStreamManager:
    def __init__(self):
        self.lock = threading.Lock()
        self.mode = "idle"  # "idle", "monitoring", "registration"
        
        # Registration state
        self.reg_name = ""
        self.reg_roll = ""
        self.reg_batch = ""
        self.reg_course = ""
        self.reg_count = 0
        self.reg_max = 100
        self.reg_status = ""

        # Models & Engines
        self.recognizer = None
        self.labels = {}
        self.face_detector = None
        self.attention_engine = None
        self.last_attention_save = {}
        self.ATTENTION_SAVE_INTERVAL = 5

        # Pre-load models if available
        self.load_models()

    def load_models(self):
        # 1. Haar Cascade
        cascade_path = os.path.join(BASE_DIR, "models", "haarcascade_frontalface_default.xml")
        if os.path.exists(cascade_path):
            self.face_detector = cv2.CascadeClassifier(cascade_path)

        # 2. LBPH Recognizer & Labels
        model_path = os.path.join(BASE_DIR, "models", "face_model.yml")
        labels_path = os.path.join(BASE_DIR, "models", "labels.json")

        if os.path.exists(model_path) and os.path.exists(labels_path):
            try:
                self.recognizer = cv2.face.LBPHFaceRecognizer_create()
                self.recognizer.read(model_path)

                with open(labels_path, "r") as f:
                    labels_raw = json.load(f)
                self.labels = {int(k): v for k, v in labels_raw.items()}
                print(f"[CameraStreamManager] Loaded LBPH model and labels: {self.labels}")
            except Exception as e:
                print(f"[CameraStreamManager] Error loading recognizer: {e}")

        # 3. Attention Engine
        try:
            from attention.engine import AttentionEngine
            self.attention_engine = AttentionEngine()
            print("[CameraStreamManager] AttentionEngine initialized.")
        except Exception as e:
            print(f"[CameraStreamManager] Warning: AttentionEngine load failed: {e}")

    def start_monitoring(self):
        with self.lock:
            # Reload models to get any newly trained faces
            self.load_models()
            self.mode = "monitoring"
            return True, "AI Monitoring Camera Started"

    def stop_camera(self):
        with self.lock:
            self.mode = "idle"
            return True, "Camera Stopped"

    def start_registration(self, name, roll_no="", batch="", course="", classroom=""):
        with self.lock:
            if not name:
                return False, "Student name is required"

            self.reg_name = name.strip()
            self.reg_roll = roll_no.strip()
            self.reg_batch = batch.strip()
            self.reg_course = course.strip()
            self.reg_classroom = classroom.strip()
            self.reg_count = 0
            self.reg_max = 100
            self.reg_status = f"Capturing faces for {self.reg_name}..."
            self.mode = "registration"

            # Create student dataset folder
            student_folder = os.path.join(BASE_DIR, "dataset", self.reg_name)
            os.makedirs(student_folder, exist_ok=True)

            # Save info.json
            info = {
                "name": self.reg_name,
                "roll_no": self.reg_roll,
                "batch": self.reg_batch,
                "course": self.reg_course,
                "classroom": self.reg_classroom
            }
            with open(os.path.join(student_folder, "info.json"), "w") as f:
                json.dump(info, f, indent=4)

            # Insert into database students table
            from database.database import add_student
            add_student(self.reg_name, self.reg_roll, self.reg_batch, self.reg_course, self.reg_classroom)

            return True, f"Registration started for {self.reg_name}"


    def get_status(self):
        with self.lock:
            return {
                "mode": self.mode,
                "ai_camera_active": self.mode == "monitoring",
                "registration_active": self.mode == "registration",
                "reg_name": self.reg_name,
                "reg_count": self.reg_count,
                "reg_max": self.reg_max,
                "reg_status": self.reg_status
            }

    def generate_frames(self):
        cap = None

        try:
            while True:
                # ----------------------------------------------------
                # MODE 1: IDLE (Webcam hardware is RELEASED/OFF)
                # ----------------------------------------------------
                if self.mode == "idle":
                    if cap is not None:
                        cap.release()
                        cap = None
                        print("[CameraStreamManager] Webcam released (Camera Hardware OFF).")

                    # Generate static dark "Camera Offline" placeholder frame
                    blank = np.zeros((480, 640, 3), dtype=np.uint8)
                    cv2.putText(blank, "AI Camera System Offline / Idle", (130, 230),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (180, 180, 180), 2)
                    cv2.putText(blank, "Click 'Start AI Camera' or Register a Student to Turn ON Camera", (70, 270),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 120, 140), 1)

                    _, buf = cv2.imencode('.jpg', blank)
                    yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buf.tobytes() + b'\r\n')
                    time.sleep(0.5)
                    continue

                # ----------------------------------------------------
                # ACTIVE MODES (Webcam Hardware TURNED ON)
                # ----------------------------------------------------
                if cap is None or not cap.isOpened():
                    cap = cv2.VideoCapture(0)
                    if not cap.isOpened():
                        blank = np.zeros((480, 640, 3), dtype=np.uint8)
                        cv2.putText(blank, "Error: Cannot Open Webcam Device", (90, 240),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                        _, buf = cv2.imencode('.jpg', blank)
                        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buf.tobytes() + b'\r\n')
                        time.sleep(1)
                        continue
                    print("[CameraStreamManager] Webcam opened (Camera Hardware ON).")

                success, frame = cap.read()
                if not success or frame is None:
                    time.sleep(0.05)
                    continue

                frame = cv2.flip(frame, 1)
                h_img, w_img, _ = frame.shape

                # ----------------------------------------------------
                # MODE 2: REGISTRATION
                # ----------------------------------------------------
                if self.mode == "registration":
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    faces = []
                    if self.face_detector:
                        faces = self.face_detector.detectMultiScale(
                            gray, scaleFactor=1.1, minNeighbors=5, minSize=(50, 50)
                        )

                    if len(faces) == 0:
                        cv2.putText(frame, "Please face the camera directly", (30, 50),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
                    else:
                        for (x, y, w, h) in faces:
                            if self.reg_count < self.reg_max:
                                self.reg_count += 1
                                face_crop = frame[y:y+h, x:x+w]
                                student_folder = os.path.join(BASE_DIR, "dataset", self.reg_name)
                                filename = os.path.join(student_folder, f"{self.reg_count}.jpg")
                                cv2.imwrite(filename, face_crop)

                            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                            cv2.putText(frame, f"{self.reg_name} ({self.reg_count}/{self.reg_max})",
                                        (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

                    # Top Progress Bar
                    progress_pct = int((self.reg_count / self.reg_max) * w_img)
                    cv2.rectangle(frame, (0, 0), (w_img, 30), (20, 25, 30), -1)
                    cv2.rectangle(frame, (0, 0), (progress_pct, 30), (69, 212, 131), -1)
                    cv2.putText(frame, f"REGISTERING: {self.reg_name.upper()} - {self.reg_count}/{self.reg_max} IMAGES CAPTURED",
                                (20, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

                    # When 100 images reached, finish registration & retrain
                    if self.reg_count >= self.reg_max:
                        self.reg_status = "Retraining AI Model..."
                        cv2.putText(frame, "TRAINING FACE RECOGNITION MODEL...", (w_img // 2 - 180, h_img // 2),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                        
                        # Save frame before retraining
                        _, buf = cv2.imencode('.jpg', frame)
                        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buf.tobytes() + b'\r\n')

                        # Retrain in background thread
                        self._trigger_retrain()
                        self.mode = "monitoring"

                # ----------------------------------------------------
                # MODE 3: AI MONITORING (Attendance + Attention)
                # ----------------------------------------------------
                elif self.mode == "monitoring":
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    
                    faces = []
                    if self.face_detector:
                        faces = self.face_detector.detectMultiScale(
                            gray, scaleFactor=1.1, minNeighbors=5, minSize=(50, 50)
                        )

                    attention_results = []
                    if self.attention_engine:
                        attention_results = self.attention_engine.process(frame)

                    for (x, y, w, h) in faces:
                        name = "Unknown"
                        color = (0, 0, 255)
                        attendance_status = "NOT REGISTERED"

                        # LBPH Recognition
                        if self.recognizer and self.labels:
                            face_crop = gray[y:y+h, x:x+w]
                            face_resized = cv2.resize(face_crop, (200, 200))
                            label, confidence = self.recognizer.predict(face_resized)

                            if confidence < 70:
                                name = self.labels.get(label, "Unknown")
                                color = (0, 255, 0)
                                marked = mark_attendance(name)
                                attendance_status = "PRESENT"

                        # Match Attention
                        attention_score = 0
                        attention_status = "NO DATA"
                        if self.attention_engine:
                            att_data = self.attention_engine.match_face(x, y, w, h, attention_results)
                            if att_data:
                                attention_score = att_data.get("score", 0)
                                attention_status = att_data.get("status", "NO DATA")

                        # Save Attention to DB
                        if name != "Unknown":
                            update_attention(name, attention_score, attention_status)
                            now = time.time()
                            if name not in self.last_attention_save or (now - self.last_attention_save[name]) >= self.ATTENTION_SAVE_INTERVAL:
                                save_attention(name, attention_score, attention_status)
                                self.last_attention_save[name] = now

                        # Draw Annotations
                        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                        cv2.putText(frame, name, (x, max(20, y - 10)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                        cv2.putText(frame, f"Status: {attendance_status}", (x, y + h + 20),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
                        cv2.putText(frame, f"Focus: {attention_score:.1f}% ({attention_status})", (x, y + h + 40),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

                    # Header Badge
                    cv2.rectangle(frame, (0, 0), (w_img, 30), (15, 20, 25), -1)
                    cv2.putText(frame, "LIVE AI MONITORING - ATTENDANCE & ATTENTION TRACKER",
                                (15, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (69, 212, 131), 1)

                # Encode to JPEG
                _, buffer = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                frame_bytes = buffer.tobytes()

                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
                
                time.sleep(0.03) # ~30 FPS

        finally:
            if cap is not None:
                cap.release()

    def _trigger_retrain(self):
        def retrain():
            print("[CameraStreamManager] Retraining LBPH model...")
            train_script = os.path.join(BASE_DIR, "models", "train_model.py")
            os.system(f'"{sys.executable}" "{train_script}"')
            self.load_models()
            print("[CameraStreamManager] Model retrained successfully.")

        t = threading.Thread(target=retrain, daemon=True)
        t.start()

# Global Instance
camera_manager = CameraStreamManager()
