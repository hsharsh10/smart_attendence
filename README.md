# VisionTrack — AI Presence & Attention Monitor

An AI-powered attendance and real-time attention monitoring system built with **OpenCV**, **MediaPipe**, **Flask**, and **SQLite**. Designed for classrooms, offices, and organizations to track presence and engagement automatically via live webcam feeds.

**Authors:** Harsh Sharma & Amit Kumar  
**University:** Jagannath University

---

## Features

- **Real-Time Face Recognition (LBPH):** Automatically detects and recognizes registered members from live camera feeds and marks daily attendance (with deduplication).
- **Attention & Engagement Tracking:** Uses MediaPipe Face Landmarker to compute Eye Aspect Ratio (EAR), gaze direction, and head pose for real-time focus scoring.
- **Web Dashboard (Flask):**
  - **Login & Multi-Classroom Support:** Switch between classrooms/departments (e.g., `BTech AIML`, `BTech FSD`) or add new ones dynamically.
  - **Presence Overview:** Live camera stream, Present/Absent counts, and average attention score.
  - **All Members:** Register new members with live webcam face capture, or remove existing members (auto-retrains the model).
  - **Attendance History:** Filterable and sortable attendance records with attention scores.
  - **Analytics:** Attention history charts and per-member engagement breakdown.
- **Hardware-Safe Camera Management:** Releases the webcam hardware immediately when stopped.

---

## Tech Stack

- **Backend:** Python, Flask, SQLite
- **Computer Vision:** OpenCV (`cv2`), MediaPipe
- **Frontend:** HTML, CSS, JavaScript, Chart.js
- **Exports:** OpenPyXL / Reports

---

## Setup & Usage

1. **Create & activate a virtual environment:**
   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the dashboard:**
   ```bash
   python dashboard/app.py
   ```

4. **Open in browser:**
   Navigate to `http://127.0.0.1:5000`  
   Default login: `admin` / `admin123`
