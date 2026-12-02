from flask import Flask, render_template, request, jsonify, Response, session, redirect, url_for, flash
from functools import wraps
import sys
import os
import subprocess
from datetime import datetime
import json


# ============================================================
# PROJECT PATH
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)


if BASE_DIR not in sys.path:
    sys.path.append(BASE_DIR)


# ============================================================
# DATABASE & STREAM MANAGER
# ============================================================

from database.database import (
    create_database,
    get_today_attendance,
    get_all_attendance,
    get_all_students_info,
    get_attention_history,
    get_attendance_stats,
    get_all_classrooms,
    add_classroom
)

from camera_stream import camera_manager


# ============================================================
# FLASK & AUTH SETUP
# ============================================================

app = Flask(__name__)
app.secret_key = os.environ.get('SECRET_KEY', 'visiontrack_secret_2025')

# Hardcoded credentials (can be expanded to DB later)
USERS = {
    'admin': {'password': 'admin123', 'name': 'Administrator'},
}

def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if 'logged_in' not in session:
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated


@app.context_processor
def inject_classrooms():
    return {'classrooms': get_all_classrooms()}


create_database()



# ============================================================
# LOGIN / LOGOUT
# ============================================================

@app.route('/login', methods=['GET', 'POST'])
def login():
    if 'logged_in' in session:
        return redirect(url_for('dashboard'))
    if request.method == 'POST':
        username  = request.form.get('username', '').strip()
        password  = request.form.get('password', '').strip()
        available_classrooms = get_all_classrooms()
        default_classroom = session.get('classroom') or (available_classrooms[0] if available_classrooms else 'BTech AIML')
        classroom = request.form.get('classroom', '').strip() or default_classroom
        user = USERS.get(username)
        if user and user['password'] == password:
            session['logged_in']  = True
            session['username']   = username
            session['user_name']  = user['name']
            session['classroom']  = classroom
            flash(f'Welcome back, {user["name"]}!', 'success')
            return redirect(url_for('dashboard'))
        else:
            flash('Invalid username or password.', 'error')
    return render_template('login.html')


@app.route('/logout')
def logout():
    session.clear()
    flash('You have been logged out.', 'success')
    return redirect(url_for('login'))


@app.route('/switch_classroom', methods=['POST'])
def switch_classroom():
    if 'logged_in' not in session:
        return redirect(url_for('login'))
    classroom = request.form.get('classroom', 'BTech AIML').strip()
    session['classroom'] = classroom
    flash(f'Switched to {classroom}', 'success')
    return redirect(request.referrer or url_for('dashboard'))


@app.route('/api/add_classroom', methods=['POST'])
def api_add_classroom():
    if 'logged_in' not in session:
        return jsonify({'status': 'error', 'message': 'Not logged in'}), 401

    data = request.get_json(silent=True) or request.form
    name = data.get('name', '').strip() if data else ''

    if not name:
        if request.is_json:
            return jsonify({'status': 'error', 'message': 'Classroom name is required.'}), 400
        flash('Classroom name is required.', 'error')
        return redirect(request.referrer or url_for('dashboard'))

    success, msg = add_classroom(name)
    if success:
        # Automatically switch user to the new classroom
        session['classroom'] = name
        if request.is_json:
            return jsonify({'status': 'success', 'message': msg, 'classroom': name})
        flash(f'Classroom "{name}" added and selected!', 'success')
        return redirect(request.referrer or url_for('dashboard'))
    else:
        if request.is_json:
            return jsonify({'status': 'error', 'message': msg}), 400
        flash(msg, 'error')
        return redirect(request.referrer or url_for('dashboard'))



# ============================================================
# LIVE CAMERA STREAM & API ENDPOINTS
# ============================================================

@app.route("/video_feed")
def video_feed():
    return Response(
        camera_manager.generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


@app.route("/api/process_frame", methods=["POST"])
def process_frame():
    if 'logged_in' not in session:
        return jsonify({'status': 'error', 'message': 'Not logged in'}), 401

    file = request.files.get("frame")
    if not file:
        return jsonify({'status': 'error', 'message': 'No frame provided'}), 400

    import cv2
    import numpy as np

    raw_bytes = file.read()
    np_arr = np.frombuffer(raw_bytes, np.uint8)
    frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if frame is None:
        return jsonify({'status': 'error', 'message': 'Invalid image frame'}), 400

    # Mirror frame to match webcam preview
    frame = cv2.flip(frame, 1)
    annotated = camera_manager.process_frame(frame)
    _, buf = cv2.imencode('.jpg', annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
    return Response(buf.tobytes(), mimetype="image/jpeg")


@app.route("/api/camera_status", methods=["GET"])
def camera_status():
    return jsonify(camera_manager.get_status())


@app.route("/api/start_camera", methods=["POST"])
def start_camera():
    if 'logged_in' not in session:
        return jsonify({'status': 'error', 'message': 'Not logged in'}), 401
    success, msg = camera_manager.start_monitoring()
    return jsonify({
        "status": "success" if success else "error",
        "message": msg
    })


@app.route("/api/stop_camera", methods=["POST"])
def stop_camera():
    if 'logged_in' not in session:
        return jsonify({'status': 'error', 'message': 'Not logged in'}), 401
    success, msg = camera_manager.stop_camera()
    return jsonify({
        "status": "success" if success else "error",
        "message": msg
    })


@app.route("/api/register_student", methods=["POST"])
def register_student():
    if 'logged_in' not in session:
        return jsonify({'status': 'error', 'message': 'Not logged in'}), 401
    data = request.get_json(silent=True) or request.form
    name      = data.get("name",      "").strip() if data else ""
    roll_no   = data.get("roll_no",   "").strip() if data else ""
    batch     = data.get("batch",     "").strip() if data else ""
    course    = data.get("course",    "").strip() if data else ""
    classroom = data.get("classroom", "").strip() if data else ""

    if not name:
        return jsonify({
            "status": "error",
            "message": "Student name is required!"
        }), 400

    success, msg = camera_manager.start_registration(name, roll_no, batch, course, classroom)
    return jsonify({
        "status": "success" if success else "error",
        "message": msg
    })


# ============================================================
# REMOVE STUDENT
# ============================================================

@app.route("/api/remove_student", methods=["POST"])
def remove_student():
    if 'logged_in' not in session:
        return jsonify({'status': 'error', 'message': 'Not logged in'}), 401

    import shutil
    import sqlite3
    from database.database import DB_PATH

    data = request.get_json(silent=True) or request.form
    name = data.get("name", "").strip() if data else ""

    if not name:
        return jsonify({"status": "error", "message": "Student name is required!"}), 400

    try:
        # Remove from all database tables
        conn = sqlite3.connect(DB_PATH)
        cur = conn.cursor()
        cur.execute("DELETE FROM students WHERE name = ?", (name,))
        cur.execute("DELETE FROM attendance WHERE student_name = ?", (name,))
        cur.execute("DELETE FROM attention_history WHERE student_name = ?", (name,))
        conn.commit()
        conn.close()

        # Delete dataset folder
        dataset_folder = os.path.join(BASE_DIR, "dataset", name)
        if os.path.exists(dataset_folder):
            shutil.rmtree(dataset_folder)

        # Retrain model in background
        train_script = os.path.join(BASE_DIR, "models", "train_model.py")
        if os.path.exists(train_script):
            import threading
            def retrain():
                os.system(f'"{sys.executable}" "{train_script}"')
                camera_manager.load_models()
            threading.Thread(target=retrain, daemon=True).start()

        return jsonify({
            "status": "success",
            "message": f"Student '{name}' removed successfully."
        })

    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


# ============================================================
# DASHBOARD
# ============================================================

@app.route("/")
@login_required
def dashboard():
    current_classroom = session.get('classroom', 'BTech AIML')

    # Get students in this classroom
    all_students_raw = get_all_students_info()
    classroom_members = {s['name'] for s in all_students_raw if s.get('classroom') == current_classroom}

    records = get_today_attendance()

    # Filter records for students in this classroom
    records = [r for r in records if r[0] in classroom_members]

    # --------------------------------------------------------
    # Convert database records into dashboard records
    # --------------------------------------------------------
    dashboard_records = []

    for record in records:
        dashboard_records.append({
            "student": record[0],
            "date": record[1],
            "time": record[2],
            "status": record[3],
            "attention": round(record[4], 1) if record[4] is not None else 0
        })

    # --------------------------------------------------------
    # Students
    # --------------------------------------------------------
    latest_records = {}
    for r in dashboard_records:
        latest_records[r["student"]] = r

    students = []
    present_count = 0

    all_names = sorted(set(list(classroom_members) + list(latest_records.keys())))

    for name in all_names:
        if name in latest_records:
            rec = latest_records[name]
            st_status = rec["status"]
            st_att = rec["attention"] if st_status == "Present" else 0
            if st_status == "Present":
                present_count += 1
            students.append({
                "name": name,
                "status": st_status,
                "attention": st_att
            })
        else:
            # Not marked present today -> Absent
            students.append({
                "name": name,
                "status": "Absent",
                "attention": 0
            })

    # Present students first, then alphabetically
    students.sort(key=lambda s: (0 if s["status"] == "Present" else 1, s["name"]))

    # --------------------------------------------------------
    # Statistics
    # --------------------------------------------------------
    total_students = len(classroom_members) if classroom_members else len(students)
    present_students = present_count
    absent_students = max(total_students - present_students, 0)

    attention_values = [
        record["attention"]
        for record in dashboard_records
        if record["status"] == "Present" and record["attention"] is not None and record["attention"] > 0
    ]

    if attention_values:
        average_attention = round(
            sum(attention_values) / len(attention_values),
            1
        )
    else:
        average_attention = 0

    current_date = datetime.now().strftime("%d %B %Y")

    return render_template(
        "dashboard.html",
        records=dashboard_records,
        students=students,
        total_students=total_students,
        present_students=present_students,
        absent_students=absent_students,
        average_attention=average_attention,
        current_date=current_date,
        active_page="overview",
        current_classroom=current_classroom,
        classrooms=get_all_classrooms()
    )


# ============================================================
# STUDENTS
# ============================================================

@app.route("/students")
@login_required
def students():
    current_classroom = session.get('classroom', 'BTech AIML')
    all_students_raw = get_all_students_info()
    all_students = [s for s in all_students_raw if s.get('classroom') == current_classroom]

    current_date = datetime.now().strftime("%d %B %Y")

    return render_template(
        "students.html",
        all_students=all_students,
        active_page="students",
        current_date=current_date,
        current_classroom=current_classroom,
        classrooms=get_all_classrooms()
    )


# ============================================================
# ATTENDANCE
# ============================================================

@app.route("/attendance")
@login_required
def attendance():
    current_classroom = session.get('classroom', 'BTech AIML')
    # Get students in this classroom
    all_students_raw = get_all_students_info()
    classroom_members = {s['name'] for s in all_students_raw if s.get('classroom') == current_classroom}

    records = get_all_attendance()

    all_attendance = []
    for record in records:
        if record[0] in classroom_members:
            all_attendance.append({
                "student": record[0],
                "date": record[1],
                "time": record[2],
                "status": record[3],
                "attention": record[4]
            })

    current_date = datetime.now().strftime("%d %B %Y")

    return render_template(
        "attendance.html",
        all_attendance=all_attendance,
        active_page="attendance",
        current_date=current_date,
        current_classroom=current_classroom,
        classrooms=get_all_classrooms()
    )


# ============================================================
# ANALYTICS
# ============================================================

@app.route("/analytics")
@login_required
def analytics():
    current_classroom = session.get('classroom', 'BTech AIML')
    all_students_raw = get_all_students_info()
    classroom_members = {s['name'] for s in all_students_raw if s.get('classroom') == current_classroom}

    history = get_attention_history()

    # Convert to JSON for charts, filtered by classroom
    history_list = []
    for row in history:
        if row[1] in classroom_members:
            history_list.append({
                "id": row[0],
                "student_name": row[1],
                "date": row[2],
                "time": row[3],
                "attention_score": row[4],
                "attention_status": row[5]
            })

    attention_data_json = json.dumps(history_list)

    all_attendance_raw = get_all_attendance()
    all_attendance = [record for record in all_attendance_raw if record[0] in classroom_members]
    total_records = len(all_attendance)

    # Calculate attendance by date for this classroom
    date_counts = {}
    for r in all_attendance:
        d = r[1]
        date_counts[d] = date_counts.get(d, 0) + 1
    attendance_by_date = sorted(date_counts.items(), key=lambda x: x[0], reverse=True)[:7]

    # Calculate per-student average attention
    student_totals = {}
    student_counts = {}

    for record in all_attendance:
        name = record[0]
        score = record[4]
        if score is not None:
            student_totals[name] = student_totals.get(name, 0) + score
            student_counts[name] = student_counts.get(name, 0) + 1

    student_averages = []
    for name, total in student_totals.items():
        count = student_counts[name]
        if count > 0:
            student_averages.append({
                "name": name,
                "avg_attention": round(total / count, 1)
            })

    student_averages.sort(key=lambda x: x["avg_attention"], reverse=True)

    overall_avg_attention = 0
    if total_records > 0:
        valid_scores = [r[4] for r in all_attendance if r[4] is not None]
        if valid_scores:
            overall_avg_attention = round(sum(valid_scores) / len(valid_scores), 1)

    current_date = datetime.now().strftime("%d %B %Y")

    return render_template(
        "analytics.html",
        attention_data_json=attention_data_json,
        student_averages=student_averages,
        attendance_by_date=attendance_by_date,
        total_records=total_records,
        overall_avg_attention=overall_avg_attention,
        active_page="analytics",
        current_date=current_date,
        current_classroom=current_classroom,
        classrooms=get_all_classrooms()
    )


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    host = "0.0.0.0" if "PORT" in os.environ else "127.0.0.1"
    debug = os.environ.get("FLASK_DEBUG", "true").lower() == "true"
    app.run(
        host=host,
        port=port,
        debug=debug,
        use_reloader=False
    )