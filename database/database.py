import sqlite3
import os
from datetime import datetime
import json
import glob


# ============================================================
# PROJECT PATH
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

DATABASE_DIR = os.path.join(
    BASE_DIR,
    "database"
)

DB_PATH = os.path.join(
    DATABASE_DIR,
    "attendance.db"
)


# ============================================================
# ============================================================
# CREATE DATABASE
# ============================================================

def create_database():

    # Make sure database folder exists
    os.makedirs(DATABASE_DIR, exist_ok=True)

    connection = sqlite3.connect(DB_PATH)
    cursor = connection.cursor()

    # --------------------------------------------------------
    # Students table
    # --------------------------------------------------------

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS students (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT UNIQUE NOT NULL,
            roll_no TEXT DEFAULT 'N/A',
            batch TEXT DEFAULT 'N/A',
            course TEXT DEFAULT 'N/A',
            classroom TEXT DEFAULT 'N/A',
            created_at TEXT
        )
    """)

    # Ensure columns exist if table was created previously without extra columns
    cursor.execute("PRAGMA table_info(students)")
    existing_cols = [col[1] for col in cursor.fetchall()]
    for col_name, col_type in [("roll_no", "TEXT DEFAULT 'N/A'"), ("batch", "TEXT DEFAULT 'N/A'"), ("course", "TEXT DEFAULT 'N/A'"), ("classroom", "TEXT DEFAULT 'N/A'"), ("created_at", "TEXT")]:
        if col_name not in existing_cols:
            cursor.execute(f"ALTER TABLE students ADD COLUMN {col_name} {col_type}")

    # --------------------------------------------------------
    # Attendance table
    # --------------------------------------------------------

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS attendance (

            id INTEGER PRIMARY KEY AUTOINCREMENT,

            student_name TEXT NOT NULL,

            date TEXT NOT NULL,

            time TEXT NOT NULL,

            status TEXT NOT NULL,

            attention_score REAL DEFAULT 0,

            attention_status TEXT DEFAULT 'NO DATA'

        )
    """)

    # --------------------------------------------------------
    # Attention history table
    # --------------------------------------------------------

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS attention_history (

            id INTEGER PRIMARY KEY AUTOINCREMENT,

            student_name TEXT NOT NULL,

            date TEXT NOT NULL,

            time TEXT NOT NULL,

            attention_score REAL NOT NULL,

            attention_status TEXT NOT NULL

        )
    """)

    # --------------------------------------------------------
    # Classrooms table
    # --------------------------------------------------------

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS classrooms (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT UNIQUE NOT NULL,
            created_at TEXT
        )
    """)

    # Pre-populate default classrooms
    default_classrooms = ["BTech AIML", "BTech FSD"]
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    for c in default_classrooms:
        cursor.execute("INSERT OR IGNORE INTO classrooms (name, created_at) VALUES (?, ?)", (c, now_str))

    # Also sync any existing classrooms from students table
    try:
        cursor.execute("SELECT DISTINCT classroom FROM students WHERE classroom IS NOT NULL AND classroom != '' AND classroom != 'N/A'")
        for (sc,) in cursor.fetchall():
            cursor.execute("INSERT OR IGNORE INTO classrooms (name, created_at) VALUES (?, ?)", (sc, now_str))
    except Exception:
        pass

    connection.commit()
    connection.close()

    print("Database initialized successfully.")

    # Automatically sync existing dataset folders into students table
    sync_students_from_dataset()


# ============================================================
# CLASSROOM OPERATIONS
# ============================================================

def get_all_classrooms():
    connection = sqlite3.connect(DB_PATH)
    cursor = connection.cursor()
    try:
        cursor.execute("SELECT name FROM classrooms ORDER BY id ASC")
        rows = cursor.fetchall()
        classrooms = [r[0] for r in rows] if rows else ["BTech AIML", "BTech FSD"]
    except Exception:
        classrooms = ["BTech AIML", "BTech FSD"]
    connection.close()
    return classrooms


def add_classroom(name):
    if not name or not name.strip():
        return False, "Classroom name cannot be empty."

    name = name.strip()
    connection = sqlite3.connect(DB_PATH)
    cursor = connection.cursor()
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    try:
        cursor.execute("INSERT INTO classrooms (name, created_at) VALUES (?, ?)", (name, now_str))
        connection.commit()
        connection.close()
        return True, f"Classroom '{name}' created successfully."
    except sqlite3.IntegrityError:
        connection.close()
        return False, f"Classroom '{name}' already exists."
    except Exception as e:
        connection.close()
        return False, str(e)



# ============================================================
# ADD / UPDATE STUDENT IN DATABASE
# ============================================================

def add_student(name, roll_no="N/A", batch="N/A", course="N/A", classroom="N/A"):

    if not name:
        return

    connection = sqlite3.connect(DB_PATH)
    cursor = connection.cursor()
    created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    try:
        cursor.execute(
            """
            INSERT INTO students (name, roll_no, batch, course, classroom, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(name) DO UPDATE SET
                roll_no   = COALESCE(NULLIF(excluded.roll_no, ''), students.roll_no),
                batch     = COALESCE(NULLIF(excluded.batch, ''), students.batch),
                course    = COALESCE(NULLIF(excluded.course, ''), students.course),
                classroom = COALESCE(NULLIF(excluded.classroom, ''), students.classroom)
            """,
            (
                name.strip(),
                roll_no.strip() if roll_no else "N/A",
                batch.strip() if batch else "N/A",
                course.strip() if course else "N/A",
                classroom.strip() if classroom else "N/A",
                created_at
            )
        )

        connection.commit()
        print(f"Student '{name}' saved to students table in database.")

    except Exception as e:
        print(f"Error adding student '{name}': {e}")

    connection.close()



# ============================================================
# SYNC STUDENTS FROM DATASET FOLDERS
# ============================================================

def sync_students_from_dataset():

    dataset_dir = os.path.join(BASE_DIR, "dataset")
    if not os.path.exists(dataset_dir):
        return

    student_folders = glob.glob(os.path.join(dataset_dir, "*"))

    connection = sqlite3.connect(DB_PATH)
    cursor = connection.cursor()

    for folder in student_folders:
        if not os.path.isdir(folder):
            continue

        student_name = os.path.basename(folder)
        info_path = os.path.join(folder, "info.json")

        roll_no = "N/A"
        batch = "N/A"
        course = "N/A"

        if os.path.exists(info_path):
            try:
                with open(info_path, "r") as f:
                    file_info = json.load(f)
                    roll_no = file_info.get("roll_no", "N/A")
                    batch = file_info.get("batch", "N/A")
                    course = file_info.get("course", "N/A")
            except Exception:
                pass

        created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        cursor.execute(
            """
            INSERT INTO students (name, roll_no, batch, course, created_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(name) DO UPDATE SET
                roll_no = CASE WHEN excluded.roll_no != 'N/A' THEN excluded.roll_no ELSE students.roll_no END,
                batch   = CASE WHEN excluded.batch != 'N/A' THEN excluded.batch ELSE students.batch END,
                course  = CASE WHEN excluded.course != 'N/A' THEN excluded.course ELSE students.course END
            """,
            (student_name, roll_no, batch, course, created_at)
        )

    connection.commit()
    connection.close()


# ============================================================
# MARK ATTENDANCE
# ============================================================

def mark_attendance(student_name):

    connection = sqlite3.connect(DB_PATH)

    cursor = connection.cursor()

    now = datetime.now()

    date = now.strftime("%Y-%m-%d")

    time = now.strftime("%H:%M:%S")

    # --------------------------------------------------------
    # Check whether attendance already exists today
    # --------------------------------------------------------

    cursor.execute(
        """
        SELECT id
        FROM attendance

        WHERE student_name = ?

        AND date = ?
        """,
        (
            student_name,
            date
        )
    )

    existing_record = cursor.fetchone()

    # --------------------------------------------------------
    # Already marked
    # --------------------------------------------------------

    if existing_record:

        connection.close()

        return False

    # --------------------------------------------------------
    # Mark attendance
    # --------------------------------------------------------

    cursor.execute(
        """
        INSERT INTO attendance
        (
            student_name,
            date,
            time,
            status
        )

        VALUES (?, ?, ?, ?)
        """,
        (
            student_name,
            date,
            time,
            "Present"
        )
    )

    connection.commit()

    connection.close()

    return True


# ============================================================
# GET TODAY'S ATTENDANCE
# ============================================================

def get_today_attendance():

    connection = sqlite3.connect(DB_PATH)

    cursor = connection.cursor()

    today = datetime.now().strftime("%Y-%m-%d")

    cursor.execute(
        """
        SELECT
            student_name,
            date,
            time,
            status,
            attention_score

        FROM attendance

        WHERE date = ?

        ORDER BY time
        """,
        (today,)
    )

    records = cursor.fetchall()

    connection.close()

    return records


# ============================================================
# UPDATE ATTENTION
# ============================================================

def update_attention(
    student_name,
    attention_score,
    attention_status
):

    connection = sqlite3.connect(DB_PATH)

    cursor = connection.cursor()

    today = datetime.now().strftime("%Y-%m-%d")

    cursor.execute(
        """
        UPDATE attendance

        SET attention_score = ?,
            attention_status = ?

        WHERE student_name = ?

        AND date = ?
        """,
        (
            attention_score,
            attention_status,
            student_name,
            today
        )
    )

    connection.commit()

    connection.close()


# ============================================================
# SAVE ATTENTION HISTORY
# ============================================================

def save_attention(
    student_name,
    attention_score,
    attention_status
):

    connection = sqlite3.connect(DB_PATH)

    cursor = connection.cursor()

    now = datetime.now()

    date = now.strftime("%Y-%m-%d")

    time = now.strftime("%H:%M:%S")

    cursor.execute(
        """
        INSERT INTO attention_history
        (
            student_name,
            date,
            time,
            attention_score,
            attention_status
        )

        VALUES (?, ?, ?, ?, ?)
        """,
        (
            student_name,
            date,
            time,
            attention_score,
            attention_status
        )
    )

    connection.commit()

    connection.close()


# ============================================================
# GET ALL ATTENDANCE
# ============================================================

def get_all_attendance():

    connection = sqlite3.connect(DB_PATH)

    cursor = connection.cursor()

    cursor.execute(
        """
        SELECT
            student_name,
            date,
            time,
            status,
            attention_score,
            attention_status

        FROM attendance

        ORDER BY date DESC, time DESC
        """
    )

    records = cursor.fetchall()

    connection.close()

    return records


# ============================================================
# GET ALL STUDENTS INFO
# ============================================================

def get_all_students_info():

    connection = sqlite3.connect(DB_PATH)

    cursor = connection.cursor()

    # Fetch all students from the DB table (includes dummy/manual entries)
    cursor.execute("""
        SELECT name, roll_no, batch, course, classroom, created_at
        FROM students
        ORDER BY name ASC
    """)

    rows = cursor.fetchall()

    students_info = []

    dataset_dir = os.path.join(BASE_DIR, "dataset")

    for row in rows:

        student_name  = row[0]
        roll_no       = row[1] or "N/A"
        batch         = row[2] or "N/A"
        course        = row[3] or "N/A"
        classroom     = row[4] or "N/A"

        # Try to enrich with info.json if dataset folder exists
        info_path = os.path.join(dataset_dir, student_name, "info.json")
        if os.path.exists(info_path):
            try:
                with open(info_path, "r") as f:
                    file_info = json.load(f)
                    roll_no   = file_info.get("roll_no",   roll_no)
                    batch     = file_info.get("batch",     batch)
                    course    = file_info.get("course",    course)
                    classroom = file_info.get("classroom", classroom)
            except Exception:
                pass

        # Get attendance stats for this student
        cursor.execute(
            """
            SELECT COUNT(*), AVG(attention_score)
            FROM attendance
            WHERE student_name = ?
            """,
            (student_name,)
        )

        stat_row = cursor.fetchone()

        students_info.append({
            "name":             student_name,
            "roll_no":          roll_no,
            "batch":            batch,
            "course":           course,
            "classroom":        classroom,
            "attendance_count": stat_row[0] if stat_row[0] is not None else 0,
            "avg_attention":    round(stat_row[1], 1) if stat_row[1] is not None else 0,
        })

    connection.close()

    return students_info


# ============================================================
# GET ATTENTION HISTORY
# ============================================================

def get_attention_history(student_name=None):

    connection = sqlite3.connect(DB_PATH)

    cursor = connection.cursor()

    if student_name:
        cursor.execute(
            """
            SELECT *
            FROM attention_history
            WHERE student_name = ?
            ORDER BY date DESC, time DESC
            """,
            (student_name,)
        )
    else:
        cursor.execute(
            """
            SELECT *
            FROM attention_history
            ORDER BY date DESC, time DESC
            """
        )

    records = cursor.fetchall()

    connection.close()

    return records


# ============================================================
# GET ATTENDANCE STATS
# ============================================================

def get_attendance_stats():

    connection = sqlite3.connect(DB_PATH)

    cursor = connection.cursor()

    stats = {}

    # Total days
    cursor.execute(
        """
        SELECT COUNT(DISTINCT date)
        FROM attendance
        """
    )
    row = cursor.fetchone()
    stats["total_days"] = row[0] if row[0] is not None else 0

    # Attendance by date (last 7)
    cursor.execute(
        """
        SELECT date, COUNT(*) as count
        FROM attendance
        GROUP BY date
        ORDER BY date DESC
        LIMIT 7
        """
    )
    stats["attendance_by_date"] = cursor.fetchall()

    connection.close()

    return stats


# ============================================================
# TEST DATABASE
# ============================================================

if __name__ == "__main__":

    create_database()

    print("Database path:")
    print(DB_PATH)