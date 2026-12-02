import sys
import os
import csv
from datetime import datetime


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
# DATABASE
# ============================================================

from database.database import (
    create_database,
    get_attendance_by_date
)


# ============================================================
# EXPORT DIRECTORY
# ============================================================

EXPORT_DIR = os.path.join(
    BASE_DIR,
    "exports"
)

os.makedirs(
    EXPORT_DIR,
    exist_ok=True
)


# ============================================================
# EXPORT DAILY ATTENDANCE TO CSV
# ============================================================

def export_daily_csv(date):

    create_database()

    records = get_attendance_by_date(
        date
    )

    if not records:

        print(
            f"No attendance data found for {date}."
        )

        return None


    filename = (
        f"attendance_{date}.csv"
    )

    file_path = os.path.join(
        EXPORT_DIR,
        filename
    )


    # --------------------------------------------------------
    # Create CSV
    # --------------------------------------------------------

    with open(
        file_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)


        # Header

        writer.writerow([
            "Student",
            "Date",
            "Time",
            "Attendance",
            "Attention Score",
            "Attention Status"
        ])


        # Data

        for record in records:

            student = record[0]

            record_date = record[1]

            time = record[2]

            status = record[3]

            attention_score = record[4]

            attention_status = record[5]


            if attention_score is not None:

                attention_score = round(
                    attention_score,
                    2
                )


            writer.writerow([

                student,

                record_date,

                time,

                status,

                attention_score,

                attention_status

            ])


    print()
    print(
        "CSV exported successfully."
    )

    print(
        f"File: {file_path}"
    )

    print(
        f"Records: {len(records)}"
    )


    return file_path


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    today = datetime.now().strftime(
        "%Y-%m-%d"
    )

    export_daily_csv(
        today
    )