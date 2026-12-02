import sys
import os
from datetime import datetime

from openpyxl import Workbook
from openpyxl.styles import Font, Alignment
from openpyxl.utils import get_column_letter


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
    get_attendance_by_date,
    get_class_attention_summary,
    get_attention_history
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
# EXCEL EXPORT
# ============================================================

def export_daily_excel(date):

    create_database()

    attendance = get_attendance_by_date(
        date
    )

    class_summary = get_class_attention_summary(
        date
    )


    # --------------------------------------------------------
    # Create workbook
    # --------------------------------------------------------

    workbook = Workbook()


    # ========================================================
    # SHEET 1 — DAILY SUMMARY
    # ========================================================

    summary_sheet = workbook.active

    summary_sheet.title = "Daily Summary"


    summary_sheet["A1"] = "VISIONTRACK AI"

    summary_sheet["A1"].font = Font(
        bold=True,
        size=18
    )


    summary_sheet["A3"] = "Report Date"

    summary_sheet["B3"] = date


    summary_sheet["A5"] = "Total Attendance Records"

    summary_sheet["B5"] = len(
        attendance
    )


    if class_summary:

        summary_sheet["A6"] = "Average Attention"

        summary_sheet["B6"] = (
            class_summary["average"]
        )


        summary_sheet["A7"] = "Highest Attention"

        summary_sheet["B7"] = (
            class_summary["maximum"]
        )


        summary_sheet["A8"] = "Lowest Attention"

        summary_sheet["B8"] = (
            class_summary["minimum"]
        )


        summary_sheet["A9"] = "Students Tracked"

        summary_sheet["B9"] = (
            class_summary["students"]
        )


    # ========================================================
    # SHEET 2 — ATTENDANCE
    # ========================================================

    attendance_sheet = workbook.create_sheet(
        "Attendance"
    )


    headers = [

        "Student",
        "Date",
        "Time",
        "Status",
        "Attention Score",
        "Attention Status"

    ]


    attendance_sheet.append(
        headers
    )


    for cell in attendance_sheet[1]:

        cell.font = Font(
            bold=True
        )

        cell.alignment = Alignment(
            horizontal="center"
        )


    for record in attendance:

        attendance_sheet.append([

            record[0],
            record[1],
            record[2],
            record[3],
            record[4],
            record[5]

        ])


    # ========================================================
    # SHEET 3 — ATTENTION HISTORY
    # ========================================================

    history_sheet = workbook.create_sheet(
        "Attention History"
    )


    history_headers = [

        "Student",
        "Date",
        "Time",
        "Attention Score",
        "Attention Status"

    ]


    history_sheet.append(
        history_headers
    )


    for cell in history_sheet[1]:

        cell.font = Font(
            bold=True
        )

        cell.alignment = Alignment(
            horizontal="center"
        )


    # --------------------------------------------------------
    # Get history for students found today
    # --------------------------------------------------------

    students = sorted(
        set(
            record[0]
            for record in attendance
        )
    )


    for student in students:

        history = get_attention_history(
            student,
            date
        )


        for record in history:

            history_sheet.append([

                record[0],
                record[1],
                record[2],
                record[3],
                record[4]

            ])


    # ========================================================
    # AUTO COLUMN WIDTH
    # ========================================================

    for sheet in workbook.worksheets:

        for column in sheet.columns:

            max_length = 0

            column_letter = (
                get_column_letter(
                    column[0].column
                )
            )


            for cell in column:

                if cell.value is not None:

                    max_length = max(

                        max_length,

                        len(
                            str(cell.value)
                        )

                    )


            sheet.column_dimensions[
                column_letter
            ].width = min(
                max_length + 3,
                40
            )


    # ========================================================
    # SAVE FILE
    # ========================================================

    filename = (
        f"Smart_Classroom_Report_{date}.xlsx"
    )


    file_path = os.path.join(
        EXPORT_DIR,
        filename
    )


    workbook.save(
        file_path
    )


    print()

    print(
        "Excel report exported successfully."
    )

    print(
        f"File: {file_path}"
    )


    return file_path


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    today = datetime.now().strftime(
        "%Y-%m-%d"
    )


    export_daily_excel(
        today
    )
