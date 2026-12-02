import sys
import os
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
    get_attendance_by_date,
    get_class_attention_summary
)


# ============================================================
# DAILY REPORT
# ============================================================

def generate_daily_report(date):

    create_database()


    # --------------------------------------------------------
    # Attendance
    # --------------------------------------------------------

    attendance = get_attendance_by_date(
        date
    )


    # --------------------------------------------------------
    # Attention
    # --------------------------------------------------------

    attention_summary = (
        get_class_attention_summary(
            date
        )
    )


    # --------------------------------------------------------
    # Print report
    # --------------------------------------------------------

    print()
    print("=" * 60)
    print("             VISIONTRACK AI")
    print("=" * 60)

    print(
        f"Date: {date}"
    )

    print("=" * 60)


    print()
    print("ATTENDANCE")
    print("-" * 60)


    if not attendance:

        print(
            "No attendance records found."
        )

    else:

        print(
            f"{'Student':<20}"
            f"{'Time':<12}"
            f"{'Status':<12}"
            f"{'Attention':<12}"
        )

        print("-" * 60)


        for record in attendance:

            student = record[0]

            time = record[2]

            status = record[3]

            attention = record[4]


            if attention is None:

                attention_text = "--"

            else:

                attention_text = (
                    f"{attention:.1f}%"
                )


            print(
                f"{student:<20}"
                f"{time:<12}"
                f"{status:<12}"
                f"{attention_text:<12}"
            )


    print()
    print("CLASS ATTENTION")
    print("-" * 60)


    if attention_summary:

        print(
            f"Average Attention : "
            f"{attention_summary['average']}%"
        )

        print(
            f"Highest Attention : "
            f"{attention_summary['maximum']}%"
        )

        print(
            f"Lowest Attention  : "
            f"{attention_summary['minimum']}%"
        )

        print(
            f"Students Tracked  : "
            f"{attention_summary['students']}"
        )

    else:

        print(
            "No attention data found."
        )


    print()
    print("=" * 60)
    print("Report generated successfully.")
    print("=" * 60)


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    today = datetime.now().strftime(
        "%Y-%m-%d"
    )

    generate_daily_report(
        today
    )
