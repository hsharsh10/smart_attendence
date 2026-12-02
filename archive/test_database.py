from database.database import create_database, mark_attendance

# Create database and tables
create_database()

# Test attendance
student = "Dheeraj"

result = mark_attendance(student)

if result:
    print(f"{student} marked Present")
else:
    print(f"{student} is already marked today")