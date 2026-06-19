import cv2
from backend.attendance import mark_attendance_from_image
from backend.storage import load_students

MAX_IMAGES = 4


def mark_attendance_from_images(image_paths):
    students = load_students()

    final_attendance = {
        sid: {"status": "ABSENT", "confidence": 0.0}
        for sid in students
    }

    for idx, img_path in enumerate(image_paths):
        if idx >= MAX_IMAGES:
            break

        img = cv2.imread(img_path)
        if img is None:
            continue

        attendance, _ = mark_attendance_from_image(img)

        for sid, result in attendance.items():
            if result["status"] == "PRESENT":
                final_attendance[sid]["status"] = "PRESENT"
                final_attendance[sid]["confidence"] = max(
                    final_attendance[sid]["confidence"],
                    float(result["confidence"])
                )

        if all(v["status"] == "PRESENT" for v in final_attendance.values()):
            break

    return final_attendance
