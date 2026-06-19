import os
import pickle
import numpy as np

DATA_DIR = "backend/data"
DB_FILE = os.path.join(DATA_DIR, "students.pkl")


def _ensure_data_dir():
    os.makedirs(DATA_DIR, exist_ok=True)


def load_students():
    _ensure_data_dir()
    if not os.path.exists(DB_FILE):
        return {}
    with open(DB_FILE, "rb") as f:
        return pickle.load(f)


def save_students(data):
    _ensure_data_dir()
    with open(DB_FILE, "wb") as f:
        pickle.dump(data, f)


def register_student(student_id, image_path):
    import cv2
    from backend.face_detector import detect_faces
    from backend.face_engine import FaceEngine

    engine = FaceEngine()
    img = cv2.imread(image_path)

    if img is None:
        raise ValueError(f"Could not read image: {image_path}")

    faces = detect_faces(img)
    if len(faces) != 1:
        raise ValueError(
            f"Expected exactly one face for registration, found {len(faces)}"
        )

    face = faces[0]
    h, w = face.shape[:2]
    if min(h, w) < 120:
        raise ValueError(f"Face too small for registration: {h}x{w}")

    gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
    sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()
    if sharpness <= 50:
        raise ValueError(
            f"Face too blurry for registration (sharpness={sharpness:.2f})"
        )

    emb = engine.extract_embedding(face)

    if emb is None:
        raise ValueError(f"No valid face embedding for {student_id}")

    # FINAL normalized embedding
    norm_emb = emb / (np.linalg.norm(emb) + 1e-6)

    print(
        f"[REGISTERED] {student_id} | "
        f"norm={np.linalg.norm(norm_emb):.6f}"
    )

    students = load_students()
    students[student_id] = {
        "avg_embedding": norm_emb.astype(np.float32)
    }

    save_students(students)


def show_students():
    """Print all registered student IDs."""
    students = load_students()
    if not students:
        print("No students registered.")
    else:
        print("Registered students:")
        for sid in students:
            print(f"- {sid}")


def delete_student(student_id):
    """Delete a student by ID from the registration database."""
    students = load_students()
    if student_id in students:
        del students[student_id]
        save_students(students)
        print(f"[DELETED] {student_id} removed from registration database.")
    else:
        print(f"[NOT FOUND] {student_id} does not exist in registration database.")


def reset_embeddings():
    """Delete all registered students and embeddings."""
    save_students({})
    print("All student registrations and embeddings have been reset.")


def change_student_id(old_id, new_id):
    """Change a student's ID, preserving their embedding."""
    students = load_students()
    if old_id not in students:
        print(f"[NOT FOUND] {old_id} does not exist.")
        return
    if new_id in students:
        print(f"[ERROR] {new_id} already exists. Choose a different ID.")
        return
    students[new_id] = students.pop(old_id)
    save_students(students)
    print(f"[UPDATED] {old_id} changed to {new_id}.")


def main():
    import sys
    while True:
        print("\nAI Attendance System - Student Management Console")
        print("Select an option:")
        print("1. Show all registered students")
        print("2. Register a new student")
        print("3. Delete a student")
        print("4. Reset all embeddings (delete all students)")
        print("5. Change a student ID")
        print("0. Exit")
        try:
            choice = int(input("Enter your choice: "))
        except Exception:
            print("Invalid input. Exiting.")
            sys.exit(1)
        if choice == 1:
            show_students()
        elif choice == 2:
            sid = input("Enter new student ID: ")
            img_path = input("Enter path to student image: ")
            try:
                register_student(sid, img_path)
            except Exception as e:
                print(f"[ERROR] {e}")
        elif choice == 3:
            sid = input("Enter student ID to delete: ")
            delete_student(sid)
        elif choice == 4:
            confirm = input("Are you sure you want to delete ALL students? (yes/no): ")
            if confirm.lower() == "yes":
                reset_embeddings()
            else:
                print("Reset cancelled.")
        elif choice == 5:
            old_id = input("Enter current student ID: ")
            new_id = input("Enter new student ID: ")
            change_student_id(old_id, new_id)
        elif choice == 0:
            print("Exiting.")
            sys.exit(0)
        else:
            print("Invalid choice.")

if __name__ == "__main__":
    main()
