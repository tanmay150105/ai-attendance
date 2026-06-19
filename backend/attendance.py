import cv2
from backend.face_detector import detect_faces
from backend.face_engine import FaceEngine, cosine_similarity
from backend.storage import load_students
import numpy as np

# ================= CONFIG =================
IDENTIFICATION_THRESHOLD = 0.90   # even stricter threshold for best precision
MIN_FACE_SIZE = 30  # Lowered to catch far faces
# =========================================


def is_face_sharp(face, threshold=50):
    """Check if the face image is sharp enough using the variance of Laplacian."""
    import cv2
    gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
    sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()
    return sharpness > threshold, sharpness


def mark_attendance_from_image(classroom_image, debug=False, save_faces_dir=None):
    engine = FaceEngine()
    students = load_students()

    # Initialize all students as ABSENT
    attendance = {
        sid: {"status": "ABSENT", "confidence": 0.0}
        for sid in students
    }

    # Detect faces ONCE
    faces = detect_faces(classroom_image)

    # Extract embeddings for all valid faces
    face_embeddings = []
    valid_faces = []
    for i, face in enumerate(faces):
        h, w = face.shape[:2]
        if min(h, w) < MIN_FACE_SIZE:
            if debug:
                print(f"Face {i} too small: {h}x{w} (skipped)")
            continue
        is_sharp, sharpness = is_face_sharp(face)
        if not is_sharp:
            if debug:
                print(f"Face {i} blurry (sharpness={sharpness:.2f}) (skipped)")
            continue
        emb = engine.extract_embedding(face)
        if emb is not None:
            face_embeddings.append(emb)
            valid_faces.append(face)
            # Optionally save detected faces for manual inspection
            if save_faces_dir is not None:
                import os
                os.makedirs(save_faces_dir, exist_ok=True)
                cv2.imwrite(f"{save_faces_dir}/face_{i}.jpg", face)

    matched_faces = set()
    matched_students = set()

    # For each face, find the best matching student (face-centric matching)
    student_best_scores = {sid: 0.0 for sid in students}
    for idx, face_emb in enumerate(face_embeddings):
        best_score = 0.0
        best_sid = None
        for sid, data in students.items():
            if sid in matched_students:
                continue  # This student already matched to a face
            score = cosine_similarity(face_emb, data["avg_embedding"])
            if debug:
                print(f"Face {idx} <-> Student {sid}: similarity={score:.4f}")
            if score is not None and score > best_score:
                best_score = score
                best_sid = sid
            # Track highest score for each student
            if score is not None and score > student_best_scores[sid]:
                student_best_scores[sid] = score
        if best_score >= IDENTIFICATION_THRESHOLD and best_sid is not None:
            attendance[best_sid] = {
                "status": "PRESENT",
                "confidence": round(best_score * 100, 2)
            }
            matched_faces.add(idx)
            matched_students.add(best_sid)
        # else: face does not match any student above threshold
    # Update confidence for ABSENT students
    for sid in students:
        if attendance[sid]["status"] == "ABSENT":
            attendance[sid]["confidence"] = round(student_best_scores[sid] * 100, 2)

    if debug:
        print("\nFinal Attendance:")
        for sid, result in attendance.items():
            print(f"{sid}: {result}")
        print(f"Total detected faces: {len(face_embeddings)}")

    return attendance, len(face_embeddings)

def check_registration_embeddings(debug=False):
    """Check for highly similar embeddings between registered students (possible duplicates or errors)."""
    students = load_students()
    sids = list(students.keys())
    for i in range(len(sids)):
        for j in range(i+1, len(sids)):
            sid1, sid2 = sids[i], sids[j]
            emb1, emb2 = students[sid1]["avg_embedding"], students[sid2]["avg_embedding"]
            score = cosine_similarity(emb1, emb2)
            if debug or score > 0.80:
                print(f"Registration similarity {sid1} <-> {sid2}: {score:.4f}")
            if score > 0.90:
                print(f"[WARNING] High similarity between {sid1} and {sid2} (possible duplicate or wrong image)")
