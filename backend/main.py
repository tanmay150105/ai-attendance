from fastapi import FastAPI

from backend.face_engine import FaceEngine

app = FastAPI(title="AI Attendance Backend")

# Load the model once so the service fails fast if the runtime is incomplete.
_face_engine = FaceEngine()


@app.get("/")
def health():
    return {
        "status": "ok",
        "service": "ai-attendance-backend",
        "face_engine": "ready",
    }
