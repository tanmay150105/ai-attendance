import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


def l2_normalize(v: np.ndarray):
    norm = np.linalg.norm(v)
    if norm < 1e-8:
        return None
    return v / norm


class FaceEngine:
    def __init__(self):
        base_options = python.BaseOptions(
            model_asset_path="face_landmarker.task"
        )
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
            num_faces=1
        )
        self.detector = vision.FaceLandmarker.create_from_options(options)

    def extract_embedding(self, image_bgr: np.ndarray):
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)

        result = self.detector.detect(mp_image)

        if not result.face_landmarks:
            return None

        landmarks = result.face_landmarks[0]
        points = np.array([[lm.x, lm.y, lm.z] for lm in landmarks], dtype=np.float32)

        mean = points.mean(axis=0)
        std = points.std(axis=0) + 1e-6

        embedding = ((points - mean) / std).flatten()
        embedding = l2_normalize(embedding)

        if embedding is None:
            return None

        return embedding.astype(np.float32)

    def extract_multiple_embeddings(self, image_bgr: np.ndarray):
        if image_bgr is None:
            return []

        h, w = image_bgr.shape[:2]
        if max(h, w) > 1200:
            scale = 1200 / max(h, w)
            image_bgr = cv2.resize(image_bgr, None, fx=scale, fy=scale)

        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)

        result = self.detector.detect(mp_image)
        embeddings = []

        if not result.face_landmarks:
            return embeddings

        for landmarks in result.face_landmarks:
            points = np.array([[lm.x, lm.y, lm.z] for lm in landmarks], dtype=np.float32)

            mean = points.mean(axis=0)
            std = points.std(axis=0) + 1e-6

            embedding = ((points - mean) / std).flatten()
            embedding = l2_normalize(embedding)

            if embedding is not None:
                embeddings.append(embedding.astype(np.float32))

        return embeddings


def cosine_similarity(v1, v2):
    if v1 is None or v2 is None:
        return None

    v1 = v1 / (np.linalg.norm(v1) + 1e-6)
    v2 = v2 / (np.linalg.norm(v2) + 1e-6)

    return float(np.dot(v1, v2))
