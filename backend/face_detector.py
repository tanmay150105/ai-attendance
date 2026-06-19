import cv2
import os

MODEL_DIR = "models"
PROTO = os.path.join(MODEL_DIR, "deploy.prototxt")
WEIGHTS = os.path.join(MODEL_DIR, "res10_300x300_ssd_iter_140000.caffemodel")

net = cv2.dnn.readNetFromCaffe(PROTO, WEIGHTS)

def detect_faces(image, conf_threshold=0.5):
    h, w = image.shape[:2]

    blob = cv2.dnn.blobFromImage(
        cv2.resize(image, (300, 300)),
        1.0,
        (300, 300),
        (104.0, 177.0, 123.0)
    )

    net.setInput(blob)
    detections = net.forward()

    faces = []
    for i in range(detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        if confidence > conf_threshold:
            box = detections[0, 0, i, 3:7] * [w, h, w, h]
            x1, y1, x2, y2 = box.astype(int)

            face = image[max(0,y1):min(h,y2), max(0,x1):min(w,x2)]
            if face.size > 0:
                faces.append(face)

    return faces
