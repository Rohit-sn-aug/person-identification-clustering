"""
face_detector.py
-----------------
Wraps OpenCV's DNN face detector (a Caffe SSD model trained on the
WIDER FACE dataset - res10_300x300_ssd). I picked this over Haar
cascades because it copes a lot better with side angles and
partially turned faces, which the assignment specifically calls out
("diverse ... angles").

The detector gives us bounding boxes + confidence. We keep only boxes
above CONF_THRESHOLD and pad them a little before cropping, since the
downstream embedding model expects a face crop with some margin
around it (not a super tight box) to work well.
"""

import cv2
import numpy as np

CONF_THRESHOLD = 0.4
PROTOTXT_PATH = "models/deploy.prototxt"
MODEL_PATH = "models/res10_300x300_ssd_iter_140000.caffemodel"


class FaceDetector:
    def __init__(self, prototxt=PROTOTXT_PATH, model=MODEL_PATH,
                 conf_threshold=CONF_THRESHOLD):
        self.net = cv2.dnn.readNetFromCaffe(prototxt, model)
        self.conf_threshold = conf_threshold

    def detect(self, image):
        """
        Returns a list of dicts: {box: (x1,y1,x2,y2), confidence: float}
        Coordinates are clamped to image bounds.
        """
        h, w = image.shape[:2]
        blob = cv2.dnn.blobFromImage(
            cv2.resize(image, (300, 300)), 1.0, (300, 300),
            (104.0, 177.0, 123.0)
        )
        self.net.setInput(blob)
        detections = self.net.forward()

        faces = []
        for i in range(detections.shape[2]):
            confidence = float(detections[0, 0, i, 2])
            if confidence < self.conf_threshold:
                continue
            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            (x1, y1, x2, y2) = box.astype("int")

            # small margin so the embedder sees a bit of context
            # around the face instead of a razor-tight crop
            pad_x = int(0.15 * (x2 - x1))
            pad_y = int(0.15 * (y2 - y1))
            x1 = max(0, x1 - pad_x)
            y1 = max(0, y1 - pad_y)
            x2 = min(w, x2 + pad_x)
            y2 = min(h, y2 + pad_y)

            if x2 <= x1 or y2 <= y1:
                continue

            faces.append({"box": (x1, y1, x2, y2), "confidence": confidence})

        return faces

    def largest_face(self, image):
        """
        Most images in a 'who is this person' dataset have one
        dominant face. If several faces are detected in a single
        photo (e.g. someone else in the background), we assume the
        largest bounding box is the subject of the photo.
        """
        faces = self.detect(image)
        if not faces:
            return None
        return max(faces, key=lambda f: (f["box"][2] - f["box"][0]) *
                                          (f["box"][3] - f["box"][1]))
