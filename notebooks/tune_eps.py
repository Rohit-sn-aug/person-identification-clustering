"""
tune_eps.py
-----------
Small helper used to pick DBSCAN's eps value: prints the full
pairwise cosine-distance matrix between every face in the dataset so
you can see, by eye, where same-person distances land vs
different-person distances, and pick a threshold between them.

Run from the project root:
    python notebooks/tune_eps.py
"""

import os
import sys

import cv2
import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from src.face_detector import FaceDetector
from src.face_embedder import FaceEmbedder

DATA_DIR = "data/raw"


def main():
    detector = FaceDetector()
    embedder = FaceEmbedder()

    names, vecs = [], []
    for fname in sorted(os.listdir(DATA_DIR)):
        if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        img = cv2.imread(os.path.join(DATA_DIR, fname))
        face = detector.largest_face(img)
        if face is None:
            print(f"{fname}: no face detected, skipping")
            continue
        x1, y1, x2, y2 = face["box"]
        vecs.append(embedder.embed(img[y1:y2, x1:x2]))
        names.append(fname)

    vecs = np.array(vecs)
    print("\nPairwise cosine distance (1 - similarity):\n")
    header = "".ljust(16) + "".join(n[:14].ljust(16) for n in names)
    print(header)
    for i, a in enumerate(names):
        row = a[:14].ljust(16)
        for j, b in enumerate(names):
            dist = 1 - np.dot(vecs[i], vecs[j])
            row += f"{dist:.3f}".ljust(16)
        print(row)

    print("\nLook for the gap between the largest same-person distance")
    print("and the smallest different-person distance - eps should sit")
    print("in that gap.")


if __name__ == "__main__":
    main()
