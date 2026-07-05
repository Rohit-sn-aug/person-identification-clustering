"""
main.py
-------
End-to-end pipeline:

    data/raw/*.jpg
        -> detect largest face in each image
        -> compute 128-d embedding
        -> DBSCAN clustering across all embeddings
        -> per-image confidence score
        -> write out/cluster_0/, out/cluster_1/, ... + a JSON report

Run with:
    python main.py --input data/raw --output output --eps 0.45
"""

import argparse
import json
import os
import shutil

import cv2

from src.face_detector import FaceDetector
from src.face_embedder import FaceEmbedder
from src.cluster_faces import cluster_embeddings, compute_confidences

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def load_image_paths(input_dir):
    paths = []
    for fname in sorted(os.listdir(input_dir)):
        if fname.lower().endswith(IMG_EXTS):
            paths.append(os.path.join(input_dir, fname))
    return paths


def run_pipeline(input_dir, output_dir, eps, min_samples):
    detector = FaceDetector()
    embedder = FaceEmbedder()

    image_paths = load_image_paths(input_dir)
    print(f"Found {len(image_paths)} images in {input_dir}")

    embeddings = []
    kept_paths = []
    skipped = []

    for path in image_paths:
        img = cv2.imread(path)
        if img is None:
            skipped.append((path, "could not read file"))
            continue

        face = detector.largest_face(img)
        if face is None:
            skipped.append((path, "no face detected"))
            continue

        x1, y1, x2, y2 = face["box"]
        crop = img[y1:y2, x1:x2]
        if crop.size == 0:
            skipped.append((path, "empty crop"))
            continue

        vec = embedder.embed(crop)
        embeddings.append(vec)
        kept_paths.append(path)

    if skipped:
        print(f"Skipped {len(skipped)} image(s):")
        for path, reason in skipped:
            print(f"  - {os.path.basename(path)}: {reason}")

    if not embeddings:
        print("No faces found in any image. Nothing to cluster.")
        return

    labels = cluster_embeddings(embeddings, eps=eps, min_samples=min_samples)
    confidences = compute_confidences(embeddings, labels)

    # reset output dir
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)
    os.makedirs(output_dir)

    report = []
    for path, label, conf in zip(kept_paths, labels, confidences):
        cluster_name = "unclustered" if label == -1 else f"person_{label}"
        cluster_dir = os.path.join(output_dir, cluster_name)
        os.makedirs(cluster_dir, exist_ok=True)

        fname = os.path.basename(path)
        shutil.copy(path, os.path.join(cluster_dir, fname))

        report.append({
            "file": fname,
            "cluster": cluster_name,
            "confidence": round(conf, 2),
        })

    report_path = os.path.join(output_dir, "report.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    n_clusters = len(set(labels) - {-1})
    n_unclustered = int((labels == -1).sum()) if hasattr(labels, "sum") else \
        sum(1 for l in labels if l == -1)

    print(f"\nDone. {n_clusters} identity cluster(s) found, "
          f"{n_unclustered} image(s) left unclustered.")
    print(f"Results written to {output_dir}/ (see report.json for scores)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/raw")
    parser.add_argument("--output", default="output")
    parser.add_argument("--eps", type=float, default=0.30,
                         help="DBSCAN distance threshold (cosine)")
    parser.add_argument("--min-samples", type=int, default=1,
                         help="DBSCAN min_samples (1 = allow singleton clusters)")
    args = parser.parse_args()

    run_pipeline(args.input, args.output, args.eps, args.min_samples)
