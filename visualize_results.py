"""
visualize_results.py
---------------------
Builds a single montage image: one row per cluster, each image
labeled with its filename and confidence score. Handy for screen
recording the demo video the assignment asks for, and for a sanity
check of your own before you submit.

Run after main.py:
    python visualize_results.py --output output
"""

import argparse
import json
import os

import cv2
import matplotlib.pyplot as plt


def build_montage(output_dir):
    report_path = os.path.join(output_dir, "report.json")
    with open(report_path) as f:
        report = json.load(f)

    clusters = {}
    for entry in report:
        clusters.setdefault(entry["cluster"], []).append(entry)

    n_rows = len(clusters)
    n_cols = max(len(v) for v in clusters.values())

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3 * n_cols, 3.4 * n_rows))
    if n_rows == 1:
        axes = [axes]
    if n_cols == 1:
        axes = [[a] for a in axes]

    for row, (cluster_name, items) in enumerate(sorted(clusters.items())):
        for col in range(n_cols):
            ax = axes[row][col]
            ax.axis("off")
            if col >= len(items):
                continue
            entry = items[col]
            img_path = os.path.join(output_dir, cluster_name, entry["file"])
            img = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)
            ax.imshow(img)
            ax.set_title(f"{entry['file']}\nconf: {entry['confidence']}%",
                         fontsize=9)
        axes[row][0].set_ylabel(cluster_name, fontsize=11, rotation=0,
                                 labelpad=50, va="center")

    plt.tight_layout()
    out_path = os.path.join(output_dir, "montage.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Saved montage to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="output")
    args = parser.parse_args()
    build_montage(args.output)
