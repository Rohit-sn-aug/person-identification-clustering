"""
cluster_faces.py
-----------------
Groups face embeddings into clusters (one cluster = one identity)
and assigns a per-image confidence score.

Why DBSCAN and not k-means?
  k-means needs you to say "there are K people" up front. In a real
  unsorted dump of photos, you don't know that number. DBSCAN instead
  groups points that are densely packed together in embedding space
  and labels anything too far from everyone else as noise/outlier
  (-1). That maps much more naturally onto "find the people in this
  folder, whoever they are, and flag anything you can't confidently
  place."

Confidence score:
  DBSCAN itself doesn't output a confidence value, so we compute our
  own: for every image, we take the cosine similarity between its
  embedding and its cluster's centroid (mean embedding of the
  cluster). That's converted to a 0-100 score. Images that sit near
  the "average face" of their cluster score high; images that are
  more borderline (unusual angle/lighting that still got grouped
  correctly) score lower. This gives a human reviewer something
  useful to sanity-check instead of a black-box label.
"""

import numpy as np
from sklearn.cluster import DBSCAN


def cluster_embeddings(embeddings, eps=0.30, min_samples=1):
    """
    embeddings: (N, 128) array, L2-normalized.
    Distance metric: cosine distance works better than raw euclidean
    for these embeddings since we only care about direction, not
    magnitude (and we already normalized, so euclidean and cosine
    order results the same way here - cosine is just more
    interpretable when we tune eps).

    eps=0.30 was chosen by printing the full pairwise cosine-distance
    matrix on the sample dataset and looking at where same-person
    pairs vs different-person pairs fall (see README, section
    "Choosing eps"). It's the single most important knob in this
    whole pipeline and the one you should re-tune first if you point
    this at a different / larger dataset - ideally by holding out a
    small labeled validation set and sweeping eps to see where
    precision/recall trade off.
    """
    if len(embeddings) == 0:
        return np.array([])

    db = DBSCAN(eps=eps, min_samples=min_samples, metric="cosine")
    labels = db.fit_predict(embeddings)
    return labels


def compute_confidences(embeddings, labels):
    """
    Returns a list of confidence scores (0-100), one per input
    embedding, based on cosine similarity to that embedding's
    cluster centroid.
    """
    embeddings = np.array(embeddings)
    confidences = np.zeros(len(embeddings))

    for cluster_id in set(labels):
        idx = np.where(labels == cluster_id)[0]
        cluster_vecs = embeddings[idx]

        if cluster_id == -1:
            # outliers: confidence reflects similarity to the single
            # nearest OTHER point, not a centroid (there isn't one)
            for i in idx:
                other = np.delete(embeddings, i, axis=0)
                if len(other) == 0:
                    confidences[i] = 0.0
                    continue
                sims = other @ embeddings[i]
                confidences[i] = float(np.clip(np.max(sims), -1, 1)) * 100
            continue

        centroid = cluster_vecs.mean(axis=0)
        centroid = centroid / (np.linalg.norm(centroid) + 1e-8)

        for i in idx:
            sim = float(np.dot(embeddings[i], centroid))
            confidences[i] = np.clip(sim, -1, 1) * 100

    return confidences.tolist()
