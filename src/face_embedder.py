"""
face_embedder.py
-----------------
Turns a cropped face image into a 512-dimensional vector (an
"embedding") using FaceNet - InceptionResnetV1, pretrained on
VGGFace2 - via the `facenet-pytorch` package.

This replaces the earlier OpenFace (nn4.small2.v1, 128-d) embedder.
Same idea as before, just a stronger network:

    distance(face_a, face_b) is small  -> same person
    distance(face_a, face_b) is large  -> different person

Why swap OpenFace for FaceNet:
  nn4.small2 is a small, fast, older (2015-era) model trained on a
  much smaller dataset. It was good enough to prove the pipeline
  works, but on a small dataset (few images per identity) its
  embeddings for different people can sit almost as close together
  as embeddings for the same person - not enough separation margin
  for DBSCAN to draw a clean line. FaceNet's InceptionResnetV1
  trained on VGGFace2 (3.3M+ images, 9000+ identities) produces a
  much more discriminative 512-d embedding space, which is exactly
  what a distance-based clustering step depends on.

Public interface is UNCHANGED from the OpenFace version:
    FaceEmbedder().embed(face_crop) -> 1-D L2-normalized numpy array
That's the only contract main.py and cluster_faces.py rely on, so
nothing downstream needs to change.
"""

import cv2
import numpy as np
import torch
from facenet_pytorch import InceptionResnetV1, fixed_image_standardization

INPUT_SIZE = (160, 160)  # required input size for InceptionResnetV1


def _align_by_eyes(face_crop):
    """
    Unchanged from the OpenFace version. Embedding networks are
    trained on roughly-aligned faces (eyes level, face centered), so
    we rotate the crop to level the eyes before embedding. Uses Haar
    cascade eye detection - no extra model download needed.

    Falls back to the un-rotated crop if we can't find two eyes
    (e.g. profile shots) - better to embed something than to drop
    the image entirely.
    """
    eye_cascade = _align_by_eyes.cascade
    gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
    eyes = eye_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

    if len(eyes) < 2:
        return face_crop

    # take the two largest detections as the eyes
    eyes = sorted(eyes, key=lambda e: e[2] * e[3], reverse=True)[:2]
    (x1, y1, w1, h1), (x2, y2, w2, h2) = eyes
    c1 = (x1 + w1 / 2, y1 + h1 / 2)
    c2 = (x2 + w2 / 2, y2 + h2 / 2)

    # left eye should be the one with smaller x
    if c1[0] > c2[0]:
        c1, c2 = c2, c1

    dy = c2[1] - c1[1]
    dx = c2[0] - c1[0]
    angle = np.degrees(np.arctan2(dy, dx))

    h, w = face_crop.shape[:2]
    center = (w / 2, h / 2)
    rot_mat = cv2.getRotationMatrix2D(center, angle, 1.0)
    aligned = cv2.warpAffine(face_crop, rot_mat, (w, h),
                              flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REPLICATE)
    return aligned


_align_by_eyes.cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_eye.xml"
)


class FaceEmbedder:
    def __init__(self, align=True, device=None):
        """
        device: pass "cuda" if you have a GPU + CUDA-enabled torch
        installed. Defaults to auto-detect, falls back to CPU (this
        model is small enough that CPU inference on a handful of
        images is still fast - no GPU required for this assignment's
        scale of dataset).
        """
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        # pretrained='vggface2' tells facenet-pytorch to fetch the
        # official pretrained weights (downloaded once, then cached
        # under ~/.cache/torch/checkpoints/ - no manual model file to
        # manage, unlike the old .t7 file this replaces).
        self.model = InceptionResnetV1(pretrained="vggface2").eval().to(self.device)
        self.align = align

    def embed(self, face_crop):
        """
        face_crop: BGR image (as read by cv2.imread), already cropped
        to roughly just the face.
        Returns: 512-d L2-normalized numpy array.
        """
        if self.align:
            face_crop = _align_by_eyes(face_crop)

        # OpenCV gives BGR; torch model expects RGB. Resize to the
        # 160x160 input size InceptionResnetV1 was trained on.
        rgb = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, INPUT_SIZE, interpolation=cv2.INTER_LINEAR)

        # HWC uint8 -> CHW float32 tensor, add batch dimension
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).float()

        # fixed_image_standardization: (x - 127.5) / 128.0
        # This is the exact preprocessing facenet-pytorch's VGGFace2
        # weights were trained with - using anything else (e.g. plain
        # /255 normalization) measurably hurts embedding quality.
        tensor = fixed_image_standardization(tensor)
        tensor = tensor.unsqueeze(0).to(self.device)

        with torch.no_grad():
            vec = self.model(tensor).cpu().numpy().flatten()

        # L2 normalize so cosine similarity and euclidean distance
        # give consistent, comparable results downstream
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        return vec
