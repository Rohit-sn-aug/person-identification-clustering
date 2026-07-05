# Person Identification & Clustering

A Computer Vision application that automatically identifies and groups images of the same person from an unordered collection of face images captured under different lighting conditions, viewing angles, and facial expressions.

The system does **not require the number of people in advance**. It extracts facial embeddings using **FaceNet**, clusters similar faces using **DBSCAN**, and assigns a confidence score to every image.

---

# Features

- Face Detection using OpenCV DNN SSD
- Face Alignment before embedding generation
- Face Embeddings using FaceNet (facenet-pytorch)
- Identity Clustering using DBSCAN
- Confidence score for every image
- Streamlit Web UI
- JSON report generation
- Automatic grouping into identity folders

---

# Project Structure

```
project/
│
├── app.py
├── main.py
├── requirements.txt
├── README.md
├── visualize_results.py
│
├── src/
│   ├── face_detector.py
│   ├── face_embedder.py
│   ├── cluster_faces.py
│
├── models/
│
├── data/
│   └── raw/
│
└── output/
```

---

# Methodology

The complete pipeline consists of four stages.

## 1. Face Detection

Faces are detected using the OpenCV DNN SSD Face Detector.

Model:

- deploy.prototxt
- res10_300x300_ssd_iter_140000.caffemodel

This detector performs better than Haar Cascades under varying lighting and pose conditions.

---

## 2. Face Alignment

Detected faces are aligned before feature extraction to improve embedding consistency across different head poses.

---

## 3. Face Embedding

Each aligned face is converted into a **512-dimensional embedding** using **FaceNet (InceptionResnetV1)** from `facenet-pytorch`.

Images belonging to the same individual generate embeddings that lie close together in the embedding space.

---

## 4. Face Clustering

The generated embeddings are clustered using **DBSCAN** with cosine distance.

Advantages of DBSCAN:

- No need to know the number of identities beforehand
- Automatically detects clusters
- Can identify outliers
- Suitable for unsupervised face grouping

---

# Confidence Score

For every image, a confidence score is calculated based on its cosine similarity to the centroid of its assigned cluster.

Higher confidence indicates stronger similarity to the cluster identity.

---

# Running the Project

## Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Launch Streamlit UI

```bash
streamlit run app.py
```

The application will open in your browser.

Default values:

```
Input Folder : data/raw
Output Folder : output
EPS : 0.35
```

Click **Run Clustering** to generate results.

---

# Output

The project generates:

```
output/

person_0/
person_1/
person_2/

report.json
```

Each folder contains images belonging to one detected identity.

The report contains:

```json
[
  {
    "file": "person_01_0.jpg",
    "cluster": "person_0",
    "confidence": 95.38
  }
]
```

---

# Technologies Used

- Python
- OpenCV
- FaceNet (facenet-pytorch)
- PyTorch
- DBSCAN
- Scikit-learn
- NumPy
- Streamlit

---

# Results

The system successfully:

- Detected all faces
- Generated FaceNet embeddings
- Correctly clustered 3 different identities
- Generated confidence scores
- Produced downloadable JSON reports

---

# Future Improvements

- ArcFace embeddings
- Landmark-based alignment
- GPU acceleration
- Batch processing
- Multiple face support
- REST API deployment

---

# Why DBSCAN?

DBSCAN was selected because:

- It does not require the number of identities beforehand.
- It naturally discovers dense groups.
- It can identify outliers.
- It is well suited for unsupervised face clustering tasks.

---

# Author

**Rohit Singh**

Computer Vision Assignment

FOG - Computer Vision Engineer Assessment