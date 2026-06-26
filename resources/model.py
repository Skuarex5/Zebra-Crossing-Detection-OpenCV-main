import os
import cv2
import joblib
import numpy as np
from skimage.feature import hog
from sklearn.svm import OneClassSVM

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
dataset_path = os.path.join(SCRIPT_DIR, "dataset", "Zebra")
data = []

if not os.path.isdir(dataset_path):
    raise FileNotFoundError(f"Ruta de dataset no encontrada: {dataset_path}")

for img_name in os.listdir(dataset_path):
    img_path = os.path.join(dataset_path, img_name)
    img = cv2.imread(img_path)
    if img is None:
        continue

    img = cv2.resize(img, (64, 64))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    features = hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        transform_sqrt=True
    )

    data.append(features)

if len(data) == 0:
    raise RuntimeError(f"No se encontraron imágenes válidas en {dataset_path}")

data = np.array(data)
print("Imágenes cargadas:", len(data))

clf = OneClassSVM(
    kernel="rbf",
    gamma="scale",
    nu=0.03
)

clf.fit(data)
train_scores = clf.decision_function(data).ravel()
score_stats = {
    "min": float(np.min(train_scores)),
    "p05": float(np.percentile(train_scores, 5)),
    "p25": float(np.percentile(train_scores, 25)),
    "p50": float(np.percentile(train_scores, 50)),
    "p75": float(np.percentile(train_scores, 75)),
    "p95": float(np.percentile(train_scores, 95)),
    "max": float(np.max(train_scores)),
}

model_path = os.path.join(SCRIPT_DIR, "zebra.pkl")
joblib.dump(
    {
        "model": clf,
        "score_stats": score_stats,
        "input_size": (64, 64),
        "features": "hog",
    },
    model_path,
)
print("Modelo guardado como", model_path)
print("Scores entrenamiento:", score_stats)
