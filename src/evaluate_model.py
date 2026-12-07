
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# ==========================================
# 1. KONFIGURASI
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    BASE_DIR / "dataset" / "processed"
    / "fer2013_processed.npz"
)

MODEL_PATH = (
    BASE_DIR / "models" / "fer2013_cnn.keras"
)

RESULT_DIR = BASE_DIR / "models"
RESULT_DIR.mkdir(exist_ok=True)

CLASSES = [
    "angry",
    "disgust",
    "fear",
    "happy",
    "neutral",
    "sad",
    "surprise"
]


# ==========================================
# 2. MEMUAT DATA TESTING
# ==========================================

print("Memuat data testing...")

data = np.load(DATA_PATH)

X_test = data["X_test"]
y_test = data["y_test"]

print("Jumlah data testing:", len(X_test))


# ==========================================
# 3. MEMUAT MODEL CNN
# ==========================================

print("\nMemuat model CNN...")

model = tf.keras.models.load_model(
    MODEL_PATH
)

print("Model berhasil dimuat!")


# ==========================================
# 4. EVALUASI MODEL
# ==========================================

print("\nMelakukan evaluasi...")

test_loss, test_accuracy = model.evaluate(
    X_test,
    y_test,
    verbose=1
)

print("\n========== HASIL EVALUASI ==========")

print(f"Test Loss     : {test_loss:.4f}")
print(f"Test Accuracy : {test_accuracy * 100:.2f}%")


# ==========================================
# 5. MELAKUKAN PREDIKSI
# ==========================================

print("\nMelakukan prediksi data testing...")

y_probability = model.predict(
    X_test,
    batch_size=64,
    verbose=1
)

y_pred = np.argmax(
    y_probability,
    axis=1
)


# ==========================================
# 6. MENGHITUNG ACCURACY
# ==========================================

accuracy = accuracy_score(
    y_test,
    y_pred
)

print("\nAccuracy:", accuracy * 100, "%")


# ==========================================
# 7. CLASSIFICATION REPORT
# ==========================================

report = classification_report(

    y_test,
    y_pred,

    labels=list(range(len(CLASSES))),

    target_names=CLASSES,

    zero_division=0

)

print("\n========== CLASSIFICATION REPORT ==========")

print(report)


# Menyimpan classification report

report_dict = classification_report(

    y_test,
    y_pred,

    labels=list(range(len(CLASSES))),

    target_names=CLASSES,

    output_dict=True,

    zero_division=0

)

import pandas as pd

report_df = pd.DataFrame(report_dict).transpose()

report_df.to_csv(
    RESULT_DIR / "classification_report.csv"
)


# ==========================================
# 8. CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=list(range(len(CLASSES)))
)

print("\n========== CONFUSION MATRIX ==========")

print(cm)

# Visualisasi

plt.figure(figsize=(10, 8))

display = ConfusionMatrixDisplay(

    confusion_matrix=cm,

    display_labels=CLASSES

)

display.plot(
    cmap="Blues",
    values_format="d",
    xticks_rotation=45
)

plt.title("Confusion Matrix - FER2013 CNN")

plt.tight_layout()

plt.savefig(
    RESULT_DIR / "confusion_matrix.png",
    dpi=150
)

plt.show()


# ==========================================
# 9. MENYIMPAN HASIL PREDIKSI
# ==========================================

np.savez_compressed(

    RESULT_DIR / "test_predictions.npz",

    y_true=y_test,

    y_pred=y_pred,

    y_probability=y_probability

)


# ==========================================
# 10. SELESAI
# ==========================================

print("\n===================================")
print("EVALUASI MODEL SELESAI!")
print("===================================")

print("Hasil tersimpan di folder models/")
