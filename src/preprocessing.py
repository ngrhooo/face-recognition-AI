import cv2
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.model_selection import train_test_split
from collections import Counter

# ==========================================
# 1. KONFIGURASI
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = BASE_DIR / "dataset"

CLASSES = [
    "angry",
    "disgust",
    "fear",
    "happy",
    "neutral",
    "sad",
    "surprise"
]

IMG_SIZE = 48
RANDOM_STATE = 42


# ==========================================
# 2. MEMBACA DATASET
# ==========================================

def load_dataset(split):

    images = []
    labels = []

    folder = DATASET_DIR / split

    print(f"\nMembaca dataset: {split}")

    for label, emotion in enumerate(CLASSES):

        emotion_folder = folder / emotion

        if not emotion_folder.exists():
            raise FileNotFoundError(
                f"Folder tidak ditemukan: {emotion_folder}"
            )

        image_files = [
            f for f in emotion_folder.iterdir()
            if f.suffix.lower() in [".jpg", ".jpeg", ".png"]
        ]

        print(f"{emotion}: {len(image_files)} gambar")

        for image_path in image_files:

            # Membaca gambar grayscale
            image = cv2.imread(
                str(image_path),
                cv2.IMREAD_GRAYSCALE
            )

            if image is None:
                print(f"Gagal membaca: {image_path}")
                continue

            # Resize gambar
            image = cv2.resize(
                image,
                (IMG_SIZE, IMG_SIZE)
            )

            images.append(image)
            labels.append(label)

    return np.array(images), np.array(labels)


# ==========================================
# 3. LOAD TRAINING DAN TESTING
# ==========================================

X_train_all, y_train_all = load_dataset("train")

X_test, y_test = load_dataset("test")


# ==========================================
# 4. NORMALISASI DATA
# ==========================================

X_train_all = X_train_all.astype("float32") / 255.0
X_test = X_test.astype("float32") / 255.0


# ==========================================
# 5. MENAMBAHKAN CHANNEL DIMENSION
# ==========================================

X_train_all = np.expand_dims(
    X_train_all,
    axis=-1
)

X_test = np.expand_dims(
    X_test,
    axis=-1
)


# ==========================================
# 6. MEMBAGI TRAINING DAN VALIDATION
# ==========================================

X_train, X_val, y_train, y_val = train_test_split(

    X_train_all,
    y_train_all,

    test_size=0.20,

    random_state=RANDOM_STATE,

    stratify=y_train_all
)


# ==========================================
# 7. MENAMPILKAN INFORMASI DATA
# ==========================================

print("\n========== HASIL PREPROCESSING ==========")

print("X_train:", X_train.shape)
print("y_train:", y_train.shape)

print("X_val:", X_val.shape)
print("y_val:", y_val.shape)

print("X_test:", X_test.shape)
print("y_test:", y_test.shape)

print("\nRentang nilai piksel:")
print("Minimum:", X_train.min())
print("Maksimum:", X_train.max())


# ==========================================
# 8. DISTRIBUSI DATASET
# ==========================================

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

datasets = [
    ("Training", y_train),
    ("Validation", y_val),
    ("Testing", y_test)
]

for ax, (title, labels) in zip(axes, datasets):

    counts = Counter(labels)

    values = [
        counts.get(i, 0)
        for i in range(len(CLASSES))
    ]

    ax.bar(CLASSES, values)

    ax.set_title(title)
    ax.set_ylabel("Jumlah gambar")
    ax.tick_params(axis="x", rotation=45)

plt.tight_layout()
plt.show()


# ==========================================
# 9. MENAMPILKAN CONTOH GAMBAR
# ==========================================

fig, axes = plt.subplots(1, 7, figsize=(15, 3))

for i, ax in enumerate(axes):

    ax.imshow(
        X_train[i].squeeze(),
        cmap="gray"
    )

    ax.set_title(CLASSES[y_train[i]])
    ax.axis("off")

plt.tight_layout()
plt.show()


# ==========================================
# 10. MENYIMPAN DATA PREPROCESSING
# ==========================================

OUTPUT_DIR = DATASET_DIR / "processed"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

np.savez_compressed(

    OUTPUT_DIR / "fer2013_processed.npz",

    X_train=X_train,
    y_train=y_train,

    X_val=X_val,
    y_val=y_val,

    X_test=X_test,
    y_test=y_test,

    classes=np.array(CLASSES)
)

print("\nPreprocessing berhasil!")

print(
    "Dataset tersimpan di:",
    OUTPUT_DIR / "fer2013_processed.npz"
)