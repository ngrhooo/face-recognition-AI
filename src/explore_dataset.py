import os
import matplotlib.pyplot as plt
from PIL import Image
from collections import Counter

# Lokasi dataset
DATASET_DIR = "dataset"

# Kategori ekspresi
CLASSES = [
    "angry",
    "disgust",
    "fear",
    "happy",
    "neutral",
    "sad",
    "surprise"
]

# Memeriksa folder dataset
for split in ["train", "test"]:

    folder_path = os.path.join(DATASET_DIR, split)

    print(f"\n===== DATA {split.upper()} =====")

    total_images = 0
    class_counts = {}

    for emotion in CLASSES:

        emotion_path = os.path.join(folder_path, emotion)

        if not os.path.isdir(emotion_path):
            print(f"Folder tidak ditemukan: {emotion_path}")
            continue

        images = [
            file for file in os.listdir(emotion_path)
            if file.lower().endswith(
                (".jpg", ".jpeg", ".png")
            )
        ]

        jumlah = len(images)

        class_counts[emotion] = jumlah
        total_images += jumlah

        print(f"{emotion:10s}: {jumlah}")

    print(f"Total gambar: {total_images}")

    # Visualisasi distribusi kelas
    if class_counts:

        plt.figure(figsize=(10, 5))

        plt.bar(
            class_counts.keys(),
            class_counts.values()
        )

        plt.title(f"Distribusi Dataset {split.upper()}")
        plt.xlabel("Ekspresi Wajah")
        plt.ylabel("Jumlah Gambar")
        plt.xticks(rotation=30)

        plt.tight_layout()
        plt.show()


# Menampilkan contoh gambar
fig, axes = plt.subplots(1, 7, figsize=(15, 3))

for i, emotion in enumerate(CLASSES):

    folder = os.path.join(
        DATASET_DIR,
        "train",
        emotion
    )

    if not os.path.isdir(folder):
        continue

    images = [
        file for file in os.listdir(folder)
        if file.lower().endswith(
            (".jpg", ".jpeg", ".png")
        )
    ]

    if not images:
        continue

    image_path = os.path.join(folder, images[0])

    image = Image.open(image_path).convert("L")

    axes[i].imshow(image, cmap="gray")
    axes[i].set_title(emotion)
    axes[i].axis("off")

plt.tight_layout()
plt.show()