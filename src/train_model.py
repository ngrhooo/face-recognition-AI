
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from pathlib import Path
from sklearn.utils.class_weight import compute_class_weight

from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau
)

# ==========================================
# 1. KONFIGURASI
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    BASE_DIR / "dataset" / "processed"
    / "fer2013_processed.npz"
)

MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "best_cnn.keras"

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
BATCH_SIZE = 64
EPOCHS = 50
SEED = 42

tf.keras.utils.set_random_seed(SEED)


# ==========================================
# 2. MEMUAT DATASET
# ==========================================

print("Memuat dataset...")

data = np.load(DATA_PATH)

X_train = data["X_train"]
y_train = data["y_train"]

X_val = data["X_val"]
y_val = data["y_val"]

print("Training:", X_train.shape)
print("Validation:", X_val.shape)


# ==========================================
# 3. MENGHITUNG CLASS WEIGHTS
# ==========================================

class_weights_array = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(y_train),
    y=y_train
)

class_weights = {
    int(label): float(weight)
    for label, weight in zip(
        np.unique(y_train),
        class_weights_array
    )
}

print("\nClass weights:")
print(class_weights)


# ==========================================
# 4. MEMBANGUN ARSITEKTUR CNN
# ==========================================

model = models.Sequential([

    layers.Input(
        shape=(IMG_SIZE, IMG_SIZE, 1)
    ),

    # CONVOLUTION BLOCK 1
    layers.Conv2D(
        32,
        (3, 3),
        padding="same",
        activation="relu"
    ),

    layers.BatchNormalization(),

    layers.Conv2D(
        32,
        (3, 3),
        padding="same",
        activation="relu"
    ),

    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.25),

    # CONVOLUTION BLOCK 2
    layers.Conv2D(
        64,
        (3, 3),
        padding="same",
        activation="relu"
    ),

    layers.BatchNormalization(),

    layers.Conv2D(
        64,
        (3, 3),
        padding="same",
        activation="relu"
    ),

    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.25),

    # CONVOLUTION BLOCK 3
    layers.Conv2D(
        128,
        (3, 3),
        padding="same",
        activation="relu"
    ),

    layers.BatchNormalization(),

    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.25),

    # CLASSIFICATION BLOCK
    layers.Flatten(),

    layers.Dense(
        128,
        activation="relu"
    ),

    layers.BatchNormalization(),
    layers.Dropout(0.5),

    # OUTPUT 7 KELAS
    layers.Dense(
        7,
        activation="softmax"
    )

])


# ==========================================
# 5. COMPILE MODEL
# ==========================================

model.compile(

    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),

    loss="sparse_categorical_crossentropy",

    metrics=["accuracy"]

)

print("\nArsitektur model:")
model.summary()


# ==========================================
# 6. CALLBACKS
# ==========================================

early_stopping = EarlyStopping(

    monitor="val_loss",

    patience=8,

    restore_best_weights=True

)

checkpoint = ModelCheckpoint(

    filepath=str(MODEL_PATH),

    monitor="val_loss",

    save_best_only=True,

    verbose=1

)

reduce_lr = ReduceLROnPlateau(

    monitor="val_loss",

    factor=0.5,

    patience=3,

    min_lr=0.00001,

    verbose=1

)


# ==========================================
# 7. TRAINING MODEL
# ==========================================

print("\nMemulai training CNN...")

history = model.fit(

    X_train,
    y_train,

    validation_data=(X_val, y_val),

    epochs=EPOCHS,

    batch_size=BATCH_SIZE,

    class_weight=class_weights,

    callbacks=[
        early_stopping,
        checkpoint,
        reduce_lr
    ],

    verbose=1

)


# ==========================================
# 8. SIMPAN MODEL TERBAIK
# ==========================================

best_model = tf.keras.models.load_model(
    MODEL_PATH
)

final_path = MODEL_DIR / "fer2013_cnn.keras"

best_model.save(final_path)

print("\nModel berhasil disimpan!")
print("Lokasi:", final_path)


# ==========================================
# 9. VISUALISASI ACCURACY
# ==========================================

plt.figure(figsize=(10, 5))

plt.plot(
    history.history["accuracy"],
    label="Training Accuracy"
)

plt.plot(
    history.history["val_accuracy"],
    label="Validation Accuracy"
)

plt.title("Training vs Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")

plt.legend()
plt.grid()

plt.tight_layout()
plt.savefig(
    MODEL_DIR / "accuracy.png",
    dpi=150
)

plt.show()


# ==========================================
# 10. VISUALISASI LOSS
# ==========================================

plt.figure(figsize=(10, 5))

plt.plot(
    history.history["loss"],
    label="Training Loss"
)

plt.plot(
    history.history["val_loss"],
    label="Validation Loss"
)

plt.title("Training vs Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")

plt.legend()
plt.grid()

plt.tight_layout()
plt.savefig(
    MODEL_DIR / "loss.png",
    dpi=150
)

plt.show()

print("\nTRAINING SELESAI!")
