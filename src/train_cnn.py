
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
import keras

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)

# ==========================================
# 1. KONFIGURASI
# ==========================================

print("TensorFlow:", tf.__version__)
print("Keras:", keras.__version__)

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "dataset"
RESULTS_DIR = BASE_DIR / "results"
MODELS_DIR = BASE_DIR / "models"

RESULTS_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)

SPLIT_PATH = RESULTS_DIR / "shared_data_split.csv"

CLASSES = ["healthy", "powdery_mildew"]

IMG_SIZE = (128, 128)
EPOCHS = 20
BATCH_SIZE = 32


# ==========================================
# 2. MEMUAT PEMBAGIAN DATA BERSAMA
# ==========================================

split_df = pd.read_csv(SPLIT_PATH)

print("\n=== DATASET CNN ===")
print("Jumlah data:", len(split_df))

print("\nDistribusi pembagian:")
print(split_df["subset"].value_counts())

print("\nDistribusi kelas:")
print(
    split_df.groupby(["subset", "label"])
    .size()
)


# ==========================================
# 3. MEMUAT GAMBAR SESUAI PEMBAGIAN DATA
# ==========================================

X_train = []
y_train = []

X_val = []
y_val = []

X_test = []
y_test = []

test_filenames = []

print("\n=== MEMUAT GAMBAR CNN ===")

for row in split_df.itertuples(index=False):

    class_name = row.label
    filename = row.filename
    subset = row.subset

    image_path = DATASET_DIR / class_name / filename

    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(
            f"Gagal membaca gambar: {image_path}"
        )

    image = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    image = cv2.resize(image, IMG_SIZE)

    # Normalisasi nilai piksel 0-255 menjadi 0-1
    image = image.astype(np.float32) / 255.0

    # Encoding label:
    # healthy = 0
    # powdery_mildew = 1
    label = CLASSES.index(class_name)

    if subset == "training":
        X_train.append(image)
        y_train.append(label)

    elif subset == "validation":
        X_val.append(image)
        y_val.append(label)

    elif subset == "testing":
        X_test.append(image)
        y_test.append(label)
        test_filenames.append(filename)

    else:
        raise ValueError(
            f"Subset tidak dikenal: {subset}"
        )


# Mengubah list menjadi NumPy array
X_train = np.array(X_train, dtype=np.float32)
y_train = np.array(y_train, dtype=np.int32)

X_val = np.array(X_val, dtype=np.float32)
y_val = np.array(y_val, dtype=np.int32)

X_test = np.array(X_test, dtype=np.float32)
y_test = np.array(y_test, dtype=np.int32)


# ==========================================
# 4. RINGKASAN DATASET
# ==========================================

print("\n=== PEMBAGIAN DATA CNN ===")

print("Training  :", len(X_train))
print("Validation:", len(X_val))
print("Testing   :", len(X_test))

print("\nShape masing-masing data:")
print("X_train:", X_train.shape)
print("X_val  :", X_val.shape)
print("X_test :", X_test.shape)

print("\nRentang nilai piksel:")
print("Minimum:", X_train.min())
print("Maksimum:", X_train.max())

print("\nPembagian data CNN berhasil!")


# ==========================================
# 5. MEMBANGUN MODEL CNN
# ==========================================

print("\n=== MEMBANGUN MODEL CNN ===")

cnn_model = keras.Sequential([
    keras.Input(shape=(128, 128, 3)),

    # Convolution Layer 1
    keras.layers.Conv2D(
        32, (3, 3), activation="relu"
    ),
    keras.layers.MaxPooling2D((2, 2)),

    # Convolution Layer 2
    keras.layers.Conv2D(
        64, (3, 3), activation="relu"
    ),
    keras.layers.MaxPooling2D((2, 2)),

    # Convolution Layer 3
    keras.layers.Conv2D(
        128, (3, 3), activation="relu"
    ),
    keras.layers.MaxPooling2D((2, 2)),

    # Flatten dan Fully Connected Layer
    keras.layers.Flatten(),
    keras.layers.Dense(128, activation="relu"),
    keras.layers.Dropout(0.5),

    # Output klasifikasi dua kelas
    keras.layers.Dense(1, activation="sigmoid")
])


# ==========================================
# 6. KOMPILASI MODEL
# ==========================================

cnn_model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

print("\nArsitektur Model CNN:")
cnn_model.summary()


# ==========================================
# 7. TRAINING MODEL CNN
# ==========================================

early_stopping = keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=4,
    restore_best_weights=True
)

print("\n=== MULAI TRAINING CNN ===")

start_training = time.perf_counter()

history = cnn_model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=[early_stopping],
    verbose=1
)

training_time = time.perf_counter() - start_training

print("\nTraining selesai!")
print(f"Waktu training: {training_time:.4f} detik")


# ==========================================
# 8. EVALUASI MODEL PADA DATA TESTING
# ==========================================

print("\n=== EVALUASI MODEL CNN ===")

start_prediction = time.perf_counter()

y_probability = cnn_model.predict(
    X_test,
    verbose=0
).flatten()

prediction_time = time.perf_counter() - start_prediction

# Threshold 0.5 untuk menentukan kelas
y_pred = (y_probability >= 0.5).astype(int)

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test,
    y_pred,
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred,
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_pred,
    zero_division=0
)

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=[0, 1]
)

print(f"\nAccuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1-Score  : {f1:.4f}")

print("\nConfusion Matrix:")
print(cm)

print(f"\nWaktu training : {training_time:.4f} detik")
print(f"Waktu prediksi : {prediction_time:.4f} detik")


# ==========================================
# 9. CLASSIFICATION REPORT
# ==========================================

print("\n=== CLASSIFICATION REPORT ===")

report = classification_report(
    y_test,
    y_pred,
    labels=[0, 1],
    target_names=CLASSES,
    zero_division=0
)

print(report)

with open(
    RESULTS_DIR / "cnn_classification_report.txt",
    "w",
    encoding="utf-8"
) as file:
    file.write(report)


# ==========================================
# 10. VISUALISASI TRAINING HISTORY
# ==========================================

plt.figure(figsize=(12, 5))

# Grafik Accuracy
plt.subplot(1, 2, 1)

plt.plot(
    history.history["accuracy"],
    label="Training Accuracy"
)

plt.plot(
    history.history["val_accuracy"],
    label="Validation Accuracy"
)

plt.title("CNN Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)

# Grafik Loss
plt.subplot(1, 2, 2)

plt.plot(
    history.history["loss"],
    label="Training Loss"
)

plt.plot(
    history.history["val_loss"],
    label="Validation Loss"
)

plt.title("CNN Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)

plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "cnn_training_history.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ==========================================
# 11. VISUALISASI CONFUSION MATRIX
# ==========================================

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=CLASSES
)

display.plot(cmap="Blues", values_format="d")

plt.title("CNN Confusion Matrix")
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "cnn_confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ==========================================
# 12. MENYIMPAN HASIL EVALUASI
# ==========================================

metrics = pd.DataFrame([{
    "model": "CNN",
    "accuracy": accuracy,
    "precision": precision,
    "recall": recall,
    "f1_score": f1,
    "training_time_seconds": training_time,
    "prediction_time_seconds": prediction_time
}])

metrics.to_csv(
    RESULTS_DIR / "cnn_metrics.csv",
    index=False
)


# ==========================================
# 13. MENYIMPAN MODEL CNN
# ==========================================

cnn_model.save(
    MODELS_DIR / "cnn_model.keras"
)


# ==========================================
# 14. MENYIMPAN HASIL PREDIKSI
# ==========================================

prediction_results = pd.DataFrame({
    "filename": test_filenames,

    "actual_label": [
        CLASSES[label] for label in y_test
    ],

    "predicted_label": [
        CLASSES[label] for label in y_pred
    ],

    "confidence": np.where(
        y_pred == 1,
        y_probability,
        1 - y_probability
    )
})

prediction_results.to_csv(
    RESULTS_DIR / "cnn_predictions.csv",
    index=False
)


# ==========================================
# 15. RINGKASAN AKHIR
# ==========================================

print("\n===================================")
print("       HASIL AKHIR MODEL CNN")
print("===================================")

print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1-Score  : {f1:.4f}")

print("\nFile berhasil disimpan:")
print("- models/cnn_model.keras")
print("- results/cnn_metrics.csv")
print("- results/cnn_predictions.csv")
print("- results/cnn_classification_report.txt")
print("- results/cnn_training_history.png")
print("- results/cnn_confusion_matrix.png")

print("\nPROSES TRAINING DAN EVALUASI CNN SELESAI!")
