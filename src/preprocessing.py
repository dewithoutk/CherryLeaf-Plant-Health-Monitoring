
from pathlib import Path
import cv2
import numpy as np
import matplotlib.pyplot as plt
import csv

# ==========================================
# 1. KONFIGURASI
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "dataset"
RESULTS_DIR = BASE_DIR / "results"

RESULTS_DIR.mkdir(exist_ok=True)

IMG_SIZE = (128, 128)

CLASSES = ["healthy", "powdery_mildew"]


# ==========================================
# 2. FUNGSI PREPROCESSING
# ==========================================

def preprocess_image(image_path):
    """
    Membaca gambar, mengubah warna BGR menjadi RGB,
    melakukan resize, dan normalisasi piksel.
    """

    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(f"Gambar tidak dapat dibaca: {image_path}")

    # Mengubah BGR menjadi RGB
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Resize gambar
    resized = cv2.resize(image, IMG_SIZE)

    # Normalisasi nilai piksel menjadi 0-1
    normalized = resized.astype(np.float32) / 255.0

    return image, normalized


# ==========================================
# 3. PENGUJIAN SELURUH DATASET
# ==========================================

evaluation_results = []
total_images = 0
failed_images = 0

print("=== PREPROCESSING DATASET CHERRY LEAF ===\n")

for class_name in CLASSES:

    folder = DATASET_DIR / class_name

    image_files = [
        file for file in folder.iterdir()
        if file.suffix.lower() in [".jpg", ".jpeg", ".png"]
    ]

    success_count = 0

    for image_path in image_files:

        try:
            original, processed = preprocess_image(image_path)

            original_height, original_width = original.shape[:2]
            processed_height, processed_width = processed.shape[:2]

            evaluation_results.append({
                "class": class_name,
                "filename": image_path.name,
                "original_size": f"{original_width}x{original_height}",
                "processed_size": f"{processed_width}x{processed_height}",
                "original_min": int(original.min()),
                "original_max": int(original.max()),
                "processed_min": float(processed.min()),
                "processed_max": float(processed.max())
            })

            success_count += 1
            total_images += 1

        except Exception as error:
            print(f"Gagal: {image_path.name} - {error}")
            failed_images += 1

    print(f"{class_name}: {success_count} gambar berhasil diproses")


# ==========================================
# 4. MENYIMPAN HASIL EVALUASI
# ==========================================

csv_path = RESULTS_DIR / "preprocessing_evaluation.csv"

with open(csv_path, "w", newline="", encoding="utf-8") as file:

    fieldnames = [
        "class",
        "filename",
        "original_size",
        "processed_size",
        "original_min",
        "original_max",
        "processed_min",
        "processed_max"
    ]

    writer = csv.DictWriter(file, fieldnames=fieldnames)

    writer.writeheader()
    writer.writerows(evaluation_results)


# ==========================================
# 5. VISUALISASI SEBELUM DAN SESUDAH
# ==========================================

fig, axes = plt.subplots(2, 2, figsize=(10, 8))

for row, class_name in enumerate(CLASSES):

    folder = DATASET_DIR / class_name

    image_files = [
        file for file in folder.iterdir()
        if file.suffix.lower() in [".jpg", ".jpeg", ".png"]
    ]

    sample_path = image_files[0]

    original, processed = preprocess_image(sample_path)

    axes[row, 0].imshow(original)
    axes[row, 0].set_title(f"{class_name} - Original")
    axes[row, 0].axis("off")

    axes[row, 1].imshow(processed)
    axes[row, 1].set_title(f"{class_name} - Preprocessed")
    axes[row, 1].axis("off")

plt.suptitle("Perbandingan Citra Sebelum dan Sesudah Preprocessing")
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "preprocessing_comparison.png",
    dpi=150
)

plt.show()


# ==========================================
# 6. RINGKASAN HASIL
# ==========================================

print("\n=== RINGKASAN PREPROCESSING ===")
print(f"Total gambar berhasil diproses : {total_images}")
print(f"Total gambar gagal diproses    : {failed_images}")
print(f"Ukuran awal                   : 256 x 256")
print(f"Ukuran setelah resize         : {IMG_SIZE[0]} x {IMG_SIZE[1]}")
print("Rentang piksel awal           : 0 - 255")
print("Rentang piksel normalisasi    : 0 - 1")

print("\nHasil evaluasi tersimpan di:")
print(csv_path)

print("\nPreprocessing selesai!")
