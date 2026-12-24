from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from skimage.feature import graycomatrix, graycoprops

# ==========================================
# 1. KONFIGURASI
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "dataset"
RESULTS_DIR = BASE_DIR / "results"

RESULTS_DIR.mkdir(exist_ok=True)

CLASSES = ["healthy", "powdery_mildew"]

IMG_SIZE = (128, 128)
HIST_BINS = 8
GLCM_LEVELS = 8


# ==========================================
# 2. EKSTRAKSI FITUR WARNA RGB
# ==========================================

def extract_rgb_histogram(image):
    features = []

    for channel in range(3):
        histogram = cv2.calcHist(
            [image],
            [channel],
            None,
            [HIST_BINS],
            [0, 256]
        )

        histogram = cv2.normalize(
            histogram,
            None,
            alpha=0,
            beta=1,
            norm_type=cv2.NORM_MINMAX
        )

        features.extend(histogram.flatten())

    return features


# ==========================================
# 3. EKSTRAKSI FITUR TEKSTUR GLCM
# ==========================================

def extract_glcm_features(image):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    # Kuantisasi grayscale menjadi 8 tingkat keabuan
    quantized = (gray // 32).astype(np.uint8)

    glcm = graycomatrix(
        quantized,
        distances=[1],
        angles=[0],
        levels=GLCM_LEVELS,
        symmetric=True,
        normed=True
    )

    properties = [
        "contrast",
        "dissimilarity",
        "homogeneity",
        "energy",
        "correlation"
    ]

    features = []

    for prop in properties:
        value = graycoprops(glcm, prop)[0, 0]
        features.append(float(value))

    return features


# ==========================================
# 4. GABUNGKAN FITUR
# ==========================================

def extract_features(image_path):
    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(f"Gagal membaca: {image_path}")

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    image = cv2.resize(image, IMG_SIZE)

    rgb_features = extract_rgb_histogram(image)
    glcm_features = extract_glcm_features(image)

    return rgb_features + glcm_features


# ==========================================
# 5. EKSTRAKSI SELURUH DATASET
# ==========================================

feature_data = []

print("=== FEATURE EXTRACTION ===\n")

for class_name in CLASSES:

    folder = DATASET_DIR / class_name

    image_files = sorted([
        file for file in folder.iterdir()
        if file.suffix.lower() in [".jpg", ".jpeg", ".png"]
    ])

    success = 0

    for image_path in image_files:

        try:
            features = extract_features(image_path)

            row = {
                "filename": image_path.name,
                "label": class_name
            }

            for index, value in enumerate(features):
                row[f"feature_{index + 1}"] = value

            feature_data.append(row)
            success += 1

        except Exception as error:
            print(f"Gagal: {image_path.name} - {error}")

    print(f"{class_name}: {success} gambar berhasil diekstraksi")


# ==========================================
# 6. SIMPAN HASIL EKSTRAKSI
# ==========================================

df = pd.DataFrame(feature_data)

output_path = RESULTS_DIR / "extracted_features.csv"

df.to_csv(output_path, index=False)

print("\n=== HASIL FEATURE EXTRACTION ===")
print("Jumlah data:", len(df))
print("Jumlah fitur:", len(df.columns) - 2)
print("Ukuran dataset fitur:", df.shape)

print("\nContoh hasil fitur:")
print(df.head())

print("\nFile tersimpan:", output_path)
print("\nFeature extraction selesai!")

# ==========================================
# 7. VISUALISASI HASIL FEATURE EXTRACTION
# ==========================================

print("\n=== VISUALISASI FEATURE EXTRACTION ===")

# Pisahkan fitur berdasarkan kelas
healthy_data = df[df["label"] == "healthy"]
powdery_data = df[df["label"] == "powdery_mildew"]

# ------------------------------------------
# A. VISUALISASI HISTOGRAM RGB
# ------------------------------------------

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

channels = ["Red", "Green", "Blue"]
channel_ranges = [
    range(1, 9),
    range(9, 17),
    range(17, 25)
]

for i, channel in enumerate(channels):

    feature_columns = [
        f"feature_{index}" for index in channel_ranges[i]
    ]

    healthy_mean = healthy_data[feature_columns].mean()
    powdery_mean = powdery_data[feature_columns].mean()

    x = np.arange(HIST_BINS)
    width = 0.35

    axes[i].bar(
        x - width / 2,
        healthy_mean,
        width,
        label="Healthy"
    )

    axes[i].bar(
        x + width / 2,
        powdery_mean,
        width,
        label="Powdery Mildew"
    )

    axes[i].set_title(f"{channel} Channel")
    axes[i].set_xlabel("Histogram Bin")
    axes[i].set_ylabel("Average Normalized Value")
    axes[i].set_xticks(x)
    axes[i].legend()

plt.suptitle("RGB Color Histogram Comparison", fontsize=14)
plt.tight_layout()

rgb_output = RESULTS_DIR / "rgb_histogram_comparison.png"
plt.savefig(rgb_output, dpi=300, bbox_inches="tight")
plt.close()

# ------------------------------------------
# B. VISUALISASI FITUR TEKSTUR GLCM
# ------------------------------------------

glcm_columns = [
    "feature_25",
    "feature_26",
    "feature_27",
    "feature_28",
    "feature_29"
]

glcm_names = [
    "Contrast",
    "Dissimilarity",
    "Homogeneity",
    "Energy",
    "Correlation"
]

fig, axes = plt.subplots(1, 5, figsize=(17, 5))

for i, column in enumerate(glcm_columns):

    axes[i].boxplot(
        [
            healthy_data[column].dropna(),
            powdery_data[column].dropna()
        ],
        tick_labels=["Healthy", "Powdery"]
    )

    axes[i].set_title(glcm_names[i])
    axes[i].set_ylabel("Feature Value")
    axes[i].tick_params(axis="x", labelrotation=20)

plt.suptitle("GLCM Texture Feature Comparison", fontsize=14)
plt.tight_layout()

glcm_output = RESULTS_DIR / "glcm_feature_comparison.png"
plt.savefig(glcm_output, dpi=300, bbox_inches="tight")
plt.close()

print("Visualisasi RGB:", rgb_output)
print("Visualisasi GLCM:", glcm_output)
print("\nVisualisasi feature extraction selesai!")
