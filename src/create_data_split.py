
from pathlib import Path
import pandas as pd

from sklearn.model_selection import train_test_split

# ==========================================
# 1. KONFIGURASI
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"

DATA_PATH = RESULTS_DIR / "extracted_features.csv"
OUTPUT_PATH = RESULTS_DIR / "shared_data_split.csv"

RANDOM_STATE = 42

# ==========================================
# 2. MEMUAT DATASET
# ==========================================

df = pd.read_csv(DATA_PATH)

print("Jumlah data:", len(df))

# ==========================================
# 3. MEMBAGI TRAINING DAN SISA DATA
# ==========================================

train_data, remaining_data = train_test_split(
    df,
    test_size=0.30,
    random_state=RANDOM_STATE,
    stratify=df["label"]
)

# ==========================================
# 4. MEMBAGI VALIDATION DAN TESTING
# ==========================================

validation_data, testing_data = train_test_split(
    remaining_data,
    test_size=0.50,
    random_state=RANDOM_STATE,
    stratify=remaining_data["label"]
)

# ==========================================
# 5. MEMBERIKAN LABEL PEMBAGIAN
# ==========================================

train_data = train_data.copy()
validation_data = validation_data.copy()
testing_data = testing_data.copy()

train_data["subset"] = "training"
validation_data["subset"] = "validation"
testing_data["subset"] = "testing"

# ==========================================
# 6. MENGGABUNGKAN DATA
# ==========================================

split_data = pd.concat([
    train_data,
    validation_data,
    testing_data
], ignore_index=True)

split_data = split_data[
    ["filename", "label", "subset"]
]

split_data.to_csv(OUTPUT_PATH, index=False)

# ==========================================
# 7. RINGKASAN HASIL
# ==========================================

print("\n=== PEMBAGIAN DATA BERSAMA ===")

print(split_data["subset"].value_counts())

print("\nDistribusi kelas:")
print(
    split_data.groupby(["subset", "label"])
    .size()
)

print("\nFile tersimpan:", OUTPUT_PATH)
print("\nPembagian data selesai!")
