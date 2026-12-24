
from pathlib import Path
import time
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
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

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"
MODELS_DIR = BASE_DIR / "models"

RESULTS_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)

DATA_PATH = RESULTS_DIR / "extracted_features.csv"
SPLIT_PATH = RESULTS_DIR / "shared_data_split.csv"

# ==========================================
# 2. MEMUAT DATASET DAN PEMBAGIAN DATA
# ==========================================

df = pd.read_csv(DATA_PATH)
split_df = pd.read_csv(SPLIT_PATH)

# Menggabungkan fitur dengan pembagian data
df = df.merge(
    split_df,
    on=["filename", "label"],
    how="inner",
    validate="one_to_one"
)

if len(df) != len(split_df):
    raise ValueError("Jumlah data fitur dan pembagian data tidak sesuai!")

feature_columns = [
    column for column in df.columns
    if column.startswith("feature_")
]

train_data = df[df["subset"] == "training"]
test_data = df[df["subset"] == "testing"]

X_train = train_data[feature_columns]
y_train = train_data["label"]

X_test = test_data[feature_columns]
y_test = test_data["label"]

print("=== DATASET SVM ===")
print("Jumlah sampel:", len(df))
print("Jumlah fitur:", len(feature_columns))

print("\n=== PEMBAGIAN DATA ===")
print("Data training:", len(X_train))
print("Data testing:", len(X_test))

# ==========================================
# 3. STANDARDISASI FITUR
# ==========================================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ==========================================
# 4. TRAINING MODEL SVM
# ==========================================

svm_model = SVC(
    kernel="rbf",
    C=1.0,
    gamma="scale"
)

start_training = time.perf_counter()

svm_model.fit(X_train_scaled, y_train)

training_time = time.perf_counter() - start_training

# ==========================================
# 5. PREDIKSI DATA TESTING
# ==========================================

start_prediction = time.perf_counter()

y_pred = svm_model.predict(X_test_scaled)

prediction_time = time.perf_counter() - start_prediction

# ==========================================
# 6. EVALUASI MODEL
# ==========================================

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test,
    y_pred,
    pos_label="powdery_mildew",
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred,
    pos_label="powdery_mildew",
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_pred,
    pos_label="powdery_mildew",
    zero_division=0
)

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=["healthy", "powdery_mildew"]
)

print("\n=== HASIL EVALUASI SVM ===")
print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1-Score  : {f1:.4f}")

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    labels=["healthy", "powdery_mildew"],
    zero_division=0
))

print("Confusion Matrix:")
print(cm)

# ==========================================
# 7. WAKTU KOMPUTASI
# ==========================================

print("\n=== WAKTU KOMPUTASI ===")
print(f"Training time  : {training_time:.4f} detik")
print(f"Prediction time: {prediction_time:.4f} detik")

# ==========================================
# 8. VISUALISASI CONFUSION MATRIX
# ==========================================

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Healthy", "Powdery Mildew"]
)

display.plot(cmap="Blues", values_format="d")

plt.title("Confusion Matrix - SVM")
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "svm_confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# ==========================================
# 9. MENYIMPAN MODEL DAN SCALER
# ==========================================

joblib.dump(
    svm_model,
    MODELS_DIR / "svm_model.pkl"
)

joblib.dump(
    scaler,
    MODELS_DIR / "svm_scaler.pkl"
)

# ==========================================
# 10. MENYIMPAN HASIL EVALUASI
# ==========================================

metrics = pd.DataFrame([{
    "model": "SVM",
    "accuracy": accuracy,
    "precision": precision,
    "recall": recall,
    "f1_score": f1,
    "training_time_seconds": training_time,
    "prediction_time_seconds": prediction_time
}])

metrics.to_csv(
    RESULTS_DIR / "svm_metrics.csv",
    index=False
)

# ==========================================
# 11. MENYIMPAN HASIL PREDIKSI
# ==========================================

prediction_results = pd.DataFrame({
    "filename": test_data["filename"].values,
    "actual_label": y_test.values,
    "predicted_label": y_pred
})

prediction_results.to_csv(
    RESULTS_DIR / "svm_predictions.csv",
    index=False
)

print("\nModel SVM dan scaler berhasil disimpan.")
print("Hasil evaluasi tersimpan di folder results.")
print("PROSES TRAINING DAN EVALUASI SVM SELESAI!")
