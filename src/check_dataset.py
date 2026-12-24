from pathlib import Path

# Lokasi dataset
DATASET_DIR = Path("dataset")

# Kategori dataset
classes = ["healthy", "powdery_mildew"]

total_images = 0

print("=== DATASET CHERRY LEAF ===\n")

for class_name in classes:
    folder = DATASET_DIR / class_name

    images = [
        file for file in folder.iterdir()
        if file.suffix.lower() in [".jpg", ".jpeg", ".png"]
    ]

    count = len(images)
    total_images += count

    print(f"{class_name}: {count} gambar")

print("\n----------------------------")
print(f"TOTAL GAMBAR: {total_images}")
print("----------------------------")