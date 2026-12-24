
from pathlib import Path
from collections import Counter
from PIL import Image
import matplotlib.pyplot as plt
import random

# 1. Lokasi dataset
DATASET_DIR = Path("dataset")
CLASSES = ["healthy", "powdery_mildew"]

# 2. Mengumpulkan informasi gambar
dataset_info = {}
all_sizes = []
all_formats = []

print("=== EKSPLORASI DATASET CHERRY LEAF ===\n")

for class_name in CLASSES:
    folder = DATASET_DIR / class_name

    image_files = [
        file for file in folder.iterdir()
        if file.suffix.lower() in [".jpg", ".jpeg", ".png"]
    ]

    dataset_info[class_name] = image_files

    for file in image_files:
        with Image.open(file) as img:
            all_sizes.append(img.size)
            all_formats.append(img.format)

    print(f"{class_name}: {len(image_files)} gambar")

# 3. Distribusi kelas
print("\n=== DISTRIBUSI DATASET ===")
total_images = sum(len(files) for files in dataset_info.values())

for class_name, files in dataset_info.items():
    percentage = len(files) / total_images * 100
    print(f"{class_name}: {percentage:.2f}%")

# 4. Ukuran gambar
size_counts = Counter(all_sizes)

print("\n=== UKURAN GAMBAR ===")
for size, count in size_counts.most_common(10):
    print(f"{size[0]} x {size[1]}: {count} gambar")

# 5. Format gambar
print("\n=== FORMAT GAMBAR ===")
for image_format, count in Counter(all_formats).items():
    print(f"{image_format}: {count} gambar")

# 6. Visualisasi distribusi kelas
class_counts = [
    len(dataset_info[class_name])
    for class_name in CLASSES
]

plt.figure(figsize=(8, 5))
plt.bar(CLASSES, class_counts)
plt.title("Distribusi Dataset Cherry Leaf")
plt.xlabel("Kategori")
plt.ylabel("Jumlah Gambar")
plt.tight_layout()
plt.savefig("results/class_distribution.png")
plt.show()

# 7. Contoh gambar setiap kelas
fig, axes = plt.subplots(1, 2, figsize=(10, 5))

for ax, class_name in zip(axes, CLASSES):
    sample_file = random.choice(dataset_info[class_name])

    with Image.open(sample_file) as img:
        ax.imshow(img.convert("RGB"))

    ax.set_title(class_name)
    ax.axis("off")

plt.tight_layout()
plt.savefig("results/sample_images.png")
plt.show()

print("\nEksplorasi dataset selesai!")
