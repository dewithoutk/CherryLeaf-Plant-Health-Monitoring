import os
from datetime import datetime, timezone

from dotenv import load_dotenv
from pymongo import MongoClient
from bson import ObjectId

# Membaca konfigurasi dari .env
load_dotenv()

MONGODB_URI = os.getenv("MONGODB_URI")

# Membuat koneksi MongoDB
client = MongoClient(MONGODB_URI)

# Memilih database dan collection
db = client["cherry_leaf_db"]
detection_history = db["detection_history"]
input_images = db["input_images"]


def save_prediction(filename, model, prediction, confidence, treatment, location):
    """
    Menyimpan hasil prediksi dan metadata gambar ke MongoDB.
    """

    # Menyimpan hasil deteksi
    detection_data = {
        "filename": filename,
        "model": model,
        "prediction": prediction,
        "confidence": float(confidence),
        "treatment": treatment,
        "location": location,
        "created_at": datetime.now(timezone.utc)
    }

    result = detection_history.insert_one(detection_data)

    # Menyimpan metadata gambar
    image_data = {
        "source_detection_id": result.inserted_id,
        "filename": filename,
        "location": location,
        "uploaded_at": datetime.now(timezone.utc)
    }

    input_images.insert_one(image_data)

    return str(result.inserted_id)


# Menguji koneksi MongoDB
if __name__ == "__main__":
    try:
        client.admin.command("ping")

        print("Berhasil terhubung ke MongoDB Atlas!")
        print("Database:", db.name)
        print("Collection:", db.list_collection_names())

    except Exception as e:
        print("Koneksi MongoDB gagal:", e)