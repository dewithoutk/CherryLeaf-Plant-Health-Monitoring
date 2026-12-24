import logging
import time

from fastapi import Request

import uuid
import shutil

from datetime import datetime, timezone
from pathlib import Path

from src.database import (
    detection_history,
    input_images
)

import numpy as np
import cv2
import tensorflow as tf

from pathlib import Path
from fastapi import UploadFile, File, HTTPException

import json

from fastapi import UploadFile, File, HTTPException, Form
from fastapi import FastAPI

# Membuat aplikasi FastAPI
app = FastAPI(
    title="Cherry Leaf Disease Detection API",
    description="REST API untuk deteksi penyakit daun cherry",
    version="1.0.0"
)

# Konfigurasi logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)

@app.middleware("http")
async def log_requests(request: Request, call_next):

    start_time = time.time()

    response = await call_next(request)

    process_time = time.time() - start_time

    logger.info(
        f"{request.method} {request.url.path} "
        f"- Status: {response.status_code} "
        f"- Time: {process_time:.4f} seconds"
    )

    response.headers["X-Process-Time"] = str(process_time)

    return response

# Lokasi model CNN
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "cnn_model.keras"

UPLOAD_DIR = BASE_DIR / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)

# Memuat model CNN
cnn_model = tf.keras.models.load_model(MODEL_PATH)

# Label kelas
CLASSES = ["healthy", "powdery_mildew"]

print("Model CNN berhasil dimuat!")

@app.get("/")
def home():
    return {
        "message": "Cherry Leaf Disease Detection API is running!"
    }

@app.get("/health")
def health_check():
    try:
        detection_history.database.command("ping")

        return {
            "status": "healthy",
            "database": "connected"
        }

    except Exception as error:
        logger.error(f"Database health check failed: {error}")

        raise HTTPException(
            status_code=503,
            detail={
                "status": "unhealthy",
                "database": "disconnected"
            }
        )

from src.database import detection_history
from bson import json_util
from fastapi.responses import JSONResponse


@app.get("/history")
def get_history():
    data = list(
        detection_history.find().sort("created_at", -1)
    )

    return JSONResponse(
        content=json.loads(json_util.dumps(data))
    )



@app.get("/statistics")
def get_statistics():
    pipeline = [
        {
            "$match": {
                "is_test": {"$ne": True}
            }
        },
        {
            "$group": {
                "_id": None,
                "total_detections": {"$sum": 1},
                "healthy": {
                    "$sum": {
                        "$cond": [
                            {"$eq": ["$prediction", "healthy"]},
                            1,
                            0
                        ]
                    }
                },
                "powdery_mildew": {
                    "$sum": {
                        "$cond": [
                            {
                                "$in": [
                                    "$prediction",
                                    ["Powdery_mildew", "powdery_mildew"]
                                ]
                            },
                            1,
                            0
                        ]
                    }
                }
            }
        }
    ]

    result = list(detection_history.aggregate(pipeline))

    if not result:
        return {
            "total_detections": 0,
            "healthy": 0,
            "powdery_mildew": 0
        }

    return {
        "total_detections": result[0]["total_detections"],
        "healthy": result[0]["healthy"],
        "powdery_mildew": result[0]["powdery_mildew"]
    }


@app.get("/statistics/location")
def get_location_statistics():

    pipeline = [
        {
            "$match": {
                "is_test": {"$ne": True}
            }
        },
        {
            "$addFields": {
                "normalized_location": {
                    "$toLower": {
                        "$trim": {
                            "input": {
                                "$ifNull": ["$location", ""]
                            }
                        }
                    }
                },
                "normalized_prediction": {
                    "$toLower": "$prediction"
                }
            }
        },
        {
            "$addFields": {
                "final_location": {
                    "$switch": {
                        "branches": [
                            # BALI
                            {
                                "case": {
                                    "$regexMatch": {
                                        "input": "$normalized_location",
                                        "regex": "bali|denpasar|gianyar|badung|tabanan|buleleng|bangli|klungkung|karangasem|jembrana"
                                    }
                                },
                                "then": "Bali"
                            },

                            # DKI JAKARTA
                            {
                                "case": {
                                    "$regexMatch": {
                                        "input": "$normalized_location",
                                        "regex": "jakarta"
                                    }
                                },
                                "then": "DKI Jakarta"
                            },

                            # JAWA BARAT
                            {
                                "case": {
                                    "$regexMatch": {
                                        "input": "$normalized_location",
                                        "regex": "jawa barat|bandung|bogor|depok|bekasi|cimahi|sukabumi|cirebon|garut|tasikmalaya|karawang|purwakarta|sumedang|subang|majalengka|kuningan|ciamis|banjar"
                                    }
                                },
                                "then": "Jawa Barat"
                            },

                            # SUMATERA UTARA
                            {
                                "case": {
                                    "$regexMatch": {
                                        "input": "$normalized_location",
                                        "regex": "sumatera utara|sumatra utara|medan|binjai|pematangsiantar|tebing tinggi|sibolga|tanjungbalai|padangsidimpuan|nias"
                                    }
                                },
                                "then": "Sumatera Utara"
                            }
                        ],
                        "default": "$normalized_location"
                    }
                }
            }
        },
        {
            "$match": {
                "final_location": {
                    "$nin": [
                        "",
                        "string",
                        "12345",
                        "belum ditentukan"
                    ]
                }
            }
        },
        {
            "$group": {
                "_id": "$final_location",
                "total_detections": {"$sum": 1},
                "healthy": {
                    "$sum": {
                        "$cond": [
                            {"$eq": ["$normalized_prediction", "healthy"]},
                            1,
                            0
                        ]
                    }
                },
                "powdery_mildew": {
                    "$sum": {
                        "$cond": [
                            {"$eq": ["$normalized_prediction", "powdery_mildew"]},
                            1,
                            0
                        ]
                    }
                }
            }
        },
        {
            "$sort": {
                "total_detections": -1
            }
        }
    ]

    result = list(detection_history.aggregate(pipeline))

    return [
        {
            "location": item["_id"],
            "total_detections": item["total_detections"],
            "healthy": item["healthy"],
            "powdery_mildew": item["powdery_mildew"]
        }
        for item in result
    ]

@app.post("/predict")
async def predict_image(
    file: UploadFile = File(...),
    location: str = Form(...)
):

    # Validasi lokasi
    location = " ".join(location.strip().split()).title()

    if not location:
        raise HTTPException(
            status_code=400,
            detail="Lokasi pengambilan gambar wajib diisi."
        )

    if len(location) > 150:
        raise HTTPException(
            status_code=400,
            detail="Lokasi maksimal 150 karakter."
        )

        # Menolak lokasi berupa placeholder
    invalid_locations = ["string", "test", "null", "none"]

    if location.lower() in invalid_locations:
        raise HTTPException(
            status_code=400,
            detail="Masukkan lokasi yang sebenarnya."
        )

    # Menolak lokasi yang hanya berisi angka
    if not any(char.isalpha() for char in location):
        raise HTTPException(
            status_code=400,
            detail="Lokasi harus berupa nama wilayah, bukan angka."
        )

    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="Nama file tidak boleh kosong."
        )

    # 1. Validasi format gambar
    allowed_types = ["image/jpeg", "image/png"]

    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail="File harus berupa gambar JPG atau PNG."
        )

    # 2. Membaca gambar
    contents = await file.read()

    if not contents:
        raise HTTPException(
            status_code=400,
            detail="File gambar kosong."
        )

    image_array = np.frombuffer(contents, np.uint8)
    image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)

    if image is None:
        raise HTTPException(
            status_code=400,
            detail="Gambar tidak dapat dibaca."
        )

    # Validasi sederhana: mendeteksi keberadaan warna hijau
    hsv_image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    lower_green = np.array([25, 30, 30])
    upper_green = np.array([100, 255, 255])

    green_mask = cv2.inRange(
        hsv_image,
        lower_green,
        upper_green
    )

    green_ratio = (
        cv2.countNonZero(green_mask) /
        (image.shape[0] * image.shape[1])
    )

    if green_ratio < 0.05:
        raise HTTPException(
            status_code=400,
            detail="Gambar tidak terdeteksi sebagai daun. Silakan unggah foto daun ceri."
        )

    # 3. Preprocessing gambar
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (128, 128))
    image = image.astype(np.float32) / 255.0
    image = np.expand_dims(image, axis=0)

    # 4. Prediksi menggunakan CNN
    probability = float(
        cnn_model.predict(image, verbose=0)[0][0]
    )

    predicted_index = 1 if probability >= 0.5 else 0
    prediction = CLASSES[predicted_index]

    if prediction == "Powdery_mildew":
        prediction = "powdery_mildew"

    confidence = (
        probability if predicted_index == 1
        else 1 - probability
    ) * 100

    # 5. Rekomendasi penanganan
    if prediction == "healthy":
        treatment = (
            "Daun terdeteksi sehat. Pertahankan perawatan "
            "tanaman, jaga kebersihan area tanam, "
            "dan lakukan pemantauan rutin."
        )
    else:
        treatment = (
            "Powdery Mildew terdeteksi. Pisahkan bagian "
            "tanaman yang terinfeksi, jaga sirkulasi udara, "
            "dan konsultasikan penggunaan fungisida yang "
            "sesuai kepada petugas pertanian."
        )

    # 6. Menyimpan gambar asli
    file_extension = Path(file.filename).suffix.lower()

    if file_extension not in [".jpg", ".jpeg", ".png"]:
        raise HTTPException(
            status_code=400,
            detail="Ekstensi file tidak didukung."
        )

    saved_filename = f"{uuid.uuid4()}{file_extension}"
    image_path = UPLOAD_DIR / saved_filename

    with open(image_path, "wb") as image_file:
        image_file.write(contents)

    # 7. Menyimpan hasil deteksi ke MongoDB
    detection_data = {
        "filename": file.filename,
        "model": "CNN",
        "prediction": prediction,
        "confidence": round(confidence, 2),
        "treatment": treatment,
        "location": location,
        "created_at": datetime.now(timezone.utc)
    }

    detection_result = detection_history.insert_one(
        detection_data
    )

    # 8. Menyimpan metadata gambar
    image_data = {
        "source_detection_id": detection_result.inserted_id,
        "filename": file.filename,
        "stored_filename": saved_filename,
        "file_path": str(image_path.relative_to(BASE_DIR)),
        "location": location,
        "uploaded_at": datetime.now(timezone.utc)
    }

    input_images.insert_one(image_data)

    # 9. Mengembalikan hasil prediksi
    return {
        "message": "Prediksi berhasil dan data tersimpan.",
        "filename": file.filename,
        "model": "CNN",
        "prediction": prediction,
        "confidence": round(confidence, 2),
        "treatment": treatment,
        "detection_id": str(detection_result.inserted_id)
    }