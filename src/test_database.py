from database import save_prediction

result_id = save_prediction(
    filename="test_cherry_leaf.jpg",
    model="CNN",
    prediction="healthy",
    confidence=99.5,
    treatment="Daun sehat, lakukan pemantauan rutin.",
    location="Denpasar, Bali"
)

print("Data berhasil disimpan!")
print("Detection ID:", result_id)