from fastapi import FastAPI, UploadFile
from ultralytics import YOLO
from PIL import Image
import io

app = FastAPI()
model = YOLO("best_edge_cases.pt")

@app.post("/predict/")
async def predict(file: UploadFile):
    image = Image.open(io.BytesIO(await file.read()))
    results = model(image)

    predictions = []
    label_counts = {}

    for box in results[0].boxes:
        class_id = int(box.cls[0])
        confidence = round(float(box.conf[0]), 2)
        label = results[0].names[class_id]

        predictions.append({
            "label": label,
            "confidence": confidence
        })

        #counts num of times each label appears
        label_counts[label] = label_counts.get(label,0) + 1

    return {
        "predictions": predictions,
        "label_counts": label_counts
    }