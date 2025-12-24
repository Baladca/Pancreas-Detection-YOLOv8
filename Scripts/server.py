import os
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from PIL import Image
import io
import base64
import numpy as np
import cv2
from ultralytics import YOLO
import torch
os.environ['ULTRALYTICS_NO_WARNINGS'] = '1'

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/static", StaticFiles(directory="."), name="static")
pt_model_path = "./pancreas.pt"
device = 'cuda' if torch.cuda.is_available() else 'cpu'
model = YOLO(pt_model_path)  # <- best.pt loaded here
class_names = {0: "Abnormal", 1: "Normal"}
def pil_to_cv2(img: Image.Image):
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
def overlay_boxes_on_image(image: np.ndarray, boxes, classes, scores):
    annotated = image.copy()
    for box, cls, conf in zip(boxes, classes, scores):
        x1, y1, x2, y2 = map(int, box)
        label = class_names.get(int(cls), str(int(cls)))
        color = (0, 0, 255) if label == "Abnormal" else (0, 255, 0)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        cv2.putText(annotated, f"{label} {conf*100:.1f}%", (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return annotated
@app.get("/")
def serve_index():
    return FileResponse("index.html") 
@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    image_bytes = await file.read()
    image_pil = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    orig_image = pil_to_cv2(image_pil)
    results = model.predict(source=image_pil, imgsz=640, conf=0.25, device=device)
    result = results[0]
    if result.boxes is not None and len(result.boxes) > 0:
        boxes = result.boxes.xyxy.cpu().numpy()
        classes = result.boxes.cls.cpu().numpy()
        scores = result.boxes.conf.cpu().numpy()
        max_idx = np.argmax(scores)
        overall_class = class_names.get(int(classes[max_idx]), "Unknown")
        confidence = float(scores[max_idx])
        annotated_image = overlay_boxes_on_image(orig_image, boxes, classes, scores)
    else:
        overall_class = "No Detection"
        confidence = 0.0
        annotated_image = orig_image
    _, buffer = cv2.imencode(".jpg", annotated_image)
    annotated_base64 = base64.b64encode(buffer).decode("utf-8")
    detections = [{"label": overall_class, "score": confidence}]
    return {
        "annotated_image": annotated_base64,
        "detections": detections
    }

