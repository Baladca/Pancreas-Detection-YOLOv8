from ultralytics import YOLO
model = YOLO("pancreas/weights/best.pt")
img = "/home/admin123/Desktop/pancreas_project/n.jpg"
results = model.predict(
    source=img,
    save=True,    
    imgsz=640,
    conf=0.25,
    device=0
)
print("Prediction completed. Saved in runs/segment/predict/")

