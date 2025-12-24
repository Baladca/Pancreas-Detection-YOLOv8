import os
from ultralytics import YOLO
import cv2
tflite_model_path = "pancreas/weights/best.pt"
test_folder = "/home/admin123/Desktop/pancreas_project/dataset/test/images"
output_dir = "/home/admin123/Desktop/pancreas_project/runs/predict"
os.makedirs(output_dir, exist_ok=True)
model = YOLO(tflite_model_path, task='segment')
class_names = {1: 'pancreas'}
for img_file in os.listdir(test_folder):
    if img_file.lower().endswith(('.jpg', '.jpeg', '.png')):
        img_path = os.path.join(test_folder, img_file)
        print(f"Processing {img_path}...")
        results = model.predict(
            source=img_path,
            save=True,
            save_dir=output_dir,
            imgsz=640,
            conf=0.25,
            device='cpu'
        )
        for result in results:
            if result.boxes is not None:
                for box, conf, cls in zip(result.boxes.xyxy, result.boxes.conf, result.boxes.cls):
                    cls_name = class_names.get(int(cls), str(int(cls)))
                    print(f"Image: {img_file}, Box: {box}, Conf: {conf:.2f}, Class: {cls_name}")
            if result.masks is not None:
                print(f"Image: {img_file}, Masks shape: {result.masks.data.shape}")
print(f"\nAll predictions saved in {output_dir}/")

