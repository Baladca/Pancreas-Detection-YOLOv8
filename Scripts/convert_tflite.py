from ultralytics import YOLO
import os
model = YOLO("pancreas/weights/best.pt")
print("Exporting TFLite ...")
model.export(format="tflite")
tflite_source = "pancreas/weights/best.tflite"
export_dir = "tflite_export"
os.makedirs(export_dir, exist_ok=True)
tflite_target = os.path.join(export_dir, "pancreas.tflite")
if os.path.exists(tflite_source):
    os.rename(tflite_source, tflite_target)
    print(f"\n TFLite model saved as: {tflite_target}")
else:
    print(" ERROR: TFLite file not found:", tflite_source)

