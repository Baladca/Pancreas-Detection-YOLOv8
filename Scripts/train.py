from ultralytics import YOLO
import numpy as np
import os

model = YOLO("yolov8m-seg.pt")

model.train(
    data="data.yaml",
    epochs=300,
    patience=25,
    imgsz=640,
    batch=16,
    device=0,
    lr0=0.001,
    lrf=0.01,
    optimizer="SGD",
    momentum=0.937,
    weight_decay=0.0005,
    warmup_epochs=3,
    warmup_bias_lr=0.05,
    hsv_h=0.015,
    hsv_s=0.7,
    hsv_v=0.4,
    degrees=10,
    translate=0.1,
    scale=0.5,
    fliplr=0.5,
    mosaic=1.0,
    mixup=0.1,
    project="pancreas",
    name="",
    save=True,
    save_period=10
)


best_model_path = "pancreas/weights/best.pt"

if not os.path.exists(best_model_path):
    raise FileNotFoundError(f"best.pt not found at {best_model_path}")

best = YOLO(best_model_path)
metrics = best.val()

cm = metrics.confusion_matrix.matrix


TP = cm.trace()
Total = cm.sum()
overall_accuracy = TP / Total

print("\n============================")
print("CONFUSION MATRIX")
print("============================")
print(cm)

print(f"\nOverall Accuracy: {overall_accuracy*100:.2f}%")
print("============================\n")


pt_model = best.model
os.makedirs("all_matrices", exist_ok=True)

print("\nSaving all model weight matrices...")

for name, param in pt_model.state_dict().items():
    save_name = name.replace('.', '_') + ".npy"
    np.save(f"all_matrices/{save_name}", param.cpu().numpy())
    print(f"Saved: {save_name}  Shape: {tuple(param.shape)}")

print("\nAll matrices saved in 'all_matrices/' folder.")
print(f"Final Accuracy = {overall_accuracy*100:.2f}%\n")

