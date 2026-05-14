from ultralytics import YOLO
import os

os.chdir(r"d:\Yan Wenya\shiyan4\第4次实验数据及提交格式")

model = YOLO("runs/detect/train-9/weights/best.pt")

test_images = [
    "test/images/000003_jpg.rf.8511b9c219dbf9799a6d58900b15917d.jpg",
    "test/images/000006_jpg.rf.89610ec419ccfab22f8314026b90ee26.jpg",
    "test/images/000012_jpg.rf.a2e9009c1ca91c2272045589701123f0.jpg",
    "test/images/000041_jpg.rf.89c814e3db33e70112e3447d54bb42c6.jpg"
]

for i, img_path in enumerate(test_images):
    results = model.predict(source=img_path, conf=0.1, iou=0.5, save=True, project="images", name=f"pred_{i}", verbose=False)
    print(f"Saved prediction {i+1}: images/pred_{i}")

print("Prediction images saved!")
