from ultralytics import YOLO
import os

os.chdir(r"d:\Yan Wenya\shiyan4\第4次实验数据及提交格式")

model = YOLO("runs/detect/train-9/weights/best.pt")

model.val(data="data.yaml", plots=True, save=True, project="images", name="confusion_matrix", verbose=False)
print("Confusion matrix saved to images/confusion_matrix/")
