import shutil
import os

os.chdir(r"d:\Yan Wenya\shiyan4\第4次实验数据及提交格式")

src_folders = [
    "runs/detect/images/pred_0",
    "runs/detect/images/pred_1",
    "runs/detect/images/pred_2",
    "runs/detect/images/pred_3"
]

for src in src_folders:
    if os.path.exists(src):
        for f in os.listdir(src):
            if f.endswith('.jpg'):
                shutil.copy(os.path.join(src, f), "images/")

print("Prediction images copied to images/")

for f in os.listdir("images/"):
    print(f" - {f}")
