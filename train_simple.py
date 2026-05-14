from ultralytics import YOLO
import os

# 设置环境变量避免下载字体
os.environ['YOLO_VERBOSE'] = 'False'

def train_model():
    # 加载预训练模型
    model = YOLO('yolov8n.pt')
    
    # 训练配置
    results = model.train(
        data='data.yaml',
        epochs=50,
        imgsz=416,
        batch=32,
        lr0=0.01,
        optimizer='SGD',
        workers=0,  # 禁用多线程避免问题
        device='cpu',
        verbose=True,
        save=True,
        val=True,
        cache=False,
        plots=False,  # 禁用绘图避免字体问题
    )
    
    return results

if __name__ == '__main__':
    train_model()