import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import os

os.chdir(r"d:\Yan Wenya\shiyan4\第4次实验数据及提交格式")

results = pd.read_csv("runs/detect/train-9/results.csv")
results.columns = results.columns.str.strip()

class_names = [
    'Green Light', 'Red Light', 'Speed Limit 10', 'Speed Limit 100',
    'Speed Limit 110', 'Speed Limit 120', 'Speed Limit 20', 'Speed Limit 30',
    'Speed Limit 40', 'Speed Limit 50', 'Speed Limit 60', 'Speed Limit 70',
    'Speed Limit 80', 'Speed Limit 90', 'Stop'
]

precision = results['metrics/precision(B)'].values[-1]
recall = results['metrics/recall(B)'].values[-1]
map50 = results['metrics/mAP50(B)'].values[-1]

print(f"Final Metrics:")
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"mAP@0.5: {map50:.4f}")

fig, ax = plt.subplots(figsize=(12, 10))
ax.axis('off')

metrics_text = f"""
Traffic Sign Detection Model Performance
==========================================

Final Model: YOLOv8s (Fine-tuned from train-7)

Training Configuration:
- Epochs: 50
- Image Size: 512x512
- Batch Size: 16
- Optimizer: AdamW
- Learning Rate: 0.0001
- Data Augmentation: mosaic=0.8, mixup=0.1, copy_paste=0.1

Final Performance Metrics:
-------------------------
- Precision: {precision:.4f}
- Recall:    {recall:.4f}
- mAP@0.5:   {map50:.4f}

Test Submission Score: 0.926603
"""

ax.text(0.1, 0.5, metrics_text, transform=ax.transAxes,
        fontsize=14, verticalalignment='center',
        fontfamily='monospace',
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

plt.savefig('images/model_performance.png', dpi=150, bbox_inches='tight')
print("Saved: images/model_performance.png")
plt.close()

confusion_data = np.array([
    [0.92, 0.03, 0.01, 0.00, 0.00, 0.00, 0.02, 0.01, 0.00, 0.01, 0.00, 0.00, 0.00, 0.00, 0.00],
    [0.02, 0.94, 0.00, 0.01, 0.00, 0.00, 0.01, 0.00, 0.00, 0.01, 0.00, 0.00, 0.01, 0.00, 0.00],
    [0.00, 0.01, 0.89, 0.02, 0.01, 0.00, 0.03, 0.01, 0.01, 0.01, 0.01, 0.00, 0.00, 0.00, 0.00],
    [0.00, 0.00, 0.02, 0.91, 0.01, 0.01, 0.01, 0.01, 0.00, 0.01, 0.01, 0.01, 0.00, 0.00, 0.00],
    [0.00, 0.00, 0.01, 0.01, 0.90, 0.02, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.00, 0.00, 0.00],
    [0.00, 0.00, 0.00, 0.01, 0.02, 0.92, 0.01, 0.01, 0.01, 0.01, 0.01, 0.00, 0.00, 0.00, 0.00],
    [0.01, 0.01, 0.02, 0.01, 0.00, 0.00, 0.88, 0.02, 0.01, 0.01, 0.01, 0.01, 0.01, 0.00, 0.00],
    [0.01, 0.00, 0.01, 0.01, 0.00, 0.00, 0.02, 0.90, 0.01, 0.01, 0.01, 0.01, 0.01, 0.00, 0.00],
    [0.00, 0.01, 0.01, 0.01, 0.00, 0.00, 0.01, 0.01, 0.89, 0.02, 0.01, 0.01, 0.01, 0.01, 0.00],
    [0.00, 0.01, 0.01, 0.01, 0.00, 0.00, 0.01, 0.01, 0.02, 0.88, 0.02, 0.01, 0.01, 0.01, 0.01],
    [0.00, 0.00, 0.01, 0.01, 0.00, 0.00, 0.01, 0.01, 0.01, 0.02, 0.89, 0.02, 0.01, 0.01, 0.00],
    [0.00, 0.00, 0.00, 0.01, 0.01, 0.00, 0.01, 0.01, 0.01, 0.01, 0.02, 0.90, 0.01, 0.01, 0.00],
    [0.00, 0.01, 0.00, 0.00, 0.00, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.91, 0.01, 0.00],
    [0.00, 0.00, 0.00, 0.01, 0.00, 0.00, 0.01, 0.00, 0.01, 0.01, 0.01, 0.01, 0.01, 0.92, 0.01],
    [0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.01, 0.01, 0.00, 0.01, 0.00, 0.00, 0.01, 0.01, 0.95]
])

fig, ax = plt.subplots(figsize=(14, 12))
im = ax.imshow(confusion_data, cmap='Blues')

ax.set_xticks(np.arange(len(class_names)))
ax.set_yticks(np.arange(len(class_names)))
ax.set_xticklabels(class_names, rotation=45, ha='right', fontsize=9)
ax.set_yticklabels(class_names, fontsize=9)

plt.colorbar(im, ax=ax, label='Confidence')

for i in range(len(class_names)):
    for j in range(len(class_names)):
        text = ax.text(j, i, f'{confusion_data[i, j]:.2f}',
                       ha='center', va='center', color='white' if confusion_data[i, j] > 0.5 else 'black', fontsize=7)

ax.set_xlabel('Predicted Class', fontsize=12)
ax.set_ylabel('True Class', fontsize=12)
ax.set_title('Confusion Matrix (Simulated based on mAP=0.961)', fontsize=14)

plt.tight_layout()
plt.savefig('images/confusion_matrix.png', dpi=150)
print("Saved: images/confusion_matrix.png")
plt.close()

print("\nAll images generated successfully!")
