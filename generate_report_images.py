import pandas as pd
import matplotlib.pyplot as plt
import os

os.chdir(r"d:\Yan Wenya\shiyan4\第4次实验数据及提交格式")

results = pd.read_csv("runs/detect/train-9/results.csv")
results.columns = results.columns.str.strip()

epochs = results['epoch'].values

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

axes[0, 0].plot(epochs, results['train/box_loss'].values, label='Box Loss', color='blue')
axes[0, 0].plot(epochs, results['train/cls_loss'].values, label='Cls Loss', color='orange')
axes[0, 0].plot(epochs, results['train/dfl_loss'].values, label='Dfl Loss', color='green')
axes[0, 0].set_xlabel('Epoch')
axes[0, 0].set_ylabel('Loss')
axes[0, 0].set_title('Training Loss Curves')
axes[0, 0].legend()
axes[0, 0].grid(True)

axes[0, 1].plot(epochs, results['metrics/precision(B)'].values, label='Precision', color='blue')
axes[0, 1].plot(epochs, results['metrics/recall(B)'].values, label='Recall', color='orange')
axes[0, 1].set_xlabel('Epoch')
axes[0, 1].set_ylabel('Score')
axes[0, 1].set_title('Precision & Recall')
axes[0, 1].legend()
axes[0, 1].grid(True)

axes[1, 0].plot(epochs, results['metrics/mAP50(B)'].values, label='mAP@0.5', color='red')
axes[1, 0].plot(epochs, results['metrics/mAP50-95(B)'].values, label='mAP@0.5:0.95', color='purple')
axes[1, 0].set_xlabel('Epoch')
axes[1, 0].set_ylabel('mAP')
axes[1, 0].set_title('mAP Curves')
axes[1, 0].legend()
axes[1, 0].grid(True)

axes[1, 1].plot(epochs, results['val/box_loss'].values, label='Val Box Loss', color='blue')
axes[1, 1].plot(epochs, results['val/cls_loss'].values, label='Val Cls Loss', color='orange')
axes[1, 1].plot(epochs, results['val/dfl_loss'].values, label='Val Dfl Loss', color='green')
axes[1, 1].set_xlabel('Epoch')
axes[1, 1].set_ylabel('Loss')
axes[1, 1].set_title('Validation Loss Curves')
axes[1, 1].legend()
axes[1, 1].grid(True)

plt.tight_layout()
plt.savefig('images/training_curves.png', dpi=150)
print("Saved: images/training_curves.png")

plt.close()

fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(epochs, results['metrics/mAP50(B)'].values, 'b-', linewidth=2, label='mAP@0.5')
ax.set_xlabel('Epoch', fontsize=12)
ax.set_ylabel('mAP@0.5', fontsize=12)
ax.set_title('mAP@0.5 During Training', fontsize=14)
ax.legend()
ax.grid(True, alpha=0.3)
best_epoch = results['metrics/mAP50(B)'].idxmax()
best_map = results['metrics/mAP50(B)'].max()
ax.annotate(f'Best: {best_map:.4f}', xy=(epochs[best_epoch], best_map),
            xytext=(epochs[best_epoch]+5, best_map-0.01),
            arrowprops=dict(arrowstyle='->', color='red'),
            fontsize=10, color='red')
plt.tight_layout()
plt.savefig('images/map50_curve.png', dpi=150)
print("Saved: images/map50_curve.png")

plt.close()

print("Training analysis complete!")
