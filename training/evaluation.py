import pandas as pd
import matplotlib.pyplot as plt

folder_path = "/mnt/common/hdd/home/SImany/panoramax-innovation/lightning_logs/version_15/"

metrics_path = folder_path + "metrics.csv"
metrics = pd.read_csv(metrics_path)

print("Available columns in CSV:", metrics.columns.tolist())

train_loss = metrics[['epoch', 'train_loss_epoch']].dropna()
val_loss = metrics[['epoch', 'val_loss']].dropna()

fig, ax1 = plt.subplots(1, 1, figsize=(10, 6))

# --- Plot 1: Loss ---
ax1.plot(train_loss['epoch'], train_loss['train_loss_epoch'], label='Train Loss', color='blue', marker='o')
ax1.plot(val_loss['epoch'], val_loss['val_loss'], label='Validation Loss', color='red', marker='s')
ax1.set_title('Training vs Validation Loss')
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Loss')
ax1.legend()
ax1.grid(True)

plt.tight_layout()
plt.savefig(folder_path + "final_training_curves.png", dpi=300)
print("Saved training curves to final_training_curves.png")