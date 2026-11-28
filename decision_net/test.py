import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import h5py
import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score
from resnet8 import ResNet8_1D

import matplotlib.pyplot as plt
from sklearn.metrics import (
    roc_curve, roc_auc_score,
    precision_recall_curve, average_precision_score
)

# ============================
# Dataset HDF5
# ============================
class H5AudioDataset(Dataset):
    def __init__(self, h5_path):
        with h5py.File(h5_path, 'r') as f:
            self.X = np.array(f['X'], dtype=np.float32)
            self.y = np.array(f['y'], dtype=np.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x = torch.tensor(self.X[idx]).unsqueeze(0)  # shape (1, L)
        y = torch.tensor(self.y[idx]).unsqueeze(0)  # shape (1,)
        return x, y

# ============================
# Parametri
# ============================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
batch_size = 32
model_path = "./saved_models/resnet_epoch50_valloss1.2211.pt"  # <-- Modifica con il tuo path
test_h5 = "/home/goltrecolli/tesi/decision_net/data/test_dataset_decision_net.h5"

# ============================
# Caricamento dataset di test
# ============================
test_dataset = H5AudioDataset(test_h5)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

# ============================
# Caricamento modello
# ============================
model = ResNet8_1D(num_classes=1).to(device)
model.load_state_dict(torch.load(model_path, map_location=device))
model.eval()

criterion = nn.BCELoss()

# ============================
# Test
# ============================
total_loss = 0.0
all_labels = []
all_preds = []
no_treshold = []

with torch.no_grad():
    for inputs, labels in test_loader:
        inputs, labels = inputs.to(device), labels.to(device)

        outputs = model(inputs)
        loss = criterion(outputs, labels)
        total_loss += loss.item() * inputs.size(0)

        preds = (outputs >= 0.5).float()
        all_labels.extend(labels.cpu().numpy())
        all_preds.extend(preds.cpu().numpy())
        no_treshold.extend(outputs.cpu().numpy())
# ============================
# Metriche
# ============================
avg_loss = total_loss / len(test_dataset)
accuracy = (np.array(all_preds) == np.array(all_labels)).mean() * 100
precision = precision_score(all_labels, all_preds)
recall = recall_score(all_labels, all_preds)
f1 = f1_score(all_labels, all_preds)

print(f"=== Risultati Test ===")
print(f"Loss media: {avg_loss:.4f}")
print(f"Accuracy: {accuracy:.2f}%")
print(f"Precision: {precision:.2f}")
print(f"Recall: {recall:.2f}")
print(f"F1-score: {f1:.2f}")



def plot_binary_curves(y_true, y_score, title="Binary classifier performance"):
    # Ensure numpy arrays
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)

    # --- ROC ---
    fpr, tpr, _ = roc_curve(y_true, y_score)
    roc_auc = roc_auc_score(y_true, y_score)

    # --- Precision–Recall ---
    precision, recall, _ = precision_recall_curve(y_true, y_score)
    ap = average_precision_score(y_true, y_score)
    pos_rate = (y_true == 1).mean()  # baseline for PR

    # --- Plot ROC ---
    plt.figure()
    plt.plot(fpr, tpr, label=f"ROC AUC = {roc_auc:.3f}")
    plt.plot([0, 1], [0, 1], linestyle="--", linewidth=1, label="Chance")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"{title} — ROC")
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"ROC_pr.png")

    # --- Plot Precision–Recall ---
    plt.figure()
    plt.plot(recall, precision, label=f"AP = {ap:.3f}")
    plt.hlines(pos_rate, 0, 1, linestyles="--", label=f"Baseline (pos rate={pos_rate:.3f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"{title} — Precision–Recall")
    plt.legend(loc="lower left")
    plt.grid(True, alpha=0.3)
    plt.savefig(f"Precision–Recall_pr.png")

plot_binary_curves(all_labels, no_treshold, title="Binary classifier performance")