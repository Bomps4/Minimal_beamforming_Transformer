import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import h5py
import numpy as np
import os
from resnet8 import ResNet8_1D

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
        y = torch.tensor(self.y[idx]).unsqueeze(0)  # shape (1,) per BCELoss
        return x, y

# ============================
# Parametri
# ============================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
epochs = 50
batch_size = 32
learning_rate = 1e-3

# ============================
# Cartella per salvare i modelli
# ============================
save_dir = "./saved_models"
os.makedirs(save_dir, exist_ok=True)

# ============================
# Caricamento dataset
# ============================
train_dataset = H5AudioDataset("/home/goltrecolli/tesi/decision_net/data/tr_dataset_decision_net.h5")
val_dataset   = H5AudioDataset("/home/goltrecolli/tesi/decision_net/data/val_dataset_decision_net.h5")

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader   = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

# ============================
# Modello, loss e ottimizzatore
# ============================
model = ResNet8_1D(num_classes=1).to(device)
criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([5]).to(device))
optimizer = optim.Adam(model.parameters(), lr=learning_rate)

# ============================
# Ciclo di training
# ============================
for epoch in range(epochs):
    model.train()
    running_loss = 0.0

    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)

        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * inputs.size(0)

    epoch_loss = running_loss / len(train_dataset)

    # ============================
    # Validazione
    # ============================
    model.eval()
    correct = 0
    total = 0
    val_loss = 0.0

    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)

            loss = criterion(outputs, labels)
            val_loss += loss.item() * inputs.size(0)

            predicted = (outputs >= 0.5).float()
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    val_loss /= len(val_dataset)
    val_acc = 100 * correct / total

    print(f"Epoch [{epoch+1}/{epochs}] - "
          f"Train Loss: {epoch_loss:.4f} - "
          f"Val Loss: {val_loss:.4f} - "
          f"Val Acc: {val_acc:.2f}%")

    # ============================
    # Salvataggio del modello
    # ============================
    save_path = os.path.join(save_dir, f"resnet_epoch{epoch+1}_valloss{val_loss:.4f}.pt")
    torch.save(model.state_dict(), save_path)
    print(f"Modello salvato in: {save_path}")
