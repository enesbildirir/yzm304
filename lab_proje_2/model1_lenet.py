"""
Model 1: LeNet-5 Benzeri CNN (CIFAR-10)
YZM304 - Derin Öğrenme - Proje II
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report
import os

# ─── Hiperparametreler ────────────────────────────────────────────────────────
BATCH_SIZE  = 64
EPOCHS      = 20
LR          = 0.001
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CLASSES     = ['airplane','automobile','bird','cat','deer',
               'dog','frog','horse','ship','truck']

# ─── Veri Seti ────────────────────────────────────────────────────────────────
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465),
                         (0.2023, 0.1994, 0.2010)),
])

train_dataset = datasets.CIFAR10(root='./data', train=True,  download=True, transform=transform)
test_dataset  = datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,  num_workers=2)
test_loader  = DataLoader(test_dataset,  batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

# ─── Model Tanımı ─────────────────────────────────────────────────────────────
class LeNet5CIFAR(nn.Module):
    """
    LeNet-5'ten esinlenen basit CNN.
    CIFAR-10 için 3 kanallı giriş, 32x32 boyut.
    """
    def __init__(self, num_classes=10):
        super(LeNet5CIFAR, self).__init__()

        # Evrişimli katmanlar
        self.conv1 = nn.Conv2d(in_channels=3,  out_channels=6,  kernel_size=5)  # 32→28
        self.conv2 = nn.Conv2d(in_channels=6,  out_channels=16, kernel_size=5)  # 14→10

        # Aktivasyon
        self.relu = nn.ReLU()

        # Havuzlama
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)  # boyutu yarıya indirir

        # Düzleştirme + Tam bağlantılı
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, num_classes)

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))   # conv1 → relu → pool
        x = self.pool(self.relu(self.conv2(x)))   # conv2 → relu → pool
        x = self.flatten(x)
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x

# ─── Eğitim & Test ────────────────────────────────────────────────────────────
def train(model, loader, criterion, optimizer):
    model.train()
    total_loss, correct = 0, 0
    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * images.size(0)
        correct    += (outputs.argmax(1) == labels).sum().item()
    return total_loss / len(loader.dataset), correct / len(loader.dataset)

def evaluate(model, loader, criterion):
    model.eval()
    total_loss, correct = 0, 0
    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item() * images.size(0)
            preds = outputs.argmax(1)
            correct += (preds == labels).sum().item()
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    return total_loss / len(loader.dataset), correct / len(loader.dataset), all_preds, all_labels

# ─── Ana Akış ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)

    model     = LeNet5CIFAR().to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)

    print(f"Model 1 - LeNet-5 | Device: {DEVICE}")
    print(model)

    train_losses, test_losses = [], []
    train_accs,   test_accs   = [], []

    for epoch in range(1, EPOCHS + 1):
        tr_loss, tr_acc = train(model, train_loader, criterion, optimizer)
        te_loss, te_acc, _, _ = evaluate(model, test_loader, criterion)

        train_losses.append(tr_loss); test_losses.append(te_loss)
        train_accs.append(tr_acc);   test_accs.append(te_acc)

        print(f"Epoch {epoch:02d}/{EPOCHS} | "
              f"Train Loss: {tr_loss:.4f} Acc: {tr_acc:.4f} | "
              f"Test  Loss: {te_loss:.4f} Acc: {te_acc:.4f}")

    # Son test değerlendirmesi
    _, final_acc, preds, labels = evaluate(model, test_loader, criterion)
    print(f"\nModel 1 Final Test Accuracy: {final_acc:.4f}")
    print(classification_report(labels, preds, target_names=CLASSES))

    # Loss grafiği
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label='Train Loss')
    plt.plot(test_losses,  label='Test Loss')
    plt.title('Model 1 - Loss'); plt.xlabel('Epoch'); plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(train_accs, label='Train Acc')
    plt.plot(test_accs,  label='Test Acc')
    plt.title('Model 1 - Accuracy'); plt.xlabel('Epoch'); plt.legend()
    plt.tight_layout()
    plt.savefig('results/model1_curves.png', dpi=150)
    plt.close()

    # Karmaşıklık matrisi
    cm = confusion_matrix(labels, preds)
    fig, ax = plt.subplots(figsize=(10, 8))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASSES)
    disp.plot(ax=ax, xticks_rotation=45)
    plt.title('Model 1 - Confusion Matrix')
    plt.tight_layout()
    plt.savefig('results/model1_confusion.png', dpi=150)
    plt.close()

    # Modeli ve metrikleri kaydet
    torch.save(model.state_dict(), 'results/model1.pth')
    np.save('results/model1_metrics.npy', {
        'train_losses': train_losses, 'test_losses': test_losses,
        'train_accs': train_accs,     'test_accs': test_accs,
        'final_acc': final_acc
    })
    print("Model 1 tamamlandı. Sonuçlar 'results/' klasörüne kaydedildi.")
