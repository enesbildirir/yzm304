"""
Model 3: VGG-16 (Pretrained) - Transfer Learning (CIFAR-10)
YZM304 - Derin Öğrenme - Proje II

torchvision.models'dan VGG-16 kullanılıyor.
CIFAR-10 için son sınıflandırıcı katmanı güncellendi.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report
import os

BATCH_SIZE = 16     # Düşük GPU belleği için küçük batch (3.68 GB GPU)
EPOCHS     = 10     # Pretrained weights sayesinde daha az epoch yeterli
LR         = 0.0001 # Transfer learning için daha düşük LR
DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CLASSES    = ['airplane','automobile','bird','cat','deer',
              'dog','frog','horse','ship','truck']

# ─── Veri Seti ────────────────────────────────────────────────────────────────
# 224x224 yerine 128x128 kullanıyoruz — GPU belleği kısıtlı (3.68 GB)
# VGG-16'nın evrişimli katmanları 128x128 girişi de kabul eder;
# avgpool çıktısını sabit 7x7'ye getirdiğinden classifier boyutu değişmez.
IMG_SIZE = 128

transform_train = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

transform_test = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

train_dataset = datasets.CIFAR10(root='./data', train=True,  download=True, transform=transform_train)
test_dataset  = datasets.CIFAR10(root='./data', train=False, download=True, transform=transform_test)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,  num_workers=2)
test_loader  = DataLoader(test_dataset,  batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

# ─── Model Hazırlama ──────────────────────────────────────────────────────────
def build_vgg16(num_classes=10, pretrained=True):
    """
    VGG-16 pretrained ağırlıklarla yüklenir.
    Evrişimli katmanlar dondurulur (freeze) — sadece classifier eğitilir.
    Bu 'feature extraction' yaklaşımı GPU bellek kullanımını önemli ölçüde azaltır.
    """
    weights = models.VGG16_Weights.IMAGENET1K_V1 if pretrained else None
    model   = models.vgg16(weights=weights)

    # Evrişimli katmanları dondur — gradyan hesaplanmaz, bellek tasarrufu
    for param in model.features.parameters():
        param.requires_grad = False

    # Son katmanı CIFAR-10'a göre güncelle (4096 → 10)
    model.classifier[6] = nn.Linear(4096, num_classes)
    return model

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

    model     = build_vgg16(num_classes=10, pretrained=True).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)

    print(f"Model 3 - VGG-16 (Pretrained) | Device: {DEVICE}")
    print(f"Sınıflandırıcı: {model.classifier}")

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

    _, final_acc, preds, labels = evaluate(model, test_loader, criterion)
    print(f"\nModel 3 Final Test Accuracy: {final_acc:.4f}")
    print(classification_report(labels, preds, target_names=CLASSES))

    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label='Train Loss')
    plt.plot(test_losses,  label='Test Loss')
    plt.title('Model 3 (VGG-16) - Loss'); plt.xlabel('Epoch'); plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(train_accs, label='Train Acc')
    plt.plot(test_accs,  label='Test Acc')
    plt.title('Model 3 (VGG-16) - Accuracy'); plt.xlabel('Epoch'); plt.legend()
    plt.tight_layout()
    plt.savefig('results/model3_curves.png', dpi=150)
    plt.close()

    cm = confusion_matrix(labels, preds)
    fig, ax = plt.subplots(figsize=(10, 8))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASSES)
    disp.plot(ax=ax, xticks_rotation=45)
    plt.title('Model 3 (VGG-16) - Confusion Matrix')
    plt.tight_layout()
    plt.savefig('results/model3_confusion.png', dpi=150)
    plt.close()

    torch.save(model.state_dict(), 'results/model3_vgg16.pth')
    print("Model 3 tamamlandı. Sonuçlar 'results/' klasörüne kaydedildi.")
