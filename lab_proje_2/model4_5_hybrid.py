"""
Model 4: CNN Özellik Çıkarımı + Random Forest (Hibrit Model)
Model 5: Tam CNN ile Karşılaştırma
YZM304 - Derin Öğrenme - Proje II

Akış:
  1. Pretrained VGG-16'nın özellik çıkarıcı kısmı ile CIFAR-10 özellik vektörleri üretilir.
  2. Özellikler ve etiketler .npy dosyasına kaydedilir.
  3. Random Forest (Model 4) bu özelliklerle eğitilip test edilir.
  4. Tam CNN (Model 5 - Model 2 mimarisi) aynı veri seti üzerinde eğitilip karşılaştırılır.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (confusion_matrix, ConfusionMatrixDisplay,
                              classification_report, accuracy_score)
import os, time

BATCH_SIZE = 64
EPOCHS     = 15       # Model 5 CNN eğitimi için
LR         = 0.001
DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CLASSES    = ['airplane','automobile','bird','cat','deer',
              'dog','frog','horse','ship','truck']

os.makedirs("results", exist_ok=True)

# ─── Veri Seti ────────────────────────────────────────────────────────────────
transform = transforms.Compose([
    transforms.Resize((224, 224)),      # VGG-16 için 224x224
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

transform_small = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465),
                         (0.2023, 0.1994, 0.2010)),
])

train_dataset_224 = datasets.CIFAR10(root='./data', train=True,  download=True, transform=transform)
test_dataset_224  = datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)

train_dataset_32  = datasets.CIFAR10(root='./data', train=True,  download=True, transform=transform_small)
test_dataset_32   = datasets.CIFAR10(root='./data', train=False, download=True, transform=transform_small)

train_loader_224 = DataLoader(train_dataset_224, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
test_loader_224  = DataLoader(test_dataset_224,  batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

train_loader_32  = DataLoader(train_dataset_32,  batch_size=BATCH_SIZE, shuffle=True,  num_workers=2)
test_loader_32   = DataLoader(test_dataset_32,   batch_size=BATCH_SIZE, shuffle=False, num_workers=2)


# ═══════════════════════════════════════════════════════════════════════════════
# MODEL 4: CNN Özellik Çıkarımı
# ═══════════════════════════════════════════════════════════════════════════════

def extract_features(loader, feature_extractor, device):
    """VGG-16 özellik çıkarıcısı ile tüm veri setinden özellik vektörleri üretir."""
    feature_extractor.eval()
    all_features, all_labels = [], []

    with torch.no_grad():
        for i, (images, labels) in enumerate(loader):
            images = images.to(device)
            feats  = feature_extractor(images)
            feats  = feats.view(feats.size(0), -1)   # Düzleştir
            all_features.append(feats.cpu().numpy())
            all_labels.append(labels.numpy())
            if (i + 1) % 50 == 0:
                print(f"  Batch {i+1}/{len(loader)} işlendi...")

    return np.vstack(all_features), np.concatenate(all_labels)


print("=" * 60)
print("MODEL 4: CNN Özellik Çıkarımı + Random Forest")
print("=" * 60)

# VGG-16 özellik çıkarıcı (classifier kısmı hariç)
vgg = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1).to(DEVICE)
feature_extractor = vgg.features   # Sadece evrişimli katmanlar
# AdaptiveAvgPool ekle
feature_extractor = nn.Sequential(
    vgg.features,
    vgg.avgpool,
    nn.Flatten()
).to(DEVICE)

# Özellikleri çıkar veya önbellekten yükle
FEAT_TRAIN = 'results/features_train.npy'
FEAT_TEST  = 'results/features_test.npy'
LBL_TRAIN  = 'results/labels_train.npy'
LBL_TEST   = 'results/labels_test.npy'

if os.path.exists(FEAT_TRAIN):
    print("Özellikler zaten mevcut, diskten yükleniyor...")
    X_train = np.load(FEAT_TRAIN)
    X_test  = np.load(FEAT_TEST)
    y_train = np.load(LBL_TRAIN)
    y_test  = np.load(LBL_TEST)
else:
    print("Eğitim verisi özellik çıkarımı başlıyor...")
    X_train, y_train = extract_features(train_loader_224, feature_extractor, DEVICE)
    print("Test verisi özellik çıkarımı başlıyor...")
    X_test,  y_test  = extract_features(test_loader_224,  feature_extractor, DEVICE)

    np.save(FEAT_TRAIN, X_train)
    np.save(FEAT_TEST,  X_test)
    np.save(LBL_TRAIN,  y_train)
    np.save(LBL_TEST,   y_test)

# Veri seti boyutlarını yazdır (ödev gereksinimi)
print("\n─── Özellik Seti Boyutları ───")
print(f"X_train shape : {X_train.shape}  (örnek sayısı × özellik boyutu)")
print(f"X_test  shape : {X_test.shape}")
print(f"y_train shape : {y_train.shape}  (etiket vektörü)")
print(f"y_test  shape : {y_test.shape}")
print(f"Özellik boyutu: {X_train.shape[1]} (VGG-16 avgpool çıktısı)")

# Random Forest eğitimi
print("\nRandom Forest eğitiliyor...")
t0 = time.time()
rf = RandomForestClassifier(
    n_estimators=200,       # 200 ağaç — doğruluk-hız dengesi
    max_depth=None,         # Tam büyüme
    random_state=42,
    n_jobs=-1               # Tüm CPU çekirdeklerini kullan
)
rf.fit(X_train, y_train)
rf_train_time = time.time() - t0
print(f"Random Forest eğitim süresi: {rf_train_time:.1f} sn")

rf_preds = rf.predict(X_test)
rf_acc   = accuracy_score(y_test, rf_preds)
print(f"\nModel 4 (Random Forest) Test Accuracy: {rf_acc:.4f}")
print(classification_report(y_test, rf_preds, target_names=CLASSES))

# Karmaşıklık matrisi - Model 4
cm4 = confusion_matrix(y_test, rf_preds)
fig, ax = plt.subplots(figsize=(10, 8))
ConfusionMatrixDisplay(cm4, display_labels=CLASSES).plot(ax=ax, xticks_rotation=45)
plt.title('Model 4 (Random Forest) - Confusion Matrix')
plt.tight_layout()
plt.savefig('results/model4_confusion.png', dpi=150)
plt.close()


# ═══════════════════════════════════════════════════════════════════════════════
# MODEL 5: Tam CNN (Model 2 mimarisi, aynı veri seti)
# ═══════════════════════════════════════════════════════════════════════════════

print("\n" + "=" * 60)
print("MODEL 5: Tam CNN (Model 2 Mimarisi) - RF ile Karşılaştırma")
print("=" * 60)

class ImprovedCNN(nn.Module):
    """Model 2 ile aynı mimari."""
    def __init__(self, num_classes=10):
        super().__init__()
        self.conv1   = nn.Conv2d(3,  6,  kernel_size=5)
        self.bn1     = nn.BatchNorm2d(6)
        self.conv2   = nn.Conv2d(6,  16, kernel_size=5)
        self.bn2     = nn.BatchNorm2d(16)
        self.relu    = nn.ReLU()
        self.pool    = nn.MaxPool2d(2, 2)
        self.flatten = nn.Flatten()
        self.fc1     = nn.Linear(16 * 5 * 5, 120)
        self.dropout = nn.Dropout(0.5)
        self.fc2     = nn.Linear(120, 84)
        self.fc3     = nn.Linear(84, num_classes)

    def forward(self, x):
        x = self.pool(self.relu(self.bn1(self.conv1(x))))
        x = self.pool(self.relu(self.bn2(self.conv2(x))))
        x = self.flatten(x)
        x = self.dropout(self.relu(self.fc1(x)))
        x = self.relu(self.fc2(x))
        return self.fc3(x)

def train_cnn(model, loader, criterion, optimizer):
    model.train()
    total_loss, correct = 0, 0
    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        out  = model(images)
        loss = criterion(out, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * images.size(0)
        correct    += (out.argmax(1) == labels).sum().item()
    return total_loss / len(loader.dataset), correct / len(loader.dataset)

def eval_cnn(model, loader, criterion):
    model.eval()
    total_loss, correct = 0, 0
    preds_all, labels_all = [], []
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            out  = model(images)
            loss = criterion(out, labels)
            total_loss += loss.item() * images.size(0)
            p = out.argmax(1)
            correct += (p == labels).sum().item()
            preds_all.extend(p.cpu().numpy())
            labels_all.extend(labels.cpu().numpy())
    return total_loss / len(loader.dataset), correct / len(loader.dataset), preds_all, labels_all

cnn5     = ImprovedCNN().to(DEVICE)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(cnn5.parameters(), lr=LR)

train_losses5, test_losses5 = [], []
train_accs5,   test_accs5   = [], []

t0 = time.time()
for epoch in range(1, EPOCHS + 1):
    tr_loss, tr_acc = train_cnn(cnn5, train_loader_32, criterion, optimizer)
    te_loss, te_acc, _, _ = eval_cnn(cnn5, test_loader_32, criterion)

    train_losses5.append(tr_loss); test_losses5.append(te_loss)
    train_accs5.append(tr_acc);   test_accs5.append(te_acc)

    print(f"Epoch {epoch:02d}/{EPOCHS} | "
          f"Train Loss: {tr_loss:.4f} Acc: {tr_acc:.4f} | "
          f"Test  Loss: {te_loss:.4f} Acc: {te_acc:.4f}")

cnn5_train_time = time.time() - t0
_, cnn5_acc, cnn5_preds, cnn5_labels = eval_cnn(cnn5, test_loader_32, criterion)

print(f"\nModel 5 (CNN) Test Accuracy: {cnn5_acc:.4f}")
print(f"Model 5 eğitim süresi: {cnn5_train_time:.1f} sn")
print(classification_report(cnn5_labels, cnn5_preds, target_names=CLASSES))

# Model 5 loss grafiği
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.plot(train_losses5, label='Train Loss')
plt.plot(test_losses5,  label='Test Loss')
plt.title('Model 5 (CNN) - Loss'); plt.xlabel('Epoch'); plt.legend()
plt.subplot(1, 2, 2)
plt.plot(train_accs5, label='Train Acc')
plt.plot(test_accs5,  label='Test Acc')
plt.title('Model 5 (CNN) - Accuracy'); plt.xlabel('Epoch'); plt.legend()
plt.tight_layout()
plt.savefig('results/model5_curves.png', dpi=150)
plt.close()

# Model 5 karmaşıklık matrisi
cm5 = confusion_matrix(cnn5_labels, cnn5_preds)
fig, ax = plt.subplots(figsize=(10, 8))
ConfusionMatrixDisplay(cm5, display_labels=CLASSES).plot(ax=ax, xticks_rotation=45)
plt.title('Model 5 (CNN) - Confusion Matrix')
plt.tight_layout()
plt.savefig('results/model5_confusion.png', dpi=150)
plt.close()

torch.save(cnn5.state_dict(), 'results/model5_cnn.pth')


# ═══════════════════════════════════════════════════════════════════════════════
# Karşılaştırma Grafiği: Model 4 vs Model 5
# ═══════════════════════════════════════════════════════════════════════════════

print("\n─── Model 4 vs Model 5 Karşılaştırması ───")
print(f"  Random Forest (Model 4) Accuracy : {rf_acc:.4f}")
print(f"  CNN           (Model 5) Accuracy : {cnn5_acc:.4f}")

fig, ax = plt.subplots(figsize=(7, 5))
models_names = ['Model 4\n(RF + CNN Features)', 'Model 5\n(CNN - End-to-End)']
accs = [rf_acc, cnn5_acc]
bars = ax.bar(models_names, accs, color=['#4C72B0', '#DD8452'], width=0.4)
ax.set_ylim(0, 1)
ax.set_ylabel('Test Accuracy')
ax.set_title('Model 4 vs Model 5 - Test Accuracy Karşılaştırması')
for bar, acc in zip(bars, accs):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
            f'{acc:.4f}', ha='center', va='bottom', fontweight='bold')
plt.tight_layout()
plt.savefig('results/model4_vs_model5.png', dpi=150)
plt.close()

print("\nTüm sonuçlar 'results/' klasörüne kaydedildi.")
