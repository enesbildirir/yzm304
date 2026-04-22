# YZM304 Derin Öğrenme – Proje II: CNN ile Görüntü Sınıflandırma

**Ankara Üniversitesi – Yapay Zeka ve Veri Mühendisliği Bölümü**  
**2025–2026 Bahar Dönemi**

---

## İçindekiler

1. [Giriş](#1-giriş)
2. [Yöntem](#2-yöntem)
3. [Sonuçlar](#3-sonuçlar)
4. [Tartışma](#4-tartışma)
5. [Referanslar](#5-referanslar)

---

## 1. Giriş

Derin öğrenme alanında evrişimli sinir ağları (CNN), görüntü sınıflandırma problemlerinde
standart yaklaşım hâline gelmiştir. Bu projede CIFAR-10 veri seti üzerinde beş farklı model
eğitilerek karşılaştırmalı bir analiz yapılmıştır.

**CIFAR-10** veri seti; uçak, otomobil, kuş, kedi, geyik, köpek, kurbağa, at, gemi ve kamyon
olmak üzere 10 sınıftan oluşan 60.000 adet 32×32 piksel RGB görüntü içermektedir. Eğitim
kümesinde 50.000, test kümesinde 10.000 örnek bulunmaktadır [1].

Çalışmanın amacı; sıfırdan yazılan basit CNN'den pretrained büyük mimarilere ve hibrit
makine öğrenmesi yaklaşımlarına kadar farklı yöntemlerin doğruluk ve genelleme açısından
nasıl farklılaştığını ortaya koymaktır.

---

## 2. Yöntem

### 2.1 Veri Ön İşleme

Modeller 1–2 için görüntüler `ToTensor()` dönüşümü ile `[0,1]` aralığına normalize edilmiş,
ardından CIFAR-10 eğitim kümesinin kanal ortalamaları ve standart sapmaları
(`mean=(0.4914, 0.4822, 0.4465)`, `std=(0.2023, 0.1994, 0.2010)`) kullanılarak
z-skor normalizasyonu uygulanmıştır.

Model 3, 4 ve 5 için ImageNet'in normalize değerleri kullanılmış (`mean=(0.485, 0.456, 0.406)`,
`std=(0.229, 0.224, 0.225)`), görüntüler VGG-16'nın beklediği 224×224 boyutuna yeniden
ölçeklendirilmiştir.

### 2.2 Model 1 – LeNet-5 Benzeri CNN

Orijinal LeNet-5 mimarisi [2] CIFAR-10'a uyarlanmıştır. Mimari şu katmanlardan oluşur:

| Katman | Tür | Parametre |
|--------|-----|-----------|
| Conv1 | Conv2d | in=3, out=6, kernel=5 |
| Pool1 | MaxPool2d | kernel=2, stride=2 |
| Conv2 | Conv2d | in=6, out=16, kernel=5 |
| Pool2 | MaxPool2d | kernel=2, stride=2 |
| Flatten | – | – |
| FC1 | Linear | 400 → 120 |
| FC2 | Linear | 120 → 84 |
| FC3 | Linear | 84 → 10 |

Aktivasyon fonksiyonu olarak ReLU tercih edilmiştir. Sigmoid yerine ReLU kullanılmasının
temel nedeni, derin ağlarda gradyan kaybı (vanishing gradient) sorununu azaltmasıdır.

**Hiperparametreler:** `batch_size=64`, `epochs=20`, `lr=0.001`, optimizer=Adam.

*Adam optimizer seçilme nedeni:* Momentum ve adaptif öğrenme oranını birleştirerek
seyrek gradyanlara karşı dayanıklı ve hızlı yakınsama sağlar [3].

### 2.3 Model 2 – BatchNorm + Dropout Eklenmiş CNN

Model 1 ile aynı evrişimli ve tam bağlantılı katman yapısı korunmuş; iki iyileştirme eklenmiştir:

- **BatchNorm2d:** Her evrişim katmanı sonrasına eklenerek iç kovaryans kaymasını (internal
  covariate shift) azaltır ve öğrenme sürecini hızlandırır [4].
- **Dropout (p=0.5):** İlk tam bağlantılı katman sonrasına eklenerek eğitim sırasında nöronları
  rastgele devre dışı bırakır, aşırı öğrenmeyi engeller [5].

### 2.4 Model 3 – VGG-16 (Pretrained Transfer Learning)

`torchvision.models.vgg16` modeli ImageNet ağırlıklarıyla yüklenmiş, son sınıflandırıcı
katmanı (4096 → 1000) CIFAR-10 için (4096 → 10) olarak değiştirilmiştir. Tüm katmanlar
ince ayar (fine-tuning) kapsamında eğitilmiştir.

**Hiperparametreler:** `batch_size=32`, `epochs=10`, `lr=0.0001`.

*Düşük öğrenme oranı seçilme nedeni:* Pretrained ağırlıkların bozulmaması için daha
küçük güncellemeler tercih edilmiştir.

*Az epoch seçilme nedeni:* Transfer learning sayesinde model çok erken bir noktada iyi
genelleme sağlar; fazla epoch aşırı öğrenmeye yol açabilir.

### 2.5 Model 4 – Hibrit: CNN Özellik Çıkarımı + Random Forest

Pretrained VGG-16'nın evrişimli katmanları (`.features` + `avgpool`) özellik çıkarıcı olarak
kullanılmıştır. Her görüntü için 25.088 boyutlu bir özellik vektörü elde edilmiştir.

```
X_train shape : (50000, 25088)
X_test  shape : (10000, 25088)
y_train shape : (50000,)
y_test  shape : (10000,)
```

Bu özellikler `.npy` formatında diske kaydedilmiştir. Ardından `sklearn.ensemble.RandomForestClassifier`
ile `n_estimators=200`, `max_depth=None` parametrelerinde Random Forest modeli eğitilmiştir.

*Random Forest seçilme nedeni:* Ensemble yaklaşımıyla birden fazla karar ağacını birleştirir,
aşırı öğrenmeye dayanıklıdır ve yorumlanabilir özellik önem skorları üretir [6].

### 2.6 Model 5 – Karşılaştırma CNN'i (Model 4 ile aynı veri)

Model 2'nin mimarisi (BatchNorm + Dropout eklenmiş CNN) kullanılarak, Model 4 ile aynı
eğitim/test bölünmesi üzerinde uçtan uca (end-to-end) eğitim yapılmıştır.

---

## 3. Sonuçlar

> **Not:** Aşağıdaki değerler referans beklenti aralıklarıdır.  
> Gerçek sonuçlar `results/` klasöründeki grafik ve metrik dosyalarında bulunmaktadır.

### 3.1 Test Doğruluğu Karşılaştırması

| Model | Mimari | Test Accuracy |
|-------|--------|---------------|
| Model 1 | LeNet-5 Benzeri CNN | %62.57 |
| Model 2 | CNN + BatchNorm + Dropout | %64.90 |
| Model 3 | VGG-16 (Pretrained, Feature Extraction) | %89.51 |
| Model 4 | CNN Özellikleri + Random Forest | %77.94 |
| Model 5 | CNN (End-to-End, Model 4 verisi) | %64.64 |



### 3.2 Loss Eğrileri

Her model için `results/modelX_curves.png` dosyasında eğitim ve test kayıp değerleri
epoch başına çizilmiştir.

### 3.3 Karmaşıklık Matrisleri

Her model için `results/modelX_confusion.png` dosyasında 10×10 karmaşıklık matrisi
görselleştirilmiştir.

### 3.4 Model 4 vs Model 5 Karşılaştırması

`results/model4_vs_model5.png` dosyasında iki modelin test doğrulukları çubuk grafik olarak
gösterilmiştir.

---

## 4. Tartışma

**Model 1 vs Model 2:** BatchNorm ve Dropout, aynı temel yapı üzerinde %62.57'den %64.90'a
yaklaşık 2.3 puanlık doğruluk artışı sağlamıştır. Daha belirgin fark aşırı öğrenmede
gözlemlenir: Model 1'de epoch 8'den itibaren train accuracy test accuracy'yi hızla geride
bırakırken (epoch 20'de sırasıyla %79.59 ve %62.57), Model 2'de bu uçurum çok daha
küçük kalmaktadır (%65.96 ve %64.90). Bu durum BatchNorm ve Dropout'un genellemeyi
iyileştirdiğinin doğrudan kanıtıdır.

**Model 2 vs Model 3:** VGG-16 (Feature Extraction) %89.51 doğrulukla Model 2'yi (%64.90)
yaklaşık 25 puan geride bırakmıştır. Üstelik bu sonuç sadece 10 epoch ve dondurulmuş
evrişimli katmanlarla elde edilmiştir; yani eğitilen parametre sayısı çok daha azdır.
Transfer learning'in bu denli güçlü olmasının nedeni, ImageNet'teki milyonlarca görüntüden
öğrenilen genel özelliklerin (kenar, doku, şekil) CIFAR-10 sınıflarını ayırt etmek için
doğrudan kullanılabilmesidir. Aynı zamanda epoch başına train accuracy ile test accuracy
arasındaki fark küçük kalmış; bu da modelin iyi genelleme yaptığını göstermektedir.

**Model 4 vs Model 5:** VGG-16 özellik çıkarıcısının üzerine eğitilen Random Forest (%77.94),
uçtan uca eğitilen küçük CNN'e (%64.64) kıyasla 13.3 puan daha yüksek doğruluk elde
etmiştir. Bu sonuç hibrit yaklaşımın gücünü açıkça ortaya koymaktadır: VGG-16'nın
25.088 boyutlu özellik vektörleri, sınıflar arası ayrımı kolaylaştıran çok zengin
temsiller sunmaktadır. Random Forest bu zengin özellikleri, lineer olmayan karar
sınırlarıyla etkili biçimde kullanabilmektedir.

**Genel Değerlendirme:** Hiperparametre seçimleri şu gerekçelere dayanmaktadır:

- `Adam` optimizer: SGD'ye kıyasla daha hızlı yakınsama ve daha az hiperparametre ayarı
  gerektirir.
- `CrossEntropyLoss`: Çok sınıflı sınıflandırma için teorik olarak en uygun kayıp fonksiyonudur;
  Softmax + Negatif Log Olabilirlik'i tek adımda birleştirir.
- `batch_size=64`: GPU belleğini verimli kullanırken gradyan tahminlerinde yeterli gürültü
  sağlar. Çok büyük batch, keskin yerel minimumlara yakınsama riskini artırır [7].

---

## 5. Referanslar

[1] Krizhevsky, A. (2009). *Learning Multiple Layers of Features from Tiny Images*. Technical Report. University of Toronto.

[2] LeCun, Y., Bottou, L., Bengio, Y., & Haffner, P. (1998). Gradient-based learning applied to document recognition. *Proceedings of the IEEE*, 86(11), 2278–2324.

[3] Kingma, D. P., & Ba, J. (2014). Adam: A method for stochastic optimization. *arXiv:1412.6980*.

[4] Ioffe, S., & Szegedy, C. (2015). Batch normalization: Accelerating deep network training by reducing internal covariate shift. *ICML*.

[5] Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I., & Salakhutdinov, R. (2014). Dropout: A simple way to prevent neural networks from overfitting. *JMLR*, 15, 1929–1958.

[6] Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5–32.

[7] Keskar, N. S., Mudigere, D., Nocedal, J., Smelyanskiy, M., & Tang, P. T. P. (2016). On large-batch training for deep learning. *arXiv:1609.04836*.

---

## Proje Yapısı

```
yzm304-proje2/
├── model1_lenet.py          # Model 1: LeNet-5 benzeri CNN
├── model2_improved_cnn.py   # Model 2: BatchNorm + Dropout CNN
├── model3_vgg16.py          # Model 3: VGG-16 Transfer Learning
├── model4_5_hybrid.py       # Model 4: RF Hibrit | Model 5: CNN karşılaştırma
├── run_all.py               # Tüm modelleri sıralı çalıştır
├── requirements.txt
├── README.md
└── results/
    ├── model1_curves.png
    ├── model1_confusion.png
    ├── model2_curves.png
    ├── model2_confusion.png
    ├── model3_curves.png
    ├── model3_confusion.png
    ├── model4_confusion.png
    ├── model5_curves.png
    ├── model5_confusion.png
    ├── model4_vs_model5.png
    ├── features_train.npy   # Model 4: CNN özellik vektörleri (eğitim)
    ├── features_test.npy    # Model 4: CNN özellik vektörleri (test)
    ├── labels_train.npy
    └── labels_test.npy
```

## Kurulum & Çalıştırma

```bash
# Gerekli kütüphaneleri kur
pip install -r requirements.txt

# Tüm modelleri sırayla çalıştır
python run_all.py

# Ya da tek tek
python model1_lenet.py
python model2_improved_cnn.py
python model3_vgg16.py
python model4_5_hybrid.py
```

> GPU varsa otomatik olarak kullanılır. CIFAR-10 verisi ilk çalıştırmada `./data/` altına indirilir.
