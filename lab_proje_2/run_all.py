"""
run_all.py - Tüm Modelleri Sıralı Çalıştır
YZM304 - Derin Öğrenme - Proje II

Kullanım:
    python run_all.py

Her modeli sırayla eğitir ve results/ klasörüne kaydeder.
"""

import subprocess, sys, time

scripts = [
    ("Model 1 - LeNet-5 CNN",                        "model1_lenet.py"),
    ("Model 2 - İyileştirilmiş CNN (BN + Dropout)",  "model2_improved_cnn.py"),
    ("Model 3 - VGG-16 Transfer Learning",            "model3_vgg16.py"),
    ("Model 4 & 5 - Hibrit (RF) + CNN Karşılaştırma","model4_5_hybrid.py"),
]

print("=" * 60)
print("YZM304 Proje II - Tüm Modeller Başlatılıyor")
print("=" * 60)

for name, script in scripts:
    print(f"\n>>> {name} başlıyor...")
    t0 = time.time()
    result = subprocess.run([sys.executable, script], check=False)
    elapsed = time.time() - t0
    if result.returncode == 0:
        print(f"✓ {name} tamamlandı ({elapsed:.1f} sn)")
    else:
        print(f"✗ {name} HATA ile sonuçlandı (returncode={result.returncode})")

print("\n" + "=" * 60)
print("Tüm modeller tamamlandı. Sonuçlar 'results/' klasöründe.")
print("=" * 60)
