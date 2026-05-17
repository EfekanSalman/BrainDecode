import numpy as np
from scipy.io import loadmat
import os
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler

# --- 1. Veri Yükleme (Load Data) ---
print("fMRI verileri yükleniyor...")
mat_path = 'BOLD500_ROIs/ROIs/CSI1/mat/CSI1_ROIs_TR34.mat'
data = loadmat(mat_path)

# LHLOC (Lateral Occipital Complex) - Nesne tanıma ile ilgili beyin bölgesi
fmri_signals = data['LHLOC'] 
print(f"fMRI Sinyal Boyutu (Örnek sayısı x Voxel sayısı): {fmri_signals.shape}")

# --- 2. Etiketleri Çıkarma (Extract Labels) ---
# Resim dosyalarımız elimizde olmasa da, dosya isimlerinden HANGİ VERİ SETİNE (Kategoriye)
# ait olduklarını bulabiliriz. Bu bizim tahmin edeceğimiz hedef (hedef değişken) olacak.
print("\nUyaran (Stimuli) listesi okunuyor...")
stim_list_path = 'BOLD500_ROIs/ROIs/stim_lists/CSI01_stim_lists.txt'

with open(stim_list_path, 'r') as f:
    image_names = [line.strip() for line in f.readlines()]

# Sınıflandırma Mantığı:
# COCO... -> 0 (COCO veri seti)
# n0...   -> 1 (ImageNet veri seti)
# diğer   -> 2 (Scene - Manzara veri seti)
labels = []
for name in image_names:
    if 'COCO' in name:
        labels.append(0)
    elif name.startswith('n') or name.startswith('rep_n'):
        labels.append(1)
    else:
        labels.append(2)

labels = np.array(labels)
print(f"Etiket Boyutu: {labels.shape}")
print(f"Sınıf Dağılımı - COCO: {sum(labels==0)}, ImageNet: {sum(labels==1)}, Scene: {sum(labels==2)}")

# fMRI sinyalleri ile etiket sayılarının eşleştiğinden emin olalım
min_len = min(fmri_signals.shape[0], labels.shape[0])
X = fmri_signals[:min_len]
y = labels[:min_len]

# --- 3. Veri Hazırlığı ve Bölme (Train/Test Split) ---
print("\nModel eğitimi için veriler hazırlanıyor...")
# Sinyalleri standartlaştıralım (z-score)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
print(f"Eğitim Seti: {X_train.shape[0]} örnek")
print(f"Test Seti: {X_test.shape[0]} örnek")

# --- 4. Model Eğitimi (Brain Decoding) ---
# Beyin sinyallerinden resmin hangi kategoriye ait olduğunu tahmin ediyoruz
print("\nLojistik Regresyon Modeli eğitiliyor (Bu işlem birkaç saniye sürebilir)...")
model = LogisticRegression(max_iter=1000, C=0.1) # C parametresi ile regularizasyon yapıyoruz
model.fit(X_train, y_train)

# --- 5. Tahmin ve Değerlendirme (Prediction & Evaluation) ---
print("\nTest seti üzerinde tahmin yapılıyor...")
y_pred = model.predict(X_test)

acc = accuracy_score(y_test, y_pred)
print(f"\n--- SONUÇLAR ---")
print(f"Doğruluk (Accuracy): %{acc * 100:.2f}")

target_names = ['COCO', 'ImageNet', 'Scene']
print("\nSınıflandırma Raporu:")
print(classification_report(y_test, y_pred, target_names=target_names))

print("\nTEBRİKLER! Başarılı bir şekilde Brain Decoding (Beyin Okuma) modeli çalıştırdınız.")
print("Modeliniz, kişinin beyninin sadece LHLOC bölgesindeki fMRI aktivitesine bakarak,")
print("o an COCO, ImageNet veya Scene veri setinden mi bir resme baktığını tahmin edebiliyor.")
