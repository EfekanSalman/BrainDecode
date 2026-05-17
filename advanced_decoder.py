import numpy as np
from scipy.io import loadmat
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity
import time

print("--- Visual Brain Decoding: Feature Regression & Identification ---")

# 1. Veri Yükleme
print("1. fMRI verileri (LHLOC & LHEarlyVis) ve ResNet50 Görsel Özellikleri yükleniyor...")
mat_path = 'BOLD500_ROIs/ROIs/CSI1/mat/CSI1_ROIs_TR34.mat'
data = loadmat(mat_path)

fmri_loc = data['LHLOC']
fmri_ev = data['LHEarlyVis']
X = np.hstack((fmri_ev, fmri_loc))  # (5254, voxel_sayısı)

Y = np.load("CSI1_image_features_resnet50.npy") # (5254, 2048)

print(f"fMRI (Girdi - X) Boyutu: {X.shape}")
print(f"ResNet50 Özellik (Hedef - Y) Boyutu: {Y.shape}")

valid_idx = ~np.all(Y == 0, axis=1)
X = X[valid_idx]
Y = Y[valid_idx]

print(f"Geçerli veri sayısı: {X.shape[0]}")

# Standartlaştırma (Çok Önemli!)
scaler_X = StandardScaler()
X = scaler_X.fit_transform(X)

scaler_Y = StandardScaler()
Y = scaler_Y.fit_transform(Y)

# 2. Model ve Değerlendirme (Cross-Validation)
print("\n2. Ridge Regression ile Brain Decoder Eğitimi (10-Fold CV)...")
kf = KFold(n_splits=10, shuffle=True, random_state=42)

top1_accuracies = []
top5_accuracies = []

fold = 1
start_time = time.time()

for train_index, test_index in kf.split(X):
    X_train, X_test = X[train_index], X[test_index]
    Y_train, Y_test = Y[train_index], Y[test_index]
    
    # Çoklu Alpha değerleri ile RidgeCV (En iyi alpha'yı otomatik bulur)
    decoder = RidgeCV(alphas=[10.0, 100.0, 1000.0, 10000.0]) 
    decoder.fit(X_train, Y_train)
    
    # 3. Test Setinde Tahmin
    Y_pred = decoder.predict(X_test)
    
    # 4. Image Identification (Cosine Similarity)
    sim_matrix = cosine_similarity(Y_pred, Y_test)
    
    fold_top1 = 0
    fold_top5 = 0
    num_test = len(Y_test)
    
    for i in range(num_test):
        similarities = sim_matrix[i]
        ranked_indices = np.argsort(similarities)[::-1]
        
        if ranked_indices[0] == i:
            fold_top1 += 1
        if i in ranked_indices[:5]:
            fold_top5 += 1
            
    top1_accuracies.append(fold_top1 / num_test)
    top5_accuracies.append(fold_top5 / num_test)
    
    print(f"Fold {fold} - Top-1 Acc: %{top1_accuracies[-1]*100:.2f} | Top-5 Acc: %{top5_accuracies[-1]*100:.2f} (En iyi alpha: {decoder.alpha_})")
    fold += 1

# 5. Sonuç Raporu
print("\n" + "="*50)
print("BRAIN DECODING - IMAGE IDENTIFICATION SONUÇLARI")
print("="*50)
print(f"Ortalama Top-1 Başarısı: %{np.mean(top1_accuracies)*100:.2f}")
print(f"Ortalama Top-5 Başarısı: %{np.mean(top5_accuracies)*100:.2f}")
print(f"Rastgele Tahmin Şansı (Top-1): %{1/len(Y_test)*100:.2f}")
print(f"Rastgele Tahmin Şansı (Top-5): %{5/len(Y_test)*100:.2f}")
print(f"Eğitim ve Test Süresi: {time.time() - start_time:.1f} saniye")
print("="*50)
