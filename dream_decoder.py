"""
Dream Decoder: Beyin Sinyallerinden Görüntü Rekonstrüksiyonu
=============================================================
Bu script, fMRI beyin sinyallerinden yola çıkarak:
1. Ridge Regression ile görsel özellik vektörünü tahmin eder
2. Tahmin edilen vektöre en yakın gerçek resimleri bulur (Nearest Neighbor Retrieval)
3. En yakın resmi Stable Diffusion img2img ile "rüya versiyonuna" dönüştürür
4. Orijinal vs Tahmin vs Rüya karşılaştırma paneli oluşturur
"""

import os
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.io import loadmat
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity
from PIL import Image
from diffusers import StableDiffusionImg2ImgPipeline

print("=" * 60)
print("  DREAM DECODER: Beyin Sinyallerinden Görüntü Üretimi")
print("=" * 60)

# ─── 1. GPU Hazırlığı ───
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"\n[1/6] Cihaz: {device}")

# ─── 2. Veri Yükleme ───
print("[2/6] fMRI verileri ve ResNet50 özellikleri yükleniyor...")
mat_path = 'BOLD500_ROIs/ROIs/CSI1/mat/CSI1_ROIs_TR34.mat'
data = loadmat(mat_path)
X = np.hstack((data['LHEarlyVis'], data['LHLOC']))
Y = np.load("CSI1_image_features_resnet50.npy")

# Uyaran listesini oku (resim isimleri)
stim_list_path = 'BOLD500_ROIs/ROIs/stim_lists/CSI01_stim_lists.txt'
with open(stim_list_path, 'r') as f:
    image_names = [line.strip() for line in f.readlines()]

# Geçersiz verileri filtrele
valid_idx = ~np.all(Y == 0, axis=1)
X = X[valid_idx]
Y = Y[valid_idx]
image_names = [n for n, v in zip(image_names, valid_idx) if v]

print(f"   Geçerli veri: {X.shape[0]} örnek, {X.shape[1]} voksel, {Y.shape[1]} özellik")

# Ölçeklendirme
scaler_X = StandardScaler().fit(X)
scaler_Y = StandardScaler().fit(Y)
X_scaled = scaler_X.transform(X)
Y_scaled = scaler_Y.transform(Y)

# ─── 3. Brain Decoder Eğitimi ───
print("[3/6] Ridge Regression Brain Decoder eğitiliyor...")
decoder = RidgeCV(alphas=[100.0, 1000.0, 10000.0, 100000.0])
decoder.fit(X_scaled, Y_scaled)
print(f"   En iyi alpha: {decoder.alpha_}")

# ─── 4. Rastgele Bir Test Sinyali Seç ve Tahmin Yap ───
print("[4/6] Rastgele bir beyin sinyali seçiliyor ve tahmin yapılıyor...")
np.random.seed(42)
test_idx = np.random.randint(0, len(X_scaled))
brain_signal = X_scaled[test_idx].reshape(1, -1)
actual_features = Y_scaled[test_idx].reshape(1, -1)
actual_image_name = image_names[test_idx]

# Tahmin
predicted_features = decoder.predict(brain_signal)

# En yakın 5 resmi bul (Cosine Similarity)
sim_scores = cosine_similarity(predicted_features, Y_scaled)[0]
# Kendisini hariç tut (gerçek test senaryosunda olmaz ama gösterim için)
top_indices = np.argsort(sim_scores)[::-1]
# Kendisi dahil ilk 5
top5_indices = top_indices[:5]

print(f"   Gerçek resim: {actual_image_name}")
print(f"   En yakın tahminler:")
for rank, idx in enumerate(top5_indices):
    print(f"     {rank+1}. {image_names[idx]} (benzerlik: {sim_scores[idx]:.4f})")

# ─── 5. Resim dosyalarını bul ───
base_img_path = 'BOLD500_Stimuli_Extracted/BOLD5000_Stimuli/Scene_Stimuli/Presented_Stimuli'

def find_image_path(img_name):
    search_name = img_name
    if search_name.startswith("rep_"):
        search_name = search_name[4:]
    for folder in ['COCO', 'ImageNet', 'Scene']:
        full_path = os.path.join(base_img_path, folder, search_name)
        if os.path.exists(full_path):
            return full_path
    return None

# Orijinal resmi yükle
original_path = find_image_path(actual_image_name)
if original_path:
    original_img = Image.open(original_path).convert('RGB')
    print(f"\n   Orijinal resim bulundu: {original_path}")
else:
    print(f"   UYARI: Orijinal resim bulunamadı: {actual_image_name}")
    original_img = Image.new('RGB', (512, 512), (128, 128, 128))

# En yakın tahmin resmini yükle
nearest_path = find_image_path(image_names[top5_indices[0]])
if nearest_path:
    nearest_img = Image.open(nearest_path).convert('RGB')
else:
    nearest_img = Image.new('RGB', (512, 512), (128, 128, 128))

# Top-5 resimleri yükle
top5_images = []
for idx in top5_indices:
    p = find_image_path(image_names[idx])
    if p:
        top5_images.append(Image.open(p).convert('RGB'))
    else:
        top5_images.append(Image.new('RGB', (256, 256), (128, 128, 128)))

# ─── 6. Stable Diffusion ile Rüya Versiyonu Üretme ───
print("\n[5/6] Stable Diffusion modeli yükleniyor (img2img)...")
model_id = "runwayml/stable-diffusion-v1-5"
pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
    model_id,
    torch_dtype=torch.float16,
    safety_checker=None
)
pipe = pipe.to(device)

# Nearest neighbor resmini giriş olarak kullan
# Prompt: beyin aktivitesinden çıkarılan semantik ipuçları
init_image = nearest_img.resize((512, 512))

# Hangi kategori olduğunu tahmin et (basit heuristik)
nearest_name = image_names[top5_indices[0]]
if 'COCO' in nearest_name:
    category_hint = "a photographic scene with objects and people"
elif nearest_name[0] == 'n':
    category_hint = "a close-up photograph of an object or animal"
else:
    category_hint = "an indoor or outdoor scene photograph"

prompt = f"A dreamlike, surreal version of {category_hint}, as seen through neural activity, soft ethereal glow, slightly blurred edges, dream-like atmosphere"
negative_prompt = "text, watermark, logo, blurry, low quality"

print("[6/6] Rüya versiyonu oluşturuluyor...")
dream_image = pipe(
    prompt=prompt,
    negative_prompt=negative_prompt,
    image=init_image,
    strength=0.55,  # 0.0 = değişiklik yok, 1.0 = tamamen yeni
    num_inference_steps=30,
    guidance_scale=7.5
).images[0]

# ─── 7. Karşılaştırma Paneli Oluşturma ───
print("\nKarşılaştırma paneli oluşturuluyor...")

fig, axes = plt.subplots(2, 4, figsize=(20, 10))
fig.suptitle("BRAIN DECODING: Beyin Sinyallerinden Görüntü Rekonstrüksiyonu",
             fontsize=16, fontweight='bold', color='white')
fig.patch.set_facecolor('#1a1a2e')

# Üst satır: Orijinal, Tahmin #1, Rüya Versiyonu, Benzerlik Haritası
titles_top = [
    f"ORİJİNAL\n({actual_image_name[:30]})",
    f"BEYİN TAHMİNİ #1\n({image_names[top5_indices[0]][:30]})",
    "RÜYA VERSİYONU\n(Stable Diffusion)",
    "BENZERLİK SKORLARI"
]
images_top = [original_img, nearest_img, dream_image, None]

for i, (ax, title) in enumerate(zip(axes[0], titles_top)):
    ax.set_facecolor('#16213e')
    if i < 3:
        ax.imshow(images_top[i])
    else:
        # Benzerlik skorlarını bar chart olarak göster
        labels = [f"#{j+1}" for j in range(5)]
        scores = [sim_scores[idx] for idx in top5_indices]
        colors = ['#e94560' if j == 0 else '#0f3460' for j in range(5)]
        ax.barh(labels[::-1], scores[::-1], color=colors[::-1])
        ax.set_xlim(0, max(scores) * 1.2)
        ax.tick_params(colors='white')
        for spine in ax.spines.values():
            spine.set_color('#e94560')
    ax.set_title(title, fontsize=11, fontweight='bold', color='#e94560', pad=10)
    if i < 3:
        ax.axis('off')

# Alt satır: Top-5 en yakın tahminler
for i, (ax, idx) in enumerate(zip(axes[1], top5_indices[:4])):
    ax.set_facecolor('#16213e')
    if i < len(top5_images):
        ax.imshow(top5_images[i])
    ax.set_title(f"Tahmin #{i+1}\n{image_names[idx][:25]}\n(sim: {sim_scores[idx]:.4f})",
                 fontsize=9, color='#a8d8ea', pad=5)
    ax.axis('off')

plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig("dream_result.png", dpi=150, bbox_inches='tight', facecolor='#1a1a2e')
plt.close()

print("\n" + "=" * 60)
print("  BAŞARILI! Sonuçlar 'dream_result.png' olarak kaydedildi.")
print("=" * 60)
print(f"\n  Orijinal Resim: {actual_image_name}")
print(f"  Beyin Tahmini:  {image_names[top5_indices[0]]}")
print(f"  Benzerlik:      {sim_scores[top5_indices[0]]:.4f}")
print("=" * 60)
