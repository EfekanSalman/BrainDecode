"""
CLIP Feature Extraction: Tüm BOLD5000 uyaran resimlerinden CLIP özellik vektörlerini çıkarır.
CLIP, resimleri ve metinleri aynı vektör uzayına yerleştirir — bu sayede
beyin sinyallerinden metin prompt'u türetebileceğiz.
"""

import os
import numpy as np
import torch
import open_clip
from PIL import Image
from tqdm import tqdm

# GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Cihaz: {device}")

# 1. CLIP Modelini Yükle (ViT-B/32)
print("CLIP modeli (ViT-B/32) yükleniyor...")
model, _, preprocess = open_clip.create_model_and_transforms('ViT-B-32', pretrained='openai')
model = model.to(device)
model.eval()
print(f"CLIP model yüklendi. Özellik boyutu: 512")

# 2. Uyaran listesini oku
stim_list_path = 'BOLD500_ROIs/ROIs/stim_lists/CSI01_stim_lists.txt'
with open(stim_list_path, 'r') as f:
    image_names = [line.strip() for line in f.readlines()]

# 3. Resim dosyasını bulma fonksiyonu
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

# 4. CLIP Özellik Çıkarımı
features_list = []
missing = 0

print(f"Toplam işlenecek resim: {len(image_names)}")

with torch.no_grad():
    for img_name in tqdm(image_names, desc="CLIP Özellikleri Çıkarılıyor"):
        img_path = find_image_path(img_name)

        if img_path is None:
            missing += 1
            features_list.append(np.zeros(512))
            continue

        try:
            img = Image.open(img_path).convert('RGB')
            img_t = preprocess(img).unsqueeze(0).to(device)
            feat = model.encode_image(img_t)
            # L2 normalize (CLIP standart)
            feat = feat / feat.norm(dim=-1, keepdim=True)
            features_list.append(feat.squeeze().cpu().numpy())
        except Exception as e:
            print(f"Hata ({img_name}): {e}")
            missing += 1
            features_list.append(np.zeros(512))

features_array = np.array(features_list)
print(f"\nTamamlandı! Özellik matrisi: {features_array.shape}")
print(f"Bulunamayan resim: {missing}")

# 5. Kaydet
np.save("CSI1_clip_features.npy", features_array)
print("Kaydedildi: CSI1_clip_features.npy")
