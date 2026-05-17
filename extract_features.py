import os
import numpy as np
import torch
import torchvision.transforms as transforms
import torchvision.models as models
from PIL import Image
from tqdm import tqdm

# Cihaz ayarı (GPU varsa GPU, yoksa CPU)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Kullanılan cihaz: {device}")

# 1. ResNet50 Modelini Yükleme
# Önceden ImageNet üzerinde eğitilmiş ResNet50 modelini kullanıyoruz.
print("ResNet50 modeli yükleniyor...")
model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
model = model.to(device)
model.eval()

# Sınıflandırma katmanını (fc) atlayıp, sondan bir önceki "avgpool" katmanından özellik alacağız (2048 boyutlu vektör)
feature_extractor = torch.nn.Sequential(*list(model.children())[:-1])

# 2. Resim Ön İşleme (Preprocessing)
# ResNet50'nin beklediği giriş boyutlarına ve normalizasyon değerlerine uygun dönüştürme
preprocess = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# 3. Yollar (Paths)
stim_list_path = 'BOLD500_ROIs/ROIs/stim_lists/CSI01_stim_lists.txt'
base_img_path = 'BOLD500_Stimuli_Extracted/BOLD5000_Stimuli/Scene_Stimuli/Presented_Stimuli'

with open(stim_list_path, 'r') as f:
    image_names = [line.strip() for line in f.readlines()]

def find_image_path(img_name):
    """
    Resmin hangi klasörde (COCO, ImageNet, Scene) olduğunu bulur.
    'rep_' ile başlayan tekrar resimlerinin başındaki rep_ kısmını atarak arama yapar.
    """
    search_name = img_name
    if search_name.startswith("rep_"):
        search_name = search_name[4:]
        
    # Olası alt klasörler
    subfolders = ['COCO', 'ImageNet', 'Scene']
    for folder in subfolders:
        full_path = os.path.join(base_img_path, folder, search_name)
        if os.path.exists(full_path):
            return full_path
    
    return None

# 4. Özellik Çıkarımı (Feature Extraction)
features_list = []
missing_images = []

print(f"Toplam işlenecek resim sayısı: {len(image_names)}")

with torch.no_grad():
    for img_name in tqdm(image_names, desc="Özellikler Çıkarılıyor"):
        img_path = find_image_path(img_name)
        
        if img_path is None:
            # Eğer resim bulunamazsa, sıfır vektörü ekle (hizalamanın bozulmaması için)
            missing_images.append(img_name)
            features_list.append(np.zeros(2048))
            continue
            
        try:
            # Resmi aç (Siyah beyaz ise RGB'ye çevir)
            img = Image.open(img_path).convert('RGB')
            # Tensöre dönüştür (1, 3, 224, 224)
            img_t = preprocess(img).unsqueeze(0).to(device)
            # Modeli çalıştır
            feat = feature_extractor(img_t)
            # Vektörü (2048,) boyutuna düzleştir
            feat = feat.view(-1).cpu().numpy()
            features_list.append(feat)
        except Exception as e:
            print(f"Hata ({img_name}): {e}")
            missing_images.append(img_name)
            features_list.append(np.zeros(2048))

features_array = np.array(features_list)
print(f"\nİşlem Tamamlandı. Çıkarılan özellik matrisi boyutu: {features_array.shape}")

if len(missing_images) > 0:
    print(f"{len(missing_images)} adet resim bulunamadı/okunamadı.")

# 5. Kaydetme
np.save("CSI1_image_features_resnet50.npy", features_array)
print("Özellikler 'CSI1_image_features_resnet50.npy' olarak kaydedildi.")
