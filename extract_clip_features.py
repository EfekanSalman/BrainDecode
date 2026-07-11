"""
CLIP Feature Extraction: Extracts CLIP feature vectors from all BOLD5000 stimulus images.
CLIP places images and texts in the same vector space — this way we will be able to
derive text prompts from brain signals.
"""

import os
import numpy as np
import torch
import open_clip
from PIL import Image
from tqdm import tqdm

# GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

# 1. Load CLIP Model (ViT-B/32)
print("Loading CLIP model (ViT-B/32)...")
model, _, preprocess = open_clip.create_model_and_transforms('ViT-B-32', pretrained='openai')
model = model.to(device)
model.eval()
print(f"CLIP model loaded. Feature dimension: 512")

# 2. Read stimulus list
stim_list_path = 'BOLD500_ROIs/ROIs/stim_lists/CSI01_stim_lists.txt'
with open(stim_list_path, 'r') as f:
    image_names = [line.strip() for line in f.readlines()]

# 3. Image file finder function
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

# 4. CLIP Feature Extraction
features_list = []
missing = 0

print(f"Total images to process: {len(image_names)}")

with torch.no_grad():
    for img_name in tqdm(image_names, desc="Extracting CLIP Features"):
        img_path = find_image_path(img_name)

        if img_path is None:
            missing += 1
            features_list.append(np.zeros(512))
            continue

        try:
            img = Image.open(img_path).convert('RGB')
            img_t = preprocess(img).unsqueeze(0).to(device)
            feat = model.encode_image(img_t)
            # L2 normalize (CLIP standard)
            feat = feat / feat.norm(dim=-1, keepdim=True)
            features_list.append(feat.squeeze().cpu().numpy())
        except Exception as e:
            print(f"Error ({img_name}): {e}")
            missing += 1
            features_list.append(np.zeros(512))

features_array = np.array(features_list)
print(f"\nCompleted! Feature matrix: {features_array.shape}")
print(f"Missing images: {missing}")

# 5. Save
np.save("CSI1_clip_features.npy", features_array)
print("Saved: CSI1_clip_features.npy")
