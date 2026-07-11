import os
import numpy as np
import torch
import torchvision.transforms as transforms
import torchvision.models as models
from PIL import Image
from tqdm import tqdm

# Device configuration (GPU if available, else CPU)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Used device: {device}")

# 1. Load ResNet50 Model
# Using pre-trained ResNet50 model on ImageNet.
print("Loading ResNet50 model...")
model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
model = model.to(device)
model.eval()

# Bypassing the classification layer (fc) to extract features from the second-to-last "avgpool" layer (2048-dimensional vector)
feature_extractor = torch.nn.Sequential(*list(model.children())[:-1])

# 2. Image Preprocessing
# Transforming according to the input sizes and normalization values expected by ResNet50
preprocess = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# 3. Paths
stim_list_path = 'BOLD500_ROIs/ROIs/stim_lists/CSI01_stim_lists.txt'
base_img_path = 'BOLD500_Stimuli_Extracted/BOLD5000_Stimuli/Scene_Stimuli/Presented_Stimuli'

with open(stim_list_path, 'r') as f:
    image_names = [line.strip() for line in f.readlines()]

def find_image_path(img_name):
    """
    Finds which folder (COCO, ImageNet, Scene) the image is in.
    Searches by discarding the 'rep_' part at the beginning of repeating images.
    """
    search_name = img_name
    if search_name.startswith("rep_"):
        search_name = search_name[4:]
        
    # Possible subfolders
    subfolders = ['COCO', 'ImageNet', 'Scene']
    for folder in subfolders:
        full_path = os.path.join(base_img_path, folder, search_name)
        if os.path.exists(full_path):
            return full_path
    
    return None

# 4. Feature Extraction
features_list = []
missing_images = []

print(f"Total number of images to process: {len(image_names)}")

with torch.no_grad():
    for img_name in tqdm(image_names, desc="Extracting Features"):
        img_path = find_image_path(img_name)
        
        if img_path is None:
            # If the image is not found, add a zero vector (to prevent misalignment)
            missing_images.append(img_name)
            features_list.append(np.zeros(2048))
            continue
            
        try:
            # Open the image (Convert to RGB if grayscale)
            img = Image.open(img_path).convert('RGB')
            # Transform to tensor (1, 3, 224, 224)
            img_t = preprocess(img).unsqueeze(0).to(device)
            # Run the model
            feat = feature_extractor(img_t)
            # Flatten vector to shape (2048,)
            feat = feat.view(-1).cpu().numpy()
            features_list.append(feat)
        except Exception as e:
            print(f"Error ({img_name}): {e}")
            missing_images.append(img_name)
            features_list.append(np.zeros(2048))

features_array = np.array(features_list)
print(f"\nProcessing Completed. Extracted feature matrix shape: {features_array.shape}")

if len(missing_images) > 0:
    print(f"{len(missing_images)} images not found/could not be read.")

# 5. Saving
np.save("CSI1_image_features_resnet50.npy", features_array)
print("Features saved as 'CSI1_image_features_resnet50.npy'.")
