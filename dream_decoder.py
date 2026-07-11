"""
Dream Decoder: Image Reconstruction from Brain Signals
=============================================================
This script, starting from fMRI brain signals:
1. Predicts the visual feature vector using Ridge Regression
2. Finds the nearest actual images to the predicted vector (Nearest Neighbor Retrieval)
3. Converts the nearest image into a "dream version" using Stable Diffusion img2img
4. Creates an Original vs Prediction vs Dream comparison panel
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
print("  DREAM DECODER: Image Generation from Brain Signals")
print("=" * 60)

# ─── 1. GPU Preparation ───
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"\n[1/6] Device: {device}")

# ─── 2. Data Loading ───
print("[2/6] Loading fMRI data and ResNet50 features...")
mat_path = 'BOLD500_ROIs/ROIs/CSI1/mat/CSI1_ROIs_TR34.mat'
data = loadmat(mat_path)
X = np.hstack((data['LHEarlyVis'], data['LHLOC']))
Y = np.load("CSI1_image_features_resnet50.npy")

# Read stimulus list (image names)
stim_list_path = 'BOLD500_ROIs/ROIs/stim_lists/CSI01_stim_lists.txt'
with open(stim_list_path, 'r') as f:
    image_names = [line.strip() for line in f.readlines()]

# Filter out invalid data
valid_idx = ~np.all(Y == 0, axis=1)
X = X[valid_idx]
Y = Y[valid_idx]
image_names = [n for n, v in zip(image_names, valid_idx) if v]

print(f"   Valid data: {X.shape[0]} samples, {X.shape[1]} voxels, {Y.shape[1]} features")

# Scaling
scaler_X = StandardScaler().fit(X)
scaler_Y = StandardScaler().fit(Y)
X_scaled = scaler_X.transform(X)
Y_scaled = scaler_Y.transform(Y)

# ─── 3. Brain Decoder Training ───
print("[3/6] Training Ridge Regression Brain Decoder...")
decoder = RidgeCV(alphas=[100.0, 1000.0, 10000.0, 100000.0])
decoder.fit(X_scaled, Y_scaled)
print(f"   Best alpha: {decoder.alpha_}")

# ─── 4. Select a Random Test Signal and Predict ───
print("[4/6] Selecting a random brain signal and predicting...")
np.random.seed(42)
test_idx = np.random.randint(0, len(X_scaled))
brain_signal = X_scaled[test_idx].reshape(1, -1)
actual_features = Y_scaled[test_idx].reshape(1, -1)
actual_image_name = image_names[test_idx]

# Prediction
predicted_features = decoder.predict(brain_signal)

# Find the nearest 5 images (Cosine Similarity)
sim_scores = cosine_similarity(predicted_features, Y_scaled)[0]
# Exclude itself (doesn't happen in real test scenario, but for demonstration)
top_indices = np.argsort(sim_scores)[::-1]
# First 5 including itself
top5_indices = top_indices[:5]

print(f"   Actual image: {actual_image_name}")
print(f"   Nearest predictions:")
for rank, idx in enumerate(top5_indices):
    print(f"     {rank+1}. {image_names[idx]} (similarity: {sim_scores[idx]:.4f})")

# ─── 5. Find Image Files ───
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

# Load original image
original_path = find_image_path(actual_image_name)
if original_path:
    original_img = Image.open(original_path).convert('RGB')
    print(f"\n   Original image found: {original_path}")
else:
    print(f"   WARNING: Original image not found: {actual_image_name}")
    original_img = Image.new('RGB', (512, 512), (128, 128, 128))

# Load nearest prediction image
nearest_path = find_image_path(image_names[top5_indices[0]])
if nearest_path:
    nearest_img = Image.open(nearest_path).convert('RGB')
else:
    nearest_img = Image.new('RGB', (512, 512), (128, 128, 128))

# Load Top-5 images
top5_images = []
for idx in top5_indices:
    p = find_image_path(image_names[idx])
    if p:
        top5_images.append(Image.open(p).convert('RGB'))
    else:
        top5_images.append(Image.new('RGB', (256, 256), (128, 128, 128)))

# ─── 6. Generate Dream Version with Stable Diffusion ───
print("\n[5/6] Loading Stable Diffusion model (img2img)...")
model_id = "runwayml/stable-diffusion-v1-5"
pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
    model_id,
    torch_dtype=torch.float16,
    safety_checker=None
)
pipe = pipe.to(device)

# Use nearest neighbor image as input
# Prompt: semantic hints derived from brain activity
init_image = nearest_img.resize((512, 512))

# Predict which category it is (simple heuristic)
nearest_name = image_names[top5_indices[0]]
if 'COCO' in nearest_name:
    category_hint = "a photographic scene with objects and people"
elif nearest_name[0] == 'n':
    category_hint = "a close-up photograph of an object or animal"
else:
    category_hint = "an indoor or outdoor scene photograph"

prompt = f"A dreamlike, surreal version of {category_hint}, as seen through neural activity, soft ethereal glow, slightly blurred edges, dream-like atmosphere"
negative_prompt = "text, watermark, logo, blurry, low quality"

print("[6/6] Generating dream version...")
dream_image = pipe(
    prompt=prompt,
    negative_prompt=negative_prompt,
    image=init_image,
    strength=0.55,  # 0.0 = no change, 1.0 = completely new
    num_inference_steps=30,
    guidance_scale=7.5
).images[0]

# ─── 7. Creating Comparison Panel ───
print("\nCreating comparison panel...")

fig, axes = plt.subplots(2, 4, figsize=(20, 10))
fig.suptitle("BRAIN DECODING: Image Reconstruction from Brain Signals",
             fontsize=16, fontweight='bold', color='white')
fig.patch.set_facecolor('#1a1a2e')

# Top row: Original, Prediction #1, Dream Version, Similarity Map
titles_top = [
    f"ORIGINAL\n({actual_image_name[:30]})",
    f"BRAIN PREDICTION #1\n({image_names[top5_indices[0]][:30]})",
    "DREAM VERSION\n(Stable Diffusion)",
    "SIMILARITY SCORES"
]
images_top = [original_img, nearest_img, dream_image, None]

for i, (ax, title) in enumerate(zip(axes[0], titles_top)):
    ax.set_facecolor('#16213e')
    if i < 3:
        ax.imshow(images_top[i])
    else:
        # Show similarity scores as horizontal bar chart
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

# Bottom row: Top-5 nearest predictions
for i, (ax, idx) in enumerate(zip(axes[1], top5_indices[:4])):
    ax.set_facecolor('#16213e')
    if i < len(top5_images):
        ax.imshow(top5_images[i])
    ax.set_title(f"Prediction #{i+1}\n{image_names[idx][:25]}\n(sim: {sim_scores[idx]:.4f})",
                 fontsize=9, color='#a8d8ea', pad=5)
    ax.axis('off')

plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig("dream_result.png", dpi=150, bbox_inches='tight', facecolor='#1a1a2e')
plt.close()

print("\n" + "=" * 60)
print("  SUCCESS! Results saved as 'dream_result.png'.")
print("=" * 60)
print(f"\n  Original Image: {actual_image_name}")
print(f"  Brain Prediction:  {image_names[top5_indices[0]]}")
print(f"  Similarity:      {sim_scores[top5_indices[0]]:.4f}")
print("=" * 60)
