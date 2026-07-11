"""
CLIP Dream Decoder: Text Prompt Derivation and Image Generation from Brain Signals
=================================================================================
fMRI → Ridge Regression → CLIP Vector → Text Prompt → Stable Diffusion → Dream Image
"""

import os
import numpy as np
import torch
import open_clip
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.io import loadmat
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity
from PIL import Image
from diffusers import StableDiffusionPipeline

print("=" * 60)
print("  CLIP DREAM DECODER: Brain to Text → Dream Image")
print("=" * 60)

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"\n[1/7] Device: {device}")

# ─── 2. Data Loading ───
print("[2/7] Loading fMRI data and CLIP features...")
mat_path = 'BOLD500_ROIs/ROIs/CSI1/mat/CSI1_ROIs_TR34.mat'
data = loadmat(mat_path)
X = np.hstack((data['LHEarlyVis'], data['LHLOC']))
Y_clip = np.load("CSI1_clip_features.npy")  # (5254, 512)

stim_list_path = 'BOLD500_ROIs/ROIs/stim_lists/CSI01_stim_lists.txt'
with open(stim_list_path, 'r') as f:
    image_names = [line.strip() for line in f.readlines()]

valid_idx = ~np.all(Y_clip == 0, axis=1)
X = X[valid_idx]
Y_clip = Y_clip[valid_idx]
image_names = [n for n, v in zip(image_names, valid_idx) if v]

print(f"   Valid data: {X.shape[0]} samples, {X.shape[1]} voxels, {Y_clip.shape[1]} CLIP dimension")

scaler_X = StandardScaler().fit(X)
scaler_Y = StandardScaler().fit(Y_clip)
X_scaled = scaler_X.transform(X)
Y_scaled = scaler_Y.transform(Y_clip)

# ─── 3. Brain Decoder Training ───
print("[3/7] Training Ridge Regression Brain Decoder (fMRI → CLIP)...")
decoder = RidgeCV(alphas=[100.0, 1000.0, 10000.0, 100000.0])
decoder.fit(X_scaled, Y_scaled)
print(f"   Best alpha: {decoder.alpha_}")

# ─── 4. Predict CLIP Vector from Brain Signal ───
print("[4/7] Selecting a random brain signal and predicting the CLIP vector...")
np.random.seed(42)
test_idx = np.random.randint(0, len(X_scaled))
brain_signal = X_scaled[test_idx].reshape(1, -1)
actual_image_name = image_names[test_idx]

predicted_clip = decoder.predict(brain_signal)

# Find the nearest images
sim_scores = cosine_similarity(predicted_clip, Y_scaled)[0]
top5_indices = np.argsort(sim_scores)[::-1][:5]

print(f"   Actual image: {actual_image_name}")
print(f"   Nearest predictions:")
for rank, idx in enumerate(top5_indices):
    print(f"     {rank+1}. {image_names[idx]} (sim: {sim_scores[idx]:.4f})")

# ─── 5. Text Prompt Derivation from CLIP Vector ───
print("\n[5/7] Deriving text prompt with CLIP model...")

clip_model, _, clip_preprocess = open_clip.create_model_and_transforms('ViT-B-32', pretrained='openai')
tokenizer = open_clip.get_tokenizer('ViT-B-32')
clip_model = clip_model.to(device)
clip_model.eval()

# Broad category descriptions — we will select the most suitable one from the brain signals
candidate_prompts = [
    # Animals
    "a photograph of a dog", "a photograph of a cat", "a photograph of a bird",
    "a photograph of a fish", "a photograph of a horse", "a photograph of a snake",
    "a photograph of a bear", "a photograph of an elephant", "a photograph of a monkey",
    "a photograph of a butterfly", "a photograph of a frog", "a photograph of a turtle",
    # Foods
    "a photograph of food on a plate", "a photograph of fruits", "a photograph of a pizza",
    "a photograph of a cake", "a photograph of vegetables",
    # Vehicles
    "a photograph of a car", "a photograph of a truck", "a photograph of an airplane",
    "a photograph of a boat on water", "a photograph of a bicycle", "a photograph of a train",
    # Indoors
    "a photograph of an office interior", "a photograph of a living room",
    "a photograph of a kitchen", "a photograph of a bedroom", "a photograph of a bathroom",
    "a photograph of a restaurant interior", "a photograph of a classroom",
    "a photograph of a laboratory", "a photograph of a hospital room",
    "a photograph of a church interior", "a photograph of a studio with equipment",
    # Outdoors / Nature
    "a photograph of a mountain landscape", "a photograph of a beach with ocean",
    "a photograph of a forest with trees", "a photograph of a city street",
    "a photograph of a bridge", "a photograph of a garden with flowers",
    "a photograph of a field of grass", "a photograph of a desert",
    "a photograph of a waterfall", "a photograph of a snowy landscape",
    "a photograph of a sunset over water", "a photograph of a farm with animals",
    # Buildings
    "a photograph of a building exterior", "a photograph of a house",
    "a photograph of a skyscraper", "a photograph of a church exterior",
    "a photograph of a parking lot", "a photograph of a sports stadium",
    # People and Activities
    "a photograph of people walking on a street", "a photograph of a person playing sports",
    "a photograph of a crowd of people", "a photograph of a person cooking",
    # Objects
    "a photograph of electronic equipment", "a photograph of furniture",
    "a photograph of musical instruments", "a photograph of tools and hardware",
    "a photograph of books on a shelf", "a photograph of clothing and accessories",
    # Sports and Entertainment
    "a photograph of a swimming pool", "a photograph of a bowling alley",
    "a photograph of a playground", "a photograph of an ice skating rink",
    # Other
    "a close-up photograph of an insect", "a photograph of a coral reef underwater",
    "an aerial photograph from above", "a photograph of a cave interior",
    "a photograph of a construction site", "a photograph of a marketplace",
]

# Convert all candidate prompts to CLIP text vectors
with torch.no_grad():
    text_tokens = tokenizer(candidate_prompts).to(device)
    text_features = clip_model.encode_text(text_tokens)
    text_features = text_features / text_features.norm(dim=-1, keepdim=True)
    text_features_np = text_features.cpu().numpy()

# Invert predicted CLIP vector back to original scale
predicted_clip_original = scaler_Y.inverse_transform(predicted_clip)
# L2 normalize
predicted_clip_original = predicted_clip_original / np.linalg.norm(predicted_clip_original, axis=-1, keepdims=True)

# Calculate similarity with text candidates
text_sim = cosine_similarity(predicted_clip_original, text_features_np)[0]
top_text_indices = np.argsort(text_sim)[::-1]

print(f"\n   Best descriptions derived from the brain:")
for i in range(5):
    idx = top_text_indices[i]
    print(f"     {i+1}. \"{candidate_prompts[idx]}\" (sim: {text_sim[idx]:.4f})")

best_prompt = candidate_prompts[top_text_indices[0]]
# Enrich prompt for dream quality
dream_prompt = f"{best_prompt}, highly detailed, sharp focus, professional photography, 8k uhd"
negative_prompt = "blurry, low quality, text, watermark, logo, distorted, ugly"

print(f"\n   Final Prompt: \"{dream_prompt}\"")

# ─── 6. Dream Generation with Stable Diffusion ───
print("\n[6/7] Loading Stable Diffusion model (text2img)...")
sd_pipe = StableDiffusionPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    torch_dtype=torch.float16,
    safety_checker=None
)
sd_pipe = sd_pipe.to(device)

print("   Generating dream image...")
dream_image = sd_pipe(
    prompt=dream_prompt,
    negative_prompt=negative_prompt,
    num_inference_steps=30,
    guidance_scale=7.5,
    width=512,
    height=512
).images[0]

# ─── 7. Comparison Panel ───
print("[7/7] Creating comparison panel...")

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

original_path = find_image_path(actual_image_name)
original_img = Image.open(original_path).convert('RGB') if original_path else Image.new('RGB', (512, 512), (128, 128, 128))

nearest_path = find_image_path(image_names[top5_indices[0]])
nearest_img = Image.open(nearest_path).convert('RGB') if nearest_path else Image.new('RGB', (512, 512), (128, 128, 128))

fig, axes = plt.subplots(1, 4, figsize=(24, 6))
fig.suptitle("CLIP DREAM DECODER: Brain → Text → Dream", fontsize=18, fontweight='bold', color='white')
fig.patch.set_facecolor('#0d1117')

panels = [
    (original_img, f"ORIGINAL\n{actual_image_name[:35]}"),
    (nearest_img, f"BRAIN PREDICTION #1\n{image_names[top5_indices[0]][:35]}"),
    (dream_image, f"DREAM (CLIP text2img)\n\"{best_prompt[:40]}\""),
]

for i, (img, title) in enumerate(panels):
    axes[i].imshow(img)
    axes[i].set_title(title, fontsize=11, fontweight='bold', color='#58a6ff', pad=10)
    axes[i].axis('off')

# Last panel: text prompt similarity scores
ax = axes[3]
ax.set_facecolor('#161b22')
top_labels = [candidate_prompts[top_text_indices[j]][:30] for j in range(7)]
top_scores = [text_sim[top_text_indices[j]] for j in range(7)]
colors = ['#e94560'] + ['#0f3460'] * 6
ax.barh(top_labels[::-1], top_scores[::-1], color=colors[::-1], height=0.6)
ax.set_title("TEXT PROMPTS\nDERIVED FROM BRAIN", fontsize=11, fontweight='bold', color='#58a6ff', pad=10)
ax.tick_params(colors='white', labelsize=8)
for spine in ax.spines.values():
    spine.set_color('#30363d')

plt.tight_layout(rect=[0, 0, 1, 0.92])
plt.savefig("clip_dream_result.png", dpi=150, bbox_inches='tight', facecolor='#0d1117')
plt.close()

print("\n" + "=" * 60)
print("  SUCCESS! Results saved as 'clip_dream_result.png'.")
print("=" * 60)
print(f"\n  Original Image:   {actual_image_name}")
print(f"  Brain Prediction: {image_names[top5_indices[0]]}")
print(f"  CLIP Prompt:      \"{best_prompt}\"")
print(f"  Prompt Similarity: {text_sim[top_text_indices[0]]:.4f}")
print("=" * 60)
