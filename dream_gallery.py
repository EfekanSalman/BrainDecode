"""
Dream Gallery: Bulk Dream Gallery from 20 Different Brain Signals
================================================================
Balanced samples are selected for each category (COCO, ImageNet, Scene).
For each sample: Original | Brain Prediction | CLIP Dream triplet is shown.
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
from tqdm import tqdm

print("=" * 60)
print("  DREAM GALLERY: Dream Gallery from 20 Brain Signals")
print("=" * 60)

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"\n[1/6] Device: {device}")

# ─── 2. Data Loading ───
print("[2/6] Loading data...")
mat_path = 'BOLD500_ROIs/ROIs/CSI1/mat/CSI1_ROIs_TR34.mat'
data = loadmat(mat_path)
X = np.hstack((data['LHEarlyVis'], data['LHLOC']))
Y_clip = np.load("CSI1_clip_features.npy")

stim_list_path = 'BOLD500_ROIs/ROIs/stim_lists/CSI01_stim_lists.txt'
with open(stim_list_path, 'r') as f:
    image_names = [line.strip() for line in f.readlines()]

valid_idx = ~np.all(Y_clip == 0, axis=1)
X = X[valid_idx]
Y_clip = Y_clip[valid_idx]
image_names = [n for n, v in zip(image_names, valid_idx) if v]

scaler_X = StandardScaler().fit(X)
scaler_Y = StandardScaler().fit(Y_clip)
X_scaled = scaler_X.transform(X)
Y_scaled = scaler_Y.transform(Y_clip)

# ─── 3. Brain Decoder Training ───
print("[3/6] Training Ridge Regression Decoder...")
decoder = RidgeCV(alphas=[1000.0, 10000.0, 100000.0])
decoder.fit(X_scaled, Y_scaled)
print(f"   Best alpha: {decoder.alpha_}")

# ─── 4. Strategic Sample Selection (7 COCO, 7 ImageNet, 6 Scene) ───
print("[4/6] Selecting 20 samples (balanced categories)...")

coco_idx = [i for i, n in enumerate(image_names) if 'COCO' in n and not n.startswith('rep_')]
imagenet_idx = [i for i, n in enumerate(image_names) if (n.startswith('n') and n[1].isdigit()) and not n.startswith('rep_')]
scene_idx = [i for i, n in enumerate(image_names) if 'COCO' not in n and not (n.startswith('n') and n[1].isdigit()) and not n.startswith('rep_')]

np.random.seed(2026)
selected = []
selected += list(np.random.choice(coco_idx, 7, replace=False))
selected += list(np.random.choice(imagenet_idx, 7, replace=False))
selected += list(np.random.choice(scene_idx, 6, replace=False))
np.random.shuffle(selected)

print(f"   COCO: 7, ImageNet: 7, Scene: 6 = Total {len(selected)} samples")

# ─── 5. CLIP Text Prompt Preparation ───
print("[5/6] Preparing CLIP text matching and Stable Diffusion...")

clip_model, _, _ = open_clip.create_model_and_transforms('ViT-B-32', pretrained='openai')
tokenizer = open_clip.get_tokenizer('ViT-B-32')
clip_model = clip_model.to(device)
clip_model.eval()

candidate_prompts = [
    "a photograph of a dog", "a photograph of a cat", "a photograph of a bird",
    "a photograph of a fish", "a photograph of a horse", "a photograph of a snake",
    "a photograph of a bear", "a photograph of an elephant", "a photograph of a monkey",
    "a photograph of a butterfly", "a photograph of a frog", "a photograph of a turtle",
    "a photograph of food on a plate", "a photograph of fruits", "a photograph of a pizza",
    "a photograph of a cake", "a photograph of vegetables",
    "a photograph of a car", "a photograph of a truck", "a photograph of an airplane",
    "a photograph of a boat on water", "a photograph of a bicycle", "a photograph of a train",
    "a photograph of an office interior", "a photograph of a living room",
    "a photograph of a kitchen", "a photograph of a bedroom", "a photograph of a bathroom",
    "a photograph of a restaurant interior", "a photograph of a classroom",
    "a photograph of a laboratory", "a photograph of a hospital room",
    "a photograph of a church interior", "a photograph of a studio with equipment",
    "a photograph of a mountain landscape", "a photograph of a beach with ocean",
    "a photograph of a forest with trees", "a photograph of a city street",
    "a photograph of a bridge", "a photograph of a garden with flowers",
    "a photograph of a field of grass", "a photograph of a desert",
    "a photograph of a waterfall", "a photograph of a snowy landscape",
    "a photograph of a sunset over water", "a photograph of a farm with animals",
    "a photograph of a building exterior", "a photograph of a house",
    "a photograph of a skyscraper", "a photograph of a church exterior",
    "a photograph of a parking lot", "a photograph of a sports stadium",
    "a photograph of people walking on a street", "a photograph of a person playing sports",
    "a photograph of a crowd of people", "a photograph of a person cooking",
    "a photograph of electronic equipment", "a photograph of furniture",
    "a photograph of musical instruments", "a photograph of tools and hardware",
    "a photograph of books on a shelf", "a photograph of clothing and accessories",
    "a photograph of a swimming pool", "a photograph of a bowling alley",
    "a photograph of a playground", "a photograph of an ice skating rink",
    "a close-up photograph of an insect", "a photograph of a coral reef underwater",
    "an aerial photograph from above", "a photograph of a cave interior",
    "a photograph of a construction site", "a photograph of a marketplace",
]

with torch.no_grad():
    text_tokens = tokenizer(candidate_prompts).to(device)
    text_features = clip_model.encode_text(text_tokens)
    text_features = text_features / text_features.norm(dim=-1, keepdim=True)
    text_features_np = text_features.cpu().numpy()

# Free CLIP model memory
del clip_model
torch.cuda.empty_cache()

# Load Stable Diffusion
sd_pipe = StableDiffusionPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    torch_dtype=torch.float16,
    safety_checker=None
)
sd_pipe = sd_pipe.to(device)

# Image finder function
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

# ─── 6. Gallery Generation ───
print("[6/6] Generating 20 dreams and creating gallery...\n")

NUM_SAMPLES = len(selected)
COLS = 4  # Original | Prediction #1 | CLIP Dream | Prompt Info
ROWS = NUM_SAMPLES

fig, axes = plt.subplots(ROWS, COLS, figsize=(24, ROWS * 3.5))
fig.suptitle("🧠 DREAM GALLERY: Reconstructing Dreams from 20 Brain Signals",
             fontsize=20, fontweight='bold', color='white', y=0.995)
fig.patch.set_facecolor('#0d1117')

results_summary = []

for row, test_idx in enumerate(tqdm(selected, desc="Generating Dreams")):
    brain_signal = X_scaled[test_idx].reshape(1, -1)
    actual_name = image_names[test_idx]

    # Prediction
    predicted_clip = decoder.predict(brain_signal)
    sim_scores = cosine_similarity(predicted_clip, Y_scaled)[0]
    top_idx = np.argsort(sim_scores)[::-1][0]
    nearest_name = image_names[top_idx]

    # Deriving text prompt
    pred_original = scaler_Y.inverse_transform(predicted_clip)
    pred_original = pred_original / np.linalg.norm(pred_original, axis=-1, keepdims=True)
    text_sim = cosine_similarity(pred_original, text_features_np)[0]
    best_text_idx = np.argsort(text_sim)[::-1][0]
    best_prompt = candidate_prompts[best_text_idx]

    # Load images
    orig_path = find_image_path(actual_name)
    orig_img = Image.open(orig_path).convert('RGB') if orig_path else Image.new('RGB', (256, 256), (80, 80, 80))

    near_path = find_image_path(nearest_name)
    near_img = Image.open(near_path).convert('RGB') if near_path else Image.new('RGB', (256, 256), (80, 80, 80))

    # Generate dream
    dream_prompt = f"{best_prompt}, detailed, sharp focus, professional photography"
    with torch.no_grad():
        dream_img = sd_pipe(
            prompt=dream_prompt,
            negative_prompt="blurry, low quality, text, watermark",
            num_inference_steps=20,  # 20 steps for speed
            guidance_scale=7.5,
            width=512, height=512
        ).images[0]

    # Determine category
    if 'COCO' in actual_name:
        cat = 'COCO'
        cat_color = '#f0883e'
    elif actual_name[0] == 'n' and actual_name[1].isdigit():
        cat = 'ImageNet'
        cat_color = '#a371f7'
    else:
        cat = 'Scene'
        cat_color = '#3fb950'

    results_summary.append({
        'actual': actual_name, 'nearest': nearest_name,
        'prompt': best_prompt, 'sim': sim_scores[top_idx],
        'category': cat
    })

    # Draw panels
    # Original
    axes[row, 0].imshow(orig_img)
    axes[row, 0].set_title(f"{actual_name[:28]}", fontsize=8, color=cat_color, fontweight='bold', pad=4)
    axes[row, 0].axis('off')
    if row == 0:
        axes[row, 0].text(0.5, 1.25, "ORIGINAL", transform=axes[row, 0].transAxes,
                          fontsize=12, fontweight='bold', color='#58a6ff', ha='center')

    # Brain Prediction
    axes[row, 1].imshow(near_img)
    axes[row, 1].set_title(f"{nearest_name[:28]}\nsim: {sim_scores[top_idx]:.3f}",
                           fontsize=8, color='#8b949e', pad=4)
    axes[row, 1].axis('off')
    if row == 0:
        axes[row, 1].text(0.5, 1.25, "BRAIN PREDICTION", transform=axes[row, 1].transAxes,
                          fontsize=12, fontweight='bold', color='#58a6ff', ha='center')

    # CLIP Dream
    axes[row, 2].imshow(dream_img)
    axes[row, 2].set_title(f"\"{best_prompt[:35]}\"", fontsize=8, color='#e94560', fontstyle='italic', pad=4)
    axes[row, 2].axis('off')
    if row == 0:
        axes[row, 2].text(0.5, 1.25, "CLIP DREAM", transform=axes[row, 2].transAxes,
                          fontsize=12, fontweight='bold', color='#58a6ff', ha='center')

    # Prompt info (text panel)
    ax_info = axes[row, 3]
    ax_info.set_facecolor('#161b22')
    ax_info.axis('off')
    info_text = (
        f"Category: {cat}\n"
        f"Actual: {actual_name[:30]}\n"
        f"Predicted: {nearest_name[:30]}\n"
        f"Prompt: \"{best_prompt[:35]}\"\n"
        f"Similarity: {sim_scores[top_idx]:.4f}"
    )
    ax_info.text(0.05, 0.5, info_text, transform=ax_info.transAxes,
                 fontsize=8, color='#c9d1d9', verticalalignment='center',
                 fontfamily='monospace',
                 bbox=dict(boxstyle='round,pad=0.5', facecolor='#21262d', edgecolor='#30363d'))
    if row == 0:
        ax_info.text(0.5, 1.25, "DETAILS", transform=ax_info.transAxes,
                     fontsize=12, fontweight='bold', color='#58a6ff', ha='center')

plt.subplots_adjust(hspace=0.35, wspace=0.08, top=0.97, bottom=0.01)
plt.savefig("dream_gallery.png", dpi=120, bbox_inches='tight', facecolor='#0d1117')
plt.close()

# ─── Summary Statistics ───
print("\n" + "=" * 60)
print("  DREAM GALLERY COMPLETED!")
print("=" * 60)
avg_sim = np.mean([r['sim'] for r in results_summary])
print(f"\n  Total Samples: {NUM_SAMPLES}")
print(f"  Average Similarity: {avg_sim:.4f}")
for cat in ['COCO', 'ImageNet', 'Scene']:
    cat_sims = [r['sim'] for r in results_summary if r['category'] == cat]
    print(f"  {cat} Avg Similarity: {np.mean(cat_sims):.4f} ({len(cat_sims)} samples)")
print(f"\n  Saved: dream_gallery.png")
print("=" * 60)
