"""
Improved Brain Decoder: 3 Model Comparison
=================================================
Model A: Ridge Regression (All 10 ROIs, 1685 voxels)
Model B: PCA + Ridge Regression (Dimensionality reduction)
Model C: MLP Deep Learning Decoder (PyTorch)

Evaluation: 10-Fold CV, Top-1 and Top-5 Image Identification Accuracy
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.io import loadmat
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import KFold
import time

print("=" * 65)
print("  IMPROVED BRAIN DECODER: 3 Model Comparison")
print("=" * 65)

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"\nDevice: {device}")

# ─── 1. LOAD ALL ROIs (1685 voxels) ───
print("\n[1/5] Loading all brain regions (10 ROIs)...")
mat_path = 'BOLD500_ROIs/ROIs/CSI1/mat/CSI1_ROIs_TR34.mat'
data = loadmat(mat_path)

roi_names = ['LHEarlyVis', 'LHLOC', 'LHOPA', 'LHPPA', 'LHRSC',
             'RHEarlyVis', 'RHLOC', 'RHOPA', 'RHPPA', 'RHRSC']

roi_list = []
for name in roi_names:
    roi = data[name]
    roi_list.append(roi)
    print(f"   {name}: {roi.shape[1]} voxels")

X_full = np.hstack(roi_list)  # (5254, 1685)
X_old = np.hstack((data['LHEarlyVis'], data['LHLOC']))  # (5254, 362) - old model

Y_clip = np.load("CSI1_clip_features.npy")  # (5254, 512)

# Filter out invalid data
valid_idx = ~np.all(Y_clip == 0, axis=1)
X_full = X_full[valid_idx]
X_old = X_old[valid_idx]
Y_clip = Y_clip[valid_idx]

print(f"\n   Total voxels (old): {X_old.shape[1]}")
print(f"   Total voxels (new): {X_full.shape[1]}")
print(f"   Increase: {X_full.shape[1] / X_old.shape[1]:.1f}x")

# ─── 2. MODELS ───
print("\n[2/5] Preparing models...")

kf = KFold(n_splits=10, shuffle=True, random_state=42)


def evaluate_identification(Y_pred, Y_test):
    """Calculate Top-1 and Top-5 Image Identification."""
    sim_matrix = cosine_similarity(Y_pred, Y_test)
    top1, top5 = 0, 0
    n = len(Y_test)
    for i in range(n):
        ranked = np.argsort(sim_matrix[i])[::-1]
        if ranked[0] == i:
            top1 += 1
        if i in ranked[:5]:
            top5 += 1
    return top1 / n, top5 / n


# ─── Model A: Ridge Regression (All ROIs) ───
def run_ridge(X, Y, label):
    print(f"\n   [{label}] Running Ridge Regression...")
    top1_list, top5_list = [], []

    scaler_X = StandardScaler()
    scaler_Y = StandardScaler()

    for fold, (train_idx, test_idx) in enumerate(kf.split(X)):
        X_tr = scaler_X.fit_transform(X[train_idx])
        X_te = scaler_X.transform(X[test_idx])
        Y_tr = scaler_Y.fit_transform(Y[train_idx])
        Y_te = scaler_Y.transform(Y[test_idx])

        model = RidgeCV(alphas=[1000.0, 10000.0, 100000.0])
        model.fit(X_tr, Y_tr)
        Y_pred = model.predict(X_te)

        t1, t5 = evaluate_identification(Y_pred, Y_te)
        top1_list.append(t1)
        top5_list.append(t5)

    avg_t1 = np.mean(top1_list) * 100
    avg_t5 = np.mean(top5_list) * 100
    print(f"   [{label}] Top-1: {avg_t1:.2f}% | Top-5: {avg_t5:.2f}%")
    return avg_t1, avg_t5, top1_list, top5_list


# ─── Model B: PCA + Ridge ───
def run_pca_ridge(X, Y, n_components, label):
    print(f"\n   [{label}] Running PCA({n_components}) + Ridge...")
    top1_list, top5_list = [], []

    scaler_X = StandardScaler()
    scaler_Y = StandardScaler()

    for fold, (train_idx, test_idx) in enumerate(kf.split(X)):
        X_tr_s = scaler_X.fit_transform(X[train_idx])
        X_te_s = scaler_X.transform(X[test_idx])
        Y_tr = scaler_Y.fit_transform(Y[train_idx])
        Y_te = scaler_Y.transform(Y[test_idx])

        pca = PCA(n_components=n_components)
        X_tr_p = pca.fit_transform(X_tr_s)
        X_te_p = pca.transform(X_te_s)

        model = RidgeCV(alphas=[1000.0, 10000.0, 100000.0])
        model.fit(X_tr_p, Y_tr)
        Y_pred = model.predict(X_te_p)

        t1, t5 = evaluate_identification(Y_pred, Y_te)
        top1_list.append(t1)
        top5_list.append(t5)

    avg_t1 = np.mean(top1_list) * 100
    avg_t5 = np.mean(top5_list) * 100
    print(f"   [{label}] Top-1: {avg_t1:.2f}% | Top-5: {avg_t5:.2f}%")
    return avg_t1, avg_t5, top1_list, top5_list


# ─── Model C: MLP Deep Learning Decoder ───
class BrainDecoder(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(512, output_dim),
        )

    def forward(self, x):
        return self.net(x)


def run_mlp(X, Y, label, epochs=60, lr=0.001, batch_size=128):
    print(f"\n   [{label}] Running MLP Decoder ({epochs} epochs)...")
    top1_list, top5_list = [], []

    scaler_X = StandardScaler()
    scaler_Y = StandardScaler()

    for fold, (train_idx, test_idx) in enumerate(kf.split(X)):
        X_tr = scaler_X.fit_transform(X[train_idx])
        X_te = scaler_X.transform(X[test_idx])
        Y_tr = scaler_Y.fit_transform(Y[train_idx])
        Y_te = scaler_Y.transform(Y[test_idx])

        # PyTorch tensors
        X_tr_t = torch.FloatTensor(X_tr).to(device)
        Y_tr_t = torch.FloatTensor(Y_tr).to(device)
        X_te_t = torch.FloatTensor(X_te).to(device)

        train_ds = TensorDataset(X_tr_t, Y_tr_t)
        train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

        model = BrainDecoder(X_tr.shape[1], Y_tr.shape[1]).to(device)
        optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

        # MSE + Cosine loss
        mse_loss = nn.MSELoss()
        cos_loss = nn.CosineEmbeddingLoss()

        model.train()
        for epoch in range(epochs):
            for xb, yb in train_dl:
                pred = model(xb)
                loss = mse_loss(pred, yb) + 0.5 * cos_loss(
                    pred, yb, torch.ones(len(xb)).to(device)
                )
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            scheduler.step()

        # Test
        model.eval()
        with torch.no_grad():
            Y_pred = model(X_te_t).cpu().numpy()

        t1, t5 = evaluate_identification(Y_pred, Y_te)
        top1_list.append(t1)
        top5_list.append(t5)

        if (fold + 1) % 5 == 0:
            print(f"     Fold {fold+1}/10 completed")

    avg_t1 = np.mean(top1_list) * 100
    avg_t5 = np.mean(top5_list) * 100
    print(f"   [{label}] Top-1: {avg_t1:.2f}% | Top-5: {avg_t5:.2f}%")
    return avg_t1, avg_t5, top1_list, top5_list


# ─── 3. RUN MODELS ───
print("\n[3/5] Training and comparing models...")
start = time.time()

# Baseline: Old model (2 ROI, Ridge)
t1_baseline, t5_baseline, _, _ = run_ridge(X_old, Y_clip, "Baseline (2 ROIs)")

# Model A: All ROIs, Ridge
t1_a, t5_a, _, _ = run_ridge(X_full, Y_clip, "Model A: Ridge (10 ROIs)")

# Model B: PCA + Ridge
t1_b, t5_b, _, _ = run_pca_ridge(X_full, Y_clip, 300, "Model B: PCA+Ridge")

# Model C: MLP
t1_c, t5_c, _, _ = run_mlp(X_full, Y_clip, "Model C: MLP (10 ROIs)")

elapsed = time.time() - start

# ─── 4. RESULTS TABLE ───
print("\n\n" + "=" * 65)
print("  MODEL COMPARISON RESULTS")
print("=" * 65)
print(f"\n  {'Model':<30} {'Top-1':>8} {'Top-5':>8} {'Improvement':>12}")
print(f"  {'-'*63}")
print(f"  {'Baseline (2 ROIs, Ridge)':<30} {f'{t1_baseline:.2f}%':>8} {f'{t5_baseline:.2f}%':>8} {'—':>12}")
print(f"  {'Model A: Ridge (10 ROIs)':<30} {f'{t1_a:.2f}%':>8} {f'{t5_a:.2f}%':>8} {f'{t5_a/t5_baseline:.1f}x':>12}")
print(f"  {'Model B: PCA+Ridge (10 ROIs)':<30} {f'{t1_b:.2f}%':>8} {f'{t5_b:.2f}%':>8} {f'{t5_b/t5_baseline:.1f}x':>12}")
print(f"  {'Model C: MLP (10 ROIs)':<30} {f'{t1_c:.2f}%':>8} {f'{t5_c:.2f}%':>8} {f'{t5_c/t5_baseline:.1f}x':>12}")
print(f"\n  Random Guess: Top-1 0.19% | Top-5 0.95%")
print(f"  Total Time: {elapsed:.0f} seconds")
print("=" * 65)

# ─── 5. COMPARISON GRAPH ───
print("\n[5/5] Creating comparison graph...")

models = ['Baseline\n(2 ROIs, Ridge)', 'Model A\n(10 ROIs, Ridge)',
          'Model B\n(PCA+Ridge)', 'Model C\n(MLP)']
top1_scores = [t1_baseline, t1_a, t1_b, t1_c]
top5_scores = [t5_baseline, t5_a, t5_b, t5_c]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
fig.suptitle("Brain Decoder Model Comparison\n(CLIP Image Identification, 10-Fold CV)",
             fontsize=16, fontweight='bold', color='white')
fig.patch.set_facecolor('#0d1117')

bar_colors = ['#8b949e', '#58a6ff', '#3fb950', '#e94560']

# Top-1
bars1 = ax1.bar(models, top1_scores, color=bar_colors, width=0.6, edgecolor='#30363d', linewidth=1.5)
ax1.axhline(y=0.19, color='#f0883e', linestyle='--', linewidth=1.5, label='Random Guess (0.19%)')
ax1.set_title("Top-1 Accuracy (%)", fontsize=14, fontweight='bold', color='#58a6ff', pad=15)
ax1.set_ylabel("Accuracy (%)", color='white', fontsize=12)
ax1.set_facecolor('#161b22')
ax1.tick_params(colors='white')
ax1.legend(fontsize=10, facecolor='#21262d', edgecolor='#30363d', labelcolor='white')
for spine in ax1.spines.values():
    spine.set_color('#30363d')
for bar, val in zip(bars1, top1_scores):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
             f'{val:.2f}%', ha='center', va='bottom', fontweight='bold', color='white', fontsize=11)

# Top-5
bars2 = ax2.bar(models, top5_scores, color=bar_colors, width=0.6, edgecolor='#30363d', linewidth=1.5)
ax2.axhline(y=0.95, color='#f0883e', linestyle='--', linewidth=1.5, label='Random Guess (0.95%)')
ax2.set_title("Top-5 Accuracy (%)", fontsize=14, fontweight='bold', color='#58a6ff', pad=15)
ax2.set_ylabel("Accuracy (%)", color='white', fontsize=12)
ax2.set_facecolor('#161b22')
ax2.tick_params(colors='white')
ax2.legend(fontsize=10, facecolor='#21262d', edgecolor='#30363d', labelcolor='white')
for spine in ax2.spines.values():
    spine.set_color('#30363d')
for bar, val in zip(bars2, top5_scores):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
             f'{val:.2f}%', ha='center', va='bottom', fontweight='bold', color='white', fontsize=11)

plt.tight_layout(rect=[0, 0, 1, 0.92])
plt.savefig("model_comparison.png", dpi=150, bbox_inches='tight', facecolor='#0d1117')
plt.close()

print("\nSaved: model_comparison.png")
print("=" * 65)
