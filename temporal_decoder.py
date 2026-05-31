"""
Temporal Brain Decoder: Zaman Serisi ile Beyin Okuma
=====================================================
Beynin bir resme baktıktan sonraki 5 zaman adımını (TR1→TR5)
tek bir sekans olarak işleyerek zamansal dinamikleri yakalar.

Model D: Bidirectional LSTM Decoder
Model E: Transformer Decoder
Model F: Temporal Averaging + Ridge (kontrol)

Karşılaştırma: Önceki en iyi model (Ridge 10 ROI, tek an) dahil.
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
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import KFold
import math
import time

print("=" * 65)
print("  TEMPORAL BRAIN DECODER: Zaman Serisi ile Beyin Okuma")
print("=" * 65)

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"\nCihaz: {device}")

# ─── 1. TÜM TR'LERİ YÜKLE → (5254, 5, 1685) ───
print("\n[1/5] 5 zaman adımı × 10 ROI yükleniyor...")

roi_names = ['LHEarlyVis', 'LHLOC', 'LHOPA', 'LHPPA', 'LHRSC',
             'RHEarlyVis', 'RHLOC', 'RHOPA', 'RHPPA', 'RHRSC']
tr_files = ['CSI1_ROIs_TR1.mat', 'CSI1_ROIs_TR2.mat', 'CSI1_ROIs_TR3.mat',
            'CSI1_ROIs_TR4.mat', 'CSI1_ROIs_TR5.mat']

temporal_data = []  # Her TR için (5254, 1685)
for tr_file in tr_files:
    data = loadmat(f'BOLD500_ROIs/ROIs/CSI1/mat/{tr_file}')
    all_rois = np.hstack([data[roi] for roi in roi_names])
    temporal_data.append(all_rois)
    print(f"   {tr_file}: {all_rois.shape}")

# (5254, 5, 1685)
X_temporal = np.stack(temporal_data, axis=1)
print(f"\n   Zamansal veri boyutu: {X_temporal.shape}")
print(f"   (örnek sayısı, zaman adımı, voksel)")

# Tek an verisi (önceki en iyi model ile karşılaştırma için)
data_tr34 = loadmat('BOLD500_ROIs/ROIs/CSI1/mat/CSI1_ROIs_TR34.mat')
X_single = np.hstack([data_tr34[roi] for roi in roi_names])  # (5254, 1685)

# CLIP hedefleri
Y_clip = np.load("CSI1_clip_features.npy")

# Geçersiz verileri filtrele
valid_idx = ~np.all(Y_clip == 0, axis=1)
X_temporal = X_temporal[valid_idx]
X_single = X_single[valid_idx]
Y_clip = Y_clip[valid_idx]

print(f"   Geçerli veri: {X_temporal.shape[0]} örnek")

# ─── 2. YARDIMCI FONKSİYONLAR ───
kf = KFold(n_splits=10, shuffle=True, random_state=42)


def evaluate_identification(Y_pred, Y_test):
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


# ─── MODEL D: Bidirectional LSTM ───
class LSTMDecoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers=2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=0.3
        )
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim * 2, 512),  # *2 for bidirectional
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, output_dim)
        )

    def forward(self, x):
        # x: (batch, seq_len=5, features=1685)
        lstm_out, _ = self.lstm(x)
        # Son zaman adımının çıktısını al
        last_output = lstm_out[:, -1, :]  # (batch, hidden*2)
        return self.fc(last_output)


# ─── MODEL E: Transformer ───
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=10):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]


class TransformerDecoder(nn.Module):
    def __init__(self, input_dim, d_model, output_dim, nhead=8, num_layers=2):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos_encoder = PositionalEncoding(d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=1024,
            dropout=0.3, batch_first=True, activation='gelu'
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.fc = nn.Sequential(
            nn.Linear(d_model, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, output_dim)
        )

    def forward(self, x):
        # x: (batch, 5, 1685)
        x = self.input_proj(x)   # (batch, 5, d_model)
        x = self.pos_encoder(x)
        x = self.transformer(x)  # (batch, 5, d_model)
        # Tüm zaman adımlarının ortalaması (mean pooling)
        x = x.mean(dim=1)        # (batch, d_model)
        return self.fc(x)


# ─── ZAMANSAL MODEL EĞİTİM FONKSİYONU ───
def train_temporal_model(model_class, model_kwargs, X, Y, label, epochs=80, lr=0.001, batch_size=128):
    print(f"\n   [{label}] Eğitiliyor ({epochs} epoch)...")
    top1_list, top5_list = [], []

    for fold, (train_idx, test_idx) in enumerate(kf.split(X)):
        # Zamansal veriyi ölçeklendir (her TR ayrı)
        X_tr_raw, X_te_raw = X[train_idx], X[test_idx]

        # Her zaman adımını ayrı standartlaştır
        X_tr_scaled = np.zeros_like(X_tr_raw)
        X_te_scaled = np.zeros_like(X_te_raw)
        for t in range(X_tr_raw.shape[1]):
            scaler = StandardScaler()
            X_tr_scaled[:, t, :] = scaler.fit_transform(X_tr_raw[:, t, :])
            X_te_scaled[:, t, :] = scaler.transform(X_te_raw[:, t, :])

        scaler_Y = StandardScaler()
        Y_tr = scaler_Y.fit_transform(Y[train_idx])
        Y_te = scaler_Y.transform(Y[test_idx])

        # Tensörler
        X_tr_t = torch.FloatTensor(X_tr_scaled).to(device)
        Y_tr_t = torch.FloatTensor(Y_tr).to(device)
        X_te_t = torch.FloatTensor(X_te_scaled).to(device)

        train_ds = TensorDataset(X_tr_t, Y_tr_t)
        train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

        model = model_class(**model_kwargs).to(device)
        optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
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

        model.eval()
        with torch.no_grad():
            Y_pred = model(X_te_t).cpu().numpy()

        t1, t5 = evaluate_identification(Y_pred, Y_te)
        top1_list.append(t1)
        top5_list.append(t5)

        if (fold + 1) % 5 == 0:
            print(f"     Fold {fold+1}/10 tamamlandı")

    avg_t1 = np.mean(top1_list) * 100
    avg_t5 = np.mean(top5_list) * 100
    print(f"   [{label}] Top-1: %{avg_t1:.2f} | Top-5: %{avg_t5:.2f}")
    return avg_t1, avg_t5


# ─── MODEL F: Temporal Averaging + Ridge ───
def run_temporal_avg_ridge(X_temporal, Y, label):
    print(f"\n   [{label}] Çalıştırılıyor...")
    # 5 TR'nin ortalamasını al → (5254, 1685)
    X_avg = X_temporal.mean(axis=1)
    top1_list, top5_list = [], []
    scaler_X = StandardScaler()
    scaler_Y = StandardScaler()

    for fold, (train_idx, test_idx) in enumerate(kf.split(X_avg)):
        X_tr = scaler_X.fit_transform(X_avg[train_idx])
        X_te = scaler_X.transform(X_avg[test_idx])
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
    print(f"   [{label}] Top-1: %{avg_t1:.2f} | Top-5: %{avg_t5:.2f}")
    return avg_t1, avg_t5


# ─── Önceki en iyi: Ridge (10 ROI, TR34) ───
def run_ridge_baseline(X, Y, label):
    print(f"\n   [{label}] Çalıştırılıyor...")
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
    print(f"   [{label}] Top-1: %{avg_t1:.2f} | Top-5: %{avg_t5:.2f}")
    return avg_t1, avg_t5


# ─── 3. MODELLERİ ÇALIŞTIR ───
print("\n[3/5] Modeller eğitiliyor ve karşılaştırılıyor...")
start = time.time()

# Önceki en iyi: Ridge (10 ROI, tek an TR34)
t1_prev, t5_prev = run_ridge_baseline(X_single, Y_clip, "Prev Best: Ridge (TR34)")

# Model F: Temporal Averaging + Ridge
t1_f, t5_f = run_temporal_avg_ridge(X_temporal, Y_clip, "Model F: TemporalAvg+Ridge")

# Model D: LSTM
t1_d, t5_d = train_temporal_model(
    LSTMDecoder,
    {'input_dim': 1685, 'hidden_dim': 256, 'output_dim': 512, 'num_layers': 2},
    X_temporal, Y_clip,
    "Model D: BiLSTM",
    epochs=80, lr=0.0008
)

# Model E: Transformer
t1_e, t5_e = train_temporal_model(
    TransformerDecoder,
    {'input_dim': 1685, 'd_model': 512, 'output_dim': 512, 'nhead': 8, 'num_layers': 2},
    X_temporal, Y_clip,
    "Model E: Transformer",
    epochs=80, lr=0.0005
)

elapsed = time.time() - start

# ─── 4. SONUÇ TABLOSU ───
print("\n\n" + "=" * 65)
print("  ZAMANSAL MODEL KARŞILAŞTIRMA SONUÇLARI")
print("=" * 65)
print(f"\n  {'Model':<35} {'Top-1':>8} {'Top-5':>8}")
print(f"  {'-'*51}")
print(f"  {'Prev Best: Ridge (TR34, tek an)':<35} {'%'+f'{t1_prev:.2f}':>8} {'%'+f'{t5_prev:.2f}':>8}")
print(f"  {'Model F: TemporalAvg + Ridge':<35} {'%'+f'{t1_f:.2f}':>8} {'%'+f'{t5_f:.2f}':>8}")
print(f"  {'Model D: BiLSTM (TR1→TR5)':<35} {'%'+f'{t1_d:.2f}':>8} {'%'+f'{t5_d:.2f}':>8}")
print(f"  {'Model E: Transformer (TR1→TR5)':<35} {'%'+f'{t1_e:.2f}':>8} {'%'+f'{t5_e:.2f}':>8}")
print(f"\n  Rastgele Şans: Top-1 %0.19 | Top-5 %0.95")
print(f"  Toplam Süre: {elapsed:.0f} saniye")
print("=" * 65)

# ─── 5. KARŞILAŞTIRMA GRAFİĞİ ───
print("\n[5/5] Karşılaştırma grafiği oluşturuluyor...")

models = ['Ridge\n(TR34, tek an)', 'TemporalAvg\n+Ridge', 'BiLSTM\n(TR1→TR5)', 'Transformer\n(TR1→TR5)']
top1_scores = [t1_prev, t1_f, t1_d, t1_e]
top5_scores = [t5_prev, t5_f, t5_d, t5_e]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
fig.suptitle("Zamansal Brain Decoder Karşılaştırması\n(CLIP Image Identification, 10-Fold CV, 10 ROI, 1685 voksel)",
             fontsize=15, fontweight='bold', color='white')
fig.patch.set_facecolor('#0d1117')

bar_colors = ['#8b949e', '#3fb950', '#58a6ff', '#e94560']

# Top-1
bars1 = ax1.bar(models, top1_scores, color=bar_colors, width=0.6, edgecolor='#30363d', linewidth=1.5)
ax1.axhline(y=0.19, color='#f0883e', linestyle='--', linewidth=1.5, label='Rastgele Şans (%0.19)')
ax1.set_title("Top-1 Accuracy (%)", fontsize=14, fontweight='bold', color='#58a6ff', pad=15)
ax1.set_ylabel("Doğruluk (%)", color='white', fontsize=12)
ax1.set_facecolor('#161b22')
ax1.tick_params(colors='white')
ax1.legend(fontsize=10, facecolor='#21262d', edgecolor='#30363d', labelcolor='white')
for spine in ax1.spines.values():
    spine.set_color('#30363d')
for bar, val in zip(bars1, top1_scores):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.08,
             f'%{val:.2f}', ha='center', va='bottom', fontweight='bold', color='white', fontsize=11)

# Top-5
bars2 = ax2.bar(models, top5_scores, color=bar_colors, width=0.6, edgecolor='#30363d', linewidth=1.5)
ax2.axhline(y=0.95, color='#f0883e', linestyle='--', linewidth=1.5, label='Rastgele Şans (%0.95)')
ax2.set_title("Top-5 Accuracy (%)", fontsize=14, fontweight='bold', color='#58a6ff', pad=15)
ax2.set_ylabel("Doğruluk (%)", color='white', fontsize=12)
ax2.set_facecolor('#161b22')
ax2.tick_params(colors='white')
ax2.legend(fontsize=10, facecolor='#21262d', edgecolor='#30363d', labelcolor='white')
for spine in ax2.spines.values():
    spine.set_color('#30363d')
for bar, val in zip(bars2, top5_scores):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2,
             f'%{val:.2f}', ha='center', va='bottom', fontweight='bold', color='white', fontsize=11)

plt.tight_layout(rect=[0, 0, 1, 0.90])
plt.savefig("temporal_comparison.png", dpi=150, bbox_inches='tight', facecolor='#0d1117')
plt.close()

print("\nKaydedildi: temporal_comparison.png")
print("=" * 65)
