import numpy as np
from scipy.io import loadmat
import os
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler

# --- 1. Load Data ---
print("Loading fMRI data...")
mat_path = 'BOLD500_ROIs/ROIs/CSI1/mat/CSI1_ROIs_TR34.mat'
data = loadmat(mat_path)

# LHLOC (Lateral Occipital Complex) - Brain region associated with object recognition
fmri_signals = data['LHLOC'] 
print(f"fMRI Signal Shape (Number of samples x Number of voxels): {fmri_signals.shape}")

# --- 2. Extract Labels ---
# Even if we do not have the image files, we can find out WHICH DATASET (Category)
# they belong to from the filenames. This will be our target (dependent variable) to predict.
print("\nReading stimulus list...")
stim_list_path = 'BOLD500_ROIs/ROIs/stim_lists/CSI01_stim_lists.txt'

with open(stim_list_path, 'r') as f:
    image_names = [line.strip() for line in f.readlines()]

# Classification Logic:
# COCO... -> 0 (COCO dataset)
# n0...   -> 1 (ImageNet dataset)
# other   -> 2 (Scene - Landscape dataset)
labels = []
for name in image_names:
    if 'COCO' in name:
        labels.append(0)
    elif name.startswith('n') or name.startswith('rep_n'):
        labels.append(1)
    else:
        labels.append(2)

labels = np.array(labels)
print(f"Label Shape: {labels.shape}")
print(f"Class Distribution - COCO: {sum(labels==0)}, ImageNet: {sum(labels==1)}, Scene: {sum(labels==2)}")

# Let's ensure fMRI signals and label counts match
min_len = min(fmri_signals.shape[0], labels.shape[0])
X = fmri_signals[:min_len]
y = labels[:min_len]

# --- 3. Data Preparation and Train/Test Split ---
print("\nPreparing data for model training...")
# Standardize signals (z-score)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
print(f"Training Set: {X_train.shape[0]} samples")
print(f"Test Set: {X_test.shape[0]} samples")

# --- 4. Model Training (Brain Decoding) ---
# Predicting which category the image belongs to from brain signals
print("\nTraining Logistic Regression Model (This may take a few seconds)...")
model = LogisticRegression(max_iter=1000, C=0.1) # Regularizing with parameter C
model.fit(X_train, y_train)

# --- 5. Prediction & Evaluation ---
print("\nPredicting on the test set...")
y_pred = model.predict(X_test)

acc = accuracy_score(y_test, y_pred)
print(f"\n--- RESULTS ---")
print(f"Accuracy: {acc * 100:.2f}%")

target_names = ['COCO', 'ImageNet', 'Scene']
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=target_names))

print("\nCONGRATULATIONS! You have successfully run a Brain Decoding model.")
print("Your model, by looking only at the fMRI activity in the LHLOC region of the brain,")
print("can predict whether the person was looking at an image from the COCO, ImageNet, or Scene dataset at that moment.")
