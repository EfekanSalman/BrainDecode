# 🧠 EncodeNeural: Neuro-AI Visual Decoding & Image Reconstruction

EncodeNeural is a research-grade neuro-AI pipeline designed to decode visual stimuli directly from human brain signals (fMRI) and reconstruct the corresponding mental representations using multimodal embeddings (CLIP) and generative models (Stable Diffusion).
---

## 🏗️ System Architecture

```mermaid
flowchart TD
    subgraph Input ["fMRI Inputs"]
        A[BOLD5000 fMRI Data] --> B[10 Regions of Interest ROIs]
        B --> C[1685 Voxels Signal Vector]
    end

    subgraph Decoders ["Brain Decoders (Ridge / MLP / RNN / Transformer)"]
        C --> D1[Single-Step Ridge CV]
        C --> D2[MLP PyTorch Decoder]
        C --> D3[BiLSTM & Transformer Sequence Decoders]
    end

    subgraph Predictions ["Multimodal Predictions"]
        D1 & D2 & D3 --> E[Predicted CLIP Embedding / ResNet Features]
    end

    subgraph Outputs ["Stimulus Reconstruction"]
        E --> F[Nearest Neighbor Stimulus Retrieval]
        E --> G[Text Prompt Projection]
        G --> H[Stable Diffusion Image Reconstruction]
    end

    classDef input fill:#21262d,stroke:#30363d,stroke-width:2px,color:#c9d1d9;
    classDef model fill:#1f6feb,stroke:#58a6ff,stroke-width:2px,color:#ffffff;
    classDef output fill:#238636,stroke:#3fb950,stroke-width:2px,color:#ffffff;
    
    class A,B,C input;
    class D1,D2,D3,E model;
    class F,G,H output;
```

---

## 🚀 Project Overview

The project decodes brain activity patterns from the **BOLD5000** dataset to reconstruct the images viewed by subjects. The visual decoding pipeline operates in three major phases:

1. **Feature Extraction:** Standardizing and extracting ResNet-50 and CLIP embeddings from visual stimuli.
2. **Brain Decoding:** Training regression models (Ridge Regression, PCA-reduced Ridge, MLPs, LSTMs, and Transformers) to predict high-dimensional visual feature vectors from multi-region fMRI voxels across 10 Regions of Interest (ROIs).
3. **Stimulus Reconstruction & Generation:** 
   - **Identification:** Retrieving similar images using Nearest Neighbor search on predicted features.
   - **Stable Diffusion Dream:** Mapping predicted vectors to candidate textual prompts and generating synthetic visual reconstructions.

---

## 📂 Codebase Structure

- **`extract_features.py`**: Extracts ResNet-50 visual feature vectors from presented stimuli images.
- **`extract_clip_features.py`**: Extracts CLIP visual features (`ViT-B-32`) to serve as multimodal semantic targets.
- **`advanced_decoder.py`**: Baseline Ridge Regression model predicting ResNet-50 visual features from fMRI signals.
- **`brain_decoding_example.py`**: Simple introductory example demonstrating Ridge Regression for CLIP feature identification.
- **`improved_decoder.py`**: Compares three approaches (Ridge Regression, PCA + Ridge, and a PyTorch MLP Decoder) using all 10 brain ROIs.
- **`temporal_decoder.py`**: Models time-series fMRI patterns (TR1 to TR5) following a stimulus, comparing Bidirectional LSTM and Transformer architectures.
- **`dream_decoder.py`**: Reconstructs viewed images from fMRI by combining predicted CLIP embeddings, nearest-neighbor image retrieval, and Stable Diffusion.
- **`clip_dream_decoder.py`**: Optimizes reconstructions by matching decoded brain features to text tokens to generate Stable Diffusion prompts.
- **`dream_gallery.py`**: Evaluates pipeline capability across a batch of 20 samples from balanced visual categories (COCO, ImageNet, Scene).

---

## 🛠️ Installation & Setup

1. **Clone the Repository:**
   ```bash
   git clone https://github.com/EfekanSalman/BrainDecode.git
   cd EncodeNeural
   ```

2. **Install Dependencies:**
   ```bash
   pip install torch torchvision open_clip_torch diffusers transformers scikit-learn scipy matplotlib numpy pillow tqdm
   ```

3. **Data Requirements:**
   - Place fMRI ROI files inside `BOLD500_ROIs/ROIs/CSI1/mat/` (e.g., `CSI1_ROIs_TR34.mat`).
   - Extract stimuli images to `BOLD500_Stimuli_Extracted/BOLD5000_Stimuli/Scene_Stimuli/Presented_Stimuli/`.

---

## 📈 Run Guide

- **Step 1: Feature Extraction**
  ```bash
  python extract_features.py
  python extract_clip_features.py
  ```

- **Step 2: Train & Evaluate Decoders**
  ```bash
  python improved_decoder.py
  python temporal_decoder.py
  ```

- **Step 3: Image Reconstruction & Dream Gallery**
  ```bash
  python dream_decoder.py
  python clip_dream_decoder.py
  python dream_gallery.py
  ```
