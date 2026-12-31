# Minor Project — Autism Spectrum Disorder (ASD) Research Papers & Datasets

Three verified **≤ 7 page** research papers on **Autism Spectrum Disorder (ASD)** using publicly available datasets, complete with structured breakdowns, Excel-ready `.csv` files, column dictionaries, and author-vs-dataset verification.

> **Note on datasets in this repo:**
> - **Paper 1 datasets** (all 4 tabular files — `0.77 MB`) are **included directly** in `Paper_1/datasets/`.
> - **Paper 2 raw dataset** (`Saliency4ASD`, `800 MB`) is **excluded** from this public repo because its `UsageAgreement.txt` prohibits third-party public redistribution (and it is near GitHub's 1 GB soft limit). Its summary CSVs are included, and you can download the raw dataset from the official Zenodo DOI below.
> - **Paper 3 images** (all **3,014 facial images** — `train: 2,654`, `valid: 80`, `test: 280`, `95.55 MB`) are **included directly** under `Paper_3/datasets/3A_Kaggle_Autism_Facial_Images/data/`. (Duplicate `consolidated/` & unused `cleanData/` folders are excluded.)

## Quick Overview

| # | Paper PDF | Pages | Data Modality | Best Model | Accuracy | Precision |
|---|---|---|---|---|---|---|
| 1 | [Paper1_SVCFL_Federated_ML_4pages.pdf](Paper_1/Paper1_SVCFL_Federated_ML_4pages.pdf) | **4** | Tabular Screening (AQ-10 / Q-CHAT-10) | FL + SVC | **99%** | **99%** |
| 2 | [Paper2_EyeGaze_ImageTransforms_6pages.pdf](Paper_2/Paper2_EyeGaze_ImageTransforms_6pages.pdf) | **6** | Eye-Tracking Scan Paths + CWT | GoogLeNet | **85.00%** | **86.21%** *(from Fig. 8)* |
| 3 | [Paper3_YOLOv26s_Facial_ASD_7pages.pdf](Paper_3/Paper3_YOLOv26s_Facial_ASD_7pages.pdf) | **7** | Facial Images (Children) | YOLOv26s-cls | **92.86%** | **92.25%** |

---

## Paper 1 — *Accurate Autism Spectrum Disorder prediction using Support Vector Classifier based on Federated Learning (SVCFL)*
- **Authors:** Ali Mohammadifar, Hasan Samadbin, Arman Daliri (Islamic Azad University, Karaj, Iran, 2023)
- **Length:** 4 pages | **arXiv:** https://arxiv.org/abs/2311.04606

1. **Abstract (Objective):** Enable faster, privacy-preserving early ASD screening by combining four separate screening datasets with Federated Learning (FL) and classifying ASD vs. non-ASD using a Support Vector Classifier (SVC).
2. **Work Done by Author:** Proposed the SVCFL framework, audited dataset flaws (duplicates across repositories and missing demographic fields), aligned adult/child datasets onto a 10-question scale, and compared Raw Data vs. Federated Learning across DT, RF, and SVC.
3. **About the Dataset (Source & Type):** Structured tabular behavioral screening questionnaires (binary AQ-10 / Q-CHAT-10 items + demographics + family/medical history) from UCI ML Repository & Kaggle.
4. **Methodology (ML / DL):** Classical ML (**SVC**, **Decision Tree**, **Random Forest**, default hyperparameters) + **Federated Learning** (local models aggregated into a global meta-classifier). No deep learning used.
5. **Results (Accuracy, Precision):**
   - Raw Data (Adults): DT `62%` acc / `85%` prec; RF `53%` acc / `83%` prec; SVC `63%` acc / `86%` prec.
   - Federated Learning: DT `94%` acc / `95%` prec; RF `94%` acc / `95%` prec; **SVC `99%` acc / `99%` prec / `99%` recall / `99%` F1**.
   - *(Note: paper Conclusion mentions "from 86% accuracy" to 99%, whereas Table 3 lists Raw Data SVC Accuracy = 63% and Precision = 86%.)*
6. **Research Gap:** No deep learning/transfer learning; duplicate Adult dataset (`1C` = `1D`); deterministic score-to-label leakage; unaddressed `age = 383` outlier; missing split/CV/FL-aggregation details; questionnaire-only modality.

### Paper 1 Datasets (Included in `Paper_1/datasets/`)
| ID | Name & Official Link | File(s) | Rows × Cols | Split |
|---|---|---|---|---|
| 1A | [UCI Children (ID 419)](https://archive.ics.uci.edu/dataset/419/autistic+spectrum+disorder+screening+data+for+children) | `Autism-Child-Data.arff` + `_EXCEL_VIEW.csv` | 292 × 21 | YES: 141, NO: 151 |
| 1B | [Kaggle Toddler](https://www.kaggle.com/datasets/fabdelja/autism-screening-for-toddlers) | `Toddler_Autism_dataset_July_2018.csv` | 1,054 × 19 | Yes: 728, No: 326 |
| 1C | [UCI Adult (ID 426)](https://archive.ics.uci.edu/dataset/426/autism+screening+adult) | `Autism-Adult-Data.arff` + `_EXCEL_VIEW.csv` | 704 × 21 | YES: 189, NO: 515 |
| 1D | [Kaggle Adult](https://www.kaggle.com/datasets/andrewmvd/autism-screening-on-adults) | `autism_screening.csv` | 704 × 21 | YES: 189, NO: 515 |

- **Author–Dataset Check:** Children = `292 + 1,054 = 1,346` (matches Table 1); Adults = `704 + 704 = 1,408` (paper writes `1,404`); `1C` & `1D` are **704/704 exact duplicates**; score rule is `Qchat-10-Score > 3` for Toddler (`1B`) and `result > 6` for Child/Adult (`1A`, `1C`, `1D`).

---

## Paper 2 — *Exploring Image Transforms derived from Eye Gaze Variables for Progressive Autism Diagnosis*
- **Authors:** Abigail Copiaco, Christian Ritz, Yassine Himeur, Valsamma Eapen, Ammar Albanna, Wathiq Mansoor (2025)
- **Length:** 6 pages | **arXiv:** https://arxiv.org/abs/2506.09065

1. **Abstract (Objective):** Build a privacy-preserving, assistive ASD screening tool using transfer learning CNNs on anonymized eye-gaze image representations and signal transforms rather than raw facial videos.
2. **Work Done by Author:** Converted eye-tracking data into Heat Maps, Scan Paths, and Fixation Maps; applied Haar CWT and FFT transforms; fine-tuned GoogLeNet and AlexNet across all 9 combinations (80/20 split).
3. **About the Dataset (Source & Type):** **Saliency4ASD** eye-tracking dataset (Duan et al., MMSys 2019; stimuli from MIT1003) — 14 ASD + 14 TD children aged 5–12, Tobii T120 (`1280×1024`, ~65 cm), 300 images per group.
4. **Methodology (ML / DL):** Haar **CWT**, **FFT**, and transfer learning with **GoogLeNet** and **AlexNet** (binary classification, cross-entropy loss).
5. **Results (Accuracy, Precision):** Best model **GoogLeNet + CWT of Scan Paths** → **85.00% Accuracy** (Table I). From Fig. 8 confusion matrix (`n = 120`: `TP=50, FN=10, FP=8, TN=52`): **Precision = 86.21%**, Recall = 83.33%, F1 = 84.75%.
6. **Research Gap:** Tiny cohort (28 children); unimodal 2D gaze data; older CNN backbones; no printed precision/recall/F1 table or XAI; omits `README.txt` warning about missing ASD views on some images.

### Paper 2 Dataset Download & Summary Files
- **Official Zenodo DOI:** https://doi.org/10.5281/zenodo.2647418
- **GitHub Release Mirror:** https://github.com/eockfen/EyeTism/releases/download/v0.1.0/Saliency4ASD.zip
- **Included CSV Views (`Paper_2/datasets/`):**
  - `Paper2_Image_Summary_EXCEL_VIEW.csv` (300 rows — ASD vs. TD fixation counts, avg duration ms, file checks, object labels)
  - `Paper2_All_Scanpaths_EXCEL_VIEW.csv` (63,627 rows — `Group, Image_ID, Fixation_Idx, x, y, duration_ms`)
  - `Paper2_ImageAnnotations_EXCEL_VIEW.csv` (924 bounding-box rows across 15 object labels)

---

## Paper 3 — *Screening Autism Spectrum Disorder in children using Deep Learning Approach : Evaluating the classification model of YOLOv26s by comparing with other models*
- **Authors:** Subash Gautam et al. (2023 / v2 Aug 2026)
- **Length:** 7 pages | **arXiv:** https://arxiv.org/abs/2306.14300

1. **Abstract (Objective):** Evaluate whether **YOLOv26s** can be repurposed via transfer learning for binary facial-image classification (`Autistic` vs. `Non_Autistic`) for fast early ASD screening.
2. **Work Done by Author:** Fine-tuned `YOLOv26s-cls.pt`, ran sequential hyperparameter tuning (optimizer, image size, epochs, learning rate), compared against Xception, CNN-VGG16, 128-layer CNN, YOLOv5, and YOLOv8, and visualized embeddings with 2D/3D t-SNE.
3. **About the Dataset (Source & Type):** **Kaggle Autism Facial Image Dataset** — 3,014 balanced 2D RGB child facial images (`data/train`: 2,654 [1,327+1,327], `data/valid`: 80, `data/test`: 280).
4. **Methodology (ML / DL):** Transfer learning with **YOLOv26s-cls** (`PyTorch`/`Ultralytics`, 100 epochs, batch 32, `192×192`, AdamW LR `0.0008`, cosine schedule, RandAugment/random erasing/flip/HSV jitter) + **t-SNE** visualization.
5. **Results (Accuracy, Precision):** Best model **YOLOv26s (AdamW)** → **92.86% Accuracy**, **92.25% Precision**, **93.57% Recall**, **0.9291 F1-score** (Table I, Table II, Fig. 4 confusion matrix `n = 280`: `TP=131, FN=9, FP=11, TN=129`). *(Minor typo in paper Conclusion writes 92.14% / 0.92.)*
6. **Research Gap:** Single web-collected dataset (unmentioned `cleanData/` subset has 2,897 vs. 3,014 images); no XAI (Grad-CAM); no mobile/edge deployment or clinical validation; facial-only modality.

### Paper 3 Dataset Download & Summary Files
- **Exact GitHub Mirror Cited by Paper:** https://github.com/mm909/Kaggle-Autism
- **Included CSV Views (`Paper_3/datasets/`):**
  - `Paper3_Split_Summary_EXCEL_VIEW.csv` (4 rows — exact split verification: `2,654 / 80 / 280 = 3,014`)
  - `Paper3_All_Images_EXCEL_VIEW.csv` (3,014 rows — `Split, Class, Filename, Format, Width_px, Height_px, Size_KB, Relative_Path`)

### Paper 3 Implementation (Ready to Run — Exact Paper Setup)
- **Script:** [`Paper_3/implementation/train_yolov26s_asd.py`](Paper_3/implementation/train_yolov26s_asd.py)
- **Google Colab T4 GPU Notebook (recommended, ~5–8 min):** [`Paper_3/implementation/Paper3_YOLOv26s_Autism_Colab.ipynb`](Paper_3/implementation/Paper3_YOLOv26s_Autism_Colab.ipynb)
- **Exact Paper 3 settings copied:** `yolo26s-cls.pt`, `192×192`, `100 epochs`, `batch=32`, `AdamW`, `lr0=0.0008`, `weight_decay=0.0008`, `cos_lr=True`, `warmup_epochs=3`, `RandAugment`, `erasing=0.4`, `fliplr=0.5`, `translate=0.1`, `scale=0.5`, `hsv=(0.015, 0.7, 0.4)`, `mosaic=mixup=cutmix=dropout=0.0`.
- **Generates:** `metrics_summary.json` (Accuracy, Precision, Recall, F1 vs. paper claims), `confusion_matrix_test.png`, `tsne_test_embeddings.png`, and `sample_predictions.png`.
- **How to run locally:**
  ```bash
  cd Paper_3/implementation
  pip install --upgrade ultralytics scikit-learn matplotlib
  python train_yolov26s_asd.py --epochs 100 --batch 32
  ```

---

## Local Verification Viewer
Clone this repo and download the two external datasets into `Paper_2/datasets/2A_Saliency4ASD/` and `Paper_3/datasets/3A_Kaggle_Autism_Facial_Images/`, then open `DATASET_VISUAL_PROOF.html` in Chrome/Edge to view embedded previews, tables, and image grids.
