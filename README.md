# ISIC 2024 SLICE-3D: Modern CNN, Vision Transformer & Multimodal "Ugly Duckling" Skin Cancer Detection

An end-to-end medical computer vision and multimodal tabular-vision pipeline built on the **ISIC 2024 SLICE-3D dataset** (**401,059 skin lesion crops + 3D-TBP clinical metadata**, extreme class imbalance at **0.098% prevalence** / 393 malignant cases). Covers controlled architectural ablations, full 5-fold patient-grouped Vision OOF with 8× Dihedral TTA, multimodal patient-relative **"Ugly Duckling"** GBDT stacking, SHAP/Grad-CAM interpretability, OOF isotonic probability calibration, and a zero-server browser **ONNX Web Runtime + Pixel Review** web application (**DermaTriage**). The project also includes an offline Android prototype for reviewing photos and recording observations on ARM64 devices.

**Live Browser Demo (DermaTriage — Research Prototype, Not for Diagnosis):** [https://dermatriage.vercel.app](https://dermatriage.vercel.app) | **Full Web Walkthrough:** [`docs/WEB_APP_WALKTHROUGH.md`](docs/WEB_APP_WALKTHROUGH.md)

**Android v0.5** · [Source and build guide](DermaTriageAndroid/README.md) · [All nine emulator screenshots](DermaTriageAndroid/screenshots/)

> [!WARNING]
> **Research Prototype Only — Not for Medical Diagnosis:** The models, live web app, and offline Android app are academic research prototypes created for study and portfolio demonstration. They are **not** a medical device, do **not** diagnose skin cancer, and must **not** be used for clinical decisions, referrals, or treatment. Always consult a qualified dermatologist for any skin concern.

---

## DermaTriage Android v0.5

Review one or two photos offline, compare them with synchronized zoom, and add optional notes before viewing the results. The Indonesian interface keeps raw scores in **Mode teknis**.

| Choose photos | Record observations | Review the summary |
| :---: | :---: | :---: |
| ![Photo guide and sample selection](DermaTriageAndroid/screenshots/v05-01-Beranda.png) | ![Optional observations for each photo](DermaTriageAndroid/screenshots/v05-02-Catatan.png) | ![Sample results and simulated notes](DermaTriageAndroid/screenshots/v05-08-Ringkasan.png) |

- **Foto and Bandingkan** — Import local JPG or PNG files or try the two bundled examples. The guide covers focus, lighting, and framing. Image quality is checked manually.
- **Catatan** — Record symmetry, [border shape](DermaTriageAndroid/screenshots/v05-03-Tepi.png), texture, color variation, relative darkness, [surrounding skin](DermaTriageAndroid/screenshots/v05-05-Kulit-Sekitar.png), changes, and symptoms. Add [dated notes](DermaTriageAndroid/screenshots/v05-06-Tanggal.png) to the [observation history](DermaTriageAndroid/screenshots/v05-04-Riwayat.png) or [skip the form](DermaTriageAndroid/screenshots/v05-07-Lewati.png). Notes follow the photo when [positions are swapped](DermaTriageAndroid/screenshots/v05-09-Tukar.png) and disappear when the session ends.
- **Hasil** — Review each image alongside its notes. The examples come from separate [PAD-UFES-20](https://doi.org/10.17632/zr7vgbcyr2.1) cases (Pacheco et al., [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). Biopsy labels come from the dataset. Example notes and measurements are fictional.

**Model scope.** ONNX Runtime runs MobileNetV4 on a 224 × 224 center crop on the device. The app requests no internet permission. Notes and dated changes are for review only and do not affect inference. The multimodal results below describe separate research experiments. The Android score is uncalibrated and cannot be interpreted as a patient's cancer probability.

**Test coverage.** The sample workflow ran on an Android 10 ARM64 emulator with 2 GB RAM. Physical-device performance and clinical use in Indonesia remain unvalidated. The current native libraries are incompatible with devices using 16 KB memory pages.

---

## End-to-End Progression (`pAUC @ TPR >= 0.80`, Full 5-Fold Patient-Grouped OOF on 401,059 Images)

ISIC 2024 evaluates models on **partial ROC-AUC above 80% sensitivity (`pAUC @ TPR >= 0.80`, theoretical max `0.2000`)** so improvements concentrate strictly in the clinically safe high-sensitivity triage regime.

| Stage | Model / Pipeline | `pAUC @ TPR>=0.80` (95% CI) | AUROC | PR-AUC | Spec @ TPR 80% | Spec @ TPR 90% |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `M0` | Naive Majority Baseline | `0.0200` | `0.5000` | `0.0010` | `0.00%` | `0.00%` |
| `M1` | Tabular Logistic Regression (Clinical Metadata) | `0.1405` `[0.1277, 0.1512]` | `0.9226` | `0.0353` | `89.95%` | `77.53%` |
| `M2` | Tabular LightGBM (+ Patient Ugly Duckling Features) | `0.1600` `[0.1504, 0.1703]` | `0.9513` | `0.0704` | `94.91%` | `86.64%` |
| `M3` | 3-Backbone Vision Ensemble (`EVA02-S` + `ConvNeXt-S` + `EffNetV2-S`, 8× TTA) | `0.1636` `[0.1566, 0.1706]` | `0.9519` | `0.0692` | `93.18%` | `86.23%` |
| `M4c` | Multimodal XGBoost (Vision OOF + Ugly Duckling) | `0.1732` `[0.1673, 0.1789]` | `0.9668` | `0.1100` | `96.16%` | `91.14%` |
| `M4a` | Multimodal LightGBM (Vision OOF + Ugly Duckling) | `0.1742` `[0.1685, 0.1800]` | `0.9687` | `0.1187` | `96.22%` | `92.04%` |
| **`M4b`** | **Multimodal CatBoost (Best Single Multimodal)** | **`0.1757`** `[0.1691, 0.1815]` | **`0.9706`** | `0.1219` | **`97.02%`** | **`92.72%`** |
| **`M5`** | **Final Multimodal Meta-Ensemble (CatBoost + LGBM + XGB)** | **`0.1756`** `[0.1697, 0.1815]` | `0.9703` | **`0.1240`** | `96.66%` | `92.61%` |

- **Clinical Triage Impact (`M5`, 401,059 OOF lesions):** Detects **315 / 393 malignant lesions (80.15% sensitivity)** while ruling out **387,493 / 400,666 benign lesions (96.71% specificity)**, with **OOF Isotonic Calibration** achieving **Brier = `0.00091`** on the true `0.098%` clinical prevalence scale.

![Multimodal Evaluation, ROC Curve, Isotonic Calibration & Global Confusion Matrix](results/figures/03_multimodal_evaluation.png)

---

## Stage 1: Controlled Modern CNN, Transfer Learning & ViT Ablations (Fold 0)

All ablations strictly isolate patients via `StratifiedGroupKFold(patient_id)` except `A1`, which intentionally quantifies naive split failure:

| Run | Experiment Focus | Params | Latency (L4) | `pAUC @ 80%` | AUROC | Key Engineering Finding |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `A2_scratch_resnet50` | CNN from scratch | `23.51M` | `6.78 ms` | `0.0886` | `0.8279` | Spatial inductive bias survives extreme imbalance |
| `A2_scratch_vit_b16` | ViT-B/16 from scratch | `85.80M` | `14.99 ms` | `0.0367` | `0.6631` | ViT collapses without pretraining (`-0.0519` vs ResNet-50) |
| `A3_feature_extraction` | Frozen backbone linear probe | `23.51M` | `6.72 ms` | `0.0279` | `0.5563` | ImageNet linear features fail on dermoscopy transfer |
| `A3_two_stage_bn_frozen` | 2-stage FT (BN frozen) | `23.51M` | `6.73 ms` | `0.1038` | `0.8392` | Preserves ImageNet running stats under small batches |
| `A4_bn_unfrozen` | 2-stage FT (BN unfrozen) | `23.51M` | `6.73 ms` | `0.0774` | `0.7524` | Unfreezing BN degrades pAUC by `-0.0264` |
| `A4_mismatched_prepro` | Mismatched normalization | `23.51M` | `6.72 ms` | `0.0904` | `0.8283` | Preprocessing mismatch costs `-0.0134` pAUC |
| `B2_mobilenetv3_large` | Lightweight mobile CNN | `4.20M` | `0.201 ms` | `0.0847` | `0.8310` | `4,987 img/s` throughput |
| **`B3_mobilenetv4_conv_s`** | **Edge / Web ONNX candidate** | **`2.49M` (`9.7 MB`)** | **`0.135 ms`** | `0.1095` | `0.8708` | **7,419 img/s**; exported to ONNX for client-side web demo |
| `B4_efficientnet_b0` | Compound-scaled CNN | `4.01M` | `0.396 ms` | `0.0877` | `0.8306` | `2,525 img/s` |
| `B6_vit_base_16` | Pretrained ViT-B/16 (2-stage) | `85.80M` | `1.355 ms` | `0.1515` | `0.9345` | Strong transfer (`+0.1148` over scratch ViT) |
| **`B5_convnext_tiny`** | **Modernized ConvNet (IN-22k)** | **`27.82M`** | **`0.879 ms`** | **`0.1617`** | **`0.9463`** | **Best single Fold-0 backbone**; 3.1× smaller & 1.54× faster than ViT-B/16 |

### Visual Interpretability: Grad-CAM (ConvNeXt) vs. `[CLS]` Attention (ViT-B/16)

ConvNeXt-Tiny Grad-CAM concentrates directly on lesion borders and pigment networks, whereas vanilla ViT-B/16 `[CLS]` attention exhibits corner/background register-token artifacts on small dermatology patches.

![Grad-CAM vs ViT CLS Attention Comparison](results/figures/01_gradcam_vs_vit_attention.png)

---

## Stage 2: Full 5-Fold Cross-Family Vision OOF + 8× Dihedral TTA

Three distinct architectural families were trained across all 5 patient-grouped folds using **Rotating High-Coverage + Hard-Negative Mining**, `ModelEmaV2`, and **8× Dihedral Test-Time Augmentation**:

| Backbone Family | Input Size | Raw OOF `pAUC` | 8× TTA OOF `pAUC` | TTA Lift | TTA AUROC | Spec @ TPR 80% |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `EVA02-Small` (`eva02_small_patch14_336.mim_in22k`) | `336×336` | `0.1613` | `0.1603` | `-0.0011` | `0.9493` | `93.12%` |
| `ConvNeXt-Small` (`convnext_small.fb_in22k`) | `224×224` | `0.1442` | `0.1480` | `+0.0038` | `0.9315` | `89.66%` |
| `EfficientNetV2-S` (`tf_efficientnetv2_s.in21k`) | `300×300` | `0.1401` | `0.1466` | `+0.0065` | `0.9304` | `91.19%` |
| **3-Family Vision Rank Blend (`M3`)** | Multi-scale | — | **`0.1636`** | — | **`0.9519`** | **`93.18%`** |

![Full 5-Fold Vision OOF Summary](results/figures/02_full5fold_vision_oof.png)

---

## Stage 3: Patient-Relative "Ugly Duckling" Features & SHAP Attribution

Dermatologists rarely diagnose a lesion in isolation; they compare it against the patient's other lesions (**the "Ugly Duckling" sign**). Computing per-`patient_id` z-scores, rank percentiles, and deltas across vision OOF logits, lesion diameter, and LAB color contrast lifted `pAUC` from `0.1600` (tabular) and `0.1636` (vision) to **`0.1757`** (multimodal CatBoost).

![SHAP Feature Attribution on Multimodal Pipeline](results/figures/03_shap_multimodal.png)

---

## DermaTriage — Research Prototype Web App (ONNX Web Runtime + Pixel Review)

The `web/` directory ships **DermaTriage**, a static **research prototype** Progressive Web App deployed at **[dermatriage.vercel.app](https://dermatriage.vercel.app)** (**strictly for academic exploration — not for medical diagnosis**):
- **100% Client-Side ONNX Inference:** Runs **`B3_mobilenetv4_conv_s`** (`mobilenetv4_conv_small`, `9.5 MB` ONNX, `224 × 224` input, ~`23 ms` WASM inference) via ONNX Runtime Web `1.20.1` — zero backend GPU cost, and user images never leave the browser.
- **Prior-Odds Recalibration & Honest Scope:** Shifts raw logits from the balanced training prior (`train_prior = 0.0323`) to the ISIC 2024 base prevalence (`true_prior = 0.00098`) and explicitly distinguishes this lightweight single-fold browser model from the offline Stage 3 multimodal GBDT ensemble (`0.1757 pAUC`). Displayed `0–1` scores are relative research outputs, **not** individual cancer probabilities.
- **Intentional CAM Disablement (`960` vs. `1,280` Channels):** Native CAM is disabled because the exported `960`-channel feature map does not align with the post-projection `1,280`-weight classification head. Instead, DermaTriage provides an independent pixel-contrast overlay (`Kontras piksel, bukan CAM`) and 4 pixel indicators explicitly separated from neural model scores.
- **Three Workspaces + Client-Side Export:** Single-lesion review (`Pemeriksaan`) with quality checks, human framing confirmation, documentation-only clinical notes, and local **PDF / PNG** report export; intra-patient comparison (`Bandingkan lesi`, 2–6 lesions with descriptive Z-scores & percentiles); longitudinal side-by-side review (`Perkembangan`); and an in-app model transparency dialog (`Tentang model`).

> [!NOTE]
> **Research Prototype & Benign Demo Samples:** DermaTriage is a non-diagnostic research prototype; its scores must never be interpreted as a medical diagnosis. All live UI screenshots below use **verified benign (`Benign (0)`) ISIC 2024 SLICE-3D lesion samples** (`patient_id=IP_0023586`) for safe, non-misleading interface documentation.

### Single-Lesion ONNX Analysis (`0,00016` on Benign Sample) & Independent Pixel Contrast Map
![DermaTriage Single-Lesion ONNX Analysis](docs/screenshots/02_single_analysis_result.png)

![DermaTriage Independent Pixel Contrast Map — Not CAM](docs/screenshots/03_single_contrast_map.png)

### Intra-Patient Comparison (4 Benign Lesions, `IP_0023586`) & Model Transparency Card
![DermaTriage Multi-Lesion Comparison Workspace](docs/screenshots/05_compare_lesions_ranked.png)

![DermaTriage Model Transparency Dialog](docs/screenshots/08_about_model_modal.png)

> Complete 9-screenshot live walkthrough (home workspace, single-lesion ONNX analysis, pixel contrast map, 4-indicator detail modal, intra-patient Z-score/percentile statistics, longitudinal workspace, model card disclosures, and exported PNG research summary) is available in [`docs/WEB_APP_WALKTHROUGH.md`](docs/WEB_APP_WALKTHROUGH.md).

---

## Repository Structure

```text
isic2024-modern-cnn-vit/
├── notebooks/
│   ├── 00_isic2024_all_in_one_colab.ipynb               # 1-click end-to-end Colab L4/A100 runner
│   ├── 01_isic2024_modern_cnn_tl_vit_l4.ipynb           # Stage 1: Controlled ablations, 6-backbone benchmark & XAI
│   ├── 02_isic2024_full5fold_vision_oof_l4.ipynb        # Stage 2: 5-fold patient-grouped OOF + 8x Dihedral TTA
│   └── 03_isic2024_multimodal_ugly_duckling_gbdt.ipynb  # Stage 3: Ugly Duckling features, GBDT stacking, SHAP & calibration
├── scripts/
│   ├── export_to_onnx.py                                # Exports PyTorch checkpoints to browser ONNX + CAM weights
│   └── generate_workflow_gifs.py                        # Generates lightweight presentation workflow GIFs
├── docs/
│   ├── WEB_APP_WALKTHROUGH.md                           # 9-screenshot live DermaTriage UI walkthrough & technical disclosures
│   └── screenshots/                                     # Verified desktop (1440x900) live web screenshots & exported PNG report
├── DermaTriageAndroid/                                  # Offline Android research prototype (v0.5)
│   ├── app/src/main/                                    # Kotlin UI, per-photo notes and sample assets
│   ├── build-local.sh                                   # macOS debug build using web/models
│   └── screenshots/                                     # Android emulator walkthrough
├── web/                                                 # Deployable DermaTriage PWA (ONNX Runtime Web + Pixel Review)
│   └── models/isic2024_vision.onnx                      # Trained MobileNetV4-Conv-S ONNX weights (9.5 MB)
├── results/
│   ├── experiment_summary.csv                           # Full Stage 1 ablation metrics
│   ├── oof/vision_oof_summary.csv                       # Full Stage 2 5-fold vision OOF metrics
│   ├── multimodal/multimodal_summary.csv                # Full Stage 3 multimodal GBDT metrics + SHAP/slice CSVs
│   └── figures/                                         # 13 verified diagnostic charts & workflow GIFs
├── netlify.toml                                         # Zero-cost Netlify deployment config
├── vercel.json                                          # Zero-cost Vercel deployment config
├── LICENSE                                              # MIT License
└── README.md
```

---

## Reproducing Locally or on Google Colab

1. Accept the competition rules at [Kaggle ISIC 2024 Challenge](https://www.kaggle.com/competitions/isic-2024-challenge) and place your personal `kaggle.json` in `~/.kaggle/kaggle.json` (never commit `kaggle.json` to Git).
2. Run `notebooks/01` -> `02` -> `03` sequentially on Colab L4/A100 (or `notebooks/00` for 1-click auto-resume execution).
3. Preview the ONNX web app locally:
   ```bash
   npx serve web
   ```

4. To run the Android demo independently, follow the [Android build guide](DermaTriageAndroid/README.md). The macOS script uses the model and metadata already in `web/models/`, so no training run or Kaggle credentials are needed. It produces `DermaTriageAndroid/demo/DermaTriageTest.apk` for ARM64.

> **Clinical Disclaimer:** The research pipeline and both DermaTriage apps are developed strictly for academic research and portfolio demonstration. They are **not** an approved medical device and must not be used for clinical diagnosis.

---

## Author

**Zufar Ahmad Maulidy**
Computer Science Student, Universitas Pendidikan Indonesia (UPI)
GitHub: [@Zeiyth-24](https://github.com/Zeiyth-24) | LinkedIn: [linkedin.com/in/zufarahmad](https://www.linkedin.com/in/zufarahmad/)
