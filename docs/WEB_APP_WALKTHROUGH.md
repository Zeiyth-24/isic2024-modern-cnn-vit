# DermaTriage Web App — Live Demo Walkthrough & Technical Documentation

Live production deployment: **[https://dermatriage.vercel.app](https://dermatriage.vercel.app)**

All screenshots below were captured live against the production Vercel deployment on a **desktop widescreen viewport (`1440 × 900`, Light Mode)** with **ONNX Runtime Web `1.20.1` (WASM)** active (`Model aktif`), executing `B3_mobilenetv4_conv_s` (`mobilenetv4_conv_small.e2400_r224_in1k`, `9.5 MB`, `224 × 224` RGB input) strictly client-side in the browser.

> **Sample Safety & Scope Disclosure:**
> - **Benign-only demo samples:** To prevent diagnostic misinterpretation, every analyzed screenshot uses **verified benign (`Benign (0)`) ISIC 2024 SLICE-3D lesion crops** from `patient_id=IP_0023586`.
> - **Browser model vs. offline pipeline:** The web app runs a lightweight single-fold vision model (`B3_mobilenetv4_conv_s`, Fold 0 `pAUC = 0.1095`), which is **distinct from** the full offline Stage 3 5-fold multimodal GBDT ensemble (`0.1757 pAUC` / `0.9706 AUROC`).
> - **Score interpretation:** Displayed `0–1` scores are **Prior-Odds Recalibrated** (`train_prior = 0.0323` → `true_prior = 0.00098`) relative research scores computed from a single `224 × 224` crop. They do **not** represent an individual's probability of cancer and must **not** be used for clinical diagnosis, referral, or treatment decisions.

---

## 1. Single-Lesion Review (`Pemeriksaan lesi`)

### 1.1 Default Workspace & On-Device Status
Clean entry state with `Model aktif` status indicator, multi-input upload zone (drag-and-drop, file picker for JPG/PNG/WebP up to `20 MB`, camera capture, and `⌘ V` / `Ctrl V` clipboard paste), photo guidance dialog (`Panduan foto`), optional clinical documentation form, and explicit privacy/non-diagnostic footer.

![DermaTriage Default Home Workspace](screenshots/01_single_home.png)

### 1.2 Lesion Framing, Quality Gate & Live ONNX Inference
Live browser analysis on a verified **benign** ISIC 2024 posterior-torso sample (`4.2 mm`, session `DT-B37BDB57`):
- **Interactive square cropper (`Bingkai`):** Supports `1,0×–3,5×` zoom, pointer pan, keyboard arrow positioning, and automated pixel quality checks (`Periksa fokus, tepi lesi, dan cahaya.`).
- **Human confirmation gate:** Inference remains disabled until the user explicitly confirms framing (`Saya sudah memeriksa foto dan bingkai lesi.`). Any crop or image change automatically invalidates prior scores and exports.
- **Calibrated model score:** **`0,00016`** (`Skor model · skala 0–1`, well below the `0,00098` ISIC 2024 clinical base prior).
- **Documentation-only clinical notes:** Age (`45 th`), anatomical site (`Punggung`), diameter (`4.2 mm`), and clinician note are strictly included in downloaded reports and **never** alter the vision model score.

![Single-Lesion Live ONNX Analysis Result](screenshots/02_single_analysis_result.png)

### 1.3 Independent Pixel Contrast Map (`Kontras piksel, bukan CAM`)
Selecting the `Kontras` view renders an adjustable-opacity (`0%–100%`, shown at `50%`) pixel saliency map computed from inner-vs-outer skin color/luminance delta and Sobel edge gradients:
- **Why native CAM is intentionally disabled:** The exported `mobilenetv4_conv_small` feature map outputs **960 channels**, whereas the post-projection classification head uses **1,280 weights**. Multiplying mismatched tensors directly would fabricate an invalid CAM.
- **Honest labeling:** Both the canvas toolbar (`Kontras piksel, bukan CAM`) and modal disclosures explicitly clarify that this overlay reflects pixel color/edge contrast rather than neural network activations or malignancy boundaries.

![Pixel Contrast Overlay — Explicitly Not CAM](screenshots/03_single_contrast_map.png)

### 1.4 Analysis Detail Modal (`Detail analisis`)
Inspects the four independent pixel indicators computed from the `224 × 224` crop alongside client-side ONNX runtime telemetry:
- `Asimetri horizontal`: **`0,236`**
- `Gradien tepi`: **`0,173`**
- `Kontras warna`: **`0,303`**
- `Selisih luminansi`: **`0,102`**
- **Runtime:** `B3_mobilenetv4_conv_s · 23 ms · 224 × 224 piksel` (pure browser WASM, zero server round-trip)

![Analysis Detail Modal with Pixel Indicators and Latency](screenshots/04_single_detail_modal.png)

---

## 2. Intra-Patient Lesion Comparison (`Bandingkan lesi`)

### 2.1 Multi-Lesion Gallery & Relative Score Ordering (2–6 Lesions)
Supports comparing **2–6 distinct lesions from the same patient** with per-lesion crop editing (`Bingkai`), anatomical site labels, duplicate-image rejection, and an explicit same-patient confirmation checkbox (`Semua foto berasal dari satu pasien dan sudah saya periksa.`).

Demonstrated below on **4 verified benign lesions from `patient_id=IP_0023586`** ranked from highest to lowest browser model score:

| Rank | Card Label | Body Location | Sample Class (ISIC 2024) | Browser Model Score (`0–1`) | Intra-Patient Z-Score | Percentile |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: |
| 1 | `Lesi 1` | `Punggung` | Benign (`0`) | `0,00016` | `+1,53` | `100` |
| 2 | `Lesi 2` | `Kaki / tungkai` | Benign (`0`) | `0,00012` | `+0,25` | `75` |
| 3 | `Lesi 4` | `Dada / perut` | Benign (`0`) | `0,00008` | `-0,79` | `50` |
| 4 | `Lesi 3` | `Kaki / tungkai` | Benign (`0`) | `0,00008` | `-0,99` | `25` |

The comparison banner explicitly notes: *"Diurutkan dari skor model tertinggi. Urutan hanya berlaku pada foto ini dan tidak menetapkan lesi normal atau ganas."*

![Intra-Patient Multi-Lesion Comparison Ranked Gallery](screenshots/05_compare_lesions_ranked.png)

### 2.2 Descriptive Intra-Patient Statistics (`Statistik perbandingan`)
When `n ≥ 3` lesions have non-identical scores, the app computes descriptive within-session **Z-scores** and **percentiles**, paired with an explicit warning that percentiles on small image groups are descriptive only and **not** patient risk percentages.

![Intra-Patient Descriptive Z-Score and Percentile Modal](screenshots/06_compare_statistics_modal.png)

---

## 3. Longitudinal Visual Review (`Perkembangan lesi`)

Side-by-side visual comparison workspace (`Foto awal` vs. `Foto lanjutan`) with chronological date validation (`Tanggal foto` rejects initial dates on or after the follow-up date), duplicate-photo checks, and fullscreen zoom inspection.

> **Why shown in clean default state:** ISIC 2024 SLICE-3D is a cross-sectional 3D-TBP snapshot dataset without multi-date follow-up photographs of the same lesion. Rather than pairing unrelated lesions as synthetic follow-ups, this screenshot documents the clean workspace layout and its explicit disclosure (*"Ukuran di layar tidak menunjukkan perubahan diameter sebenarnya."*).

![Longitudinal Visual Comparison Workspace](screenshots/07_longitudinal_perkembangan.png)

---

## 4. Model Card Transparency & Client-Side Report Export

### 4.1 Model Transparency Dialog (`Tentang model`)
Accessible from the global header, presenting live runtime status (`Model aktif`), scope boundaries, prior-odds score interpretation, expandable **web implementation details** (`MobileNetV4 Conv Small · B3_mobilenetv4_conv_s`, disabled CAM `960 vs. 1,280` explanation, jsDelivr WASM loading with strictly on-device image processing, and pixel-only fallback when offline), plus previewable & downloadable research workflow GIFs.

![About Model Dialog with Expanded Web Implementation Details](screenshots/08_about_model_modal.png)

### 4.2 Client-Side Exported Research Summary (`PNG` & Single-Page `PDF`)
Generated completely locally via Canvas (`web/js/report.js`, `1240 × 1754` A4 layout) without uploading images or clinical notes to any server. Captures the session ID (`DT-B37BDB57`), timestamp, immutable `224 × 224` analyzed crop, recalibrated score (`0,00016`), model identifier, optional notes, and non-diagnostic disclaimers.

![Client-Side Exported PNG Research Summary Report](screenshots/09_exported_report_png.png)

---

## 5. Architecture & Local Reproduction Summary

| Aspect | Implementation Detail |
| :--- | :--- |
| **Stack** | Vanilla HTML/CSS/ES6 Progressive Web App (`web/`), Lucide icons, Service Worker (`sw.js`) |
| **Inference Engine** | `onnxruntime-web@1.20.1` (WASM, single-threaded) loaded from jsDelivr CDN |
| **Model Weights** | `web/models/isic2024_vision.onnx` (`B3_mobilenetv4_conv_s`, `9.5 MB`, `224 × 224` ImageNet-normalized) |
| **Recalibration** | Prior-odds shift from balanced training prior (`0.0323`) to ISIC 2024 prevalence (`0.00098`) |
| **Privacy Boundary** | 100% on-device processing; photos and notes never leave the browser; session resets on reload or `Pemeriksaan baru` |
| **Graceful Degradation** | If ONNX weights fail to load, switches cleanly to pixel-only visual review without displaying fake predictions |
| **Local Preview** | `python3 -m http.server 8000 --bind 127.0.0.1 --directory web` (open `http://127.0.0.1:8000`) or `npx serve web` |
