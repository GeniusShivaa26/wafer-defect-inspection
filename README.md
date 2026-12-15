# Semiconductor Wafer Defect Inspection & Yield Dashboard

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://wafer-defect-inspection-kcaupsdbzwnzucygdnxzt3.streamlit.app/)

**Live Demo:** [Wafer Defect Inspection Dashboard · Streamlit](https://wafer-defect-inspection-kcaupsdbzwnzucygdnxzt3.streamlit.app/)

An end-to-end computer vision and machine learning pipeline for classifying semiconductor wafer map defect patterns from the **LSWMD (WM-811K)** dataset using OpenCV geometric feature engineering, a class-balanced Random Forest classifier, and an interactive Streamlit inspection dashboard with LabVIEW sensor log monitoring.

---

## Problem Statement

During semiconductor manufacturing, wafer probe tests produce 2D spatial die maps (`waferMap`) where each pixel encodes:
- `0`: Non-wafer background
- `1`: Normal (passing) die
- `2`: Defective (failing) die

Manual visual inspection of hundreds of thousands of wafers does not scale, and raw wafer maps vary widely in grid dimensions (`15×3` up to `212×84` across `346` unique shapes in LSWMD) while exhibiting severe class imbalance (`147,431` `none` wafers vs. `149` `Near-full` wafers). Rather than relying on heavy deep-learning models tied to fixed image dimensions, this project extracts **scale-invariant geometric and physical defect features** using OpenCV and pairs them with an interpretable classifier and a real-time **PASS / FAIL** yield decision dashboard.

---

## Dataset Overview (`01_explore.py`)

Running `01_explore.py` loads `LSWMD.pkl` from `LSWMD.pkl.zip`, filters out `638,507` unlabeled wafer maps, and retains **`172,950` labeled wafer maps** across 9 classes:

| Defect Class | Sample Count |
| --- | ---: |
| `none` | 147,431 |
| `Edge-Ring` | 9,680 |
| `Edge-Loc` | 5,189 |
| `Center` | 4,294 |
| `Loc` | 3,593 |
| `Scratch` | 1,193 |
| `Random` | 866 |
| `Donut` | 555 |
| `Near-full` | 149 |
| **Total Labeled** | **172,950** |

![LSWMD Sample Wafer Maps by Defect Class](outputs/sample_wafers.png)

---

## OpenCV Feature Engineering (`02_features_opencv.py`)

Each labeled wafer map is converted into a clean binary defect mask (`waferMap == 2`), denoised with a **`3×3` median filter** (`cv2.medianBlur`) to eliminate isolated single-die noise, and masked to valid wafer dies (`waferMap > 0`). Five physics/geometry features are extracted via `cv2.findContours` and `cv2.minAreaRect` and saved to `data/wafer_features.csv`:

1. **`defect_density`**: Ratio of clean defective pixels to total valid wafer dies (`waferMap > 0`).
2. **`num_clusters`**: Number of external defect contours detected by `cv2.findContours`.
3. **`largest_cluster_area`**: Pixel area (`cv2.contourArea`) of the largest defect contour.
4. **`aspect_ratio`**: Elongation of the largest cluster from its rotated minimum-area bounding box (`cv2.minAreaRect`), distinguishing linear patterns such as `Scratch` and `Edge-Ring` from circular `Center` or `Near-full` regions.
5. **`mean_radial_distance`**: Mean Euclidean distance of clean defective pixels from the wafer centroid, normalized by wafer radius (`0.0` at center, `1.0` at wafer rim).

### Mean Extracted Features by Class

| Class | `defect_density` | `num_clusters` | `largest_cluster_area` | `aspect_ratio` | `mean_radial_distance` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `Center` | 0.1039 | 5.9872 | 52.2315 | 1.3680 | 0.3781 |
| `Donut` | 0.2052 | 5.9279 | 253.2126 | 1.5733 | 0.4790 |
| `Edge-Loc` | 0.0859 | 5.1210 | 55.3996 | 3.0207 | 0.8298 |
| `Edge-Ring` | 0.0653 | 12.0893 | 27.7979 | 4.9317 | 0.9313 |
| `Loc` | 0.0629 | 4.0404 | 40.6990 | 1.8805 | 0.6217 |
| `Near-full` | 0.9222 | 1.4497 | 717.4262 | 1.0683 | 0.6316 |
| `Random` | 0.4280 | 14.1767 | 340.1109 | 1.4651 | 0.6282 |
| `Scratch` | 0.0204 | 4.1408 | 6.5298 | 3.0518 | 0.6701 |
| `none` | 0.0078 | 2.2710 | 0.5379 | 1.2930 | 0.6375 |

---

## Model Training & Results (`03_train_model.py`)

A `RandomForestClassifier` (`n_estimators=200`, `class_weight="balanced"`, `random_state=42`) is trained on a **stratified 80/20 split** (`138,360` train / `34,590` test) of `data/wafer_features.csv` and saved to `models/wafer_rf_model.joblib`.

### Overall Test Set Metrics
- **Accuracy:** `0.9355` (`93.55%`)
- **Precision:** `0.6663` (macro) | `0.9452` (weighted)
- **Recall:** `0.7224` (macro) | `0.9355` (weighted)
- **F1-score:** `0.6900` (macro) | `0.9392` (weighted)

### Per-Class Classification Report

| Class | Precision | Recall | F1-score | Support |
| --- | ---: | ---: | ---: | ---: |
| `Center` | 0.7057 | 0.9127 | 0.7959 | 859 |
| `Donut` | 0.5657 | 0.5045 | 0.5333 | 111 |
| `Edge-Loc` | 0.5712 | 0.7765 | 0.6582 | 1,038 |
| `Edge-Ring` | 0.8854 | 0.9256 | 0.9051 | 1,936 |
| `Loc` | 0.4982 | 0.5877 | 0.5393 | 718 |
| `Near-full` | 0.8571 | 0.8000 | 0.8276 | 30 |
| `Random` | 0.7487 | 0.8266 | 0.7857 | 173 |
| `Scratch` | 0.1754 | 0.2092 | 0.1908 | 239 |
| `none` | 0.9891 | 0.9592 | 0.9739 | 29,486 |

![Wafer Defect Classification Confusion Matrix](outputs/confusion_matrix.png)

> **Note:** Strong separation is achieved on spatially distinct classes (`none`: 0.9739 F1, `Edge-Ring`: 0.9051 F1, `Near-full`: 0.8276 F1, `Center`: 0.7959 F1, `Random`: 0.7857 F1). Thin 1-pixel `Scratch` defects are harder to isolate with a `3×3` median filter alone, creating a natural opportunity for future morphological/Hough-line features.

---

## Project Structure

```text
.
├── 01_explore.py                # Dataset exploration & sample grid generation
├── 02_features_opencv.py        # OpenCV denoising & geometric feature extraction
├── 03_train_model.py            # Stratified training, evaluation & model export
├── app.py                       # Two-tab Streamlit inspection & sensor dashboard
├── requirements.txt             # Python dependencies
├── LSWMD.pkl.zip                # LSWMD wafer dataset archive
├── data/
│   ├── wafer_features.csv       # Extracted features + labels (172,950 rows)
│   └── sample_labview_log.csv   # Sample LabVIEW sensor CSV log
├── samples/
│   └── sample_wafers.pkl        # Cached sample wafers (< 5 MB) for fast app startup
├── models/
│   └── wafer_rf_model.joblib    # Trained balanced RandomForestClassifier
└── outputs/
    ├── sample_wafers.png        # Sample wafer map per defect class
    └── confusion_matrix.png     # Test-set confusion matrix heatmap
```

---

## How to Run

### 1. Install Dependencies

Requires Python 3:

```bash
pip install -r requirements.txt
```

### 2. Run the Full Pipeline (Optional if artifacts already exist)

```bash
python 01_explore.py
python 02_features_opencv.py
python 03_train_model.py
```

### 3. Launch the Streamlit Dashboard (`app.py`)

```bash
streamlit run app.py
```

Then open the URL printed in the terminal (by default `http://localhost:8501`):

- **Tab 1 — `Wafer Inspection`**:
  - Choose a pre-loaded LSWMD sample wafer or upload a wafer/defect image (`.png`, `.jpg`, `.jpeg`, `.bmp`, `.npy`).
  - Inspect the original wafer map side-by-side with the OpenCV `3×3` median-denoised defect mask.
  - View the 5 extracted geometric features, predicted defect class with confidence `%`, and real-time **PASS / FAIL** yield status controlled by the defect density threshold slider.
- **Tab 2 — `Sensor Log Viewer`**:
  - Upload a LabVIEW CSV log containing `Timestamp`, `Voltage`, and `Status` columns (or preview with the built-in `data/sample_labview_log.csv`).
  - Adjust upper/lower voltage tolerance limits to plot the sensor trend and inspect flagged out-of-tolerance alerts.
