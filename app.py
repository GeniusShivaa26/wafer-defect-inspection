"""Streamlit dashboard for Wafer Defect Inspection and LabVIEW Sensor Log Viewing."""

import importlib.util
from pathlib import Path
import pickle

import cv2
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "wafer_rf_model.joblib"
FEATURES_CSV_PATH = BASE_DIR / "data" / "wafer_features.csv"
SAMPLE_WAFERS_PATH = BASE_DIR / "samples" / "sample_wafers.pkl"
SAMPLE_LOG_PATH = BASE_DIR / "data" / "sample_labview_log.csv"

FEATURE_COLUMNS = [
    "defect_density",
    "num_clusters",
    "largest_cluster_area",
    "aspect_ratio",
    "mean_radial_distance",
]

PALETTE_RGB = np.array(
    [
        [30, 30, 46],    # 0: Non-wafer background
        [76, 149, 108],  # 1: Normal die
        [230, 57, 70],   # 2: Defective die
    ],
    dtype=np.uint8,
)


def _import_module(module_name: str, path: Path):
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_features_mod = _import_module("features_02", BASE_DIR / "02_features_opencv.py")
build_clean_defect_mask = _features_mod.build_clean_defect_mask
extract_wafer_features = _features_mod.extract_wafer_features


@st.cache_resource
def load_model():
    """Load the trained RandomForestClassifier, or train from CSV if missing."""
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)

    if not FEATURES_CSV_PATH.exists():
        raise FileNotFoundError(
            f"Neither {MODEL_PATH} nor {FEATURES_CSV_PATH} was found."
        )

    df = pd.read_csv(FEATURES_CSV_PATH)
    X = df[FEATURE_COLUMNS]
    y = df["label"]
    clf = RandomForestClassifier(
        n_estimators=50,
        max_depth=15,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    clf.fit(X, y)
    return clf


@st.cache_data
def load_sample_wafers() -> list[dict]:
    """Load pre-extracted sample wafer maps for instant interactive selection."""
    with SAMPLE_WAFERS_PATH.open("rb") as f:
        return pickle.load(f)


def wafer_map_to_rgb(wafer_map: np.ndarray, display_size: int = 320) -> np.ndarray:
    """Render a {0, 1, 2} wafer map array as a crisp nearest-neighbor RGB image."""
    clipped = np.clip(np.asarray(wafer_map, dtype=np.int32), 0, 2)
    rgb = PALETTE_RGB[clipped]
    return _resize_square_keep_aspect(rgb, display_size)


def mask_to_rgb(
    clean_mask: np.ndarray, wafer_mask: np.ndarray, display_size: int = 320
) -> np.ndarray:
    """Render the OpenCV denoised binary defect mask as a crisp RGB visualization."""
    vis = np.zeros((*clean_mask.shape, 3), dtype=np.uint8)
    vis[:] = [20, 20, 30]
    vis[wafer_mask] = [48, 56, 72]
    vis[clean_mask > 0] = [230, 57, 70]
    return _resize_square_keep_aspect(vis, display_size)


def _resize_square_keep_aspect(img: np.ndarray, target_max: int = 320) -> np.ndarray:
    h, w = img.shape[:2]
    scale = target_max / max(h, w, 1)
    new_w = max(int(round(w * scale)), 1)
    new_h = max(int(round(h * scale)), 1)
    return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_NEAREST)


def uploaded_file_to_wafer(uploaded_file) -> tuple[np.ndarray, np.ndarray]:
    """Convert an uploaded wafer/defect image or .npy array to (display_rgb, wafer_map)."""
    name = uploaded_file.name.lower()
    if name.endswith(".npy"):
        arr = np.load(uploaded_file, allow_pickle=False)
        wafer = np.clip(np.asarray(arr, dtype=np.int32), 0, 2).astype(np.uint8)
        return wafer_map_to_rgb(wafer), wafer

    file_bytes = np.frombuffer(uploaded_file.getvalue(), dtype=np.uint8)
    bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Could not decode the uploaded image file.")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    display_rgb = _resize_square_keep_aspect(rgb, 320)

    # Downscale large screenshots to match LSWMD grid scale for OpenCV 3x3 median denoising.
    h, w = rgb.shape[:2]
    if max(h, w) > 80:
        scale = 56.0 / max(h, w)
        rgb_proc = cv2.resize(
            rgb,
            (max(int(round(w * scale)), 3), max(int(round(h * scale)), 3)),
            interpolation=cv2.INTER_NEAREST,
        )
    else:
        rgb_proc = rgb

    r = rgb_proc[:, :, 0].astype(np.int16)
    g = rgb_proc[:, :, 1].astype(np.int16)
    b = rgb_proc[:, :, 2].astype(np.int16)

    if np.array_equal(rgb_proc[:, :, 0], rgb_proc[:, :, 1]) and np.array_equal(
        rgb_proc[:, :, 1], rgb_proc[:, :, 2]
    ):
        gray = rgb_proc[:, :, 0]
        uniq = np.unique(gray)
        if np.all(np.isin(uniq, [0, 1, 2])):
            wafer = gray.astype(np.uint8)
        elif len(uniq) <= 2:
            # Binary defect mask: infer circular wafer interior and mark bright pixels as defects.
            gh, gw = gray.shape
            yy, xx = np.ogrid[:gh, :gw]
            cy, cx = (gh - 1) / 2.0, (gw - 1) / 2.0
            rad = min(gh, gw) / 2.0
            in_circle = ((yy - cy) ** 2 + (xx - cx) ** 2) <= rad**2
            wafer = np.where(in_circle, 1, 0).astype(np.uint8)
            wafer[gray > 127] = 2
        else:
            wafer = np.where(gray < 45, 0, np.where(gray > 180, 2, 1)).astype(np.uint8)
    else:
        max_c = np.maximum(np.maximum(r, g), b)
        min_c = np.minimum(np.minimum(r, g), b)
        is_defect = (r - np.maximum(g, b) > 35) & (r > 100)
        is_bg = (max_c < 45) | (min_c > 240)
        wafer = np.where(is_defect, 2, np.where(is_bg, 0, 1)).astype(np.uint8)

    return display_rgb, wafer


def render_wafer_inspection_tab() -> None:
    """Render Tab 1: Wafer Inspection."""
    st.subheader("Wafer Defect Inspection & Yield Decision")

    model = load_model()
    samples = load_sample_wafers()

    ctrl_col1, ctrl_col2 = st.columns([1.4, 1.0])
    with ctrl_col1:
        source_mode = st.radio(
            "Input Source",
            options=["Sample Wafer (LSWMD)", "Upload Wafer / Defect Image"],
            horizontal=True,
        )
    with ctrl_col2:
        density_threshold = st.slider(
            "Max Allowed Defect Density Threshold (PASS / FAIL)",
            min_value=0.0,
            max_value=1.0,
            value=0.05,
            step=0.005,
            format="%.3f",
            help="Wafers with denoised defect density <= threshold are marked PASS; otherwise FAIL.",
        )

    true_label: str | None = None
    display_orig: np.ndarray | None = None
    wafer_map: np.ndarray | None = None

    if source_mode == "Sample Wafer (LSWMD)":
        sample_names = [s["name"] for s in samples]
        selected_name = st.selectbox("Select a Sample Wafer", options=sample_names, index=4)
        sample = next(s for s in samples if s["name"] == selected_name)
        wafer_map = sample["waferMap"]
        true_label = sample["true_label"]
        display_orig = wafer_map_to_rgb(wafer_map)
    else:
        uploaded_img = st.file_uploader(
            "Upload Wafer / Defect Image (.png, .jpg, .bmp, .npy)",
            type=["png", "jpg", "jpeg", "bmp", "npy"],
            key="wafer_uploader",
        )
        if uploaded_img is None:
            st.info("Upload a wafer map or defect mask image to run inspection.")
            return
        try:
            display_orig, wafer_map = uploaded_file_to_wafer(uploaded_img)
        except Exception as exc:
            st.error(f"Failed to read uploaded wafer image: {exc}")
            return

    clean_mask, wafer_mask = build_clean_defect_mask(wafer_map)
    display_mask = mask_to_rgb(clean_mask, wafer_mask)
    features = extract_wafer_features(wafer_map)

    feature_df = pd.DataFrame([features], columns=FEATURE_COLUMNS)
    pred_label = str(model.predict(feature_df)[0])
    probs = model.predict_proba(feature_df)[0]
    confidence_pct = float(np.max(probs) * 100.0)
    passed = features["defect_density"] <= density_threshold
    yield_status = "PASS" if passed else "FAIL"

    img_col1, img_col2 = st.columns(2)
    with img_col1:
        st.markdown("**Original Wafer Map**")
        st.image(
            display_orig,
            caption=f"Original ({wafer_map.shape[0]}x{wafer_map.shape[1]})"
            + (f" — Ground truth: {true_label}" if true_label else ""),
            width="stretch",
        )
    with img_col2:
        st.markdown("**OpenCV Denoised Defect Mask (3x3 Median)**")
        st.image(
            display_mask,
            caption="Red: clean defective clusters | Slate: wafer body | Dark: background",
            width="stretch",
        )

    st.divider()
    res_col1, res_col2, res_col3 = st.columns(3)
    with res_col1:
        st.metric("Predicted Defect Class", pred_label)
    with res_col2:
        st.metric("Prediction Confidence", f"{confidence_pct:.1f}%")
    with res_col3:
        st.metric(
            "Yield Status",
            yield_status,
            delta=f"Density {features['defect_density']:.3f} vs {density_threshold:.3f}",
            delta_color="normal" if passed else "inverse",
        )

    if passed:
        st.success(
            f"YIELD: PASS — Defect density ({features['defect_density']:.4f}) is within "
            f"the allowed threshold ({density_threshold:.3f})."
        )
    else:
        st.error(
            f"YIELD: FAIL — Defect density ({features['defect_density']:.4f}) exceeds "
            f"the allowed threshold ({density_threshold:.3f})."
        )

    st.markdown("**Extracted Geometric & Physics Features**")
    fcols = st.columns(5)
    fcols[0].metric("Defect Density", f"{features['defect_density']:.4f}")
    fcols[1].metric("Defect Clusters", f"{int(features['num_clusters'])}")
    fcols[2].metric("Largest Cluster Area", f"{features['largest_cluster_area']:.1f}")
    fcols[3].metric("Aspect Ratio", f"{features['aspect_ratio']:.2f}")
    fcols[4].metric("Mean Radial Dist.", f"{features['mean_radial_distance']:.3f}")

    prob_df = pd.DataFrame(
        {"Defect Class": model.classes_, "Probability (%)": np.round(probs * 100.0, 2)}
    ).sort_values("Probability (%)", ascending=False)
    with st.expander("Class Confidence Breakdown", expanded=False):
        st.dataframe(prob_df, width="stretch", hide_index=True)


def _normalize_sensor_columns(df: pd.DataFrame) -> pd.DataFrame:
    col_map = {c.strip().lower(): c for c in df.columns}
    required = ["timestamp", "voltage", "status"]
    missing = [req for req in required if req not in col_map]
    if missing:
        raise ValueError(
            f"CSV is missing required column(s): {', '.join(m.title() for m in missing)}. "
            f"Found columns: {', '.join(df.columns)}"
        )
    out = pd.DataFrame(
        {
            "Timestamp": pd.to_datetime(df[col_map["timestamp"]], errors="coerce"),
            "Voltage": pd.to_numeric(df[col_map["voltage"]], errors="coerce"),
            "Status": df[col_map["status"]].astype(str).str.strip(),
        }
    ).dropna(subset=["Timestamp", "Voltage"])
    return out.sort_values("Timestamp").reset_index(drop=True)


def render_sensor_log_tab() -> None:
    """Render Tab 2: Sensor Log Viewer."""
    st.subheader("LabVIEW Sensor Log Viewer")

    up_col, opt_col = st.columns([2.0, 1.0])
    with up_col:
        uploaded_csv = st.file_uploader(
            "Upload LabVIEW CSV Log (Timestamp, Voltage, Status)",
            type=["csv"],
            key="sensor_csv_uploader",
        )
    with opt_col:
        use_sample = st.checkbox(
            "Use built-in sample LabVIEW CSV",
            value=True,
            help="Preview with data/sample_labview_log.csv when no CSV is uploaded.",
        )

    if uploaded_csv is not None:
        raw_df = pd.read_csv(uploaded_csv)
        source_label = uploaded_csv.name
    elif use_sample and SAMPLE_LOG_PATH.exists():
        raw_df = pd.read_csv(SAMPLE_LOG_PATH)
        source_label = SAMPLE_LOG_PATH.name
    else:
        st.info("Upload a CSV log with Timestamp, Voltage, and Status columns.")
        return

    try:
        sensor_df = _normalize_sensor_columns(raw_df)
    except Exception as exc:
        st.error(str(exc))
        return

    if sensor_df.empty:
        st.warning("No valid Timestamp/Voltage rows found in the CSV.")
        return

    tol_col1, tol_col2 = st.columns(2)
    with tol_col1:
        min_v = st.number_input("Lower Voltage Tolerance (V)", value=4.50, step=0.05)
    with tol_col2:
        max_v = st.number_input("Upper Voltage Tolerance (V)", value=5.50, step=0.05)

    ok_statuses = {"OK", "PASS", "NORMAL", "GOOD"}
    status_alert = ~sensor_df["Status"].str.upper().isin(ok_statuses)
    voltage_alert = (sensor_df["Voltage"] < min_v) | (sensor_df["Voltage"] > max_v)
    sensor_df["OutOfTolerance"] = status_alert | voltage_alert

    alerts_df = sensor_df[sensor_df["OutOfTolerance"]].copy()

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Log Source", source_label)
    m2.metric("Total Readings", f"{len(sensor_df):,}")
    m3.metric("Mean Voltage", f"{sensor_df['Voltage'].mean():.3f} V")
    m4.metric("Out-of-Tolerance Alerts", f"{len(alerts_df):,}")

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(
        sensor_df["Timestamp"],
        sensor_df["Voltage"],
        color="#2b6cb0",
        linewidth=1.8,
        label="Voltage (V)",
        zorder=2,
    )
    ax.axhline(max_v, color="#dd6b20", linestyle="--", linewidth=1.2, label=f"Upper Tol ({max_v:.2f} V)")
    ax.axhline(min_v, color="#dd6b20", linestyle="--", linewidth=1.2, label=f"Lower Tol ({min_v:.2f} V)")

    if not alerts_df.empty:
        ax.scatter(
            alerts_df["Timestamp"],
            alerts_df["Voltage"],
            color="#e53e3e",
            s=65,
            zorder=4,
            label="Out-of-Tolerance Alert",
        )

    ax.set_title("Sensor Voltage Trend & Out-of-Tolerance Alerts", fontsize=12, fontweight="bold")
    ax.set_xlabel("Timestamp")
    ax.set_ylabel("Voltage (V)")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S"))
    fig.autofmt_xdate()
    ax.legend(loc="best", fontsize=9)
    plt.tight_layout()
    st.pyplot(fig, width="stretch")
    plt.close(fig)

    st.markdown("**Out-of-Tolerance Alerts**")
    if alerts_df.empty:
        st.success("All sensor readings are within tolerance.")
    else:
        st.dataframe(
            alerts_df[["Timestamp", "Voltage", "Status"]],
            width="stretch",
            hide_index=True,
        )


def main() -> None:
    st.set_page_config(
        page_title="Wafer Defect Inspection Dashboard",
        layout="wide",
    )
    st.title("Semiconductor Wafer Defect Inspection & Sensor Monitor")
    tab1, tab2 = st.tabs(["Wafer Inspection", "Sensor Log Viewer"])
    with tab1:
        render_wafer_inspection_tab()
    with tab2:
        render_sensor_log_tab()


if __name__ == "__main__":
    main()
