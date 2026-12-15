"""Extract physics/geometry defect features from labeled LSWMD wafer maps using OpenCV."""

import importlib.util
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


def _load_explore_module(base_dir: Path):
    """Import dataset loading helpers from 01_explore.py."""
    explore_path = base_dir / "01_explore.py"
    spec = importlib.util.spec_from_file_location("explore_01", explore_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load {explore_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_clean_defect_mask(wafer_map: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (clean_defect_mask, wafer_mask) after 3x3 median denoising."""
    wafer = np.asarray(wafer_map)
    wafer_mask = wafer > 0
    raw_defect = (wafer == 2).astype(np.uint8) * 255

    if min(raw_defect.shape) < 3:
        padded = cv2.copyMakeBorder(raw_defect, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
        clean_defect = cv2.medianBlur(padded, 3)[1:-1, 1:-1]
    else:
        clean_defect = cv2.medianBlur(raw_defect, 3)

    clean_defect[~wafer_mask] = 0
    return clean_defect, wafer_mask


def extract_wafer_features(wafer_map: np.ndarray) -> dict[str, float]:
    """Extract 5 geometry/physics features from a single wafer map."""
    clean_mask, wafer_mask = build_clean_defect_mask(wafer_map)
    wafer_area = int(np.count_nonzero(wafer_mask))
    defect_pixels = int(np.count_nonzero(clean_mask))
    defect_density = defect_pixels / max(wafer_area, 1)

    contours, _ = cv2.findContours(
        clean_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    num_clusters = len(contours)

    if contours:
        largest = max(
            contours, key=lambda c: (cv2.contourArea(c), cv2.arcLength(c, True))
        )
        largest_cluster_area = float(cv2.contourArea(largest))
        _, (rect_w, rect_h), _ = cv2.minAreaRect(largest)
        aspect_ratio = float(max(rect_w, rect_h, 1.0) / max(min(rect_w, rect_h), 1.0))
    else:
        largest_cluster_area = 0.0
        aspect_ratio = 0.0

    if defect_pixels > 0 and wafer_area > 0:
        wys, wxs = np.nonzero(wafer_mask)
        cy = float(wys.mean())
        cx = float(wxs.mean())
        wafer_radius = max(float(np.hypot(wys - cy, wxs - cx).max()), 1.0)
        dys, dxs = np.nonzero(clean_mask)
        mean_radial_distance = float(
            np.hypot(dys - cy, dxs - cx).mean() / wafer_radius
        )
    else:
        mean_radial_distance = 0.0

    return {
        "defect_density": defect_density,
        "num_clusters": float(num_clusters),
        "largest_cluster_area": largest_cluster_area,
        "aspect_ratio": aspect_ratio,
        "mean_radial_distance": mean_radial_distance,
    }


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    explore = _load_explore_module(base_dir)

    df = explore.load_dataset(base_dir)
    labels = df["failureType"].map(explore.extract_label)
    labeled_mask = labels.notna()
    df_labeled = df.loc[labeled_mask].copy()
    labels_labeled = labels.loc[labeled_mask].reset_index(drop=True)

    print(f"Extracting OpenCV features for {len(df_labeled):,} labeled wafer maps...")
    records = [extract_wafer_features(wm) for wm in df_labeled["waferMap"]]
    features_df = pd.DataFrame(records)
    features_df["label"] = labels_labeled

    output_path = base_dir / "data" / "wafer_features.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    features_df.to_csv(output_path, index=False)

    print(f"Saved {len(features_df):,} rows to: {output_path}")
    print("\nMean feature values by defect class:")
    print(features_df.groupby("label").mean(numeric_only=True).round(4).to_string())


if __name__ == "__main__":
    main()
