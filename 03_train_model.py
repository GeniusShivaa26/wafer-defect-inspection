"""Train and evaluate a balanced RandomForestClassifier on extracted wafer defect features."""

from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

FEATURE_COLUMNS = [
    "defect_density",
    "num_clusters",
    "largest_cluster_area",
    "aspect_ratio",
    "mean_radial_distance",
]


def plot_confusion_matrix(
    y_true: pd.Series,
    y_pred: np.ndarray,
    labels: list[str],
    output_path: Path,
) -> None:
    """Save a row-normalized confusion matrix heatmap with raw counts annotated."""
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(
        cm.astype(float), row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums > 0
    )

    fig, ax = plt.subplots(figsize=(11, 9))
    im = ax.imshow(cm_norm, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=1.0)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Recall (Row-Normalized)", fontsize=10)

    ax.set(
        xticks=np.arange(len(labels)),
        yticks=np.arange(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        ylabel="True Label",
        xlabel="Predicted Label",
        title="Wafer Defect Classification Confusion Matrix (Test Set, 20%)",
    )
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor")

    for i in range(len(labels)):
        for j in range(len(labels)):
            pct = cm_norm[i, j] * 100.0
            color = "white" if cm_norm[i, j] > 0.55 else "black"
            ax.text(
                j,
                i,
                f"{pct:.1f}%\n({cm[i, j]:,})",
                ha="center",
                va="center",
                color=color,
                fontsize=8,
            )

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    data_path = base_dir / "data" / "wafer_features.csv"
    df = pd.read_csv(data_path)

    X = df[FEATURE_COLUMNS]
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    print(
        f"Training RandomForestClassifier on {len(X_train):,} samples "
        f"(evaluating on {len(X_test):,} samples)..."
    )
    clf = RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    precision_macro = precision_score(y_test, y_pred, average="macro", zero_division=0)
    recall_macro = recall_score(y_test, y_pred, average="macro", zero_division=0)
    f1_macro = f1_score(y_test, y_pred, average="macro", zero_division=0)
    precision_weighted = precision_score(
        y_test, y_pred, average="weighted", zero_division=0
    )
    recall_weighted = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    f1_weighted = f1_score(y_test, y_pred, average="weighted", zero_division=0)

    print(f"\nAccuracy:           {accuracy:.4f}")
    print(f"Precision (macro):  {precision_macro:.4f}  | (weighted): {precision_weighted:.4f}")
    print(f"Recall    (macro):  {recall_macro:.4f}  | (weighted): {recall_weighted:.4f}")
    print(f"F1-score  (macro):  {f1_macro:.4f}  | (weighted): {f1_weighted:.4f}")
    print("\nPer-class Classification Report:")
    print(classification_report(y_test, y_pred, digits=4, zero_division=0))

    labels = sorted(y.unique().tolist())
    cm_path = base_dir / "outputs" / "confusion_matrix.png"
    plot_confusion_matrix(y_test, y_pred, labels, cm_path)
    print(f"Saved confusion matrix plot to: {cm_path}")

    model_path = base_dir / "models" / "wafer_rf_model.joblib"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, model_path)
    print(f"Saved trained model to: {model_path}")


if __name__ == "__main__":
    main()
