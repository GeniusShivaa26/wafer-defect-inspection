"""Explore the LSWMD wafer defect dataset and save sample visualizations."""

from pathlib import Path
import pickle
import zipfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch
import numpy as np
import pandas as pd


class _CompatUnpickler(pickle.Unpickler):
    """Unpickler that remaps legacy pandas/numpy module paths."""

    def find_class(self, module: str, name: str):
        if module.startswith("pandas.indexes."):
            module = module.replace("pandas.indexes.", "pandas.core.indexes.", 1)
        elif module.startswith("numpy.core."):
            module = module.replace("numpy.core.", "numpy._core.", 1)
        elif module == "numpy.core":
            module = "numpy._core"
        return super().find_class(module, name)


def load_dataset(base_dir: Path) -> pd.DataFrame:
    """Load LSWMD.pkl directly or from LSWMD.pkl.zip in base_dir."""
    pkl_path = base_dir / "LSWMD.pkl"
    if pkl_path.exists():
        with pkl_path.open("rb") as f:
            return _CompatUnpickler(f, encoding="latin1").load()

    zip_path = base_dir / "LSWMD.pkl.zip"
    if zip_path.exists():
        with zipfile.ZipFile(zip_path) as zf:
            pkl_members = [n for n in zf.namelist() if n.endswith(".pkl")]
            if not pkl_members:
                raise FileNotFoundError(f"No .pkl file found inside {zip_path}")
            with zf.open(pkl_members[0]) as f:
                return _CompatUnpickler(f, encoding="latin1").load()

    raise FileNotFoundError(
        f"Neither LSWMD.pkl nor LSWMD.pkl.zip was found in {base_dir}"
    )


def extract_label(val) -> str | None:
    """Extract string class label from nested failureType entry, or None if unlabeled."""
    if val is None:
        return None
    if isinstance(val, np.ndarray):
        return None if val.size == 0 else str(val.flat[0]).strip() or None
    if isinstance(val, (list, tuple)):
        arr = np.asarray(val)
        return None if arr.size == 0 else str(arr.flat[0]).strip() or None
    text = str(val).strip()
    return text or None


def plot_sample_wafers(
    df_labeled: pd.DataFrame, class_counts: pd.Series, output_path: Path
) -> None:
    """Save a grid image showing one example wafer map for each defect class."""
    classes = class_counts.index.tolist()
    n_classes = len(classes)
    ncols = 3
    nrows = int(np.ceil(n_classes / ncols))

    cmap = ListedColormap(["#1e1e2e", "#4c956c", "#e63946"])
    norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5], cmap.N)

    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 4.0 * nrows))
    axes = np.atleast_1d(axes).ravel()

    for ax, label in zip(axes, classes):
        sample_row = df_labeled[df_labeled["failureLabel"] == label].iloc[0]
        wafer = np.asarray(sample_row["waferMap"])
        ax.imshow(wafer, cmap=cmap, norm=norm, interpolation="nearest")
        ax.set_title(
            f"{label}\n(n={class_counts[label]:,}, shape={wafer.shape[0]}x{wafer.shape[1]})",
            fontsize=11,
            fontweight="bold",
        )
        ax.set_xticks([])
        ax.set_yticks([])

    for ax in axes[n_classes:]:
        ax.axis("off")

    legend_handles = [
        Patch(facecolor="#1e1e2e", edgecolor="#888", label="0: Non-wafer"),
        Patch(facecolor="#4c956c", edgecolor="#888", label="1: Normal die"),
        Patch(facecolor="#e63946", edgecolor="#888", label="2: Defective die"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=3,
        frameon=False,
        fontsize=10,
        bbox_to_anchor=(0.5, 0.01),
    )
    fig.suptitle(
        "LSWMD Sample Wafer Maps by Defect Class",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0.05, 1, 0.94])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    df = load_dataset(base_dir)
    total_count = len(df)

    df = df.copy()
    df["failureLabel"] = df["failureType"].map(extract_label)
    df_labeled = df[df["failureLabel"].notna()].copy()
    unlabeled_count = total_count - len(df_labeled)

    class_counts = df_labeled["failureLabel"].value_counts()

    print(f"Total wafer maps:     {total_count:,}")
    print(f"Unlabeled (filtered): {unlabeled_count:,}")
    print(f"Labeled wafer maps:   {len(df_labeled):,}")
    print("\nDefect class counts:")
    for label, count in class_counts.items():
        print(f"  {label:<12s} {count:>7,}")

    output_path = base_dir / "outputs" / "sample_wafers.png"
    plot_sample_wafers(df_labeled, class_counts, output_path)
    print(f"\nSaved sample figure to: {output_path}")


if __name__ == "__main__":
    main()
