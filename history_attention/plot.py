import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np

from .data import DATASETS


def project_pca(z):
    centered = z.astype(np.float64) - z.mean(axis=0, dtype=np.float64)
    variance, directions = np.linalg.eigh(centered.T @ centered)
    top = np.argsort(variance)[::-1][:2]
    return centered @ directions[:, top], 100 * variance[top] / max(variance.sum(), 1e-12)


def main():
    parser = argparse.ArgumentParser(description="Plot attention weights and per-dataset PCA of z.")
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--split", choices=("train", "valid", "test"), default="train")
    args = parser.parse_args()
    fig, axes = plt.subplots(
        len(args.datasets), 2, figsize=(10.6, 2.85 * len(args.datasets) + 0.6),
        squeeze=False, layout="constrained",
    )
    bins = np.linspace(0, 1, 41)
    for name, (weight_ax, embedding_ax) in zip(args.datasets, axes):
        with np.load(args.run / name / f"{args.split}.npz") as data:
            attention, z = data["attention"], data["z"]
        for i, (modality, color) in enumerate((("Text", "#1565a9"), ("Image", "#c66821"))):
            weights = attention[:, i]
            density = np.histogram(weights, bins=bins)[0] / len(weights)
            weight_ax.stairs(100 * density, bins, label=modality, color=color, linewidth=1.75)
            print(
                f"{name} {modality}: P10/P50/P90 "
                + " ".join(f"{x:.3f}" for x in np.quantile(weights, [0.1, 0.5, 0.9]))
                + f", mean {weights.mean():.3f}"
            )
        weight_ax.axvline(0.5, color="#777777", ls="--", lw=0.8)
        weight_ax.set(xlim=(0, 1), xlabel="Modality attention weight", ylabel="Prefixes per bin (%)",
                      title=f"{name}  |  {len(attention):,} prefixes")
        weight_ax.legend(frameon=False)

        coordinates, explained = project_pca(z)
        if coordinates.shape[1] == 1:
            coordinates = np.column_stack((coordinates, np.zeros(len(z))))
            explained = np.append(explained, 0)
        density = embedding_ax.hexbin(*coordinates.T, gridsize=55, mincnt=1,
                                      cmap="viridis", norm=LogNorm())
        embedding_ax.set(xlabel=f"PC1 ({explained[0]:.1f}%)", ylabel=f"PC2 ({explained[1]:.1f}%)",
                         title=f"{name}  |  Attention output z(H)")
        bar = fig.colorbar(density, ax=embedding_ax, pad=0.025)
        bar.set_label("Prefixes per hexagon")
    fig.suptitle(f"MACRec-DI  /  {args.split.capitalize()} prefix attention", fontsize=15)
    fig.savefig(args.run / f"attention-{args.split}.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
