"""Inspect user-level modality weights and train-prefix clusters within one dataset."""
import argparse
from pathlib import Path

import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import silhouette_score
from threadpoolctl import threadpool_limits
import torch

from .data import DATASETS, load_catalog
from .index import load_upstream
from .plot import plt, project_pca
from .train import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--dataset", choices=DATASETS, default="Instruments")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--clusters", type=int, default=8)
    parser.add_argument("--seed", type=int, default=2023)
    args = parser.parse_args()
    torch.set_num_threads(1)
    folder = args.run / args.dataset
    with np.load(folder / "train.npz") as data:
        z, user, attention, gate = (data[key] for key in ("z", "user_index", "attention", "gate"))
        user_ids = data["user_ids"]
    user_count = np.bincount(user, minlength=len(user_ids))
    active = user_count > 0
    with threadpool_limits(limits=1):
        kmeans = MiniBatchKMeans(n_clusters=args.clusters, n_init=5, random_state=args.seed).fit(z)
        labels = kmeans.labels_
        silhouette = silhouette_score(z, labels, sample_size=min(len(z), 4000), random_state=args.seed)

    _, features = load_catalog(args.data_root, args.dataset)
    model, _ = load_upstream(folder, features, torch.device("cpu"))
    with torch.no_grad():
        center_gate = model.gate(torch.from_numpy(kmeans.cluster_centers_)).softmax(-1).numpy()

    counts = np.bincount(labels, minlength=args.clusters)
    order = np.argsort(-counts, kind="stable")
    rank = np.argsort(order)
    users_by_cluster = np.zeros((len(user_ids), args.clusters), dtype=int)
    np.add.at(users_by_cluster, (user, labels), 1)
    visited = (users_by_cluster > 0).sum(axis=1)
    spans = np.full(len(user_ids), -np.inf)
    np.maximum.at(spans, user, gate[:, 0])
    lows = np.full(len(user_ids), np.inf)
    np.minimum.at(lows, user, gate[:, 0])
    multi = user_count > 1
    user_means = [
        np.bincount(user, weights=matrix[:, 0], minlength=len(user_ids))[active] / user_count[active]
        for matrix in (attention, gate)
    ]
    print(f"Train prefixes={len(z):,}; users={active.sum():,}; users with multiple prefixes={multi.sum():,}")
    for label, values in zip(("Text attention", "Text gate"), user_means):
        print(f"{label} user mean P10/P50/P90={np.quantile(values, [.1, .5, .9]).round(3)}; "
              f"users above 0.5={(values > .5).mean():.1%}")
    if multi.any():
        print(f"Multi-prefix users with more than one cluster={(visited[multi] > 1).mean():.1%}; "
              f"median within-user gate range={np.median(spans[multi] - lows[multi]):.3f}")
    print(f"Silhouette in original z space (sample): {silhouette:.3f}")

    fig, axes = plt.subplots(2, 2, figsize=(12, 8.2), layout="constrained")
    hist, within, pca, profile = axes.ravel()
    for label, color, values in zip(
        ("Text attention", "Text gate"), ("#1565a9", "#c66821"), user_means,
    ):
        density, bins = np.histogram(values, bins=np.linspace(0, 1, 41))
        hist.stairs(100 * density / len(values), bins, label=label, color=color, linewidth=1.8)
    hist.axvline(.5, color="#777777", ls="--", lw=.8)
    hist.set(xlim=(0, 1), xlabel="Mean text weight over a user's training prefixes",
             ylabel="Users per bin (%)", title=f"User averages  |  {active.sum():,} users")
    hist.legend(frameon=False)
    span = spans[multi] - lows[multi]
    if span.size:
        edges = np.linspace(0, max(.05, span.max()), 34)
        density, bins = np.histogram(span, bins=edges)
        within.stairs(100 * density / len(span), bins, fill=True, color="#3d816b", alpha=.8)
    within.set(xlabel="Maximum minus minimum text gate within a user",
               ylabel="Users per bin (%)", title=f"Within-user variation  |  {multi.sum():,} users with 2+ prefixes")

    coords, explained = project_pca(np.concatenate((z, kmeans.cluster_centers_)))
    centers = coords[-args.clusters:]
    coords = coords[:len(z)]
    rng = np.random.default_rng(args.seed)
    sample = rng.choice(len(z), min(16000, len(z)), replace=False)
    colors = plt.get_cmap("tab10")(np.arange(args.clusters) % 10)
    pca.scatter(*coords[sample].T, c=colors[rank[labels[sample]]], s=4, alpha=.24, linewidths=0)
    for i, group in enumerate(order):
        pca.scatter(*centers[group], marker="X", color=colors[i], edgecolor="black", s=90)
        pca.annotate(f"C{i + 1}", centers[group], xytext=(5, 6), textcoords="offset points")
    pca.set(xlabel=f"PC1 ({explained[0]:.1f}%)", ylabel=f"PC2 ({explained[1]:.1f}%)",
            title=f"K-means clusters in PCA  |  silhouette {silhouette:.3f}")

    for i, group in enumerate(order):
        mask = labels == group
        lo, mid, hi = np.quantile(gate[mask, 0], [.1, .5, .9])
        profile.plot((lo, hi), (i, i), lw=2, color=colors[i])
        profile.scatter(mid, i, color=colors[i], s=40)
        profile.scatter(center_gate[group, 0], i, marker="X", color=colors[i], edgecolor="black", s=78)
        print(f"C{i + 1}: {counts[group]:,} ({mask.mean():.1%}); text gate P10/P50/P90 "
              f"{lo:.3f}/{mid:.3f}/{hi:.3f}; center gate={center_gate[group, 0]:.3f}; "
              f"mean attention={attention[mask, 0].mean():.3f}")
    profile.axvline(.5, color="#777777", ls="--", lw=.8)
    profile.set(yticks=np.arange(args.clusters),
                yticklabels=[f"C{i + 1}  ({counts[group] / len(z):.1%})" for i, group in enumerate(order)],
                xlim=(0, 1), xlabel="Text gate (dot: median, line: P10–P90, X: center gate)",
                title="Modality gate by cluster")
    profile.invert_yaxis()
    fig.suptitle(f"{args.dataset}  /  Training-prefix modality weights and clusters", fontsize=15)
    fig.savefig(folder / f"user-clusters-k{args.clusters}.png", dpi=180)


if __name__ == "__main__":
    main()
