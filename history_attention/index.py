import argparse
from pathlib import Path

import numpy as np
import torch
from sklearn.cluster import MiniBatchKMeans
from threadpoolctl import threadpool_limits
from torch import nn
from torch.nn.functional import mse_loss
from torch.utils.data import DataLoader

from cross_index.models.rq import ResidualVectorQuantizer

from .data import DATASETS, load_catalog
from .model import HistoryAttention
from .train import ROOT

SID_FORMAT = 2


class SharedRQVAE(nn.Module):
    def __init__(self, input_width, codes, levels):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(input_width, 128), nn.GELU(), nn.Linear(128, 32))
        self.rq = ResidualVectorQuantizer(
            [codes] * levels, 32, [0.0] * levels, kmeans_init=True, kmeans_iters=20,
        )
        self.decoder = nn.Sequential(nn.Linear(32, 128), nn.GELU(), nn.Linear(128, input_width))

    def forward(self, features):
        quantized, loss, indices, _ = self.rq(self.encoder(features), use_sk=False)
        return self.decoder(quantized), loss, indices


def load_upstream(run, features, device):
    state = torch.load(run / "upstream.pt", map_location=device, weights_only=True)
    model = HistoryAttention(features, **state["settings"]).to(device)
    model.load_state_dict(state["model"])
    return model.eval().requires_grad_(False), state["settings"]["max_length"]


def route(z, centers):
    return torch.cdist(z, centers).argmin(dim=1)


def catalog_codes(indices, codes):
    """Globally disambiguate items sharing a prefix and reuse identical item aliases."""
    clusters, items, levels = indices.shape
    result = np.empty((clusters, items, levels + 1), dtype=np.int64)
    result[:, :, :levels] = indices + 2 + np.arange(levels) * codes
    collision_start = 2 + levels * codes
    owners = {}
    for group in result:
        for item, sid in enumerate(group):
            prefix = tuple(sid[:-1])
            by_item = owners.setdefault(prefix, {})
            sid[-1] = by_item.setdefault(item, collision_start + len(by_item))
    return result


def build(args):
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    run = args.run / args.dataset
    _, features = load_catalog(args.data_root, args.dataset)
    upstream, _ = load_upstream(run, features, device)
    del features
    with np.load(run / "train.npz") as data:
        z = data["z"]
    if len(z) < args.clusters:
        raise ValueError("The number of training prefixes must cover all clusters")
    with threadpool_limits(limits=args.threads):
        cluster = MiniBatchKMeans(n_clusters=args.clusters, random_state=args.seed, n_init=5)
        centers = torch.from_numpy(cluster.fit(z).cluster_centers_).to(device)
    with torch.no_grad():
        weights = upstream.gate(centers).softmax(dim=-1)
        text, image = upstream.project_items(torch.arange(1, upstream.item_count + 1, device=device))
        fused = torch.cat(
            (weights[:, :1, None] * text, weights[:, 1:, None] * image), dim=-1,
        ).flatten(0, 1)
    model = SharedRQVAE(fused.size(-1), args.codes, args.levels).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    batch_size = min(args.batch_size, len(fused))
    if batch_size < args.codes:
        raise ValueError("RQ-VAE initialization requires at least one batch of codebook size")
    loader = DataLoader(fused, batch_size=batch_size, shuffle=True)
    with threadpool_limits(limits=args.threads):
        for epoch in range(args.epochs):
            total = 0
            for batch in loader:
                reconstructed, quantization, _ = model(batch)
                loss = mse_loss(reconstructed, batch) + quantization
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                total += loss.detach() * len(batch)
            print(f"RQ-VAE epoch {epoch + 1}: loss={(total / len(fused)).item():.6f}")
    model.eval()
    with torch.no_grad():
        indices = torch.cat([
            model.rq(model.encoder(batch), use_sk=False)[2].cpu()
            for batch in fused.split(batch_size)
        ]).numpy()
    sids = catalog_codes(indices.reshape(args.clusters, upstream.item_count, args.levels), args.codes)
    np.savez(run / "conditional_index.npz", sid_format=SID_FORMAT, centers=centers.cpu().numpy(),
             gates=weights.cpu().numpy(), sids=sids)
    torch.save(model.state_dict(), run / "shared_rqvae.pt")
    if len(sids) > 1:
        changed = (sids[:, :, :-1] != sids[:1, :, :-1]).any(axis=(0, 2)).mean()
        first_changed = (sids[:, :, 0] != sids[:1, :, 0]).any(axis=0).mean()
        print(f"Items with SID code changes across clusters: {changed:.2%}; first code: {first_changed:.2%}")


def main():
    parser = argparse.ArgumentParser(description="Fit train-only routing centers and shared RQ-VAE.")
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--clusters", type=int, default=8)
    parser.add_argument("--codes", type=int, default=256)
    parser.add_argument("--levels", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=2023)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if min(args.clusters, args.codes, args.levels, args.epochs, args.batch_size, args.threads) < 1:
        parser.error("cluster, quantizer, and training dimensions must be positive")
    torch.set_num_threads(args.threads)
    build(args)


if __name__ == "__main__":
    main()
