import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import cross_entropy
from torch.utils.data import DataLoader, Subset

from .data import DATASETS, Prefixes, collate_prefixes, load_catalog
from .model import HistoryAttention


ROOT = Path(__file__).resolve().parents[1]


def make_loader(dataset, args, shuffle=False, limit=0):
    if 0 < limit < len(dataset):
        indices = np.random.default_rng(args.seed).choice(len(dataset), limit, replace=False)
        dataset = Subset(dataset, indices.tolist())
    return DataLoader(
        dataset, batch_size=args.batch_size, shuffle=shuffle, collate_fn=collate_prefixes,
        generator=torch.Generator().manual_seed(args.seed),
    )


def train_epoch(model, loader, optimizer, negatives, device):
    model.train()
    loss_sum = 0
    for history, target, _, _ in loader:
        history, target = history.to(device), target.to(device)
        if negatives:
            random_ids = torch.randint(model.item_count, (negatives,), device=device)
            candidates, inverse = torch.unique(
                torch.cat((target, random_ids)), return_inverse=True
            )
            labels = inverse[:len(target)]
        else:
            candidates = torch.arange(model.item_count, device=device)
            labels = target
        z, _ = model.encode(history)
        scores = model.scores(z, model.project_items(candidates + 1))
        loss = cross_entropy(scores, labels)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        loss_sum += loss.detach() * len(target)
    return (loss_sum / len(loader.dataset)).item()


@torch.no_grad()
def validation_loss(model, loader, device):
    model.eval()
    catalog = model.project_items(torch.arange(model.item_count + 1, device=device))
    candidates = tuple(features[1:] for features in catalog)
    total = 0
    for history, target, _, _ in loader:
        z, _ = model.encode(history.to(device), catalog)
        total += cross_entropy(model.scores(z, candidates), target.to(device), reduction="sum")
    return (total / len(loader.dataset)).item()


@torch.no_grad()
def export(model, dataset, args, path, device):
    model.eval()
    catalog = model.project_items(torch.arange(model.item_count + 1, device=device))
    arrays = {key: [] for key in ("z", "attention", "gate", "user_index", "target_position", "target_id")}
    for history, target, users, ends in make_loader(dataset, args):
        z, attention = model.encode(history.to(device), catalog)
        gate = model.gate(z).softmax(dim=-1)
        for key, tensor in zip(arrays, (z, attention, gate, users, ends, target)):
            arrays[key].append(tensor.cpu().numpy())
    np.savez(
        path, user_ids=np.asarray(dataset.users), modality_order=np.array(["text", "image"]),
        **{key: np.concatenate(batches) for key, batches in arrays.items()},
    )


def run(name, args, device):
    torch.manual_seed(args.seed)
    interactions, features = load_catalog(args.data_root, name)
    datasets = {
        split: Prefixes(interactions, split, args.max_length) for split in ("train", "valid", "test")
    }
    if any(not len(dataset) for dataset in datasets.values()):
        raise ValueError(f"{name}: train, valid and test must each have nonempty prefixes")
    print(f"{name}: " + ", ".join(f"{split}={len(data):,}" for split, data in datasets.items()))
    settings = dict(width=args.width, max_length=args.max_length, layers=args.layers,
                    heads=args.heads, dropout=args.dropout)
    model = HistoryAttention(features, **settings).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    train = make_loader(datasets["train"], args, shuffle=True, limit=args.train_limit)
    valid = make_loader(datasets["valid"], args, limit=args.valid_limit)
    output = args.output / name
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / "upstream.pt"
    if not args.export_only:
        best = float("inf")
        for epoch in range(1, args.epochs + 1):
            loss = train_epoch(model, train, optimizer, args.negatives, device)
            val = validation_loss(model, valid, device)
            print(f"{name} epoch {epoch}: train CE={loss:.4f}, validation catalog CE={val:.4f}")
            if val < best:
                best = val
                torch.save({"model": model.state_dict(), "settings": settings}, checkpoint)
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    model = HistoryAttention(features, **state["settings"]).to(device)
    model.load_state_dict(state["model"])
    for split in args.export_splits:
        data = Prefixes(interactions, split, state["settings"]["max_length"])
        export(model, data, args, output / f"{split}.npz", device)
        print(f"{name}: exported {len(data):,} {split} prefixes")


def main():
    parser = argparse.ArgumentParser(description="Train and export MACRec history attention.")
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, default=ROOT / "logs/history_attention")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--max-length", type=int, default=20)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--heads", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=0.002)
    parser.add_argument("--negatives", type=int, default=0,
                        help="Random candidate draws per batch; zero uses the whole catalog.")
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--valid-limit", type=int, default=0)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=2023)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--export-only", action="store_true")
    parser.add_argument("--export-splits", nargs="+", choices=["train", "valid", "test"],
                        default=["train", "valid", "test"])
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.max_length, args.width, args.layers,
           args.heads, args.threads) <= 0 or args.width % args.heads:
        parser.error("positive dimensions required and width must be divisible by heads")
    if min(args.negatives, args.train_limit, args.valid_limit) < 0:
        parser.error("sample limits must be nonnegative")
    torch.set_num_threads(args.threads)
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device={device}, seed={args.seed}")
    for name in args.datasets:
        run(name, args, torch.device(device))


if __name__ == "__main__":
    main()
