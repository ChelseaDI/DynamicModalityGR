import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from transformers import T5Config, T5ForConditionalGeneration

from generation_trie import Trie

from .data import DATASETS, Prefixes, collate_prefixes, load_catalog
from .index import SID_FORMAT, load_upstream, route
from .train import ROOT


PAD, EOS = 0, 1


class ConditionalSID:
    def __init__(self, path, device):
        with np.load(path) as index:
            if int(index.get("sid_format", 0)) != SID_FORMAT:
                raise ValueError("Rebuild conditional_index.npz with history_attention.index")
            self.centers = torch.from_numpy(index["centers"]).to(device)
            self.sids = torch.from_numpy(index["sids"]).to(device)
        self.cluster_offset = int(self.sids.max().item()) + 1
        self.vocab_size = self.cluster_offset + len(self.centers)
        self.reverse = {}
        representatives = np.zeros(self.sids.shape[:2], dtype=bool)
        for cluster, group in enumerate(self.sids.tolist()):
            for item, sid in enumerate(group):
                sid = tuple(sid)
                representatives[cluster, item] = sid not in self.reverse
                if self.reverse.setdefault(sid, item) != item:
                    raise ValueError("A global SID refers to multiple items")
        self.representatives = torch.from_numpy(representatives).to(device)
        self.trie = Trie([[PAD, *sid, EOS] for sid in self.reverse])

    def item_codes(self, items, clusters, augmentation_probability=0.0):
        codes = self.sids[clusters, items]
        if augmentation_probability == 0 or self.sids.size(0) == 1:
            return codes
        candidates = self.sids[:, items]
        eligible = self.representatives[:, items] & candidates.ne(codes).any(dim=-1)
        priorities = torch.rand(eligible.shape, device=items.device).masked_fill(~eligible, -1)
        alternative_cluster = priorities.argmax(dim=0)
        replace = eligible.any(dim=0) & (
            torch.rand(items.shape, device=items.device) < augmentation_probability
        )
        return torch.where(replace.unsqueeze(-1), self.sids[alternative_cluster, items], codes)

    def inputs(self, history, clusters, augmentation_probability=0.0):
        mask = history.ne(PAD)
        codes = self.item_codes((history - 1).clamp_min(0), clusters[:, None],
                                augmentation_probability)
        codes = codes.masked_fill(~mask.unsqueeze(-1), PAD).flatten(1)
        cluster_token = (clusters + self.cluster_offset).unsqueeze(1)
        input_ids = torch.cat((cluster_token, codes, torch.zeros_like(cluster_token)), dim=1)
        end = 1 + mask.sum(dim=1, keepdim=True) * self.sids.size(-1)
        input_ids.scatter_(1, end, EOS)
        return {"input_ids": input_ids, "attention_mask": input_ids.ne(PAD)}

    def labels(self, targets, clusters, augmentation_probability=0.0):
        codes = self.item_codes(targets, clusters, augmentation_probability)
        return torch.cat((codes, torch.full_like(codes[:, :1], EOS)), dim=1)

    def rank_paths(self, paths, scores, top_k):
        """Sum distinct complete SID path probabilities by original item ID."""
        best_path_scores = {}
        sid_length = self.sids.size(-1)
        for path, score in zip(paths, scores):
            if not np.isfinite(score) or len(path) <= sid_length + 1:
                continue
            if path[0] != PAD or path[sid_length + 1] != EOS:
                continue
            sid = tuple(path[1:sid_length + 1])
            if sid in self.reverse:
                best_path_scores[sid] = max(score, best_path_scores.get(sid, -np.inf))
        item_scores = {}
        for sid, score in best_path_scores.items():
            item = self.reverse[sid]
            item_scores[item] = np.logaddexp(item_scores.get(item, -np.inf), score)
        return sorted(item_scores.items(), key=lambda entry: (-entry[1], entry[0]))[:top_k]

    @torch.no_grad()
    def generate(self, model, history, clusters, top_k, beams, return_log_probs=False):
        def allowed(_batch_id, prefix):
            # Invalid beams can survive with -inf score when fewer legal paths remain.
            return self.trie.get(prefix.tolist()) or [EOS]

        beams = min(beams, len(self.reverse))
        generated = model.generate(
            **self.inputs(history, clusters), prefix_allowed_tokens_fn=allowed,
            max_new_tokens=self.sids.size(-1) + 1, num_beams=beams,
            num_return_sequences=beams, length_penalty=0.0, renormalize_logits=False,
            return_dict_in_generate=True, output_scores=True, output_logits=beams == 1,
        )
        if beams == 1:
            logits = torch.stack(generated.logits, dim=1).float().log_softmax(dim=-1)
            tokens = generated.sequences[:, 1:].unsqueeze(-1)
            scores = logits.gather(-1, tokens).squeeze(-1).sum(dim=1).tolist()
        else:
            scores = generated.sequences_scores.tolist()
        paths = generated.sequences.tolist()
        ranked = [
            self.rank_paths(paths[start:start + beams], scores[start:start + beams], top_k)
            for start in range(0, len(paths), beams)
        ]
        if return_log_probs:
            return ranked
        return [[item for item, _ in row] for row in ranked]


class Router:
    def __init__(self, upstream, index):
        self.upstream = upstream
        self.index = index
        with torch.no_grad():
            self.catalog = upstream.project_items(
                torch.arange(upstream.item_count + 1, device=index.centers.device)
            )

    @torch.no_grad()
    def __call__(self, history):
        z, _ = self.upstream.encode(history, self.catalog)
        return route(z, self.index.centers)


def batches(data, args, split):
    if args.limit and len(data) > args.limit:
        subset = np.random.default_rng(args.seed).choice(len(data), args.limit, replace=False)
        data = Subset(data, subset.tolist())
    return DataLoader(
        data, batch_size=args.batch_size, shuffle=split == "train",
        collate_fn=collate_prefixes,
        generator=torch.Generator().manual_seed(args.seed),
    )


def run_epoch(model, index, router, loader, device, optimizer=None, augmentation_probability=0.0):
    model.train(optimizer is not None)
    total = 0
    with torch.set_grad_enabled(optimizer is not None):
        for history, target, _, _ in loader:
            history, target = history.to(device), target.to(device)
            clusters = router(history)
            loss = model(
                **index.inputs(history, clusters, augmentation_probability),
                labels=index.labels(target, clusters, augmentation_probability),
            ).loss
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            total += loss.detach() * len(target)
    return (total / len(loader.dataset)).item()


@torch.no_grad()
def evaluate(model, index, router, loader, args, device):
    model.eval()
    hits, dcg = 0, 0.0
    for history, targets, _, _ in loader:
        history = history.to(device)
        predictions = index.generate(model, history, router(history), args.top_k, args.beams)
        for ranked, target in zip(predictions, targets.tolist()):
            if target in ranked:
                hits += 1
                dcg += 1.0 / np.log2(ranked.index(target) + 2)
    size = len(loader.dataset)
    print(f"Test prefixes={size:,}, Recall@{args.top_k}={hits / size:.6f}, "
          f"NDCG@{args.top_k}={dcg / size:.6f}")


def main():
    parser = argparse.ArgumentParser(description="Train a routed SID T5 and merge alias beam probabilities.")
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--limit", type=int, default=0, help="Optional prefix limit per split.")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--beams", type=int, default=20)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=2023)
    parser.add_argument("--augmentation-probability", type=float, default=0.7,
                        help="Training-only probability per history or target item of using another SID.")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.augmentation_probability <= 1:
        parser.error("augmentation probability must be in [0, 1]")
    if min(args.epochs, args.batch_size, args.threads, args.top_k, args.layers) < 1:
        parser.error("training and generation sizes must be positive")
    if args.width < 4 or args.width % 4 or args.beams < args.top_k or args.limit < 0:
        parser.error("width must be divisible by four, beams must cover top-k and limit must be nonnegative")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    run = args.run / args.dataset
    interactions, features = load_catalog(args.data_root, args.dataset)
    upstream, max_length = load_upstream(run, features, device)
    index = ConditionalSID(run / "conditional_index.npz", device)
    if index.sids.size(1) != upstream.item_count:
        raise ValueError("SID index and upstream catalog sizes differ")
    if args.top_k > upstream.item_count:
        parser.error("top-k cannot exceed the item catalog size")
    router = Router(upstream, index)
    splits = {split: Prefixes(interactions, split, max_length) for split in ("train", "valid", "test")}
    if any(not len(data) for data in splits.values()):
        raise ValueError("T5 requires nonempty train, valid and test prefixes")
    loaders = {split: batches(data, args, split) for split, data in splits.items()}
    checkpoint = run / "conditional_t5"
    if not args.evaluate_only:
        config = T5Config(
            vocab_size=index.vocab_size, d_model=args.width, d_kv=args.width // 4,
            d_ff=4 * args.width, num_layers=args.layers, num_heads=4,
            pad_token_id=PAD, eos_token_id=EOS, decoder_start_token_id=PAD,
            conditional_sid_format=SID_FORMAT,
            augmentation_probability=args.augmentation_probability,
        )
        model = T5ForConditionalGeneration(config).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
        best = float("inf")
        for epoch in range(args.epochs):
            train_ce = run_epoch(model, index, router, loaders["train"], device, optimizer,
                                 args.augmentation_probability)
            valid_ce = run_epoch(model, index, router, loaders["valid"], device)
            print(f"T5 epoch {epoch + 1}: train CE={train_ce:.4f}, valid CE={valid_ce:.4f}")
            if valid_ce < best:
                best = valid_ce
                model.save_pretrained(checkpoint)
    model = T5ForConditionalGeneration.from_pretrained(checkpoint).to(device)
    if (model.config.vocab_size != index.vocab_size
            or getattr(model.config, "conditional_sid_format", None) != SID_FORMAT):
        raise ValueError("Retrain T5 with the current conditional SID index")
    evaluate(model, index, router, loaders["test"], args, device)


if __name__ == "__main__":
    main()
