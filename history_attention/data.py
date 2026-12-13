import json

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset


DATASETS = ("Instruments", "Arts", "Games")


def load_catalog(data_root, name):
    root = data_root / name
    with (root / f"{name}.inter.json").open() as source:
        interactions = {
            user: np.asarray([int(item) for item in items], dtype=np.int64)
            for user, items in json.load(source).items()
        }

    features = []
    for suffix in ("llama-td", "ViT-L-14"):
        path = root / f"{name}.emb-{suffix}.npy"
        array = np.load(path, allow_pickle=False)
        if array.ndim != 2 or not array.size or not np.isfinite(array).all():
            raise ValueError(f"Invalid item features in {path}")
        padded = np.zeros((len(array) + 1, array.shape[1]), dtype=np.float32)
        padded[1:] = array
        features.append(torch.from_numpy(padded))

    count = len(features[0]) - 1
    if len(features[1]) != count + 1:
        raise ValueError(f"{name}: modality catalogs have different row counts")
    for user, items in interactions.items():
        if len(items) and (items.min() < 0 or items.max() >= count):
            raise ValueError(f"{name}: item ID outside feature table for user {user}")
    return interactions, features


class Prefixes(Dataset):
    """MACRec mode 0, with targets indexed in the original user sequence."""

    def __init__(self, interactions, split, max_length):
        self.users = list(interactions)
        self.sequences = list(interactions.values())
        self.max_length = max_length
        self.samples = []
        for user, items in enumerate(self.sequences):
            last = len(items) - 1
            if split == "train":
                positions = range(1, last - 1)
            elif split == "valid":
                positions = [last - 1]
            elif split == "test":
                positions = [last]
            else:
                raise ValueError(f"Unknown split: {split}")
            self.samples.extend((user, end) for end in positions if end >= 1)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        user, end = self.samples[index]
        items = self.sequences[user]
        history = items[max(0, end - self.max_length):end]
        return torch.from_numpy(history + 1), int(items[end]), user, end


def collate_prefixes(rows):
    histories, targets, users, ends = zip(*rows)
    return (
        pad_sequence(histories, batch_first=True),
        torch.tensor(targets),
        torch.tensor(users),
        torch.tensor(ends),
    )
