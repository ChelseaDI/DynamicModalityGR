from math import sqrt

import torch
from torch import nn
from torch.nn import functional as F


class SASRec(nn.Module):
    def __init__(self, width, max_length, layers, heads, dropout):
        super().__init__()
        self.position = nn.Embedding(max_length, width)
        self.dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            nn.TransformerEncoderLayer(
                width, heads, 4 * width, dropout, activation="gelu",
                batch_first=True, norm_first=True,
            )
            for _ in range(layers)
        )
        self.norm = nn.LayerNorm(width)
        self.register_buffer(
            "causal_mask", torch.ones(max_length, max_length, dtype=torch.bool).triu(1),
            persistent=False,
        )

    def forward(self, features, history):
        length = history.size(1)
        padding = history.eq(0)
        positions = torch.arange(length, device=history.device)
        hidden = self.dropout(features + self.position(positions))
        for block in self.blocks:
            hidden = block(
                hidden, src_mask=self.causal_mask[:length, :length],
                src_key_padding_mask=padding,
            )
        last = (~padding).sum(dim=1) - 1
        return self.norm(hidden[torch.arange(len(history), device=history.device), last])


class HistoryAttention(nn.Module):
    def __init__(self, features, width=32, max_length=20, layers=2, heads=2, dropout=0.1):
        super().__init__()
        text, image = features
        self.register_buffer("text", text, persistent=False)
        self.register_buffer("image", image, persistent=False)
        self.item = nn.Embedding(len(text), width, padding_idx=0)
        self.text_projection = nn.Linear(text.size(1), width)
        self.image_projection = nn.Linear(image.size(1), width)
        self.encoders = nn.ModuleList(
            SASRec(width, max_length, layers, heads, dropout) for _ in range(3)
        )
        self.query = nn.Linear(width, width)
        self.key = nn.Linear(width, width)
        self.value = nn.Linear(width, width)
        self.gate = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, 2))
        self.predictor = nn.Linear(width, width)
        self.scale = sqrt(width)

    @property
    def item_count(self):
        return self.item.num_embeddings - 1

    def project_items(self, ids):
        return (
            F.normalize(self.text_projection(self.text[ids]), dim=-1),
            F.normalize(self.image_projection(self.image[ids]), dim=-1),
        )

    def encode(self, history, catalog=None):
        if catalog is None:
            ids, inverse = torch.unique(history, return_inverse=True)
            text, image = (features[inverse] for features in self.project_items(ids))
        else:
            text, image = (features[history] for features in catalog)
        h_id = self.encoders[0](self.item(history) * self.scale, history)
        h_text = self.encoders[1](text * self.scale, history)
        h_image = self.encoders[2](image * self.scale, history)
        tokens = torch.stack((h_text, h_image), dim=1)
        scores = (self.query(h_id).unsqueeze(1) * self.key(tokens)).sum(-1) / self.scale
        attention = scores.softmax(dim=-1)
        z = (attention.unsqueeze(-1) * self.value(tokens)).sum(dim=1)
        return z, attention

    def scores(self, z, projected_candidates):
        query = self.predictor(z)
        gates = self.gate(z).softmax(dim=-1)
        text, image = projected_candidates
        return (
            gates[:, :1] * (query @ text.T)
            + gates[:, 1:] * (query @ image.T)
        )
