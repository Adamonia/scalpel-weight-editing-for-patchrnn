"""A small text classifier: word embeddings, one Transformer encoder layer with one head, a linear head."""
import torch
import torch.nn as nn


class TinyText(nn.Module):
    def __init__(self, vocab=2000, d=32, heads=1, classes=2, max_len=21):
        super().__init__()
        self.embed = nn.Embedding(vocab, d)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.pos = nn.Parameter(torch.zeros(1, max_len, d))
        self.encoder = nn.TransformerEncoderLayer(d, heads, 64, dropout=0.0, batch_first=True)
        self.head = nn.Linear(d, classes)

    def forward(self, tokens):
        x = self.embed(tokens)
        x = torch.cat([self.cls.expand(len(x), -1, -1), x], 1) + self.pos[:, :x.shape[1] + 1]
        return self.head(self.encoder(x)[:, 0])
