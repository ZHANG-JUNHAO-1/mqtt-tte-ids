"""Teacher and student networks."""
import torch
import torch.nn as nn


class MLPStudent(nn.Module):
    """Tiny MLP student intended for MCU / gateway deployment."""
    def __init__(self, n_in, n_cls, hidden=(64, 32)):
        super().__init__()
        layers, d = [], n_in
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        layers.append(nn.Linear(d, n_cls))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class CNN1DStudent(nn.Module):
    """The 1D-CNN student from the capstone thesis (kept as a reference baseline)."""
    def __init__(self, n_in, n_cls, c1=32, c2=64, k=3, fc=64, dropout=0.2):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(1, c1, k, padding=k // 2), nn.BatchNorm1d(c1), nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(c1, c2, k, padding=k // 2), nn.BatchNorm1d(c2), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1))
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout),
                                  nn.Linear(c2, fc), nn.ReLU(), nn.Dropout(dropout),
                                  nn.Linear(fc, n_cls))

    def forward(self, x):
        return self.head(self.features(x.unsqueeze(1)))


class FTTransformer(nn.Module):
    """Feature-tokenizer Transformer teacher (per-feature linear embedding + CLS token)."""
    def __init__(self, n_in, n_cls, d=64, heads=4, layers=3, ff=128, dropout=0.1):
        super().__init__()
        self.w = nn.Parameter(torch.randn(n_in, d) * 0.02)
        self.b = nn.Parameter(torch.zeros(n_in, d))
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        layer = nn.TransformerEncoderLayer(d, heads, ff, dropout, batch_first=True,
                                           activation="gelu", norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, n_cls))

    def forward(self, x):
        tok = x.unsqueeze(-1) * self.w + self.b             # (B, F, d)
        tok = torch.cat([self.cls.expand(len(x), -1, -1), tok], 1)
        return self.head(self.enc(tok)[:, 0])


def n_params(m):
    return sum(p.numel() for p in m.parameters())
