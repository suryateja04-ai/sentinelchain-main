"""Neural architectures that are trained with federated averaging.

Each architecture is federated on its own: hospitals average weights only with other copies of
the same architecture. Every hospital starts from identical initial weights (fixed seed).

Default federated set (Phase-II design):
  mb_tcn       multi-branch temporal convolutional network
  cnn_rnn      convolutional feature extractor followed by a GRU
  event_lstm   heterogeneous event aggregation: vitals as an LSTM sequence, sparse labs as
               event features (last value, hours since measured, number of measurements)
  lstm         recurrent baseline, also the feature extractor for the LSTM deep-feature model
  transformer  self-attention encoder over the 16 hours

Also available: logistic_regression, gru, temporal_cnn (the Phase-I models).
The layer sizes are this module's defaults.
"""
from __future__ import annotations

import torch
from torch import nn

from .config import FLAT, N_FEATURES, WINDOW

VITALS = slice(0, 8)
LABS = slice(8, 34)
DEMO = slice(34, 39)


class LogisticRegression(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(FLAT, 1)

    def forward(self, x):                      # x: (batch, 16, 39)
        return self.linear(x.flatten(1)).squeeze(1)


class Recurrent(nn.Module):
    def __init__(self, cell: str, hidden: int = 64, layers: int = 1, dropout: float = 0.0):
        super().__init__()
        rnn = {"lstm": nn.LSTM, "gru": nn.GRU}[cell]
        self.rnn = rnn(N_FEATURES, hidden, layers, batch_first=True,
                       dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Linear(hidden, 1)

    def features(self, x):
        out, _ = self.rnn(x)
        return out[:, -1]

    def forward(self, x):
        return self.head(self.features(x)).squeeze(1)


class CausalBlock(nn.Module):
    def __init__(self, c_in, c_out, kernel, dilation):
        super().__init__()
        self.pad = (kernel - 1) * dilation
        self.conv = nn.Conv1d(c_in, c_out, kernel, dilation=dilation)
        self.skip = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else nn.Identity()
        self.act = nn.ReLU()

    def forward(self, x):                      # x: (batch, channels, time)
        y = self.conv(nn.functional.pad(x, (self.pad, 0)))   # pad on the left only: causal
        return self.act(y + self.skip(x))


class TemporalCNN(nn.Module):
    def __init__(self, channels: int = 64, kernel: int = 3, dilations=(1, 2, 4)):
        super().__init__()
        blocks, c = [], N_FEATURES
        for d in dilations:
            blocks.append(CausalBlock(c, channels, kernel, d))
            c = channels
        self.net = nn.Sequential(*blocks)
        self.head = nn.Linear(channels, 1)

    def forward(self, x):
        h = self.net(x.transpose(1, 2))
        return self.head(h[:, :, -1]).squeeze(1)


class MultiBranchTCN(nn.Module):
    """Parallel causal TCN branches with different kernel sizes see short and long patterns;
    their last-hour features are concatenated."""

    def __init__(self, kernels=(2, 3, 5), channels: int = 32, dilations=(1, 2, 4)):
        super().__init__()
        self.branches = nn.ModuleList()
        for k in kernels:
            blocks, c = [], N_FEATURES
            for d in dilations:
                blocks.append(CausalBlock(c, channels, k, d))
                c = channels
            self.branches.append(nn.Sequential(*blocks))
        self.head = nn.Sequential(nn.Linear(channels * len(kernels), 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, x):
        z = x.transpose(1, 2)
        h = torch.cat([b(z)[:, :, -1] for b in self.branches], 1)
        return self.head(h).squeeze(1)


class CNNRNN(nn.Module):
    """1-D convolutions extract local temporal features; a GRU reads them in order."""

    def __init__(self, channels: int = 64, hidden: int = 64):
        super().__init__()
        self.conv = nn.Sequential(CausalBlock(N_FEATURES, channels, 3, 1), CausalBlock(channels, channels, 3, 2))
        self.rnn = nn.GRU(channels, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        h = self.conv(x.transpose(1, 2)).transpose(1, 2)
        out, _ = self.rnn(h)
        return self.head(out[:, -1]).squeeze(1)


class EventLSTM(nn.Module):
    """Heterogeneous event aggregation.

    Vital signs are dense, so they are read as a sequence (values and observed flags) by an
    LSTM. Laboratory values are sparse events, so each lab is summarised by its last measured
    value, the hours since it was measured and how often it was measured in the window.
    Demographics come from the last hour. Input: (batch, 16, 78) = values + observed mask.
    """
    uses_mask = True

    def __init__(self, hidden: int = 64):
        super().__init__()
        self.rnn = nn.LSTM(16, hidden, batch_first=True)
        n_labs = LABS.stop - LABS.start
        self.head = nn.Sequential(nn.Linear(hidden + 3 * n_labs + 5, 64), nn.ReLU(), nn.Dropout(0.1),
                                  nn.Linear(64, 1))

    def forward(self, x):
        v, m = x[:, :, :N_FEATURES], x[:, :, N_FEATURES:]
        out, _ = self.rnn(torch.cat([v[:, :, VITALS], m[:, :, VITALS]], 2))
        lab_v, lab_m = v[:, :, LABS], m[:, :, LABS]
        hours = torch.arange(1, WINDOW + 1, device=x.device, dtype=x.dtype).view(1, -1, 1)
        last = (lab_m * hours).amax(1)                                   # 0 if never measured
        has = last > 0
        idx = (last.long() - 1).clamp(min=0).unsqueeze(1)
        last_val = torch.where(has, lab_v.gather(1, idx).squeeze(1), lab_v[:, -1])
        since = torch.where(has, (WINDOW - last) / WINDOW, torch.ones_like(last))
        count = lab_m.sum(1) / WINDOW
        z = torch.cat([out[:, -1], last_val, since, count, v[:, -1, DEMO]], 1)
        return self.head(z).squeeze(1)


class TransformerModel(nn.Module):
    """Self-attention over the 16 hours with learned position embeddings."""

    def __init__(self, d_model: int = 64, heads: int = 4, layers: int = 2):
        super().__init__()
        self.proj = nn.Linear(N_FEATURES, d_model)
        self.pos = nn.Parameter(torch.randn(1, WINDOW, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(d_model, heads, 2 * d_model, dropout=0.1, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.head = nn.Linear(d_model, 1)

    def forward(self, x):
        h = self.encoder(self.proj(x) + self.pos)
        return self.head(h.mean(1)).squeeze(1)


NEURAL = {
    "mb_tcn": MultiBranchTCN,
    "cnn_rnn": CNNRNN,
    "event_lstm": EventLSTM,
    "lstm": lambda: Recurrent("lstm"),
    "transformer": TransformerModel,
    # Phase-I models, still available
    "logistic_regression": LogisticRegression,
    "gru": lambda: Recurrent("gru"),
    "temporal_cnn": TemporalCNN,
}
DEFAULT_NEURAL = ["mb_tcn", "cnn_rnn", "event_lstm", "lstm", "transformer"]


def build(name: str) -> nn.Module:
    torch.manual_seed(42)                      # every hospital starts from the same weights
    return NEURAL[name]()


def uses_mask(model) -> bool:
    return bool(getattr(model, "uses_mask", False))
