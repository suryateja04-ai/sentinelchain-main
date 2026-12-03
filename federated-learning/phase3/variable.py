"""Phase-III Step 3: predictions from ICU hour 1 (no 16-hour waiting period).

Windows end at EVERY row (from the first ICU hour). Hours before the first record are padding:
values 0, measured-flags 0, time-in-ICU 0 and an explicit padding flag 1, so padding is never
confused with a value that was not measured. Inputs per hour: 39 values + 39 measured flags +
time in ICU + padding flag = 80 channels. Only rows up to the window's end are used (causal).

Models (registered in fedsepsis.models.NEURAL so the federated server trains them unchanged):
  event_lstm_w<W>   Event-Aggregation LSTM with masked recurrence: the real hours are moved to
                    the front and packed, so the LSTM never reads padding
  transformer_w<W>  Transformer with an attention padding mask and a masked mean
Tree models use the causal history features at every row plus the number of hours available."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

from fedsepsis import models as M
from fedsepsis.config import FEATURES
from fedsepsis.data import missingness, split_patients
from fedsepsis.features import forward_fill, history_features, iculos_channel
from fedsepsis.unit import HospitalUnit

NF = len(FEATURES)
N_IN_VAR = 2 * NF + 2
VITALS, LABS, DEMO = slice(0, 8), slice(8, 34), slice(34, 39)


class VarWindowSet:
    """Windows of `window` hours ending at every row from `start` (0 = first ICU hour)."""

    def __init__(self, patients, window: int = 16, start: int = 0):
        self.patients, self.W = patients, window
        rows, labels = [], []
        for p, pat in enumerate(patients):
            ends = np.arange(start, len(pat.y))
            rows.append(np.stack([np.full(len(ends), p), ends], 1))
            labels.append(pat.y[ends])
        self.index = np.concatenate(rows).astype(int) if rows else np.zeros((0, 2), int)
        self.labels = np.concatenate(labels).astype(np.float32) if labels else np.zeros(0, np.float32)
        self.start = start

    def __len__(self):
        return len(self.index)

    @property
    def n_patients_with_window(self):
        return len(np.unique(self.index[:, 0])) if len(self.index) else 0

    def prepare(self, prep) -> None:
        W = self.W
        vals, obs, icu, pad = [], [], [], []
        for pat in self.patients:
            T = len(pat.y)
            vals += [np.zeros((W - 1, NF), np.float32), prep.transform(forward_fill(pat.x))]
            obs += [np.zeros((W - 1, NF), np.float32), (~np.isnan(pat.x)).astype(np.float32)]
            icu += [np.zeros(W - 1, np.float32), iculos_channel(pat.iculos)]
            pad += [np.ones(W - 1, np.float32), np.zeros(T, np.float32)]
        self._vals, self._obs = np.concatenate(vals), np.concatenate(obs)
        self._icu, self._pad = np.concatenate(icu)[:, None], np.concatenate(pad)[:, None]
        offsets = np.cumsum([0] + [len(p.y) + W - 1 for p in self.patients])[:-1]
        self._start = offsets[self.index[:, 0]] + self.index[:, 1]        # padded row of (end - W + 1)

    def batch(self, ids: np.ndarray) -> np.ndarray:
        rows = self._start[ids][:, None] + np.arange(self.W)
        return np.concatenate([self._vals[rows], self._obs[rows], self._icu[rows], self._pad[rows]], 2)

    def features(self, ids=None) -> np.ndarray:
        if getattr(self, "_feat", None) is None:
            parts = []
            for p, pat in enumerate(self.patients):
                ends = self.index[self.index[:, 0] == p, 1]
                if len(ends):
                    f, names = history_features(pat.x, pat.iculos)
                    parts.append(np.concatenate([f[ends], (ends + 1)[:, None].astype(np.float32)], 1))
                    self.feature_names = names + ["hours_available"]
            self._feat = np.concatenate(parts) if parts else np.zeros((0, 1), np.float32)
        return self._feat if ids is None else self._feat[ids]

    def row_weights(self):
        """Number of windows each row belongs to (for the federated median/mean)."""
        for pat in self.patients:
            T = len(pat.y); t = np.arange(T)
            w = np.minimum(t + self.W - 1, T - 1) - np.maximum(t, self.start) + 1
            yield forward_fill(pat.x), np.clip(w, 0, None).astype(np.float64)

    def summary(self) -> dict:
        pos = int(self.labels.sum())
        return {"patients": len(self.patients), "patients_with_window": self.n_patients_with_window,
                "windows": len(self), "positive_windows": pos, "positive_rate": round(pos / max(len(self), 1), 5)}


class VarUnit(HospitalUnit):
    """A hospital unit whose windows start at ICU hour 1."""

    def __init__(self, hid, name, patients, window=16, split=None):
        self.id, self.name = hid, name
        self.train_p, self.val_p, self.test_p = split or split_patients(patients)
        self.train, self.val, self.test = (VarWindowSet(self.train_p, window), VarWindowSet(self.val_p, window),
                                           VarWindowSet(self.test_p, window))
        self.missing = missingness(self.train_p)


def _shift_real_first(seq, n_pad):
    """Move each sequence's real hours to the front (padding to the back) for packing."""
    W = seq.size(1)
    idx = (torch.arange(W, device=seq.device)[None, :] + n_pad[:, None]).clamp(max=W - 1)
    return seq.gather(1, idx[:, :, None].expand(-1, -1, seq.size(2)))


class EventLSTMVar(nn.Module):
    def __init__(self, W: int, hidden: int = 64):
        super().__init__()
        self.W = W
        self.rnn = nn.LSTM(16, hidden, batch_first=True)
        n_labs = LABS.stop - LABS.start
        self.head = nn.Sequential(nn.Linear(hidden + 3 * n_labs + 6 + 1, 64), nn.ReLU(), nn.Dropout(0.1), nn.Linear(64, 1))

    def forward(self, x):
        v, m = x[:, :, :NF], x[:, :, NF:2 * NF]
        icu, pad = x[:, :, 2 * NF], x[:, :, 2 * NF + 1]
        n_pad = pad.sum(1).round().long()
        lengths = (self.W - n_pad).clamp(min=1)
        seq = _shift_real_first(torch.cat([v[:, :, VITALS], m[:, :, VITALS]], 2), n_pad)
        _, (h, _) = self.rnn(pack_padded_sequence(seq, lengths.cpu(), batch_first=True, enforce_sorted=False))
        lab_v, lab_m = v[:, :, LABS], m[:, :, LABS] * (1 - pad)[:, :, None]      # padding is never "measured"
        hours = torch.arange(1, self.W + 1, device=x.device, dtype=x.dtype).view(1, -1, 1)
        last = (lab_m * hours).amax(1)
        has = last > 0
        idx = (last.long() - 1).clamp(min=0, max=self.W - 1).unsqueeze(1)
        last_val = torch.where(has, lab_v.gather(1, idx).squeeze(1), lab_v[:, -1])
        since = torch.where(has, (self.W - last) / self.W, torch.ones_like(last))
        count = lab_m.sum(1) / self.W
        z = torch.cat([h[-1], last_val, since, count, v[:, -1, DEMO], icu[:, -1:], (n_pad.float() / self.W)[:, None]], 1)
        return self.head(z).squeeze(1)


class TransformerVar(nn.Module):
    def __init__(self, W: int, d_model: int = 64, heads: int = 4, layers: int = 2):
        super().__init__()
        self.proj = nn.Linear(2 * NF + 1, d_model)
        self.pos = nn.Parameter(torch.randn(1, W, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(d_model, heads, 2 * d_model, dropout=0.1, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.head = nn.Linear(d_model, 1)

    def forward(self, x):
        mask = x[:, :, 2 * NF + 1] > 0.5                       # True = padding, ignored by attention
        h = self.encoder(self.proj(x[:, :, :2 * NF + 1]) + self.pos, src_key_padding_mask=mask)
        keep = (~mask).float().unsqueeze(2)
        return self.head((h * keep).sum(1) / keep.sum(1).clamp(min=1)).squeeze(1)


def register(windows=(4, 8, 12, 16, 24, 48)):
    for W in windows:
        M.NEURAL[f"event_lstm_w{W}"] = (lambda W=W: EventLSTMVar(W))
        M.NEURAL[f"transformer_w{W}"] = (lambda W=W: TransformerVar(W))


register()
