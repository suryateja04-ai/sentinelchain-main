"""Secure aggregation for the federated trees: the server adds the hospitals' histograms without seeing them.

Federated histogram boosting (fed_trees.py) shares two kinds of aggregates, and both are sums:
  1 bin edges     per-feature count histograms (4,096 fine bins) -> secure_federated_bin_edges
  2 tree growing  per node, per feature and bin, the sums of gradients and hessians -> HistGBDT
With secure_agg.secure_sum the server receives only masked vectors and recovers only their sum, so no
single hospital's data distribution or gradients are visible. The per-feature minimum and maximum
(two numbers per feature, needed to lay out the fine bins) are still exchanged as before.

HistGBDT is a small, self-contained histogram gradient-boosting learner (logistic loss, depth-wise
growth, L2-regularised leaves, missing values sent right) used to show, on the real binned data,
that growing trees from securely aggregated histograms gives exactly the same trees as growing them
from plainly added histograms and from the pooled data."""
from __future__ import annotations

import numpy as np

from .fed_trees import FINE_BINS, MAX_BINS, local_histogram, local_range
from .secure_agg import secure_sum


def secure_federated_bin_edges(hospital_X: list[np.ndarray], identities: dict):
    names = sorted(identities)
    ranges = [local_range(X) for X in hospital_X]
    with np.errstate(all="ignore"):
        lo = np.nanmin(np.stack([r[0] for r in ranges]), 0); hi = np.nanmax(np.stack([r[1] for r in ranges]), 0)
    lo = np.nan_to_num(lo); hi = np.nan_to_num(hi)
    local = {h: local_histogram(X, lo, hi) for h, X in zip(names, hospital_X)}
    hist, seen = secure_sum(local, identities, round_=0, base="bin-edges")
    hist = np.rint(hist).astype(np.int64)
    edges = []
    for j in range(hist.shape[0]):
        c = np.cumsum(hist[j])
        if c[-1] == 0 or hi[j] <= lo[j]:
            edges.append(np.array([], np.float64)); continue
        qs = np.searchsorted(c, np.linspace(0, c[-1], MAX_BINS + 1)[1:-1])
        edges.append(np.unique(lo[j] + (qs + 1) / FINE_BINS * (hi[j] - lo[j])))
    return edges, {"local": local, "seen_by_server": seen, "sum": hist}


def to_codes(Xb: np.ndarray) -> np.ndarray:
    """Binned matrix (NaN = missing) -> uint16 codes, missing = MAX_BINS + 1."""
    c = np.where(np.isnan(Xb), MAX_BINS + 1, Xb)
    return c.astype(np.uint16)


class HistGBDT:
    """aggregate(name, {hospital: array}) -> summed array: 'pooled', 'plain' or 'secure'."""

    def __init__(self, n_trees=10, depth=3, lr=0.3, lam=1.0, min_hess=1.0):
        self.n_trees, self.depth, self.lr, self.lam, self.min_hess = n_trees, depth, lr, lam, min_hess
        self.nb = MAX_BINS + 2

    def _hist(self, codes, node, g, h, n_nodes):
        """One hospital's histogram for all nodes of a level: (n_nodes, features, bins, 2)."""
        F = codes.shape[1]; out = np.zeros((n_nodes, F, self.nb, 2))
        act = node >= 0
        for j in range(F):
            idx = node[act] * self.nb + codes[act, j]
            out[:, j, :, 0] = np.bincount(idx, g[act], n_nodes * self.nb).reshape(n_nodes, self.nb)
            out[:, j, :, 1] = np.bincount(idx, h[act], n_nodes * self.nb).reshape(n_nodes, self.nb)
        return out

    def fit(self, parts: dict, aggregate):
        """parts: hospital -> (codes, y). The server-side logic sees only aggregated histograms."""
        self.trees = []
        F = next(iter(parts.values()))[0].shape[1]
        y_all = {k: v[1].astype(np.float64) for k, v in parts.items()}
        p0 = np.mean(np.concatenate(list(y_all.values())))
        self.base = float(np.log(p0 / (1 - p0)))
        margin = {k: np.full(len(v), self.base) for k, v in y_all.items()}
        for _ in range(self.n_trees):
            g = {k: 1 / (1 + np.exp(-margin[k])) - y_all[k] for k in parts}
            h = {k: np.maximum((g[k] + y_all[k]) * (1 - g[k] - y_all[k]), 1e-16) for k in parts}
            node = {k: np.zeros(len(y_all[k]), np.int64) for k in parts}
            tree = []                                         # per level: list of (feature, bin) or None per node
            n_nodes = 1
            for d in range(self.depth):
                H = aggregate(f"t{len(self.trees)}d{d}", {k: self._hist(parts[k][0], node[k], g[k], h[k], n_nodes) for k in parts})
                level = []
                for nd in range(n_nodes):
                    G_, H_ = H[nd, :, :, 0], H[nd, :, :, 1]
                    Gt, Ht = G_[0].sum(), H_[0].sum()
                    cg, ch = np.cumsum(G_[:, :-1], 1)[:, :-1], np.cumsum(H_[:, :-1], 1)[:, :-1]   # left = bins <= b (missing right)
                    gr, hr = Gt - cg, Ht - ch
                    gain = cg ** 2 / (ch + self.lam) + gr ** 2 / (hr + self.lam) - Gt ** 2 / (Ht + self.lam)
                    gain[(ch < self.min_hess) | (hr < self.min_hess)] = -np.inf
                    j, b = np.unravel_index(np.argmax(gain), gain.shape)
                    level.append((int(j), int(b), float(gain[j, b])) if np.isfinite(gain[j, b]) and gain[j, b] > 0 else None)
                for k in parts:
                    c = parts[k][0]; nn = node[k].copy()
                    for nd, sp in enumerate(level):
                        m = node[k] == nd
                        if sp is None:
                            nn[m] = 2 * nd
                        else:
                            nn[m] = 2 * nd + (c[m, sp[0]] > sp[1])
                    node[k] = nn
                tree.append(level); n_nodes *= 2
            # leaves: sums of g and h per leaf, aggregated the same way
            L = aggregate(f"t{len(self.trees)}leaf", {k: np.stack([np.bincount(node[k], g[k], n_nodes), np.bincount(node[k], h[k], n_nodes)], 1) for k in parts})
            leaf = -L[:, 0] / (L[:, 1] + self.lam) * self.lr
            self.trees.append((tree, leaf))
            for k in parts:
                margin[k] = margin[k] + leaf[node[k]]
        return self

    def predict_margin(self, codes):
        out = np.full(len(codes), self.base)
        for tree, leaf in self.trees:
            node = np.zeros(len(codes), np.int64)
            for level in tree:
                nn = node.copy()
                for nd, sp in enumerate(level):
                    m = node == nd
                    nn[m] = 2 * nd if sp is None else 2 * nd + (codes[m, sp[0]] > sp[1])
                node = nn
            out += leaf[node]
        return out

    def structure(self):
        return [[[None if s is None else s[:2] for s in level] for level in tree] for tree, _ in self.trees]
