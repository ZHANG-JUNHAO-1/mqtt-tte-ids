"""Training-only thresholds. All encoders use strict greater-than thermometer bits."""
import numpy as np


def thresholds(X, method, k, seed, teacher=None):
    """Independent quantiles see no teacher, labels, validation or test arrays."""
    if method == "independent":
        budget = {j: k for j in range(X.shape[1])}
    elif method in ("random", "uniform", "quantile"):
        budget = {j: len(t) for j, t in sorted(teacher.items())}
    else:
        raise ValueError(method)
    out = {}
    for j, count in budget.items():
        x = X[:, j].astype(np.float64)
        lo, hi = x.min(), x.max()
        frac = np.arange(1, count + 1) / (count + 1)
        if method == "random":
            rng = np.random.default_rng([seed, j, k, 1701])
            cuts = np.sort(rng.uniform(lo, hi, count))
        elif method == "uniform":
            cuts = lo + (hi - lo) * frac
        else:
            cuts = np.quantile(x, frac, method="linear")
        if method == "independent":
            # Keep a single copy of each nonconstant split on the training partition.
            ranks, index = np.unique(np.searchsorted(np.sort(x), cuts, side="right"),
                                     return_index=True)
            cuts = cuts[index[(ranks > 0) & (ranks < len(x))]]
        if len(cuts):
            out[j] = cuts
    return out


def audit_bits(X, cuts):
    """Unique nonconstant partitions WITHIN each feature, not across features."""
    counts = [0, 0, 0]
    for j, v in cuts.items():
        if not np.isfinite(v).all():
            raise ValueError("Invalid threshold")
        rank = np.searchsorted(np.sort(X[:, j].astype(np.float64)), v, side="right")
        active = rank[(rank > 0) & (rank < len(X))]
        counts[0] += len(rank)
        counts[1] += len(rank) - len(active)
        counts[2] += len(active) - len(np.unique(active))
    n, const, dup = counts
    return dict(bits=n, constant_bits=const, repeated_bits=dup, effective_bits=n-const-dup)


def augment(raw, scaled, cuts):
    if not cuts:
        return scaled
    out = np.empty((len(raw), scaled.shape[1]+sum(map(len, cuts.values()))), np.float32)
    pos = scaled.shape[1]
    out[:, :pos] = scaled
    for j, t in sorted(cuts.items()):
        out[:, pos:pos+len(t)] = raw[:, j:j+1] > t[None, :]
        pos += len(t)
    return out
