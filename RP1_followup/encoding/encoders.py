"""Train-only PLE and supervised binning controls. See README.md for the design."""
from __future__ import annotations

import numpy as np
from sklearn.tree import DecisionTreeClassifier


def _fit(train, labels, cap, seed):
    ple, supervised = [], []
    levels = np.linspace(0.0, 1.0, num=cap + 1)
    for j in range(train.shape[1]):
        x = np.ascontiguousarray(train[:, j])
        # Use actual order statistics: no interpolated knots in unobserved gaps.
        edges = np.unique(np.quantile(x, levels, method="nearest")).astype(np.float64)
        if edges.size == 1:
            ple.append([])
            supervised.append([])
            continue
        ple.append(edges.tolist())
        tree = DecisionTreeClassifier(
            criterion="gini", splitter="best", max_leaf_nodes=cap + 1,
            min_samples_leaf=1, random_state=seed,
        ).fit(x[:, None], labels)
        nodes = tree.tree_
        cuts = np.unique(nodes.threshold[nodes.children_left >= 0])
        # Strict > corresponds to the tree's right branch, including exact ties.
        ranks = np.searchsorted(np.sort(x).astype(np.float64), cuts, side="right")
        if np.any(ranks == 0) or np.any(ranks == len(x)) or np.any(np.diff(ranks) <= 0):
            raise ValueError("A tree cut does not separate distinct training values")
        supervised.append(cuts.tolist())
    return ple, supervised


def _encode(X, meta):
    ple = meta["method"] == "ple"
    bins = meta["edges" if ple else "cuts"]
    out = np.empty((len(X), meta["n_columns"]), dtype=np.float32)
    pos = 0
    for j, values in enumerate(bins):
        if not values:
            continue
        knots = np.asarray(values, dtype=np.float64)
        x = X[:, j].astype(np.float64)
        if ple:
            # Bound workspace by processing one ramp at a time.
            for left, right in zip(knots[:-1], knots[1:]):
                col = (x - left) / (right - left)
                np.clip(col, 0.0, 1.0, out=col)
                out[:, pos] = col
                pos += 1
        else:
            out[:, pos:pos + len(knots)] = x[:, None] > knots[None, :]
            pos += len(knots)
    if pos != meta["n_columns"]:
        raise RuntimeError("Unexpected encoding width")
    return out


def fit_transform(Xtr, Xva, Xte, ytr, k, seed):
    """Return {method: (train_extra, val_extra, test_extra, metadata)}.

    Pass the unstandardized feature matrices in identical column order. No
    scaled original inputs are included in the result. All output matrices
    are C-contiguous float32 and metadata is JSON serializable.
    """
    if not isinstance(k, (int, np.integer)) or k < 1:
        raise ValueError("k must be a positive integer")
    k, seed = int(k), int(seed)
    parts = tuple(np.asarray(X, dtype=np.float32) for X in (Xtr, Xva, Xte))
    train = parts[0]
    labels = np.asarray(ytr)
    if any(a.ndim != 2 or a.shape[1] != train.shape[1] for a in parts):
        raise ValueError("Expected aligned two-dimensional feature matrices")
    if not len(train) or labels.shape != (len(train),):
        raise ValueError("Expected one training label per training row")
    if not all(np.isfinite(a).all() for a in parts):
        raise ValueError("Nonfinite feature; apply the original imputation first")
    edges, thresholds = _fit(train, labels, k, seed)
    result = {}
    for method, bins in (("ple", edges), ("supervised", thresholds)):
        ple = method == "ple"
        widths = [max(0, len(v) - int(ple)) for v in bins]
        if any(w > k for w in widths):
            raise RuntimeError("Encoding exceeds the per-feature budget")
        meta = dict(method=method, k=k, seed=seed, n_columns=sum(widths),
                    widths=widths, train_rows=len(train), uses_labels=not ple)
        if ple:
            meta.update(edges=bins, quantile_method="nearest", clip=True)
        else:
            meta.update(cuts=bins, criterion="gini", max_leaf_nodes=k + 1,
                        min_samples_leaf=1, comparison=">")
        result[method] = (*(_encode(X, meta) for X in parts), meta)
    return result
