"""Teacher-Threshold Encoding (TTE).

The split thresholds learned by the tree-ensemble teacher are collected per feature;
the most frequently used k thresholds of each feature are kept, and the student receives,
in addition to the scaled raw features, a binary thermometer vector [x_j > t_jk].
Encoding costs one comparison per kept threshold (no multiplications).
"""
import collections
import numpy as np


class TeacherThresholdEncoder:
    def __init__(self, max_per_feature=32):
        self.k = max_per_feature

    def fit(self, lgbm_model, n_features):
        df = lgbm_model.booster_.trees_to_dataframe()
        df = df[df.split_feature.notna()]
        self.thresholds = {}
        for f, g in df.groupby("split_feature"):
            j = int(f.split("_")[1])            # LightGBM names unnamed columns Column_<j>
            cnt = collections.Counter(np.round(g.threshold.values, 9))
            self.thresholds[j] = np.array(sorted(t for t, _ in cnt.most_common(self.k)),
                                          dtype=np.float64)
        self.n_features = n_features
        self.dim = int(sum(len(t) for t in self.thresholds.values()))
        return self

    def transform(self, X):
        cols = [(X[:, j:j + 1] > t[None, :]) for j, t in sorted(self.thresholds.items())]
        return np.hstack(cols).astype(np.float32)

    def augment(self, X_raw, Z_scaled):
        return np.hstack([Z_scaled, self.transform(X_raw)]).astype(np.float32)
