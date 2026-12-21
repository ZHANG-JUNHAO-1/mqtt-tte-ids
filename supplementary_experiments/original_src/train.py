"""Training utilities: tree teachers (with out-of-fold soft labels), NN training with/without KD."""
import copy
import time
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
import lightgbm as lgb

EPS = 1e-6


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------------- tree teachers
N_JOBS = 1   # set >1 when running a single process on a multi-core machine

# LightGBM candidate configurations; the one with the best validation macro-F1 is used.
# (Multiclass LightGBM can collapse on very small classes depending on weighting, and
#  which setting is safe differs by dataset, so the choice is made on validation data.)
LGBM_GRID = {
    "mcs5":      dict(min_child_samples=5),
    "balanced":  dict(min_child_samples=5, class_weight="balanced"),
    "sqrt_w":    dict(min_child_samples=5, sqrt_weights=True),
}
LGBM_BIG = dict(n_estimators=300, learning_rate=0.05, num_leaves=63)
LGBM_SMALL = dict(n_estimators=50, learning_rate=0.1, num_leaves=15)


def _sqrt_w(y):
    cnt = np.bincount(y).astype(float)
    w = (cnt.sum() / (len(cnt) * np.maximum(cnt, 1))) ** 0.5
    return w[y]


class LGBMWrap:
    """LightGBM with an optional sqrt-inverse-frequency sample weighting."""
    def __init__(self, seed, size=LGBM_BIG, **cfg):
        cfg = dict(cfg)
        self.sqrt_weights = cfg.pop("sqrt_weights", False)
        self.m = lgb.LGBMClassifier(**size, **cfg, random_state=seed, n_jobs=N_JOBS, verbose=-1)

    def fit(self, X, y):
        self.m.fit(X, y, sample_weight=_sqrt_w(y) if self.sqrt_weights else None)
        self.classes_ = self.m.classes_
        self.booster_ = self.m.booster_
        return self

    def predict_proba(self, X):
        return self.m.predict_proba(X)

    def predict(self, X):
        return self.m.predict(X)


def select_lgbm(X, y, Xva, yva, seed, size=LGBM_BIG):
    best = None
    for name, cfg in LGBM_GRID.items():
        m = LGBMWrap(seed, size, **cfg).fit(X, y)
        f = f1_score(yva, m.predict(Xva), average="macro")
        if best is None or f > best[1]:
            best = (name, f, cfg)
    return best  # (name, val_f1, cfg)


def make_tree(kind, seed, n_cls, cfg=None):
    if kind == "rf":
        return RandomForestClassifier(n_estimators=100, n_jobs=N_JOBS, random_state=seed)
    if kind == "lgbm":
        return LGBMWrap(seed, LGBM_BIG, **(cfg or LGBM_GRID["mcs5"]))
    raise ValueError(kind)


def fit_tree_teacher(kind, X, y, Xva, Xte, seed, n_cls, n_folds=5, cfg=None):
    """Returns full-data model probs on val/test and OUT-OF-FOLD probs on train.

    In-sample tree probabilities are close to one-hot (trees memorise the training
    set), which removes the 'dark knowledge' KD relies on. OOF probabilities are what
    the teacher would say about samples it has not seen.
    """
    t0 = time.time()
    oof = np.zeros((len(X), n_cls), np.float32)
    skf = StratifiedKFold(n_folds, shuffle=True, random_state=seed)
    for tr_i, ho_i in skf.split(X, y):
        m = make_tree(kind, seed, n_cls, cfg).fit(X[tr_i], y[tr_i])
        oof[np.ix_(ho_i, m.classes_)] = m.predict_proba(X[ho_i])
    m = make_tree(kind, seed, n_cls, cfg).fit(X, y)
    def P(A):
        p = np.zeros((len(A), n_cls), np.float32)
        p[:, m.classes_] = m.predict_proba(A)
        return p
    return dict(model=m, p_train_oof=oof, p_train_insample=P(X), p_val=P(Xva), p_test=P(Xte),
                fit_time=time.time() - t0)


# ---------------------------------------------------------------- NN training
def predict_logits(model, Z, bs=8192):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(Z), bs):
            out.append(model(torch.from_numpy(Z[i:i + bs])))
    return torch.cat(out).numpy()


def class_weights(y, n_cls, power=0.5):
    cnt = np.bincount(y, minlength=n_cls).astype(np.float64)
    w = (cnt.sum() / (n_cls * np.maximum(cnt, 1))) ** power
    w = w / (w[y].mean())          # average sample weight = 1
    return torch.tensor(w, dtype=torch.float32)


def train_nn(model, Ztr, ytr, Zva, yva, n_cls, seed, *, soft=None, alpha=1.0, T=1.0,
             cw=None, epochs=40, lr=2e-3, bs=512, patience=8, wd=1e-4, verbose=False):
    """alpha=1 -> pure cross-entropy. soft: teacher probability matrix for Ztr.

    loss = alpha * CE_w(y, s) + (1 - alpha) * T^2 * KL(p_T^(1/T) || softmax(s / T))  (per-sample weighted)
    """
    set_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    Zt, yt = torch.from_numpy(Ztr), torch.from_numpy(ytr)
    if soft is not None:
        # tempered teacher distribution: softmax(log p / T)
        lt = torch.from_numpy(np.log(soft + EPS)) / T
        qt = F.softmax(lt, 1)
    w_cls = cw if cw is not None else torch.ones(n_cls)
    g = torch.Generator().manual_seed(seed)
    best, best_f1, bad, hist = None, -1, 0, []
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Zt), generator=g)
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            s = model(Zt[idx])
            sw = w_cls[yt[idx]]
            loss = alpha * (F.cross_entropy(s, yt[idx], reduction="none") * sw).mean()
            if soft is not None and alpha < 1:
                kl = (qt[idx] * (torch.log(qt[idx] + EPS) - F.log_softmax(s / T, 1))).sum(1)
                loss = loss + (1 - alpha) * T * T * (kl * sw).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        f1 = f1_score(yva, predict_logits(model, Zva).argmax(1), average="macro")
        hist.append(f1)
        if verbose:
            print(f"    ep{ep:02d} val macroF1={f1:.4f}")
        if f1 > best_f1:
            best_f1, best, bad = f1, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best)
    return dict(best_val_f1=best_f1, epochs_run=len(hist), train_time=time.time() - t0,
                val_hist=hist)
