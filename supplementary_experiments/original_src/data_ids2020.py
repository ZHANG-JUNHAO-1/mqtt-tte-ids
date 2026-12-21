"""
MQTT-IoT-IDS2020 (Hindy et al.) bidirectional-flow features.

Label = scenario file name if is_attack == 1, else 'normal' (attack captures contain
background normal traffic). The two scan scenarios (scan_A, scan_sU) are merged into one
'scan' class: after removing flows whose feature vector also occurs as normal traffic,
only a few dozen scan flows per scenario remain.

Identifier columns (IPs, ports) are dropped: the attacker IP is fixed in this dataset.

Protocols
---------
naive : random stratified split of all flows (what most prior work does).
dedup : exact duplicates and label-conflicting feature vectors removed before splitting.
"""
import glob
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

CLASS_ORDER = ["normal", "mqtt_bruteforce", "sparta", "scan"]
ID_COLS = ["ip_src", "ip_dst", "prt_src", "prt_dst"]


def load_raw(root, kind="biflow"):
    dfs = []
    for f in sorted(glob.glob(os.path.join(root, kind, f"{kind}_*.csv"))):
        sc = os.path.basename(f)[len(kind) + 1:-4]
        d = pd.read_csv(f)
        lab = {"scan_A": "scan", "scan_sU": "scan"}.get(sc, sc)
        d["target"] = np.where(d.is_attack == 1, lab, "normal")
        dfs.append(d)
    d = pd.concat(dfs, ignore_index=True).drop(columns=ID_COLS + ["is_attack"])
    return d


def _xy(df, feats):
    X = df[feats].astype(np.float32).replace([np.inf, -np.inf], 0).fillna(0).values
    y = df["target"].map({c: i for i, c in enumerate(CLASS_ORDER)}).values.astype(np.int64)
    return X, y


def make_split(root, protocol, seed, drop_features=(), val_frac=0.1, cache={}):
    if root not in cache:
        cache[root] = load_raw(root)
    d = cache[root]
    feats_all = [c for c in d.columns if c != "target"]
    if protocol == "dedup":
        d = d.drop_duplicates()
        n_lab = d.groupby(feats_all, dropna=False)["target"].transform("nunique")
        d = d[n_lab == 1]
    elif protocol != "naive":
        raise ValueError(protocol)
    train_df, test_df = train_test_split(d, test_size=0.3, stratify=d["target"], random_state=seed)
    feats = [c for c in feats_all if train_df[c].nunique(dropna=False) > 1 and c not in drop_features]
    train_df, val_df = train_test_split(train_df, test_size=val_frac, stratify=train_df["target"],
                                        random_state=seed)
    Xtr, ytr = _xy(train_df, feats)
    Xva, yva = _xy(val_df, feats)
    Xte, yte = _xy(test_df, feats)
    f = lambda a: np.sign(a) * np.log1p(np.abs(a))
    scaler = StandardScaler().fit(f(Xtr))
    S = lambda a: scaler.transform(f(a)).astype(np.float32)
    return dict(feats=feats, classes=CLASS_ORDER, Xtr=Xtr, ytr=ytr, Xva=Xva, yva=yva,
                Xte=Xte, yte=yte, Ztr=S(Xtr), Zva=S(Xva), Zte=S(Xte))


if __name__ == "__main__":
    import sys
    for p in ["naive", "dedup"]:
        s = make_split(sys.argv[1], p, 0)
        print(p, "features", len(s["feats"]),
              {n: np.bincount(s["y" + n], minlength=4).tolist() for n in ["tr", "va", "te"]})
