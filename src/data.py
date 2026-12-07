"""
MQTTset loading and evaluation protocols.

Protocols
---------
official : the authors' train70_reduced / test30_reduced split (kept for comparability
           with prior work; contains heavy duplication and train/test overlap).
dedup    : train+test merged, exact duplicate rows removed, feature vectors that occur
           with more than one label removed, then a stratified 70/30 split per seed.

Encoding is fitted on the training partition only and applied to val/test with the
same mapping (unlike the official example script, which category-encodes train and
test separately).
"""
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

HEX_COLS = ["tcp.flags", "mqtt.hdrflags", "mqtt.conflags", "mqtt.conack.flags"]
CLASS_ORDER = ["legitimate", "dos", "bruteforce", "malformed", "slowite", "flood"]


def _hex_or_float(v):
    s = str(v)
    if s.startswith("0x"):
        return float(int(s, 16))
    try:
        return float(s)
    except ValueError:
        return np.nan


def _encode(df):
    df = df.copy()
    for c in HEX_COLS:
        if c in df:
            df[c] = df[c].map(_hex_or_float)
    # Payload content is replaced by its byte length (payload text itself is not a
    # deployable feature and would let models memorise sensor values).
    msg = df["mqtt.msg"].astype(str)
    df["mqtt.msg_bytes"] = np.where(msg == "0", 0, msg.str.len() // 2)
    df = df.drop(columns=["mqtt.msg"])
    df["mqtt.protoname"] = (df["mqtt.protoname"].astype(str) != "0").astype(float)
    return df


def load_raw(root):
    d = os.path.join(root, "Data", "FINAL_CSV")
    tr = pd.read_csv(os.path.join(d, "train70_reduced.csv"), low_memory=False)
    te = pd.read_csv(os.path.join(d, "test30_reduced.csv"), low_memory=False)
    tr, te = _encode(tr), _encode(te)
    return tr, te


def _xy(df, feats):
    X = df[feats].astype(np.float32).fillna(0).values
    y = df["target"].map({c: i for i, c in enumerate(CLASS_ORDER)}).values.astype(np.int64)
    return X, y


def make_split(root, protocol, seed, drop_features=(), val_frac=0.1, cache={}):
    key = root
    if key not in cache:
        cache[key] = load_raw(root)
    tr, te = cache[key]

    if protocol == "official":
        train_df, test_df = tr, te
    elif protocol == "dedup":
        allx = pd.concat([tr, te], ignore_index=True)
        feats_all = [c for c in allx.columns if c != "target"]
        allx = allx.drop_duplicates()
        n_lab = allx.groupby(feats_all, dropna=False)["target"].transform("nunique")
        allx = allx[n_lab == 1]
        train_df, test_df = train_test_split(
            allx, test_size=0.3, stratify=allx["target"], random_state=seed)
    else:
        raise ValueError(protocol)

    # constant columns decided on training data only
    feats = [c for c in train_df.columns
             if c != "target" and train_df[c].nunique(dropna=False) > 1
             and c not in drop_features]

    train_df, val_df = train_test_split(
        train_df, test_size=val_frac, stratify=train_df["target"], random_state=seed)

    Xtr, ytr = _xy(train_df, feats)
    Xva, yva = _xy(val_df, feats)
    Xte, yte = _xy(test_df, feats)

    # NN input scaling: signed log1p then standardisation, fitted on train only
    f = lambda a: np.sign(a) * np.log1p(np.abs(a))
    scaler = StandardScaler().fit(f(Xtr))
    S = lambda a: scaler.transform(f(a)).astype(np.float32)

    return dict(
        feats=feats, classes=CLASS_ORDER,
        Xtr=Xtr, ytr=ytr, Xva=Xva, yva=yva, Xte=Xte, yte=yte,
        Ztr=S(Xtr), Zva=S(Xva), Zte=S(Xte),
    )


def describe(root):
    for p in ["official", "dedup"]:
        s = make_split(root, p, 0)
        print(p, "features:", len(s["feats"]))
        for name in ["tr", "va", "te"]:
            y = s["y" + name]
            print(f"  {name}: n={len(y)} counts={np.bincount(y, minlength=6).tolist()}")


if __name__ == "__main__":
    import sys
    describe(sys.argv[1])
