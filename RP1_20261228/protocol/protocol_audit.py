"""Audit MQTTset and IDS2020 feature counts and overlap without training."""
import argparse
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn


def module(src, name):
    spec = spec_from_file_location(name, src / (name + ".py"))
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def keys(frame):
    # Group on the full tuple, not an approximation or the class label.
    return frame.groupby(list(frame), dropna=False, sort=False).ngroup().to_numpy()


def groups(y):
    yield "ALL", np.ones(len(y), dtype=bool)
    for label in sorted(np.unique(y)):
        yield label, y == label


def trace(df, name, stages, official, split=None, drop=()):
    cols = [c for c in df if c != "target" and c not in drop]
    key = keys(df[cols])
    y = df.target.to_numpy()
    # First remove duplicate labeled rows. Then discard all conflicting keys.
    xy = pd.DataFrame({"key": key, "target": y})
    first = ~xy.duplicated().to_numpy()
    frequencies = np.bincount(key[first])
    conflict = frequencies[key] > 1
    clean = first & ~conflict
    assert clean.sum() == (frequencies == 1).sum()
    for label, mask in groups(y):
        n = int(mask.sum())
        stages.append(dict(view=name, label=label, original=n,
                           distinct_x=np.unique(key[mask]).size,
                           conflicting_x=np.unique(key[mask & conflict]).size,
                           original_rows_with_conflict=(mask & conflict).sum(),
                           pct_original_with_conflict=100 * (mask & conflict).sum() / n,
                           distinct_labeled_rows=(first & mask).sum(),
                           labeled_rows_lost_to_conflict=(first & mask & conflict).sum(),
                           clean=(clean & mask).sum()))
    if split is not None:
        train = np.arange(len(df)) < split
        for part, mask in (("train", train), ("test", ~train)):
            in_train = np.isin(key[mask], key[train])
            repeated = xy[mask].duplicated().to_numpy()
            constant = sum(df.loc[mask, cols].nunique(dropna=False) == 1)
            for label, sel in groups(y[mask]):
                official.append(dict(view=name, part=part, label=label,
                                     rows=sel.sum(), constant_fields_in_part=constant,
                                     fields_before_constant_removal=len(cols),
                                     repeated_labeled_rows=repeated[sel].sum(),
                                     pct_repeated_labeled_rows=100 * repeated[sel].mean(),
                                     rows_with_conflict=conflict[mask][sel].sum(),
                                     pct_with_conflict=100 * conflict[mask][sel].mean(),
                                     hits_in_official_train=in_train[sel].sum() if part == "test" else None,
                                     pct_hits_in_official_train=100 * in_train[sel].mean() if part == "test" else None))
    return df.loc[clean, cols + ["target"]].reset_index(drop=True)


def patterns(clean, name, omit, out):
    # Count distinct patterns only after full-feature cleaning.
    key = keys(clean.drop(columns=["target", *omit]))
    for label, mask in groups(clean.target.to_numpy()):
        out.append(dict(dataset=name, label=label, clean_rows=mask.sum(),
                        distinct_without_timing=np.unique(key[mask]).size))


def overlaps(mqtt, root):
    # Use the original split code directly, including its validation set.
    rows = []
    cache = {}
    for proto in ("dedup", "official"):
        for seed in range(5):
            for omit in ((), ("tcp.time_delta",)):
                s = mqtt.make_split(str(root), proto, seed, drop_features=omit, cache=cache)
                assert len(s["feats"]) == 20 - len(omit)
                labels = np.asarray(s["classes"])[s["yte"]]
                for field in ("X", "Z"):
                    fit, val, test = [s[field + p] for p in ("tr", "va", "te")]
                    ids = keys(pd.DataFrame(np.vstack((fit, val, test))))
                    cut = len(fit) + len(val)
                    train_hits = np.isin(ids[cut:], ids[:len(fit)])
                    pool_hits = np.isin(ids[cut:], ids[:cut])
                    for label, mask in groups(labels):
                        rows.append(dict(protocol=proto, seed=seed, fields=len(s["feats"]),
                                         representation=field, label=label, test_rows=mask.sum(),
                                         fit_hits=train_hits[mask].sum(),
                                         pct_fit_hits=100 * train_hits[mask].mean(),
                                         fit_or_val_hits=pool_hits[mask].sum(),
                                         pct_fit_or_val_hits=100 * pool_hits[mask].mean()))
                del s, fit, val, test
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", required=True, type=Path, help="Directory with data.py and data_ids2020.py")
    ap.add_argument("--mqtt", required=True, type=Path, help="MQTTset directory containing Data")
    ap.add_argument("--ids", required=True, type=Path, help="IDS2020 directory containing biflow")
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    print("NumPy, pandas, scikit-learn:", np.__version__, pd.__version__, sklearn.__version__, flush=True)
    mqtt = module(args.src, "data")
    flows = module(args.src, "data_ids2020")
    stages, official, modes = [], [], []
    files = args.mqtt / "Data" / "FINAL_CSV"
    train, test = (pd.read_csv(files / n, low_memory=False)
                   for n in ("train70_reduced.csv", "test30_reduced.csv"))
    split = len(train)
    trace(pd.concat((train, test), ignore_index=True), "MQTT-raw", stages, official, split)
    encoded = pd.concat((mqtt._encode(train), mqtt._encode(test)), ignore_index=True)
    del train, test
    clean = trace(encoded, "MQTT-encoded", stages, official, split)
    patterns(clean, "MQTTset", ["tcp.time_delta"], modes)
    trace(encoded, "MQTT-drop-time-first", stages, official, drop=("tcp.time_delta",))
    del clean, encoded
    assert len(list((args.ids / "biflow").glob("biflow_*.csv"))) == 5
    df = flows.load_raw(str(args.ids))
    clean = trace(df, "IDS-biflow", stages, official)
    patterns(clean, "IDS2020", [c for c in clean if c.endswith("_iat")], modes)
    del df, clean
    counts = pd.DataFrame(stages)
    print(counts[(counts.label == "ALL") | (counts.label == "scan")].to_string(index=False), flush=True)
    hits = overlaps(mqtt, args.mqtt)
    avg = hits[hits.label == "ALL"].groupby(
        ["protocol", "fields", "representation"], as_index=False
    )[["pct_fit_hits", "pct_fit_or_val_hits"]].mean()
    print(avg.to_string(index=False), flush=True)
    for filename, table in [("stage_counts", counts), ("official_split", pd.DataFrame(official)),
                            ("patterns", pd.DataFrame(modes)), ("test_overlap", hits),
                            ("mean_overlap", avg)]:
        table.to_csv(args.out / (filename + ".csv"), index=False, float_format="%.8f")


if __name__ == "__main__":
    main()

