"""Reproduce the MQTTset payload and stream-holdout sensitivity checks.

Only output summaries and split metadata are written. No packet data are saved.
"""
from pathlib import Path
import argparse
import json
import platform
import importlib.util

import numpy as np
import pandas as pd
import sklearn
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split


CLASSES = ("legitimate", "dos", "bruteforce", "malformed", "slowite", "flood")
FILES = ("legitimate_1w", "malaria", "bruteforce", "malformed", "slowite", "flood")
LEGIT_ROWS = 11_915_716
SAMPLE_SEED = 20261228
SEEDS = range(10)
MODES = ("historical", "zero_only", "decimal_suffix")
PAYLOAD = "mqtt.msg"
BYTES = "mqtt.msg_bytes"


def start():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path, help="MQTTset root containing Data/")
    p.add_argument("--repo", required=True, type=Path, help="mqtt-tte-ids root containing src/")
    p.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "results")
    p.add_argument("--which", choices=["payload", "stream", "both"], default="both")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    spec = importlib.util.spec_from_file_location("original_mqttset", args.repo / "src" / "data.py")
    data = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(data)
    assert tuple(data.CLASS_ORDER) == CLASSES
    (args.out / "environment.json").write_text(json.dumps(dict(
        python=platform.python_version(), pandas=pd.__version__,
        numpy=np.__version__, scikit_learn=sklearn.__version__,
        seeds=list(SEEDS), sample_seed=SAMPLE_SEED, tree_depth=10,
    ), indent=2)+"\n", encoding="utf-8")
    return args, data


def save(rows, out, name):
    pd.DataFrame(rows).to_csv(out / (name + ".csv"), index=False, lineterminator="\n")


def metrics(xtr, ytr, xte, yte, seed, names):
    assert np.isfinite(xtr).all() and np.isfinite(xte).all()
    dt = DecisionTreeClassifier(max_depth=10, random_state=seed).fit(xtr, ytr)
    pred = dt.predict(xte)
    fs = f1_score(yte, pred, labels=np.arange(len(names)), average=None, zero_division=0)
    return dict(seed=seed, train=len(ytr), test=len(yte), features=xtr.shape[1],
                macro_f1=fs.mean(), accuracy=(pred == yte).mean(),
                **{"f1_" + c: score for c, score in zip(names, fs)})


def describe(scores, name, out):
    z = pd.DataFrame(scores)
    numeric = [c for c in z.columns if c.startswith("f1_") or c in
               ("macro_f1", "accuracy", "test_stream_seen_fraction", "exact_x_seen_fraction")]
    grouped = z.groupby("mode", sort=False)
    tables = []
    for mode, g in grouped:
        for c in numeric:
            tables.append(dict(mode=mode, metric=c, seeds=len(g), mean=g[c].mean(),
                               sd=g[c].std(ddof=1), minimum=g[c].min(), maximum=g[c].max()))
    save(tables, out, name + "_summary")
    print(name, grouped.macro_f1.agg(["mean", "std", "min", "max"]), sep="\n", flush=True)


def read_reduced(root):
    return [pd.read_csv(root / "Data" / "FINAL_CSV" / (s + "_reduced.csv"),
                        low_memory=False, dtype={PAYLOAD: "string"})
            for s in ("train70", "test30")]


def normalize(raw, mode, data):
    d = raw.copy()
    if mode == "zero_only":
        d[PAYLOAD] = d[PAYLOAD].replace({"0.0": "0"})
    elif mode == "decimal_suffix":
        d[PAYLOAD] = d[PAYLOAD].str.replace(r"^([0-9]+)\.0$", r"\1", regex=True)
    else:
        assert mode == "historical"
    return data._encode(d)


def dedup_profile(tr, te, mode):
    df = pd.concat([tr, te], ignore_index=True)
    feat = [c for c in df if c != "target"]
    keys = df.groupby(feat, sort=False, dropna=False).ngroup()
    assert keys.notna().all()
    n_labels = df.target.groupby(keys).transform("nunique")
    bad = n_labels.gt(1)
    keep = ~keys.duplicated() & ~bad
    out = dict(mode=mode, unique_x=keys.nunique(), conflicting_x=keys[bad].nunique(),
               conflict_rows=bad.sum(), conflict_rows_test=bad.iloc[len(tr):].sum(),
               surviving_rows=keep.sum(),
               official_test_x_in_train=keys.iloc[len(tr):].isin(keys.iloc[:len(tr)]).sum())
    out.update({"surviving_" + k: int((keep & df.target.eq(k)).sum()) for k in CLASSES})
    return out


def payload_study(args, data):
    tr, te = read_reduced(args.root)
    counts, profiles, scores = [], [], []
    for name, d in (("train", tr), ("test", te)):
        for c in CLASSES:
            s = d.loc[d.target.eq(c), PAYLOAD]
            zero = s.eq("0")
            dec_zero = s.eq("0.0")
            dec_digits = s.str.fullmatch(r"(?:[0-9]{2})+\.0")
            hexdigits = s.str.fullmatch(r"(?:[0-9A-Fa-f]{2})+")
            assert s.notna().all() and (zero | dec_zero | dec_digits | hexdigits).all()
            counts.append(dict(partition=name, label=c, rows=len(s), literal_zero=zero.sum(),
                               decimal_zero=dec_zero.sum(), digit_pair_decimal=dec_digits.sum(),
                               even_length_hex=hexdigits.sum()))
    save(counts, args.out, "payload_strings")
    archive = args.repo / "results" / "main" / "mqttset.jsonl"
    historical = {}
    if archive.is_file():
        with archive.open(encoding="utf-8-sig") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                if row["model"] == "edge_dt_depth10" and row["protocol"] == "official":
                    historical[row["seed"]] = row["macro_f1"]
    for mode in MODES:
        a, b = (normalize(x, mode, data) for x in (tr, te))
        profiles.append(dedup_profile(a, b, mode))
        feats = [c for c in a if c != "target" and a[c].nunique(dropna=False) > 1]
        assert len(feats) == 20
        xx, yy = data._xy(a, feats)
        xte, yte = data._xy(b, feats)
        for seed in SEEDS:
            fit, _ = train_test_split(np.arange(len(a)), test_size=.1,
                                      stratify=a.target, random_state=seed)
            result = metrics(xx[fit], yy[fit], xte, yte, seed, CLASSES)
            if mode == "historical" and historical:
                assert abs(result["macro_f1"] - historical[seed]) < 1e-12
            scores.append(dict(mode=mode, **result))
        print("Finished payload", mode, flush=True)
        del a, b
    save(profiles, args.out, "payload_dedup_counts")
    save(scores, args.out, "payload_scores")
    describe(scores, "payload", args.out)


def capture_frame(d, cols, data):
    # Parse the official reduced feature allow-list plus a separate grouping key.
    # Strings are explicitly typed to prevent NA-only blocks from producing "0.0".
    v = d[cols].copy()
    for k in (PAYLOAD, "mqtt.protoname", *data.HEX_COLS):
        v[k] = v[k].fillna("0")
    return data._encode(v.fillna(0)).astype(np.float64)


def compare_attacks(capture, official):
    # Full numerical tuple matching without timestamp or row-order inference.
    assert list(capture.columns) == list(official.columns)
    z = pd.concat([capture, official], ignore_index=True)
    keys = z.groupby(list(z.columns), sort=False, dropna=False).ngroup()
    n = len(capture)
    delta = keys.iloc[:n].value_counts().subtract(keys.iloc[n:].value_counts(), fill_value=0)
    return int(delta.clip(lower=0).sum()), int(-delta.clip(upper=0).sum())


def load_capture(args, data):
    tr, te = read_reduced(args.root)
    cols = [c for c in tr if c != "target"]
    ref = normalize(pd.concat([tr, te], ignore_index=True), "decimal_suffix", data)
    del tr, te
    frames, groups, audit = {}, {}, []
    n_attack = 0
    for c, stem in list(zip(CLASSES, FILES))[1:] + [(CLASSES[0], FILES[0])]:
        path = args.root / "Data" / "CSV" / (stem + ".csv")
        keep = []
        file_n, blanks, decimals = 0, 0, 0
        n = n_attack if c == "legitimate" else None
        if n is not None:
            # Draw row indices before parsing feature values, without replacement.
            selected = np.sort(np.random.default_rng(SAMPLE_SEED).choice(
                LEGIT_ROWS, size=n, replace=False))
        for block in pd.read_csv(path, chunksize=65536, low_memory=False,
                                 usecols=cols + ["tcp.stream"],
                                 dtype={s: "string" for s in
                                        (PAYLOAD, "mqtt.protoname", *data.HEX_COLS)}):
            assert block["tcp.stream"].notna().all()
            blanks += block[PAYLOAD].isna().sum()
            decimals += block[PAYLOAD].str.contains(".", regex=False, na=False).sum()
            end = file_n + len(block)
            if n is not None:
                lo, hi = np.searchsorted(selected, [file_n, end])
                keep.append(block.iloc[selected[lo:hi] - file_n].copy())
            else:
                keep.append(block)
            file_n = end
        d = pd.concat(keep, ignore_index=True)
        del keep
        if n is not None:
            assert file_n == LEGIT_ROWS and len(d) == n
        elif c != "flood":
            n_attack += file_n
        dstream = d["tcp.stream"].to_numpy(dtype=np.int64)
        assert np.array_equal(dstream, d["tcp.stream"].to_numpy())
        n_stream = len(np.unique(dstream))
        assert n_stream > 1 if c != "flood" else n_stream == 1
        x = capture_frame(d, cols, data)
        assert np.isfinite(x.values).all() and decimals == 0
        orig = ref.loc[ref.target.eq(c), list(x.columns)]
        a, b = (None, None) if n is not None else compare_attacks(x, orig)
        if n is None:
            assert a == 0 and b == (10 if c == "dos" else 0), (c,a,b)
        audit.append(dict(label=c, capture=path.name, capture_rows=file_n,
                          capture_payload_blank=blanks, capture_payload_decimal=decimals,
                          sampled_streams=n_stream, included_rows=0 if c=="flood" else len(x),
                          reduced_rows=len(orig), unmatched_capture_attack_rows=a,
                          unmatched_reduced_attack_rows=b))
        if c != "flood":
            groups[c], frames[c] = dstream, x
        print("Verified capture", c, file_n, len(x), n_stream, flush=True)
    save(audit, args.out, "capture_inventory")
    return frames, groups


def paired_indices(groups, seed):
    test_group, test_row, stats = [], [], []
    offset = 0
    for i, c in enumerate(CLASSES[:-1]):
        streams = groups[c]
        ids, counts = np.unique(streams, return_counts=True)
        perm = np.random.default_rng([seed, i, 0]).permutation(len(ids))
        # Choose the prefix of a random stream order nearest the target row count.
        cut = 1 + np.argmin(abs(counts[perm].cumsum()[:-1] - .30 * len(streams)))
        chosen = ids[perm[:cut]]
        group_rows = np.flatnonzero(np.isin(streams, chosen))
        row_rows = np.random.default_rng([seed, i, 1]).choice(
            len(streams), size=len(group_rows), replace=False)
        test_group.append(group_rows + offset)
        test_row.append(row_rows + offset)
        stats.append(dict(seed=seed, label=c, train_rows=len(streams)-len(group_rows),
                          test_rows=len(group_rows), train_streams=len(ids)-cut,
                          test_streams=cut, test_streams_csv_order=" ".join(map(str, chosen))))
        offset += len(streams)
    return np.concatenate(test_group), np.concatenate(test_row), stats


def stream_study(args, data):
    frames, groups = load_capture(args, data)
    names = CLASSES[:-1]
    df = pd.concat([frames[c] for c in names], ignore_index=True)
    yy = np.repeat(np.arange(len(names)), [len(frames[c]) for c in names])
    # Each file is one capture. Offset IDs to prevent any cross-capture ambiguity.
    groups_unique = np.concatenate([np.unique(groups[c], return_inverse=True)[1] + offset
                                    for c, offset in zip(names, np.cumsum(
                                        [0] + [len(np.unique(groups[c])) for c in names[:-1]]))])
    assert len(np.unique(groups_unique)) == sum(len(np.unique(g)) for g in groups.values())
    del frames
    scores, records = [], []
    for seed in SEEDS:
        g, r, stats = paired_indices(groups, seed)
        assert np.array_equal(np.bincount(yy[g]), np.bincount(yy[r]))
        records.extend(stats)
        for mode, indices in (("stream", g), ("row", r)):
            test = np.zeros(len(df), dtype=bool)
            test[indices] = True
            seen = np.isin(groups_unique[test], groups_unique[~test])
            if mode == "stream":
                assert not seen.any()
            feat = df.columns[df.loc[~test].nunique(dropna=False).gt(1)]
            xx = df.loc[:, feat].to_numpy(dtype=np.float32)
            xx[xx == 0] = 0.0  # Canonicalize any signed zero for exact matching.
            keys = np.ascontiguousarray(xx).view(np.dtype((np.void, 4*len(feat)))).ravel()
            overlap = np.isin(keys[test], keys[~test])
            result = metrics(xx[~test], yy[~test], xx[test], yy[test], seed, names)
            scores.append(dict(mode=mode, test_stream_seen_fraction=seen.mean(),
                               exact_x_seen_fraction=overlap.mean(), **result))
        print("Finished stream pair", seed, flush=True)
    save(records, args.out, "stream_partitions")
    save(scores, args.out, "stream_scores")
    describe(scores, "stream", args.out)


if __name__ == "__main__":
    args, data = start()
    if args.which in ("stream", "both"):
        stream_study(args, data)
    if args.which in ("payload", "both"):
        payload_study(args, data)
