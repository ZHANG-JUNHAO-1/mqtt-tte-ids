"""Reproduce depth-10 tree controls for the two successive filtering steps."""
import os
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import argparse
import json
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits


def populations(name, loader, root):
    if name == "mqttset":
        train, test = loader.load_raw(str(root))
        yield "official", train, test
        df = pd.concat([train, test], ignore_index=True)
        del train, test
    else:
        df = loader.load_raw(str(root))
    yield "unfiltered", df, None
    unique = df.drop_duplicates()
    yield "unique_xy", unique, None
    cols = [c for c in unique if c != "target"]
    n_labels = unique.groupby(cols, dropna=False)["target"].transform("nunique")
    yield "clean", unique.loc[n_labels == 1], None


def run_seed(data, fixed, loader, seed):
    if fixed is None:
        pool, test = train_test_split(data, test_size=0.3, stratify=data.target, random_state=seed)
    else:
        pool, test = data, fixed
    cols = [c for c in pool if c != "target" and pool[c].nunique(dropna=False) > 1]
    train, val = train_test_split(pool, test_size=0.1, stratify=pool.target, random_state=seed)
    X, y = loader._xy(train, cols)
    Xt, yt = loader._xy(test, cols)
    clf = DecisionTreeClassifier(max_depth=10, random_state=seed).fit(X, y)
    pred = clf.predict(Xt)
    K = len(loader.CLASS_ORDER)
    assert len(np.unique(yt)) == K
    by_class = f1_score(yt, pred, average=None, labels=range(K))
    result = dict(rows=len(pool) + len(test), fit_rows=len(train), validation_rows=len(val),
                  test_rows=len(test), n_features=len(cols), nodes=clf.tree_.node_count,
                  macro_f1=f1_score(yt, pred, average="macro"), accuracy=accuracy_score(yt, pred))
    details = [dict(label=lab, count=int(np.sum(yt == i)), f1=by_class[i])
               for i, lab in enumerate(loader.CLASS_ORDER)]
    return result, details


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", required=True, type=Path)
    ap.add_argument("--mqtt", required=True, type=Path)
    ap.add_argument("--ids", required=True, type=Path)
    ap.add_argument("--main", required=True, type=Path, help="Original results/main directory")
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    tests, classes, summaries = [], [], []
    for dataset, src, root in [("mqttset", "data", args.mqtt), ("ids2020", "data_ids2020", args.ids)]:
        spec = spec_from_file_location(src, args.src / (src + ".py"))
        loader = module_from_spec(spec)
        spec.loader.exec_module(loader)
        reference = {}
        with (args.main / (dataset + ".jsonl")).open(encoding="utf8") as f:
            for line in f:
                row = json.loads(line)
                if row["model"] == "edge_dt_depth10" and not row.get("dropped"):
                    key = row["protocol"], row["seed"]
                    assert key not in reference
                    reference[key] = row
        for population, data, fixed in populations(dataset, loader, root):
            original = {"clean": "dedup", "official": "official"}.get(population)
            if dataset == "ids2020" and population == "unfiltered":
                original = "naive"
            scores, diffs = [], []
            for seed in range(10):
                tag = dict(dataset=dataset, population=population, seed=seed)
                result, per_class = run_seed(data, fixed, loader, seed)
                scores.append(result["macro_f1"])
                if original is not None:
                    ref = reference[original, seed]
                    errors = [abs(result["macro_f1"] - ref["macro_f1"]),
                              abs(result["accuracy"] - ref["acc"]),
                              *[abs(r["f1"] - t) for r, t in zip(per_class, ref["per_class_f1"], strict=True)]]
                    assert ref["nodes"] == result["nodes"] and max(errors) < 1e-12, (tag, errors)
                    diffs.append(max(errors))
                tests.append(dict(**tag, **result, reference_protocol=original,
                                  max_metric_difference=diffs[-1] if original else None))
                classes.extend(dict(**tag, **r) for r in per_class)
            summary = dict(dataset=dataset, population=population, n_seeds=len(scores),
                           rows=result["rows"], test_rows=result["test_rows"],
                           mean_macro_f1=np.mean(scores), sample_sd_macro_f1=np.std(scores, ddof=1),
                           reference_seeds=len(diffs), max_metric_difference=max(diffs) if diffs else None)
            print(summary, flush=True)
            summaries.append(summary)
    assert len(tests) == 70 and sum(r["reference_seeds"] for r in summaries) == 40
    for name, rows in [("tree_summary", summaries), ("tree_runs", tests), ("tree_by_class", classes)]:
        pd.DataFrame(rows).to_csv(args.out / (name + ".csv"), index=False, float_format="%.15g")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()

