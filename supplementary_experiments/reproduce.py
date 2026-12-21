"""Rebuild the Section 5.7 results from saved records without retraining."""
import argparse
import csv
import io
import json
import math
import shutil
from tempfile import TemporaryDirectory
from pathlib import Path

from analyze_supplementary import analyze
from design import HERE, MODELS, cell, digest, dump, load, tasks

REFERENCE = HERE / "results"
REPORTS = ("summary.csv", "paired_tests.csv", "capacity.csv", "table_9.csv")
SETTINGS = [
    ("mqttset", "dedup", "MQTT-D"),
    ("mqttset", "official", "MQTT-O"),
    ("ids2020", "dedup", "IDS-D"),
    ("ids2020", "naive", "IDS-R"),
]


def restore(folder):
    """Expand the compact archive, rejecting unexpected or duplicate keys."""
    manifest = load(REFERENCE / "manifest.json")
    for name, expected in manifest["sources"].items():
        if digest(HERE / name) != expected:
            raise ValueError(f"Source mismatch: {name}. Check file contents and line endings.")
    dump(folder / "manifest.json", manifest)
    jobs = tasks(False)
    for kind in ("teachers", "students"):
        names = ["teacher"] if kind == "teachers" else MODELS
        pending = {(*job, name) for job in jobs for name in names}
        with (REFERENCE / f"{kind}.jsonl").open(encoding="utf-8") as records:
            for line in records:
                record = json.loads(line)
                job = (record["dataset"], record["protocol"], record["seed"])
                name = "teacher" if kind == "teachers" else record["model"]
                key = (*job, name)
                if key not in pending:
                    raise ValueError(f"Unexpected or duplicate record: {key}")
                pending.remove(key)
                dump(cell(folder, *job) / f"{name}.json", record.get("teacher", record))
        if pending:
            raise ValueError(f"Missing {len(pending)} {kind} records")


def table9(folder):
    with (folder / "summary.csv").open(newline="") as f:
        means = {(r["dataset"], r["protocol"], r["model"]): float(r["macro_f1"])
                 for r in csv.DictReader(f)}
    with (folder / "paired_tests.csv").open(newline="") as f:
        wins = {(r["dataset"], r["protocol"], r["comparison"])
                for r in csv.DictReader(f)
                if float(r["mean_delta"]) > 0 and float(r["p_holm_family5"]) < 0.05}
    with (folder / "table_9.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["Setting", "k", "MLP", "TTE", "Random", "Uniform", "Quant.", "Indep.", "Matched"])
        for ds, protocol, label in SETTINGS:
            for k in (8, 32):
                row = [label, k]
                for method in ("raw", "tte", "random", "uniform", "quantile", "independent", "matched"):
                    name = method if method == "raw" else f"{method}_{k}"
                    key = (ds, protocol, name)
                    row.append(f"{means[key]:.4f}" + ("*" if key in wins else ""))
                writer.writerow(row)


def equivalent(a, b):
    if a == b:
        return True
    try:
        return math.isclose(float(a), float(b), rel_tol=1e-12, abs_tol=1e-14)
    except ValueError:
        return False


def check_reports(folder):
    for name in REPORTS:
        with (folder / name).open(newline="") as actual, (REFERENCE / name).open(newline="") as expected:
            for i, (a, b) in enumerate(zip(csv.reader(actual), csv.reader(expected), strict=True), 1):
                if name == "table_9.csv":
                    match = a == b
                else:
                    match = all(equivalent(x, y) for x, y in zip(a, b, strict=True))
                if not match:
                    raise ValueError(f"Mismatch in {name}, row {i}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plots", action="store_true", help="Also regenerate the two figure pairs")
    parser.add_argument("--fresh", action="store_true", help="Summarize a local full retraining run")
    args = parser.parse_args()
    with TemporaryDirectory() as temp:
        if args.fresh:
            root = HERE / "outputs" / "full"
        else:
            root = Path(temp)
            restore(root)
        if args.plots:
            from make_supplementary_figures import figures
            figures(False, root)
        else:
            analyze(False, root)
        reports = root / "analysis"
        table9(reports)
        if args.fresh:
            print("Retraining results:", reports)
            return
        check_reports(reports)
        output = HERE / "outputs" / "reproduced"
        output.mkdir(parents=True, exist_ok=True)
        for file in reports.iterdir():
            if file.suffix in {".csv", ".png", ".pdf"}:
                shutil.copyfile(file, output / file.name)
        print("Verified all statistics and Table 9:", output)


if __name__ == "__main__":
    main()
