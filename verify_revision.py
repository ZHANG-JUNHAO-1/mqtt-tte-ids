"""Check revision records and rebuild Tables 10(a), 10(b) and 11 (Python 3.8+).

Only the standard library is required. This is a read-only numerical audit:
it checks per-seed confusion matrices, score files, summaries and tests. It
does not train models, validate the original splits or need a manuscript.
"""

import csv
import itertools
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
AUDIT = ROOT / "RP1_20261228"
FOLLOW = ROOT / "RP1_followup"
SEEDS = range(10)
PAYLOADS = {"scaling": "Original", "normalized": "Normalized"}
SPLITS = {"official": "Official", "dedup": "Cleaned"}
UNITS = {"sec": "s", "us": "us"}
MODELS = ("raw", "kd", "matched_32", "tte_32", "independent_32")
ENCODERS = ("ple", "supervised")
STREAM = ("tree", "small", "teacher", "raw", "matched", "tte",
          "independent", "supervised", "ple", "kd")
IDS = ("raw", "teacher", "tte", "supervised", "ple")


def check(condition, context):
    if not condition:
        raise ValueError(str(context))


def close(expected, saved, context):
    # The original scaling CSVs use 12 significant digits.
    check(abs(expected - float(saved)) <= 1e-11, (context, expected, saved))


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def integrity():
    """Check the original, overlapping file lists and their external code inputs."""
    unique = {}
    for path, count in ((AUDIT / "SHA256SUMS.txt", 465), (ROOT / "CHECKSUMS.sha256", 712)):
        seen = set()
        for line in path.read_text(encoding="utf-8").splitlines():
            expected, name = line.split("  ", 1)
            file = (path.parent / name).resolve()
            check(AUDIT in file.parents or FOLLOW in file.parents, name)
            check(file not in seen, ("duplicate entry", name))
            seen.add(file)
            if file not in unique:
                unique[file] = digest(file)
            check(unique[file] == expected, ("checksum mismatch", file))
        check(len(seen) == count, path)
    check(len(unique) == 973, "Unexpected archive overlap")
    source = ROOT / "supplementary_experiments"
    for folder in (FOLLOW / "mqtt", FOLLOW / "controls", FOLLOW / "ids2020" / "neural"):
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        for name, expected in manifest["sources"].items():
            check(digest(source / name) == expected, ("source", name))
        for name, expected in manifest["paths"].items():
            check(digest(FOLLOW / name) == expected, ("run input", name))
    manifest = json.loads((AUDIT / "scaling" / "manifest.json").read_text(encoding="utf-8"))
    check(digest(source / "results" / "teachers.jsonl") == manifest["teachers"], "Teacher archive")
    print("Verified 973 distinct archived files, shared code and teacher inputs.")


def scores_from_cm(cm, size, key):
    check(len(cm) == size and all(len(r) == size for r in cm), key)
    check(all(type(n) is int and n >= 0 for r in cm for n in r), key)
    check(all(sum(r) > 0 for r in cm), ("missing class", key))
    f1 = [2 * cm[i][i] / (sum(cm[i]) + sum(col)) for i, col in enumerate(zip(*cm))]
    accuracy = sum(cm[i][i] for i in range(size)) / sum(map(sum, cm))
    return mean(f1), accuracy


def timing(folder):
    models = ("edge_dt_depth10", "teacher_lgbm", "mlp_ce", "mlp_tte32_ce")
    arms = ("with_time", "without_time")
    missing = set(itertools.product(range(5), arms, models))
    computed = {}
    for seed, arm in itertools.product(range(5), arms):
        data = json.loads((folder / "results" / f"s{seed}_{arm}.json").read_text(encoding="utf-8"))
        check((data["seed"], data["arm"]) == (seed, arm), (folder, seed, arm))
        check(data["manifest_sha256"] == digest(folder / "manifest.json"), folder)
        check(all(max(x.values()) == 0 for x in data["overlap"].values()), ("overlap", folder))
        for model, row in data["metrics"].items():
            key = seed, arm, model
            check(key in missing, key)
            f1, accuracy = scores_from_cm(row["confusion"], 6, key)
            close(f1, row["macro_f1"], key)
            close(accuracy, row["accuracy"], key)
            computed[key] = f1
    for row in read_csv(folder / "scores.csv"):
        key = int(row["seed"]), row["arm"], row["model"]
        check(key in missing, key)
        missing.remove(key)
        close(computed[key], row["macro_f1"], key)
    check(not missing, missing)
    gaps = [mean(computed[i, arm, "mlp_tte32_ce"] - computed[i, arm, "mlp_ce"]
                 for i in range(5)) for arm in arms]
    summary, = [r for r in read_csv(folder / "summary.csv") if r["model"] == "tte_minus_mlp"]
    for arm, gap in zip(arms, gaps):
        close(gap, summary[arm + "_mean"], folder)
    print(f"{folder.name}: TTE minus MLP with/without time = {gaps[0]:.4f} / {gaps[1]:.4f}")


def ids_trees():
    folder = FOLLOW / "ids2020"
    missing = set(itertools.product(("all", "clean"), ("group", "row"), SEEDS))
    values = {}
    for row in read_csv(folder / "scores.csv"):
        key = row["dataset"], row["mode"], int(row["seed"])
        check(key in missing, key)
        missing.remove(key)
        cm = json.loads(row["confusion_json"])
        check(sum(map(sum, cm)) == int(row["test_rows"]), key)
        f1, accuracy = scores_from_cm(cm, 4, key)
        close(f1, row["macro_f1"], key)
        close(accuracy, row["accuracy"], key)
        if row["mode"] == "group":
            check(float(row["non_iat_overlap"]) == float(row["exact_overlap"]) == 0, key)
        values.setdefault(key[:2], []).append(f1)
    check(not missing, missing)
    for row in read_csv(folder / "summary.csv"):
        if row["metric"] == "macro_f1":
            group = row["dataset"], row["mode"]
            close(mean(values.pop(group)), row["mean"], group)
    check(not values, values)
    scan = [r for r in read_csv(folder / "neural" / "pattern_support.csv")
            if (r["protocol"], r["subset"], r["label"]) == ("group", "test", "scan")]
    check(sorted(int(r["seed"]) for r in scan) == list(SEEDS), "scan coverage")
    fraction = min(int(r["largest_full"]) / int(r["rows"]) for r in scan)
    print(f"Minimum share of scan rows with the same input in a grouped test split: {fraction:.2%}")


def series(folder, classes, models, conditions, reference=None):
    """Return ordered ten-seed vectors keyed by (setting, model)."""
    scale = folder.parent == AUDIT
    controls = folder.name == "controls"
    data = {} if reference is None else dict(reference)
    files = folder / ("results" if scale else "runs")
    for path in sorted(files.glob("*.json")):
        row = json.loads(path.read_text(encoding="utf-8-sig"))
        setting = row["protocol"]
        if scale:
            setting = row["unit"] + "_" + setting
        elif controls:
            setting = row["branch"] + "_" + row["unit"] + "_" + setting
        key = (setting, row["model"], row["seed"])
        check(key not in data and type(row["seed"]) is int, ("duplicate or invalid key", key))
        cm = row["confusion"]
        close(scores_from_cm(cm, classes, key)[0], row["macro_f1"], path)
        data[key] = row["macro_f1"]

    expected = set(itertools.product(conditions, models, SEEDS))
    check(data.keys() == expected, ("unexpected or missing runs", folder, expected ^ data.keys()))
    vectors = {(s, m): [data[s, m, i] for i in SEEDS] for s, m in itertools.product(conditions, models)}
    files = ("scale_runs.csv", "scale_summary.csv") if scale else ("scores.csv", "summary.csv")
    for scores, filename in zip((True, False), files):
        path = folder / filename
        missing = set(data if scores else vectors)
        for row in read_csv(path):
            setting = row.get("setting", row.get("protocol"))
            if scale:
                setting = row["unit"] + "_" + setting
            key = (setting, row["model"])
            if scores:
                key += (int(row["seed"]),)
                close(data[key], row["macro_f1"], (path, key))
            else:
                check(int(row.get("count") or row.get("n") or row.get("runs")) == len(SEEDS), key)
                close(mean(vectors[key]), row["mean"], (path, key))
            check(key in missing, ("unexpected or duplicate CSV row", path, key))
            missing.remove(key)
        check(not missing, (path, missing))
    return vectors


def subtract(a, b):
    return [x - y for x, y in zip(a, b)]


def exact_p(delta):
    """Two-sided paired signed-rank test. Enumerate all signs after dropping zeros."""
    nz = [x for x in delta if x]
    magnitudes = sorted(abs(x) for x in nz)
    # Twice the midrank keeps all comparisons integral, including ties.
    ranks = [2 * magnitudes.index(abs(x)) + magnitudes.count(abs(x)) + 1 for x in nz]
    observed = abs(sum(r if x > 0 else -r for x, r in zip(nz, ranks)))
    sums = [0]
    for r in ranks:
        sums = [n + sign * r for n in sums for sign in (-1, 1)]
    return sum(abs(n) >= observed for n in sums) / len(sums)


def tests(folder, families, *, scale=False, ids=False):
    """Recalculate all comparisons within each archived Holm family."""
    name = "scale_tests.csv" if scale else "contrasts.csv" if ids else "tests.csv"
    stored = {}
    for row in read_csv(folder / name):
        label = row["contrast"] if scale or ids else (row["setting"], row["left"], row["right"])
        key = (row["family"], label)
        check(key not in stored, ("duplicate contrast", key))
        stored[key] = row
    values = {}
    for family, contrasts in families.items():
        results = []
        for label, vector in contrasts.items():
            key = (family, label)
            row = stored.pop(key)
            # Follow-up analyses round paired differences before ranking.
            delta = vector if scale else [round(x, 12) for x in vector]
            p = exact_p(delta)
            close(mean(delta), row["mean"], key)
            close(p, row["p"], key)
            results.append((key, p, mean(delta), row))
        adjusted = 0.0
        for i, (key, p, effect, row) in enumerate(sorted(results, key=lambda v: v[1])):
            adjusted = min(1.0, max(adjusted, p * (len(results) - i)))
            close(adjusted, row["p_holm" if ids else "holm"], key)
            values[key] = (effect, adjusted)
    check(not stored, ("unexpected contrasts", stored.keys()))
    return values


def sensitivity():
    rows, contrasts, references = [], {}, {}
    settings = [u + "_" + s for u in UNITS for s in SPLITS]
    for branch, payload in PAYLOADS.items():
        folder = AUDIT / branch
        vectors = series(folder, 6, MODELS, settings)
        families = {}
        for split, title in SPLITS.items():
            arms = {}
            for unit, symbol in UNITS.items():
                setting = unit + "_" + split
                arm = arms[unit] = {m: vectors[setting, m] for m in MODELS}
                means = [mean(arm[m]) for m in MODELS]
                rows.append([payload, title, symbol, *(f"{x:.4f}" for x in means),
                             f"{means[3] - means[0]:+.4f}"])
                if (branch, unit) in [("scaling", "sec"), ("normalized", "us")]:
                    for m in MODELS:
                        for seed in SEEDS:
                            references[branch + "_" + setting, m, seed] = arm[m][seed]
            sec, us = arms["sec"], arms["us"]
            gap = subtract(us["tte_32"], us["raw"])
            family = "Six sensitivity contrasts within " + split
            families[family] = {
                "MLP change": subtract(us["raw"], sec["raw"]),
                "TTE advantage change": subtract(gap, subtract(sec["tte_32"], sec["raw"])),
                "KD - MLP (us)": subtract(us["kd"], us["raw"]),
                "TTE - MLP (us)": gap,
                "TTE - matched (us)": subtract(us["tte_32"], us["matched_32"]),
                "TTE - independent (us)": subtract(us["tte_32"], us["independent_32"]),
            }
        checked = tests(folder, families, scale=True)
        for family, labels in families.items():
            for label in labels:
                effect, adjusted = checked[family, label]
                contrasts.setdefault(label, []).append(f"{effect:+.4f} / {adjusted:.4f}")
    return rows, [[label, *cells] for label, cells in contrasts.items()], references


def encodings(references):
    rows = []

    def append(dataset, title, scores, setting, tte, p=None):
        means = [mean(scores[setting, model]) for model in ("raw", tte, *ENCODERS)]
        cells = ["--", "--"] if p is None else [f"{value:.4f}" for value in p]
        rows.append([dataset, title, *(f"{x:.4f}" for x in means), *cells])

    folder = FOLLOW / "controls"
    labels = {f"{b}_{u}_{s}": f"{PAYLOADS[b]}, {UNITS[u]} / {SPLITS[s].lower()}"
              for b, u in (("scaling", "sec"), ("normalized", "us")) for s in SPLITS}
    v = series(folder, 6, MODELS + ENCODERS, labels, references)
    checked = tests(folder, {"controls_8": {
        (s, "tte_32", m): subtract(v[s, "tte_32"], v[s, m]) for s in labels for m in ENCODERS}})
    for s, label in labels.items():
        append("MQTT-6", label, v, s, "tte_32",
               [checked["controls_8", (s, "tte_32", m)][1] for m in ENCODERS])

    folder = FOLLOW / "mqtt"
    v = series(folder, 5, STREAM, ["row", "stream"])
    pairs = [("tte", m) for m in ("raw", "matched", "independent", "supervised", "ple", "small", "tree")]
    checked = tests(folder, {
        "split_10": {(m, "stream", "row"): subtract(v["stream", m], v["row", m]) for m in STREAM},
        "neural_8": {("stream", m, n): subtract(v["stream", m], v["stream", n])
                     for m, n in pairs + [("kd", "raw")]},
    })
    append("MQTT-5", "Matched rows", v, "row", "tte")
    append("MQTT-5", "Disjoint TCP streams", v, "stream", "tte",
           [checked["neural_8", ("stream", "tte", m)][1] for m in ENCODERS])

    folder = FOLLOW / "ids2020" / "neural"
    v = series(folder, 4, IDS, ["row", "group"])
    checked = tests(folder, {
        "group_minus_row": {m: subtract(v["group", m], v["row", m]) for m in IDS},
        "group_tte_minus": {m: subtract(v["group", "tte"], v["group", m]) for m in ("raw", *ENCODERS)},
    }, ids=True)
    append("IDS-4", "Matched rows", v, "row", "tte")
    append("IDS-4", "Disjoint patterns", v, "group", "tte",
           [checked["group_tte_minus", m][1] for m in ENCODERS])
    return rows


def main():
    integrity()
    timing(FOLLOW / "ablation")
    timing(FOLLOW / "ablation" / "grouped")
    ids_trees()
    scores, paired, references = sensitivity()
    encoding = encodings(references)
    print("Verified 900 confusion matrices (400 sensitivity, 500 follow-up) and 58 paired contrasts.")
    print("us = microseconds. Matched rows are outside the TTE-vs-encoder test families.")
    for name, header, rows in (
        ("10(a)", "Payload | Split | Unit | MLP | KD | Matched | TTE | Independent | TTE minus MLP", scores),
        ("10(b)", "Effect / Holm p | Original official | Original cleaned | Normalized official | Normalized cleaned", paired),
        ("11", "Dataset | Input / split | MLP | TTE | PLE | SB | p (PLE) | p (SB)", encoding),
    ):
        print("\nTable", name)
        print(header)
        for row in rows:
            print(" | ".join(row))


if __name__ == "__main__":
    main()
