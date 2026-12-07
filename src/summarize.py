"""Aggregate jsonl results: mean ± std over seeds, per-class F1, paired Wilcoxon vs a reference.
Usage: python summarize.py out.md results1.jsonl [results2.jsonl ...]
"""
import json
import sys
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, ttest_rel

OUT = sys.argv[1]
rows = [json.loads(l) for f in sys.argv[2:] for l in open(f)]
df = pd.DataFrame(rows)
# identical (protocol, seed, model) may appear in two rounds (e.g. teacher_lgbm): keep first
df = df.drop_duplicates(["protocol", "seed", "model"])
K = len(df.per_class_f1.iloc[0])
CLS = (["legitimate", "dos", "bruteforce", "malformed", "slowite", "flood"] if K == 6
       else ["normal", "mqtt_bruteforce", "sparta", "scan"])
pc = pd.DataFrame(df.per_class_f1.tolist(), columns=CLS, index=df.index)
df = pd.concat([df, pc], axis=1)

lines = []
for proto in list(dict.fromkeys(df.protocol)):
    d = df[df.protocol == proto]
    g = d.groupby("model")
    tab = pd.DataFrame({
        "n_seeds": g.seed.nunique(),
        "macro_f1_mean": g.macro_f1.mean(), "macro_f1_std": g.macro_f1.std(),
        **{c: g[c].mean() for c in CLS},
        "params": g["params"].first() if "params" in d else np.nan,
    }).sort_values("macro_f1_mean", ascending=False)
    lines.append(f"\n## Protocol: {proto}\n")
    lines.append(tab.round(4).to_markdown())

    # paired comparisons against the raw-feature MLP trained with CE
    ref = "mlp_ce"
    piv = d.pivot(index="seed", columns="model", values="macro_f1")
    lines.append(f"\nPaired differences vs `{ref}` (same seeds; mean diff, paired t p-value, Wilcoxon p):\n")
    lines.append("| model | mean diff | t-test p | Wilcoxon p | wins/n |\n|---|---|---|---|---|")
    for m in piv.columns:
        if m == ref or piv[m].isna().any() or piv[ref].isna().any():
            continue
        diff = piv[m] - piv[ref]
        tp = ttest_rel(piv[m], piv[ref]).pvalue
        try:
            wp = wilcoxon(piv[m], piv[ref]).pvalue
        except ValueError:
            wp = float("nan")
        lines.append(f"| {m} | {diff.mean():+.4f} | {tp:.3g} | {wp:.3g} | {(diff > 0).sum()}/{len(diff)} |")

open(OUT, "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
