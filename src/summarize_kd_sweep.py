"""Summarize run_kd_sweep.py output: mean Macro-F1 per (alpha, T), difference to mlp_ce, Wilcoxon p, wins/10.

Usage: python summarize_kd_sweep.py <out.md> <sweep_*.jsonl ...>
"""
import json
import sys
from collections import defaultdict
import numpy as np
from scipy.stats import wilcoxon

rows = [json.loads(l) for f in sys.argv[2:] for l in open(f)]
by = defaultdict(dict)
for r in rows:
    by[(r["dataset"], r["protocol"], r["model"])][r["seed"]] = r["macro_f1"]
out = ["# Logit-distillation sensitivity (MLP student, 10 seeds)", ""]
for ds, pr in sorted({(k[0], k[1]) for k in by}):
    ce = by[(ds, pr, "mlp_ce")]
    seeds = sorted(ce)
    out += [f"## {ds} / {pr}", "", f"mlp_ce: {np.mean([ce[s] for s in seeds]):.4f}", "",
            "| alpha | T | Macro-F1 | diff vs mlp_ce | Wilcoxon p | wins/10 |", "|---|---|---|---|---|---|"]
    for m in sorted(k[2] for k in by if k[0] == ds and k[1] == pr and k[2].startswith("mlp_kd")):
        kd = by[(ds, pr, m)]
        x = np.array([kd[s] for s in seeds]); y = np.array([ce[s] for s in seeds])
        d = x - y
        p = 1.0 if np.allclose(d, 0) else wilcoxon(x, y).pvalue
        al, tp = m.split("_a")[1].split("_T")
        out.append(f"| {al} | {tp} | {x.mean():.4f} | {d.mean():+.4f} | {p:.3f} | {(d > 0).sum()}/{len(seeds)} |")
    out.append("")
open(sys.argv[1], "w").write("\n".join(out))
print("\n".join(out))
