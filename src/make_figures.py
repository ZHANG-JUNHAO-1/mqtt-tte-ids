"""Paper figures (PDF + PNG). Usage: python make_figures.py <results/main dir> <out dir>"""
import json
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
BLUE, ORANGE = "#257de0", "#f47230"          # validated categorical slots 1-2
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False})


def load(name):
    return pd.DataFrame([json.loads(l) for l in open(os.path.join(RES, name))])


def save(fig, name):
    for ext in ["pdf", "png"]:
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- Fig. 1: main comparison
MODELS = [("mlp_ce", "MLP"), ("mlp_kd", "MLP\n+KD"), ("mlp_tte32_ce", "MLP\n+TTE"),
          ("edge_dt_depth10", "DT\nd=10"), ("teacher_lgbm", "LightGBM\nteacher")]
PANELS = [("mqttset.jsonl", "dedup", "MQTTset - deduplicated"),
          ("mqttset.jsonl", "official", "MQTTset - official split"),
          ("ids2020.jsonl", "dedup", "MQTT-IoT-IDS2020 - deduplicated"),
          ("ids2020.jsonl", "naive", "MQTT-IoT-IDS2020 - random split")]
fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.6))
fig.subplots_adjust(hspace=0.45, wspace=0.28)
for ax, (f, proto, title) in zip(axes.flat, PANELS):
    d = load(f)
    d = d[d.protocol == proto]
    for i, (m, lab) in enumerate(MODELS):
        v = d[d.model == m].macro_f1.values
        col = BLUE if m == "mlp_tte32_ce" else INK2
        ax.scatter(np.full(len(v), i) + np.linspace(-0.12, 0.12, len(v)), v, s=7,
                   color=col, alpha=0.35, linewidths=0, zorder=2)
        ax.errorbar(i, v.mean(), yerr=v.std(ddof=1), fmt="o", ms=6, color=col,
                    mec="white", mew=1.2, elinewidth=1.5, capsize=0, zorder=3)
        ax.annotate(f"{v.mean():.3f}", (i, v.mean() + v.std(ddof=1)), xytext=(0, 4),
                    textcoords="offset points", ha="center", va="bottom", fontsize=7, color=INK)
    ax.set_xticks(range(len(MODELS)))
    ax.set_xticklabels([l for _, l in MODELS], fontsize=7)
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + (hi - lo) * 0.12)
    ax.set_title(title, fontsize=8.5, color=INK, loc="left")
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_xlim(-0.5, len(MODELS) - 0.5)
for ax in axes[:, 0]:
    ax.set_ylabel("Macro-F1 (10 seeds)")
save(fig, "fig_main_comparison")

# ---------------------------------------------------------------- Fig. 2: accuracy vs size
cost = json.load(open(os.path.join(RES, "deploy_cost_e2e.json")))
d = load("mqttset.jsonl")
d = d[d.protocol == "official"]
pts = [("mlp_ce", "mlp", "MLP"), ("mlp_kd", "mlp", "MLP+KD"),
       ("cnn_ce", "cnn1d_thesis", "1D-CNN (thesis)"), ("mlp_tte32_ce", "mlp_tte32", "MLP+TTE"),
       ("edge_dt_depth10", "dt_depth10", "DT (d=10)"),
       ("edge_lgbm_50x15", "lgbm_small_50x15", "LightGBM 50x15"),
       ("teacher_lgbm", "lgbm_teacher_300x63", "LightGBM teacher")]
offs = {"MLP": (6, -10), "MLP+KD": (6, 4), "1D-CNN (thesis)": (6, -4), "MLP+TTE": (6, 4),
        "DT (d=10)": (6, -10), "LightGBM 50x15": (6, -10), "LightGBM teacher": (-8, 6)}
fig, ax = plt.subplots(figsize=(4.6, 3.0))
for m, c, lab in pts:
    v = d[d.model == m].macro_f1
    col = BLUE if m == "mlp_tte32_ce" else INK2
    ax.errorbar(cost[c]["onnx_kb"], v.mean(), yerr=v.std(ddof=1), fmt="o", ms=6, color=col,
                mec="white", mew=1.2, elinewidth=1.2)
    ax.annotate(lab, (cost[c]["onnx_kb"], v.mean()), xytext=offs[lab], textcoords="offset points",
                fontsize=7, color=INK, ha="right" if offs[lab][0] < 0 else "left")
ax.set_xscale("log")
ax.set_xlabel("Serialized model size (ONNX, KB, log scale)")
ax.set_ylabel("Macro-F1, MQTTset official split")
ax.grid(color=GRID, lw=0.6)
ax.set_axisbelow(True)
save(fig, "fig_accuracy_vs_size")

# ---------------------------------------------------------------- Fig. 3: time_delta ablation
full = load("mqttset.jsonl")
abl = load("mqttset_no_timedelta.jsonl")
AM = [("mlp_ce", "MLP"), ("mlp_tte32_ce", "MLP+TTE"), ("edge_dt_depth10", "DT (d=10)"),
      ("teacher_lgbm", "LightGBM teacher")]
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True)
fig.subplots_adjust(wspace=0.12)
for ax, proto, title in zip(axes, ["dedup", "official"], ["MQTTset - deduplicated", "MQTTset - official split"]):
    for i, (m, lab) in enumerate(AM):
        seeds = sorted(abl[(abl.protocol == proto) & (abl.model == m)].seed)
        a = full[(full.protocol == proto) & (full.model == m) & full.seed.isin(seeds)].macro_f1.mean()
        b = abl[(abl.protocol == proto) & (abl.model == m)].macro_f1.mean()
        ax.plot([b, a], [i, i], color=GRID, lw=3, solid_capstyle="round", zorder=1)
        ax.scatter([a], [i], s=40, color=BLUE, zorder=3, edgecolors="white", linewidths=1.2,
                   label="all features" if i == 0 else None)
        ax.scatter([b], [i], s=40, color=ORANGE, marker="s", zorder=3, edgecolors="white",
                   linewidths=1.2, label="without tcp.time_delta" if i == 0 else None)
        ax.annotate(f"{a:.3f}", (a, i), xytext=(6, 0), textcoords="offset points", va="center", fontsize=7)
        ax.annotate(f"{b:.3f}", (b, i), xytext=(-6, 0), textcoords="offset points", va="center",
                    ha="right", fontsize=7)
    ax.set_yticks(range(len(AM)))
    ax.set_yticklabels([l for _, l in AM])
    ax.set_ylim(-0.6, len(AM) - 0.4)
    ax.set_title(title, fontsize=8.5, loc="left", color=INK)
    ax.set_xlabel("Macro-F1 (seeds 0-4)")
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    lo, hi = ax.get_xlim()
    ax.set_xlim(lo - (hi - lo) * 0.22, hi + (hi - lo) * 0.22)
axes[1].legend(frameon=False, fontsize=7, loc="lower right")
save(fig, "fig_timedelta_ablation")
print("figures written to", OUT)
