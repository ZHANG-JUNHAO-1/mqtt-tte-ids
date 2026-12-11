"""Sensitivity of logit distillation to temperature T and weight alpha (reviewer check).

For every (protocol, seed) the LightGBM teacher (config selected on validation, 5-fold OOF soft labels)
is trained once; then the plain MLP (mlp_ce) and the distilled MLP for every (alpha, T) in the grid are trained.
alpha is the weight of the cross-entropy term (alpha=1 would be pure CE).

Usage:
  python run_kd_sweep.py mqttset <MQTTset root> <out.jsonl> --protocols dedup [--seeds 0-9]
  python run_kd_sweep.py ids2020 <IDS2020 root> <out.jsonl> --protocols naive [--seeds 0-9]
"""
import argparse
import json
import torch
from sklearn.metrics import f1_score, accuracy_score

import data as data_mqttset
import data_ids2020
import train as T_
from models import MLPStudent, n_params
from train import fit_tree_teacher, train_nn, predict_logits, select_lgbm

ALPHAS = [0.1, 0.3, 0.5, 0.7]
TEMPS = [1.0, 2.0, 4.0, 8.0]

ap = argparse.ArgumentParser()
ap.add_argument("dataset", choices=["mqttset", "ids2020"])
ap.add_argument("root")
ap.add_argument("out")
ap.add_argument("--seeds", default="0-9")
ap.add_argument("--protocols", required=True)
ap.add_argument("--n_jobs", type=int, default=1)
a = ap.parse_args()

torch.set_num_threads(a.n_jobs)
T_.N_JOBS = a.n_jobs
lo, hi = (a.seeds.split("-") + [None])[:2]
SEEDS = list(range(int(lo), int(hi) + 1)) if hi else [int(x) for x in a.seeds.split(",")]
DATA = data_mqttset if a.dataset == "mqttset" else data_ids2020


def log(rec, y, pred, K):
    rec.update(macro_f1=f1_score(y, pred, average="macro"), acc=accuracy_score(y, pred),
               per_class_f1=f1_score(y, pred, average=None, labels=range(K)).tolist())
    with open(a.out, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"{a.dataset} {rec['protocol']:8s} s{rec['seed']} {rec['model']:22s} F1={rec['macro_f1']:.4f}",
          flush=True)


for proto in a.protocols.split(","):
    for seed in SEEDS:
        s = DATA.make_split(a.root, proto, seed)
        K, nf = len(s["classes"]), len(s["feats"])
        base = dict(dataset=a.dataset, protocol=proto, seed=seed)
        yte = s["yte"]
        cfg_name, _, cfg = select_lgbm(s["Xtr"], s["ytr"], s["Xva"], s["yva"], seed)
        t = fit_tree_teacher("lgbm", s["Xtr"], s["ytr"], s["Xva"], s["Xte"], seed, K, cfg=cfg)
        log(dict(base, model="teacher_lgbm", lgbm_cfg=cfg_name), yte, t["p_test"].argmax(1), K)

        def run(name, **kw):
            m = MLPStudent(nf, K)
            train_nn(m, s["Ztr"], s["ytr"], s["Zva"], s["yva"], K, seed, epochs=60, patience=12, **kw)
            log(dict(base, model=name, params=n_params(m), **{k: v for k, v in kw.items() if k in ("alpha", "T")}),
                yte, predict_logits(m, s["Zte"]).argmax(1), K)

        run("mlp_ce")
        for al in ALPHAS:
            for tp in TEMPS:
                run(f"mlp_kd_a{al}_T{int(tp)}", soft=t["p_train_oof"], alpha=al, T=tp)
print("DONE", flush=True)
