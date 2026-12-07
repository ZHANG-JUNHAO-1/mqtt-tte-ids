"""Main experiment (paper version).

Usage:
  python run_main.py mqttset <MQTTset root> <out.jsonl> [--seeds 0-9] [--protocols dedup,official]
                     [--drop tcp.time_delta]
  python run_main.py ids2020 <IDS2020 root (contains biflow/)> <out.jsonl> [--protocols dedup,naive]

Models per (protocol, seed):
  teacher_lgbm      LightGBM 300x63, config selected on validation (LGBM_GRID); 5-fold OOF soft labels
  teacher_rf        Random forest, 100 trees
  edge_dt_depth10   Decision tree, max depth 10
  edge_lgbm_50x15   Small LightGBM, config selected on validation
  mlp_ce            MLP 64-32 on scaled raw features, cross-entropy
  mlp_kd            same MLP, Hinton KD from teacher_lgbm OOF probabilities (alpha=0.5, T=2)
  mlp_tte8_ce / mlp_tte32_ce / mlp_tte32_kd   MLP on [scaled raw || teacher-threshold encoding]
  cnn_ce            1D-CNN from the capstone thesis (reference)
"""
import argparse
import json
import time
import numpy as np
import torch
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import f1_score, accuracy_score

import data as data_mqttset
import data_ids2020
import train as T_
from models import MLPStudent, CNN1DStudent, n_params
from train import (fit_tree_teacher, train_nn, predict_logits, select_lgbm, LGBMWrap,
                   LGBM_SMALL)
from tte import TeacherThresholdEncoder

ap = argparse.ArgumentParser()
ap.add_argument("dataset", choices=["mqttset", "ids2020"])
ap.add_argument("root")
ap.add_argument("out")
ap.add_argument("--seeds", default="0-9")
ap.add_argument("--protocols", default=None)
ap.add_argument("--drop", default="")
ap.add_argument("--models", default="all")
ap.add_argument("--n_jobs", type=int, default=1)
a = ap.parse_args()

torch.set_num_threads(a.n_jobs)
T_.N_JOBS = a.n_jobs
lo, hi = (a.seeds.split("-") + [None])[:2]
SEEDS = list(range(int(lo), int(hi) + 1)) if hi else [int(x) for x in a.seeds.split(",")]
DATA = data_mqttset if a.dataset == "mqttset" else data_ids2020
PROTOCOLS = (a.protocols.split(",") if a.protocols else
             (["dedup", "official"] if a.dataset == "mqttset" else ["dedup", "naive"]))
DROP = tuple(x for x in a.drop.split(",") if x)
ALPHA, TEMP = 0.5, 2.0
WANT = None if a.models == "all" else set(a.models.split(","))


def want(name):
    return WANT is None or name in WANT


def log(rec, y, pred, K):
    rec.update(macro_f1=f1_score(y, pred, average="macro"), acc=accuracy_score(y, pred),
               per_class_f1=f1_score(y, pred, average=None, labels=range(K)).tolist())
    with open(a.out, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"{a.dataset} {rec['protocol']:8s} s{rec['seed']} {rec['model']:18s} "
          f"F1={rec['macro_f1']:.4f}", flush=True)


def nn_run(model, Atr, Ava, Ate, s, seed, **kw):
    r = train_nn(model, Atr, s["ytr"], Ava, s["yva"], len(s["classes"]), seed,
                 epochs=60, patience=12, **kw)
    return predict_logits(model, Ate).argmax(1), r


for proto in PROTOCOLS:
    for seed in SEEDS:
        s = DATA.make_split(a.root, proto, seed, drop_features=DROP)
        K, nf = len(s["classes"]), len(s["feats"])
        base = dict(dataset=a.dataset, protocol=proto, seed=seed, dropped=list(DROP))
        yte = s["yte"]

        cfg_name, cfg_val, cfg = select_lgbm(s["Xtr"], s["ytr"], s["Xva"], s["yva"], seed)
        t = fit_tree_teacher("lgbm", s["Xtr"], s["ytr"], s["Xva"], s["Xte"], seed, K, cfg=cfg)
        log(dict(base, model="teacher_lgbm", lgbm_cfg=cfg_name, fit_time=t["fit_time"]),
            yte, t["p_test"].argmax(1), K)

        if want("teacher_rf"):
            rf = T_.make_tree("rf", seed, K).fit(s["Xtr"], s["ytr"])
            log(dict(base, model="teacher_rf"), yte, rf.predict(s["Xte"]), K)
        if want("edge_dt_depth10"):
            dt = DecisionTreeClassifier(max_depth=10, random_state=seed).fit(s["Xtr"], s["ytr"])
            log(dict(base, model="edge_dt_depth10", nodes=int(dt.tree_.node_count)),
                yte, dt.predict(s["Xte"]), K)
        if want("edge_lgbm_50x15"):
            sn, sv, scfg = select_lgbm(s["Xtr"], s["ytr"], s["Xva"], s["yva"], seed, LGBM_SMALL)
            sm = LGBMWrap(seed, LGBM_SMALL, **scfg).fit(s["Xtr"], s["ytr"])
            log(dict(base, model="edge_lgbm_50x15", lgbm_cfg=sn), yte, sm.predict(s["Xte"]), K)

        if want("mlp_ce"):
            m = MLPStudent(nf, K)
            p, r = nn_run(m, s["Ztr"], s["Zva"], s["Zte"], s, seed)
            log(dict(base, model="mlp_ce", params=n_params(m)), yte, p, K)
        if want("mlp_kd"):
            m = MLPStudent(nf, K)
            p, r = nn_run(m, s["Ztr"], s["Zva"], s["Zte"], s, seed,
                          soft=t["p_train_oof"], alpha=ALPHA, T=TEMP)
            log(dict(base, model="mlp_kd", params=n_params(m)), yte, p, K)
        for k in [8, 32]:
            names = [f"mlp_tte{k}_ce"] + ([f"mlp_tte{k}_kd"] if k == 32 else [])
            if not any(want(n) for n in names):
                continue
            enc = TeacherThresholdEncoder(k).fit(t["model"], nf)
            Atr, Ava, Ate = (enc.augment(s["X" + n], s["Z" + n]) for n in ["tr", "va", "te"])
            for name in names:
                if not want(name):
                    continue
                kw = dict(soft=t["p_train_oof"], alpha=ALPHA, T=TEMP) if name.endswith("_kd") else {}
                m = MLPStudent(Atr.shape[1], K)
                p, r = nn_run(m, Atr, Ava, Ate, s, seed, **kw)
                log(dict(base, model=name, params=n_params(m), tte_dim=enc.dim), yte, p, K)
        if want("cnn_ce"):
            m = CNN1DStudent(nf, K)
            p, r = nn_run(m, s["Ztr"], s["Zva"], s["Zte"], s, seed)
            log(dict(base, model="cnn_ce", params=n_params(m)), yte, p, K)
print("DONE", flush=True)
