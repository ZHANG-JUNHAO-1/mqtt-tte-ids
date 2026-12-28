"""End-to-end deployment cost, from raw feature vector to class scores.

Compared with deploy_cost.py, every neural model now contains its own preprocessing
(signed log1p + standardisation) and, for TTE students, the thermometer encoding inside the
ONNX graph, so the measured latency includes everything done at inference time.
Also reports device-independent cost: parameter memory (fp32 / int8), multiply-accumulates,
and average number of threshold comparisons per sample (trees: average root-to-leaf path
length over the test set, summed over all trees).

Usage: python deploy_cost2.py <MQTTset root> <out.json>
"""
import json
import os
import platform
import sys
import tempfile
import time
import numpy as np
import torch
import torch.nn as nn
import onnxruntime as ort
from sklearn.tree import DecisionTreeClassifier
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType
import onnxmltools
from onnxmltools.convert.common.data_types import FloatTensorType as OmlFloat

from data import make_split
from models import MLPStudent, CNN1DStudent, n_params
from train import LGBMWrap, LGBM_BIG, LGBM_SMALL, LGBM_GRID
from tte import TeacherThresholdEncoder

ROOT, OUT = sys.argv[1], sys.argv[2]
K, N_WARM, N_RUN = 6, 300, 3000
s = make_split(ROOT, "dedup", 0)
nf = len(s["feats"])
Xr = s["Xte"].astype(np.float32)
tmp = tempfile.mkdtemp()
res = {}

# scaler constants used by make_split (re-derived from the training data)
f = lambda a: np.sign(a) * np.log1p(np.abs(a))
mu = f(s["Xtr"]).mean(0)
sd = f(s["Xtr"]).std(0)
sd[sd == 0] = 1.0


class Pre(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mu", torch.tensor(mu, dtype=torch.float32))
        self.register_buffer("sd", torch.tensor(sd, dtype=torch.float32))

    def forward(self, x):
        return (torch.sign(x) * torch.log1p(torch.abs(x)) - self.mu) / self.sd


class Therm(nn.Module):
    def __init__(self, enc):
        super().__init__()
        idx, thr = [], []
        for j, t in sorted(enc.thresholds.items()):
            idx += [j] * len(t)
            thr += list(t)
        self.register_buffer("idx", torch.tensor(idx, dtype=torch.long))
        self.register_buffer("thr", torch.tensor(thr, dtype=torch.float32))

    def forward(self, x):
        return (x[:, self.idx] > self.thr).float()


class EndToEnd(nn.Module):
    def __init__(self, net, therm=None):
        super().__init__()
        self.pre, self.therm, self.net = Pre(), therm, net

    def forward(self, x):
        z = self.pre(x)
        if self.therm is not None:
            z = torch.cat([z, self.therm(x)], 1)
        return self.net(z)


def macs(m):
    return int(sum(l.in_features * l.out_features for l in m.modules() if isinstance(l, nn.Linear)))


def session(path):
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    return ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])


def bench(name, path, extra):
    sess = session(path)
    inp = sess.get_inputs()[0].name
    for i in range(N_WARM):
        sess.run(None, {inp: Xr[i:i + 1]})
    rounds = []
    for r in range(5):                       # 5 rounds; report the round with the median mean
        t = []
        for i in range(N_WARM, N_WARM + N_RUN):
            t0 = time.perf_counter()
            sess.run(None, {inp: Xr[i:i + 1]})
            t.append((time.perf_counter() - t0) * 1e3)
        rounds.append(np.array(t))
    rounds.sort(key=lambda a: a.mean())
    t = rounds[2]
    # sanity: graph must accept the raw feature vector
    res[name] = dict(onnx_kb=round(os.path.getsize(path) / 1024, 1),
                     mean_us=round(float(t.mean()) * 1000, 2), p50_us=round(float(np.median(t)) * 1000, 2),
                     p99_us=round(float(np.percentile(t, 99)) * 1000, 2), **extra)
    print(name, res[name], flush=True)


def export(model, name):
    p = os.path.join(tmp, name + ".onnx")
    torch.onnx.export(model.eval(), torch.zeros(1, nf), p, input_names=["x"], output_names=["y"],
                      opset_version=17, dynamo=False)
    return p


teacher = LGBMWrap(0, LGBM_BIG, **LGBM_GRID["mcs5"]).fit(s["Xtr"], s["ytr"])

# --- neural students, end to end
m = MLPStudent(nf, K)
bench("mlp", export(EndToEnd(m), "mlp"),
      dict(params=n_params(m), fp32_kb=round(n_params(m) * 4 / 1024, 1), int8_kb=round(n_params(m) / 1024, 1),
           macs=macs(m), comparisons=0))
m = CNN1DStudent(nf, K)
bench("cnn1d_thesis", export(EndToEnd(m), "cnn"),
      dict(params=n_params(m), fp32_kb=round(n_params(m) * 4 / 1024, 1), int8_kb=round(n_params(m) / 1024, 1)))
for k in [8, 32]:
    enc = TeacherThresholdEncoder(k).fit(teacher, nf)
    m = MLPStudent(nf + enc.dim, K)
    thr_kb = enc.dim * (4 + 1) / 1024          # fp32 threshold + 1-byte feature index
    bench(f"mlp_tte{k}", export(EndToEnd(m, Therm(enc)), f"tte{k}"),
          dict(params=n_params(m), fp32_kb=round(n_params(m) * 4 / 1024 + thr_kb, 1),
               int8_kb=round(n_params(m) / 1024 + thr_kb, 1), macs=macs(m), comparisons=enc.dim))


# --- trees
def lgbm_avg_path(model):
    """average number of comparisons per sample = sum over trees of the depth of the reached leaf"""
    df = model.booster_.trees_to_dataframe()
    leaves = df[df.split_feature.isna()]
    depth = {(r.tree_index, int(r.node_index.split("-L")[1])): r.node_depth - 1
             for r in leaves.itertuples()}
    pl = model.booster_.predict(Xr[:5000], pred_leaf=True)
    tot = np.zeros(len(pl))
    for t in range(pl.shape[1]):
        tot += np.array([depth[(t, int(l))] for l in pl[:, t]])
    return float(tot.mean()), int(df.tree_index.nunique()), int(len(df))


dt = DecisionTreeClassifier(max_depth=10, random_state=0).fit(s["Xtr"], s["ytr"])
p = os.path.join(tmp, "dt.onnx")
open(p, "wb").write(convert_sklearn(dt, initial_types=[("x", FloatTensorType([None, nf]))],
                                    options={id(dt): {"zipmap": False}}).SerializeToString())
path_len = dt.decision_path(Xr[:5000]).sum(1).mean() - 1
bench("dt_depth10", p, dict(nodes=int(dt.tree_.node_count), comparisons=round(float(path_len), 1),
                            approx_kb=round(dt.tree_.node_count * 16 / 1024, 1)))

small = LGBMWrap(0, LGBM_SMALL, **LGBM_GRID["mcs5"]).fit(s["Xtr"], s["ytr"])
for name, model in [("lgbm_small_50x15", small), ("lgbm_teacher_300x63", teacher)]:
    onx = onnxmltools.convert_lightgbm(model.m, initial_types=[("x", OmlFloat([None, nf]))], zipmap=False)
    p = os.path.join(tmp, name + ".onnx")
    open(p, "wb").write(onx.SerializeToString())
    apl, ntree, nnode = lgbm_avg_path(model)
    bench(name, p, dict(trees=ntree, nodes=nnode, comparisons=round(apl, 1),
                        approx_kb=round(nnode * 16 / 1024, 1)))

cpu = platform.processor() or platform.machine() or "unspecified"
res["_note"] = (f"CPU: {cpu}, ONNX Runtime 1.x, 1 thread, batch 1, 5 rounds x 3000 runs after 300 warm-up runs, median round reported; "
                "input = raw feature vector; NN graphs include preprocessing and TTE encoding. "
                "approx_kb for trees assumes 16 bytes per node (feature id, threshold, two child ids/leaf value).")
json.dump(res, open(OUT, "w"), indent=2)
