"""Preregistered ordering and file layouts for this local experiment."""
from pathlib import Path
import hashlib
import json
import os
import tempfile

HERE = Path(__file__).resolve().parent
CELLS = [('mqttset','dedup'),('ids2020','dedup'),('mqttset','official'),('ids2020','naive')]
METHODS = ('tte','random','uniform','quantile','matched','independent')
MODELS = ['raw'] + [f'{name}_{k}' for k in (8,32) for name in METHODS]
TRAIN = dict(epochs=60, patience=12, bs=512, lr=.002, wd=.0001)


def tasks(smoke):
    return [(ds,pr,i) for ds,pr in CELLS for i in range(1 if smoke else 10)]


def target(smoke):
    return HERE / 'outputs' / ('smoke' if smoke else 'full')


def atomic(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile('w', dir=path.parent, delete=False, encoding='utf-8') as h:
        h.write(data)
    os.replace(h.name, path)


def dump(path, obj):
    atomic(path,json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False))


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def cell(root,ds,pr,i):
    return root/ds/pr/f'seed_{i:02d}'


def validate(row, task, model, run):
    key = (row["dataset"],row["protocol"],row["seed"])
    if (task != key or model != row['model'] or run != row['run']
            or not 0 <= row['macro_f1'] <= 1 or not 0 <= row['accuracy'] <= 1):
        raise ValueError(f'Invalid record {task} {model}')
