"""Run a four-cell smoke test or the 520-model study. Never modify RP1 source data."""
import os
import sys
sys.dont_write_bytecode = True
for var in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[var] = '1'
import argparse
import hashlib
import json
import platform
import time
import importlib.metadata as meta
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from design import HERE, TRAIN, MODELS, tasks, cell, target, validate, load, dump, digest
sys.path.insert(0,str(HERE/'original_src'))
import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
import data
import data_ids2020
import train
from tte import TeacherThresholdEncoder
from models import MLPStudent, n_params
from matched_mlp import params, match
from alternative_encoders import thresholds, augment, audit_bits


def locations(base):
    files = base/'MQTTset'/'Data'/'FINAL_CSV'
    found = [f for f in base.glob('MQTT-IoT-IDS2020*') if (f/'biflow').is_dir()]
    if len(found) != 1:
        raise ValueError('Expected one IDS2020 directory containing biflow under '+str(base))
    csvs = sorted((found[0]/'biflow').glob('biflow_*.csv'))
    if len(csvs) != 5:
        raise ValueError('Check IDS2020 input files')
    csvs += [files/(p+'_reduced.csv') for p in ('train70','test30')]
    return dict(mqttset=base/'MQTTset',ids2020=found[0]),csvs


def manifest(base, csvs, smoke):
    code = [HERE/f for f in ('run_supplementary.py','design.py','alternative_encoders.py',
                              'matched_mlp.py')] + sorted((HERE/'original_src').glob('*.py'))
    info = dict(mode='smoke' if smoke else 'full', training=dict(TRAIN,epochs=2 if smoke else 60),
                models=MODELS, threads=1, python=platform.python_version(),
                libs={p:meta.version(p) for p in ['torch','numpy','pandas','scipy','lightgbm','scikit-learn']},
                sources={p.relative_to(HERE).as_posix():digest(p) for p in code},
                data={p.relative_to(base).as_posix():digest(p) for p in csvs})
    info['run'] = hashlib.sha256(json.dumps(info,sort_keys=True).encode()).hexdigest()
    return info


def subset(s, seed):
    # Keep every available class, even when a stratified sample would round it to zero.
    for part,limit in [('tr',8192),('va',2048),('te',2048)]:
        rng = np.random.default_rng(seed+limit+len(part)+ord(part[1]))
        y = s['y'+part]
        pos = np.concatenate([rng.choice(idx,min(len(idx),max(2,round(len(idx)*limit/len(y)))),
                                         replace=False)
                              for label in np.unique(y) for idx in [np.flatnonzero(y==label)]])
        for prefix in 'XZy':
            s[prefix+part] = s[prefix+part][pos]


def one_task(task, paths, smoke, run):
    ds,pr,seed = task
    folder = cell(target(smoke),*task)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    train.N_JOBS = 1
    todo = []
    for key in MODELS:
        dest = folder/(key+'.json')
        if dest.exists():
            validate(load(dest),task,key,run)
        else:
            todo.append(key)
    if not todo:
        return 0
    start = time.monotonic()
    loader = data if ds=='mqttset' else data_ids2020
    s = loader.make_split(str(paths[ds]),pr,seed)
    if smoke:
        subset(s,seed)
    d,c = len(s['feats']),len(s['classes'])
    X,y = s['Xtr'],s['ytr']
    teacher_start = time.monotonic()
    cfg_name, score, cfg = train.select_lgbm(X,y,s['Xva'],s['yva'],seed)
    # This study uses CE only. No OOF logits are consumed.
    teacher = train.make_tree('lgbm',seed,c,cfg=cfg).fit(X,y)
    if tuple(teacher.classes_) != tuple(range(c)):
        raise ValueError('Missing training class')
    encs = {k:TeacherThresholdEncoder(k).fit(teacher,d) for k in [8,32]}
    detail = dict(run=run, cfg=cfg_name, features=s['feats'], classes=s['classes'],
                  rows=[len(s['y'+p]) for p in ['tr','va','te']],
                  val_f1=float(score), teacher_time=time.monotonic()-teacher_start,
                  thresholds={str(k):{str(j):v.tolist() for j,v in enc.thresholds.items()}
                              for k,enc in encs.items()})
    teacher_path = folder/'teacher.json'
    if teacher_path.exists():
        old = load(teacher_path)
        if any(old[k]!=detail[k] for k in ['run','cfg','features','classes','rows','thresholds']):
            raise ValueError('Teacher changed on resume')
    else:
        dump(teacher_path,detail)
    for key in todo:
        method,_,budget = key.partition('_')
        k = int(budget or 0)
        begin = time.monotonic()
        cuts = {}
        widths = (64,32)
        goal = None
        if k:
            enc = encs[k]
            goal = params(d+enc.dim,c)
            if method=='matched':
                widths = match(d,c,goal)
            elif method=='tte':
                cuts = enc.thresholds
            elif method=='independent':
                cuts = thresholds(X,method,k,seed)
            else:
                cuts = thresholds(X,method,k,seed,enc.thresholds)
                if {j:len(v) for j,v in cuts.items()} != {j:len(v) for j,v in enc.thresholds.items()}:
                    raise ValueError("Threshold budget mismatch")
        report = audit_bits(X,cuts)
        Z = [augment(s['X'+p],s['Z'+p],cuts) for p in ('tr','va','te')]
        if method=='tte' and not np.array_equal(Z[0][:256],enc.augment(X[:256],s['Ztr'][:256])):
            raise ValueError("TTE encoding differs from source")
        train.set_seed(seed)
        net = MLPStudent(Z[0].shape[1],c,hidden=widths)
        size = n_params(net)
        if method in ('tte','random','uniform','quantile') and size!=goal:
            raise ValueError('Dimension mismatch')
        opts = dict(TRAIN,epochs=2 if smoke else 60)
        result = train.train_nn(net,Z[0],y,Z[1],s['yva'],c,seed,**opts)
        pred = train.predict_logits(net,Z[2]).argmax(1)
        test = s['yte']
        row = dict(run=run, dataset=ds, protocol=pr, seed=seed, model=key, params=size,
                   target_params=goal, widths=list(widths), teacher_config=cfg_name,
                   macro_f1=float(f1_score(test,pred,average='macro')),
                   accuracy=float(accuracy_score(test,pred)),
                   per_class_f1=f1_score(test,pred,average=None,labels=range(c),zero_division=0).tolist(),
                   best_val_f1=float(result['best_val_f1']), epochs=result['epochs_run'],
                   seconds=time.monotonic()-begin, **report)
        validate(row,task,key,run)
        dump(folder/(key+'.json'),row)
        del Z, net
    print(f'{ds} {pr} seed {seed} +{len(todo)} students in {time.monotonic()-start:.1f}s',flush=True)
    return len(todo)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument('--smoke',action='store_true')
    mode.add_argument('--full',action='store_true')
    ap.add_argument('--workers',type=int,choices=range(1,5),default=2)
    ap.add_argument('--root',type=Path,default=Path(os.environ.get('RP1_ROOT',Path.home()/'Desktop'/'RP1 sci')))
    args = ap.parse_args()
    smoke = args.smoke
    dest = target(smoke)
    base = args.root.resolve()
    paths,csvs = locations(base)
    info = manifest(base,csvs,smoke)
    dest.mkdir(parents=True,exist_ok=True)
    # OS-level lock releases automatically if the launcher stops.
    import msvcrt
    lock = (dest/'.run.lock').open('a+b')
    lock.seek(0)
    try:
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    except OSError as err:
        raise SystemExit('Another run is using this output directory.') from err
    mf = dest/'manifest.json'
    if mf.exists():
        if info!=load(mf):
            raise SystemExit('Fingerprint changed. Keep existing outputs and start in a new folder.')
    else:
        dump(mf,info)
    jobs = tasks(smoke)
    total = len(jobs)*len(MODELS)
    pending = []
    done = 0
    for job in jobs:
        missing = False
        for name in MODELS:
            path = cell(dest,*job)/(name+'.json')
            if path.exists():
                validate(load(path),job,name,info['run'])
                done += 1
            else:
                missing = True
        if missing:
            pending.append(job)
    print(f'{info["mode"]} | {done}/{total} saved | {len(pending)} pending splits | workers={args.workers}',flush=True)
    if pending:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(one_task,t,paths,smoke,info['run']) for t in pending]
            for fut in as_completed(futures):
                done += fut.result()
                print(f'Checked {done}/{total}',flush=True)
    print('Completed',total,'student runs. Output:',dest,flush=True)


if __name__=='__main__':
    main()
