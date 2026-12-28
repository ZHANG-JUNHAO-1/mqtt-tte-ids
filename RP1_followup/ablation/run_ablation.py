"""Strict drop-first MQTTset sensitivity analysis. No raw data are written."""
import os
import sys
import time
import json
import hashlib
import argparse
import platform
import importlib.metadata as md
from pathlib import Path
from datetime import datetime, timezone

for var in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[var]='1'
sys.dont_write_bytecode=True
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import torch

ap=argparse.ArgumentParser(description=__doc__)
ap.add_argument('--root',type=Path,default=Path.home()/'Desktop'/'RP1 sci',help='Parent of MQTTset and mqtt-tte-ids')
ap.add_argument('--src',type=Path,help='Directory of original data.py, models.py, train.py and tte.py')
ap.add_argument('--out',type=Path,default=Path(__file__).resolve().parent)
a=ap.parse_args()
src=a.src or (a.root/'mqtt-tte-ids'/'src')
sys.path.insert(0,str(src))
import data, train, tte, models
out=a.out
results=out/'results'
results.mkdir(exist_ok=True,parents=True)
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)
train.N_JOBS=1
pool=threadpool_limits(limits=1)
targets=data.CLASS_ORDER
timecol='tcp.time_delta'
K=len(targets)
parts=('fit','val','test')
seeds=list(range(5))
hyp=dict(epochs=60,patience=12,bs=512,lr=.002,wd=.0001)
def hash_bytes(b):return hashlib.sha256(b).hexdigest()
def fingerprint(f):return hash_bytes(f.read_bytes())
def array_hash(x):return hash_bytes(np.ascontiguousarray(x).tobytes())
def save(f,x):
    tmp=f.with_suffix('.partial')
    tmp.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    tmp.replace(f)
def emit(*x):print(datetime.now(timezone.utc).isoformat(timespec='seconds'),*x,flush=True)
def overlaps(xs):
    # Canonicalize signed zero. Exact byte keys are unique for the finite float32 rows.
    def key(x):
        u=np.ascontiguousarray(x,dtype=np.float32).copy()
        assert np.isfinite(u).all()
        u[u==0]=0.
        return u.view(np.dtype((np.void,4*u.shape[1]))).ravel()
    q=[key(x) for x in xs]
    stats={parts[j]+'_in_'+parts[i]:int(np.isin(q[j],q[i]).sum()) for i,j in ((0,1),(0,2),(1,2))}
    assert sum(stats.values())==0,stats
    return stats

files={'MQTTset/Data/FINAL_CSV/'+s+'_reduced.csv':fingerprint(a.root/'MQTTset'/'Data'/'FINAL_CSV'/(s+'_reduced.csv')) for s in ('train70','test30')}
manifest=dict(classes=targets,units='seconds',payload='historical',seeds=seeds,
    method='Pool train70 then test30. Group on encoded features except tcp.time_delta. Remove all multi-label groups and retain first row of each single-label group. Restore only that row\u2019s original time in the paired control. Fit-only feature mask, scaling, teacher and thresholds. Validation-selected teacher configuration. Each arm starts its network with the seed set before initialization.',
    split='Stratified 30% test, 10% of remainder for validation. Paired rows in both arms.',
    purpose='Descriptive sensitivity diagnostic. Extremely small minority classes. Not a drop-in replacement of Table 8 or an independent generalization estimate.',
    models=['edge_dt_depth10','teacher_lgbm','mlp_ce','mlp_tte32_ce'],hyperparameters=hyp,
    source={k:fingerprint(src/k) for k in ('data.py','train.py','models.py','tte.py')},data=files,
    python=platform.python_version(),versions={k:md.version(k) for k in ('pandas','torch','scikit-learn','lightgbm','numpy','scipy')},
    script=fingerprint(Path(__file__)),threads=1)
mf=out/'manifest.json'
if mf.exists():assert json.loads(mf.read_text(encoding='utf8'))==manifest
else:save(mf,manifest)
stamp=fingerprint(mf)
emit('Loading MQTTset',stamp)
df=pd.concat(data.load_raw(str(a.root/'MQTTset')),ignore_index=True)
assert len(df)==330936
cols=[f for f in df if f not in ('target',timecol)]
gid=df.groupby(cols,dropna=False,sort=False).ngroup()
assert gid.notna().all()
conf=df.target.groupby(gid).transform('nunique').gt(1)
keep=~gid.duplicated() & ~conf
obs=df[keep]
assert not obs.duplicated(cols).any()
counts=[]
for label in targets:
    mask=df.target==label
    counts.append(dict(label=label,pooled=int(mask.sum()),distinct_keys=int(gid[mask].nunique()),conflicting_keys=int(gid[mask&conf].nunique()),excluded_conflict_rows=int((mask&conf).sum()),retained=int((mask&keep).sum())))
pd.DataFrame(counts).to_csv(out/'support.csv',index=False)
assert [r['retained'] for r in counts]==[21,82138,20,85,14,82]
assert (gid.nunique(),gid[conf].nunique(),int(conf.sum()))==(82391,31,118699)
emit('Rows retained',len(obs),'class counts',[r['retained'] for r in counts])
del df,gid,conf,keep
def run_arm(seed,idx,with_time):
    arm='with_time' if with_time else 'without_time'
    path=results/f's{seed}_{arm}.json'
    if path.exists():
        assert json.loads(path.read_text(encoding='utf8'))['manifest_sha256']==stamp
        return
    start=time.monotonic()
    sub=[obs.iloc[ix] for ix in idx]
    feats=[f for f in obs if f!='target' and (with_time or f!=timecol) and sub[0][f].nunique(dropna=False)>1]
    X,Y=zip(*(data._xy(p,feats) for p in sub))
    support=[np.bincount(y,minlength=K).tolist() for y in Y]
    assert min(map(min,support))>0
    z=[np.sign(x)*np.log1p(np.abs(x)) for x in X]
    scaler=StandardScaler().fit(z[0])
    Z=[scaler.transform(x).astype(np.float32) for x in z]
    info=dict(manifest_sha256=stamp,seed=seed,arm=arm,classes=targets,features=feats,
              split={p:dict(n=len(frame),counts=cnt,pooled_index_sha256=array_hash(frame.index.to_numpy(dtype=np.int64)),y_sha256=array_hash(y)) for p,frame,cnt,y in zip(parts,sub,support,Y)},
              overlap={'float32':overlaps(X),'scaled':overlaps(Z)},metrics={})
    def record(key,pred,**extra):
        cm=confusion_matrix(Y[2],pred,labels=range(K))
        fs=f1_score(Y[2],pred,average=None,labels=range(K),zero_division=0)
        info['metrics'][key]=dict(macro_f1=float(fs.mean()),class_f1=fs.tolist(),confusion=cm.tolist(),accuracy=float(np.mean(Y[2]==pred)),**extra)
        emit('seed',seed,arm,key,'macro_f1',round(float(fs.mean()),6),'elapsed_s',round(time.monotonic()-start,1))
    dt=DecisionTreeClassifier(random_state=seed,max_depth=10).fit(X[0],Y[0])
    record('edge_dt_depth10',dt.predict(X[2]))
    scores={}
    for name,cfg in train.LGBM_GRID.items():
        m=train.make_tree('lgbm',seed,K,cfg=cfg).fit(X[0],Y[0])
        scores[name]=float(f1_score(Y[1],m.predict(X[1]),labels=range(K),average='macro',zero_division=0))
        if max(scores,key=scores.get)==name:best=m
    record('teacher_lgbm',best.predict(X[2]),config=max(scores,key=scores.get),validation=scores)
    enc=tte.TeacherThresholdEncoder(32).fit(best,len(feats))
    info['cuts']={str(j):v.tolist() for j,v in enc.thresholds.items()}
    A=[enc.augment(x,z) for x,z in zip(X,Z)]
    info['overlap']['tte_augmented']=overlaps(A)
    for name,inputs in [('mlp_ce',Z),('mlp_tte32_ce',A)]:
        train.set_seed(seed)
        net=models.MLPStudent(inputs[0].shape[1],K)
        init=hash_bytes(b''.join(p.detach().numpy().tobytes() for p in net.parameters()))
        res=train.train_nn(net,inputs[0],Y[0],inputs[1],Y[1],K,seed,**hyp)
        pred=train.predict_logits(net,inputs[2]).argmax(1)
        record(name,pred,initialization_sha256=init,epochs=int(res['epochs_run']),validation=res['val_hist'],inputs=int(inputs[0].shape[1]),params=int(models.n_params(net)))
    info['seconds']=time.monotonic()-start
    save(path,info)
for seed in seeds:
    poolidx,test=train_test_split(np.arange(len(obs)),stratify=obs.target,test_size=.3,random_state=seed)
    fit,val=train_test_split(poolidx,stratify=obs.target.iloc[poolidx],test_size=.1,random_state=seed)
    assert len(np.unique(np.concatenate([fit,val,test])))==len(obs)
    for flag in [False,True]:run_arm(seed,[fit,val,test],flag)
emit('DONE')

