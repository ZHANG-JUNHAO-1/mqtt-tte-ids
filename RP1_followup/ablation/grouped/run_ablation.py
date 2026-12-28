"""Pattern-isolated MQTTset sensitivity analysis. No raw data are written."""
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
    method='Historical full-feature cleaning. Keep all original cleaned rows sharing identical non-time patterns together. Group keys use signed log1p on float32 for all non-time columns. Holdout and validation sharing is checked after fit-only feature selection and standardization.',
    split='Paired 63/7/30 target fractions. Draw 16384 seeded candidates for groups containing any non-DoS packet. Require all classes in all parts and protect fit feature variability. Minimize the sum over five non-DoS classes and 3 partitions of squared differences between assigned and target class fractions divided by target fraction. Four passes of single-group local improvement. DoS-only groups assigned by cumulative rows in independently shuffled order from the same seeded generator. No score-based choice.',
    purpose='Sensitivity diagnostic conditioned on features not seen during fitting. Repeated overlapping splits on one cleaned sample, not an estimate for new sites or TCP flows.',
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
full=[c for c in df if c!='target']
gid=df.groupby(full,dropna=False,sort=False).ngroup()
assert gid.notna().all()
conf=df.target.groupby(gid).transform('nunique').gt(1)
keep=~gid.duplicated() & ~conf
obs=df[keep]
assert not obs.duplicated(full).any()
del df,gid,conf,keep
# Coarsen to the actual model precision and group after the nonlinear transform.
V,labels=data._xy(obs,cols)
V=np.sign(V)*np.log1p(np.abs(V))
V[V==0]=0
assert np.isfinite(V).all()
gid2=pd.DataFrame(V).groupby(list(range(V.shape[1])),sort=False,dropna=False).ngroup().to_numpy()
tab=np.zeros((int(gid2.max())+1,K),dtype=np.int64)
np.add.at(tab,(gid2,labels),1)
dos=targets.index('dos')
others=[i for i in range(K) if i!=dos]
rare=np.flatnonzero(tab[:,others].sum(axis=1)>0)
major=np.flatnonzero(tab[:,others].sum(axis=1)==0)
tot=tab.sum(axis=0)
assert len(obs)==107773 and len(rare)>0 and len(major)>0

_,first=np.unique(gid2,return_index=True)
rare_key=V[first[rare]]
dos_only_key=V[first[major]]
var_test=[rare_key[:,j]!=dos_only_key[0,j] for j in range(V.shape[1])
          if np.ptp(dos_only_key[:,j])==0 and np.ptp(V[:,j])>0]

def grouped_split(seed):
    # Assign groups that contain non-DoS classes jointly. Fix the random budget
    # and objective before any fits. All 6 classes must occur in every partition.
    rng=np.random.default_rng(seed)
    frac=np.array([.63,.07,.30])
    tt=tab[rare][:,others]
    target=tt.sum(axis=0)
    best=None
    n_ok=0
    for block in range(16):
        u=rng.random((1024,len(rare)))
        a=(u<.63).astype(float)@tt
        b=(u>=.70).astype(float)@tt
        counts=np.stack([a,target-a-b,b],axis=1)
        valid=np.all(counts>0,axis=(1,2))
        # If a feature varies only in rare groups, require at least one
        # different value in fit. Otherwise fit-only masking could merge keys.
        for changed in var_test:
            valid&=(u[:,changed]<.63).any(axis=1)
        n_ok+=int(valid.sum())
        # Equal class weight. Inverse expected partition fraction weights the
        # small validation allocation more than unweighted L2 would.
        err=(((counts/target-frac[None,:,None])**2)/frac[None,:,None]).sum(axis=(1,2))
        err[~valid]=np.inf
        j=int(np.argmin(err))
        if valid[j] and (best is None or err[j]<best[0]):
            best=float(err[j]),block*1024+j,u[j].copy()
    if best is None:raise RuntimeError('No admissible assignment')
    score,candidate,u=best
    assign=np.full(len(tab),-1,dtype=np.int8)
    assign[rare]=np.where(u<.63,0,np.where(u>=.70,2,1))
    # Four seeded passes for local improvement of the exact same objective.
    # A move may not remove an entire class or defeat the fit-variation rule.
    initial_score=score
    rare_assign=assign[rare].copy()
    totals=np.stack([tt[rare_assign==q].sum(0) for q in range(3)])
    for _ in range(4):
        for i in rng.permutation(len(rare)):
            source=int(rare_assign[i])
            if source==0 and any(mask[i] and np.sum(mask & (rare_assign==0))==1 for mask in var_test):continue
            proposal=None
            for dest in range(3):
                if dest==source:continue
                current=totals.copy()
                current[source]-=tt[i]
                current[dest]+=tt[i]
                if np.any(current<=0):continue
                value=float((((current/target-frac[:,None])**2)/frac[:,None]).sum())
                if value+1e-14<score:
                    score=value
                    proposal=(current,dest)
            if proposal is not None:
                totals,rare_assign[i]=proposal
    assign[rare]=rare_assign
    # DoS-only keys supply the remaining counts. Choose whole-key cut points
    # on an independent random ordering, nearest each cumulative target.
    order=rng.permutation(major)
    mass=tab[order,dos].cumsum()
    goals=tot[dos]*frac[:2]-np.bincount(assign[rare],weights=tab[rare,dos],minlength=3)[:2]
    cut1,cut2=[1+int(np.argmin(np.abs(mass-goal))) for goal in goals.cumsum()]
    assert 0<cut1<cut2<len(major)
    for i,g in enumerate((order[:cut1],order[cut1:cut2],order[cut2:])):assign[g]=i
    assert np.all(assign>=0)
    split=[rng.permutation(np.flatnonzero(assign[gid2]==i)) for i in range(3)]
    actual=np.stack([tab[assign==i].sum(axis=0) for i in range(3)])
    assert np.all(actual>0)
    stats=dict(seed=seed,admissible=n_ok,candidate=candidate,score=score,initial_score=initial_score)
    for i,p in enumerate(parts):
        stats[p]=dict(rows=actual[i].tolist(),groups=int((assign==i).sum()),groups_per_class=(tab[assign==i]>0).sum(axis=0).tolist(),fractions=(actual[i]/tot).tolist())
    return split,stats
emit('Total rows, keys, non-DoS-containing keys, multi-label keys:',len(obs),len(tab),len(rare),int(((tab>0).sum(axis=1)>1).sum()))
assert len(tab)==82390 and len(rare)==252
assert tot.tolist()==[7337,90572,3340,3703,2580,241]
assert int(((tab>0).sum(axis=1)>1).sum())==30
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
# Prepare and commit all folds before fitting any model.
splits={}
support=[]
for seed in seeds:
    split,stats=grouped_split(seed)
    assert len(np.unique(np.concatenate(split)))==len(obs)
    for i,p in enumerate(parts):
        assert not any(np.isin(gid2[split[i]],gid2[v]).any() for v in split[:i])
        stats[p]['group_id_sha256']=array_hash(np.unique(gid2[split[i]]))
        for j,label in enumerate(targets):
            support.append(dict(seed=seed,partition=p,label=label,rows=stats[p]['rows'][j],
                                groups=stats[p]['groups_per_class'][j],fraction=stats[p]['fractions'][j]))
    save(out/f'split_{seed}.json',stats)
    splits[seed]=split
    emit('seed',seed,'test counts',stats['test']['rows'],'test groups per class',stats['test']['groups_per_class'])
pd.DataFrame(support).to_csv(out/'support.csv',index=False)
for seed in seeds:
    for flag in [False,True]:run_arm(seed,splits[seed],flag)
emit('DONE')

