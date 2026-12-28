"""Split helpers for the supplementary IDS2020 neural sensitivity study."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE.parent)]
import common
import numpy as np
import pandas as pd
import pattern_study as patterns
from sklearn.preprocessing import StandardScaler
from functools import lru_cache
CLASSES=patterns.CLASSES
MODELS=['raw','teacher','tte','supervised','ple']
DATA=next(common.BASE.glob('*IDS2020*/biflow')).parent

@lru_cache(1)
def load_arrays():
    parts=[]
    sources=[]
    for item in pd.read_csv(HERE/'capture_support.csv').itertuples():
        path=DATA/'biflow'/item.file
        assert common.sha(path)==item.sha256
        d=pd.read_csv(path)
        scenario=path.stem[7:]
        label='scan' if scenario.startswith('scan_') else scenario
        d['target']=np.where(d.is_attack==1,CLASSES.index(label),0)
        parts.append(d.drop(columns=['ip_src','ip_dst','prt_src','prt_dst','is_attack']))
        sources.extend([scenario]*len(d))
    f=pd.concat(parts,ignore_index=True)
    y=f.pop('target').to_numpy(dtype=np.int64)
    x=f.astype(np.float32).replace([np.inf,-np.inf],0).fillna(0)
    fields=[c for c in x if not c.endswith('_iat')]
    g=patterns.group_id(x[fields])
    assert len(fields)==19 and len(f)==259379 and len(np.unique(g))==28112
    source=np.asarray(sources)
    assert tuple(np.bincount(y))==(188378,14544,14116,42341)
    outer=pd.read_csv(HERE/'scores.csv')
    return x.to_numpy(),list(x),y,g,source,outer

def validation(y,g,seed):
    ids,index=np.unique(g,return_inverse=True)
    counts=np.bincount(index*4+y,minlength=len(ids)*4).reshape(-1,4)
    dominant=counts.argmax(1)
    selected=np.zeros(len(ids),dtype=bool)
    for c in range(4):
        members=np.flatnonzero(dominant==c)
        assert len(members)>=3
        rng=np.random.default_rng([seed,c,290])
        target=.10*counts[members].sum()
        options=[]
        for _ in range(16):
            order=rng.permutation(members)
            size=counts[order].sum(axis=1)
            err=np.abs(size.cumsum()[:-2]-target)
            n=int(np.argmin(err))
            options.append((err[n],order[:n+1]))
        selected[min(options,key=lambda v:v[0])[1]]=True
    return selected[index]

def partition(seed):
    x,cols,y,g,source,outer=load_arrays()
    test=patterns.group_holdout(y,g,seed)
    rand=patterns.matched_random(y,source,test,seed)
    val=np.zeros_like(test)
    val[~test]=validation(y[~test],g[~test],seed)
    val_rand=np.zeros_like(rand)
    # Reassign within each label and capture, matching the validation counts of the group arm.
    rng=np.random.default_rng([seed,291])
    for capture in np.unique(source):
        for c in range(4):
            cell=(y==c)&(source==capture)
            n=int((cell&val).sum())
            ids=np.flatnonzero(cell&~rand)
            if n:val_rand[rng.choice(ids,size=n,replace=False)]=True
            assert (cell&val_rand).sum()==n
    result={}
    for mode,t,v in [('group',test,val),('row',rand,val_rand)]:
        ix=[np.flatnonzero(~(t|v)),np.flatnonzero(v),np.flatnonzero(t)]
        ref=outer[(outer.dataset=='all')&(outer['mode']==mode)&(outer.seed==seed)].iloc[0]
        assert patterns.fingerprints(ix[2])==ref.test_indices_sha256
        assert patterns.fingerprints(np.flatnonzero(~t))==ref.train_indices_sha256
        assert not np.any(t&v) and sum(map(len,ix))==len(y)
        result[mode]=ix
    return result

def parts(seed,mode,ix):
    x,cols,y,g,source,outer=load_arrays()
    use=np.flatnonzero(np.ptp(x[ix[0]],axis=0)>0)
    feat=[cols[i] for i in use]
    X=[np.ascontiguousarray(x[a][:,use]) for a in ix]
    Y=[y[a] for a in ix]
    G=[g[a] for a in ix]
    assert all(np.bincount(a,minlength=4).min()>0 for a in Y)
    assert all(k not in feat for k in ['ip_src','ip_dst','prt_src','prt_dst','target','source','is_attack'])
    R=[np.sign(a)*np.log1p(np.abs(a)) for a in X]
    z=StandardScaler().fit(R[0])
    Z=[np.ascontiguousarray(z.transform(a),dtype=np.float32) for a in R]
    assert all(np.isfinite(a).all() for a in Z)
    counts=[np.bincount(a,minlength=4).tolist() for a in Y]
    pairs=[(0,1),(0,2),(1,2)]
    intersections=[int(np.intersect1d(G[i],G[j]).size) for i,j in pairs]
    if mode=='group':assert not any(intersections)
    # Additional audit in the projected and standardized feature spaces.
    def count_hits(arrays):
        ids=patterns.group_id(pd.DataFrame(np.vstack(arrays)))
        gp=np.split(ids,np.cumsum(list(map(len,ix)))[:-1])
        return [int(np.isin(gp[j],gp[i]).sum()) for i,j in pairs]
    non_iat=[i for i,k in enumerate(feat) if not k.endswith('_iat')]
    proj=count_hits([a[:,non_iat] for a in X])
    std=count_hits(Z)
    scaled_proj=count_hits([a[:,non_iat] for a in Z])
    details=dict(protocol=mode,seed=seed,classes=list(CLASSES),features=feat,counts=counts,
                 indices=list(map(patterns.fingerprints,ix)),hashes=list(map(common.mem,X)),
                 labels=list(map(common.mem,Y)),scaled_hashes=list(map(common.mem,Z)),
                 groups_per_class=[[int(np.unique(q[l==c]).size) for c in range(4)] for q,l in zip(G,Y)],
                 group_overlap=intersections,projected_non_time_hits=proj,
                 scaled_non_time_hits=scaled_proj,scaled_full_hits=std)
    return X,Y,Z,details

def preflight():
    records=[]
    for seed in range(10):
        split=partition(seed)
        counts=[]
        for mode,ix in split.items():
            X,Y,Z,meta=parts(seed,mode,ix)
            counts.append(meta['counts'])
            if mode=='group':
                print(seed,'counts',meta['counts'],'scan_groups',[c[3] for c in meta['groups_per_class']],
                      'hits',meta['projected_non_time_hits'],meta['scaled_non_time_hits'],meta['scaled_full_hits'],flush=True)
            records.append(meta)
            del X,Y,Z
        assert counts[0]==counts[1]
    common.save(HERE/'neural_support.json',records)
if __name__=='__main__':preflight()

