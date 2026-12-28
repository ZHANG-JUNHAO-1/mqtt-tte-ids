"""IDS2020 pattern holdout on bidirectional flows, with matched random-row controls."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[k]='1'

import argparse, json, sys, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import confusion_matrix, f1_score

HERE = Path(__file__).resolve().parent
CLASSES = ('normal','mqtt_bruteforce','sparta','scan')
SEEDS = range(10)
def filehash(p):
    with p.open('rb') as fp: return hashlib.file_digest(fp,'sha256').hexdigest()
def fingerprints(a):
    return hashlib.sha256(np.asarray(a, dtype='<i8').tobytes()).hexdigest()
def csv(name, rows):
    pd.DataFrame(rows).to_csv(HERE/(name+'.csv'),index=False,lineterminator='\n')

def load(root):
    files=sorted((root/'biflow').glob('biflow_*.csv'))
    assert len(files)==5
    parts, meta=[],[]
    for path in files:
        d=pd.read_csv(path)
        stem=path.stem[7:]
        label='scan' if stem in ['scan_A','scan_sU'] else stem
        assert d.is_attack.isin([0,1]).all()
        y=np.where(d.is_attack==1,CLASSES.index(label),0)
        a=d.ip_src.astype(str)+':'+d.prt_src.astype(str)
        b=d.ip_dst.astype(str)+':'+d.prt_dst.astype(str)
        endpoints=pd.DataFrame({'lo':a.where(a.lt(b),b),'hi':b.where(a.lt(b),a)})
        meta.append(dict(file=path.name,sha256=filehash(path),rows=len(d),
                 within_file_endpoint_pairs=len(endpoints.drop_duplicates()),
                 **dict(zip(CLASSES,np.bincount(y,minlength=4)))))
        assert meta[-1]['within_file_endpoint_pairs']==len(d)
        x=d.drop(columns=['ip_src','ip_dst','prt_src','prt_dst','is_attack'])
        x['label']=y
        x['source']=stem
        parts.append(x)
    csv('capture_support',meta)
    frame=pd.concat(parts,ignore_index=True)
    source=frame.pop('source').to_numpy()
    y=frame.pop('label').to_numpy(dtype=np.int64)
    assert len(y)==259379 and frame.shape[1]==27
    assert not any('timestamp' in c.lower() for c in frame.columns)
    return frame,source,y,meta

def group_id(frame):
    return frame.groupby(list(frame.columns),dropna=False,sort=False).ngroup().to_numpy(dtype=np.int64)

def prep(frame,y):
    # The optional historical cleaning is based on source precision before float32 conversion.
    raw_ids=group_id(frame)
    ky=pd.DataFrame({'i':raw_ids,'y':y})
    cleaned=(~ky.duplicated() & (ky.y.groupby(ky.i).transform('nunique')==1)).to_numpy()
    assert cleaned.sum()==206642 and np.bincount(y[cleaned]).tolist()==[177894,14544,14116,88]
    df=frame.astype(np.float32).replace([np.inf,-np.inf],0).fillna(0)
    fields=[c for c in frame if not c.endswith('_iat')]
    assert len(fields)==19
    g=group_id(df[fields])
    exact=group_id(df)
    return cleaned,df,g,exact,fields

def group_holdout(y,g,seed):
    # Group identities depend only on non-IAT features. Labels serve only to balance partition sizes.
    # Assign a mixed-label group to the class with the largest count (ties: lowest class index).
    groups,group_idx=np.unique(g,return_inverse=True)
    counts=np.bincount(group_idx*4+y,minlength=len(groups)*4).reshape(-1,4)
    dominant=counts.argmax(1)
    chosen=np.zeros(len(groups),dtype=bool)
    for i in range(4):
        members=np.flatnonzero(dominant==i)
        assert len(members)>1
        candidates=np.random.default_rng([seed,i,11]).permutation(members)
        size=counts[candidates].sum(axis=1)
        cut=1+int(np.argmin(np.abs(np.cumsum(size)[:-1]-.30*size.sum())))
        chosen[candidates[:cut]]=True
    test=chosen[group_idx]
    assert not np.intersect1d(g[test],g[~test]).size
    return test

def matched_random(y,source,test,seed):
    # Random comparator exactly matches held-out class-by-capture cell sizes.
    rng=np.random.default_rng([seed,23])
    flags=np.zeros(len(y),dtype=bool)
    for group in np.unique(source):
        for i in range(4):
            idx=np.flatnonzero((source==group)&(y==i))
            if len(idx):
                flags[rng.choice(idx,size=test[idx].sum(),replace=False)]=True
                assert test[idx].sum()==flags[idx].sum()
    assert np.array_equal(np.bincount(y[test]),np.bincount(y[flags]))
    return flags

def evaluate(df,y,idx,g,exact,test,seed,name,mode):
    train=~test
    fit=idx[train]
    out=idx[test]
    assert np.all(np.bincount(y[out],minlength=4)>0) and np.all(np.bincount(y[fit],minlength=4)>0)
    x=df.to_numpy(dtype=np.float32,copy=False)
    variable=np.ptp(x[fit],axis=0)>0
    # Retain all 27 fields for overlap accounting. Training-constant fields cannot split the fitted tree.
    model=DecisionTreeClassifier(max_depth=10,random_state=seed).fit(x[fit][:,variable],y[fit])
    pred=model.predict(x[out][:,variable])
    fc=f1_score(y[out],pred,labels=np.arange(4),average=None,zero_division=0)
    cm=confusion_matrix(y[out],pred,labels=np.arange(4))
    seen=np.isin(g[out],g[fit])
    raw=np.isin(exact[out],exact[fit])
    projected=df.loc[:,variable]
    if mode=='group':
        cols=[c for c in projected if not c.endswith('_iat')]
        # Check for projection-induced collisions if another constant field was dropped.
        gp=group_id(projected[cols])
        assert not np.isin(gp[out],gp[fit]).any(), (name,mode,seed,list(df.columns[~variable]))
        assert not seen.any() and not raw.any()
    row=dict(dataset=name,mode=mode,seed=seed,train_rows=len(fit),test_rows=len(out),
             features=int(variable.sum()),macro_f1=fc.mean(),accuracy=np.mean(y[out]==pred),
             non_iat_overlap=seen.mean(),exact_overlap=raw.mean(),
             train_indices_sha256=fingerprints(fit),test_indices_sha256=fingerprints(out),
             confusion_json=json.dumps(cm.tolist(),separators=(',',':')))
    for i,c in enumerate(CLASSES):
        m=y[out]==i
        row.update({'f1_'+c:fc[i],'test_'+c:int(m.sum()),'seen_'+c:seen[m].mean(),
                    'exact_'+c:raw[m].mean(),'test_groups_'+c:len(np.unique(g[out][m]))})
    return row

def study(root):
    frame,source,y,meta=load(root)
    keep,df,g,exact,fields=prep(frame,y)
    plan=dict(python=sys.version,numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__,
              script_sha256=filehash(Path(__file__)),features=list(df.columns),pattern_fields=fields,
              split='Fit a depth-10 tree with all varying input fields on each non-test subset. No tuning or validation.',
              design='Within dominant-class strata, permute whole non-IAT patterns and choose the prefix closest to 30% of rows. Match random controls within source file by class. No identifiers enter the model.',
              seeds=list(SEEDS),classes=CLASSES,rows=len(df),encoding='float32',index_definition='Zero-based ascending ordinal in concatenated biflow CSVs, sorted by filename.',
              primary='all',sensitivity='clean',classes_present_per_source=[list(np.flatnonzero([r[c] for c in CLASSES]).astype(int).tolist()) for r in meta])
    (HERE/'manifest.json').write_text(json.dumps(plan,indent=2)+'\n',encoding='utf-8')
    pairs,rows,profiles=[],[],[]
    for name,idx in [('all',np.arange(len(y))),('clean',np.flatnonzero(keep))]:
        for i,label in enumerate(CLASSES):
            z=idx[y[idx]==i]
            ids,size=np.unique(g[z],return_counts=True)
            profiles.append(dict(dataset=name,label=label,n=len(z),groups=len(ids),
                           largest=int(size.max()),second=int(np.sort(size)[-2])))
        csv('pattern_counts',profiles)
        for seed in SEEDS:
            test=group_holdout(y[idx],g[idx],seed)
            flags=matched_random(y[idx],source[idx],test,seed)
            q=[]
            for mode,t in [('group',test),('row',flags)]:
                r=evaluate(df,y,idx,g,exact,t,seed,name,mode)
                q.append(r)
            rows.extend(q)
            a,b=q
            pairs.append(dict(dataset=name,seed=seed,group=a['macro_f1'],row=b['macro_f1'],
                              group_minus_row=a['macro_f1']-b['macro_f1'],matched_test_rows=a['test_rows']))
            print(name,seed,len(idx),a['test_rows'],'group',round(a['macro_f1'],6),'row',round(b['macro_f1'],6),'scan',a['test_scan'],flush=True)
            csv('scores',rows)
            csv('pairs',pairs)
    for name,tab in pd.DataFrame(pairs).groupby('dataset'):
        print(name,tab[['group','row','group_minus_row']].agg(['mean','std','min','max']).to_string(),flush=True)
    table=pd.DataFrame(rows)
    summary=[]
    for (dataset,mode),block in table.groupby(['dataset','mode']):
        for field in ['macro_f1','accuracy','non_iat_overlap','exact_overlap']+['f1_'+c for c in CLASSES]+['seen_'+c for c in CLASSES]:
            s=block[field]
            summary.append(dict(dataset=dataset,mode=mode,metric=field,runs=len(s),mean=s.mean(),sd=s.std(),minimum=s.min(),maximum=s.max()))
    csv('summary',summary)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('root',type=Path)
    study(ap.parse_args().root)

