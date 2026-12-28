"""Reconstruct the split audit from source files independently of model outputs."""
from pathlib import Path
import sys, json, hashlib, csv
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE.parent)]
import common as c
from neural_split import load_arrays,partition,CLASSES
import numpy as np, pandas as pd
import data_ids2020 as original
from neural_split import DATA

def key(data,fields):
    t=pd.DataFrame(data,columns=fields)
    return t.groupby(list(t),sort=False,dropna=False).ngroup().to_numpy()

def audit():
    x,cols,y,g,source,outer=load_arrays()
    frame=original.load_raw(str(DATA))
    retrieved,labels=original._xy(frame,cols)
    assert np.array_equal(retrieved,x) and np.array_equal(labels,y)
    assert [v for v in frame.columns if v!='target']==cols
    assert tuple(original.CLASS_ORDER)==CLASSES
    assert set(cols).isdisjoint({'target','is_attack','label','source','index','time','timestamp','packet_id','ip_src','ip_dst','prt_src','prt_dst'})
    assert len(cols)==27 and np.isfinite(x).all()
    z=key(x,cols)
    h=pd.DataFrame({'target':y,'key':z})
    conflict=h.target.groupby(h.key).transform('nunique').to_numpy()>1
    info={(row['protocol'],row['seed']):row for row in c.read(HERE/'neural_support.json')}
    summary=[]
    cells=[]
    for seed in range(10):
        p=partition(seed)
        assert len(p)==2
        for arm,ix in p.items():
            meta=info[arm,seed]
            assert [hashlib.sha256(i.astype('<i8').tobytes()).hexdigest() for i in ix]==meta['indices']
            assert np.array_equal(np.sort(np.concatenate(ix)),np.arange(len(y)))
            positions=[cols.index(k) for k in meta['features']]
            assert np.array_equal(positions,np.flatnonzero(np.ptp(x[ix[0]],axis=0)>0))
            assert [c.mem(np.ascontiguousarray(x[i][:,positions])) for i in ix]==meta['hashes']
            assert [c.mem(y[i]) for i in ix]==meta['labels']
            if arm=='group':
                for h1,h2 in [(0,1),(0,2),(1,2)]:
                    assert not np.isin(g[ix[h2]],g[ix[h1]]).any()
                    assert not np.isin(z[ix[h2]],z[ix[h1]]).any()
            for n,i in enumerate(ix):
                subset=['fit','validation','test'][n]
                keys=y[i]
                for j,cl in enumerate(CLASSES):
                    q=i[keys==j]
                    count=np.bincount(g[q])
                    ct=np.bincount(z[q])
                    summary.append(dict(seed=seed,protocol=arm,subset=subset,label=cl,rows=len(q),
                     no_iat_groups=int(np.count_nonzero(count)),largest_no_iat=int(count.max()),
                     full_inputs=int(np.count_nonzero(ct)),largest_full=int(ct.max()),
                     conflicting_full_rows=int(conflict[q].sum())))
                    for f in np.unique(source):
                        cells.append(dict(seed=seed,protocol=arm,subset=subset,label=cl,capture=f,rows=int((source[q]==f).sum())))
    cnt=pd.DataFrame(cells)
    assert (cnt.groupby(['seed','subset','capture','label']).rows.nunique()==1).all()
    cnt.to_csv(HERE/'neural'/'class_capture_support.csv',index=False,lineterminator='\n')
    detail=pd.DataFrame(summary)
    detail.to_csv(HERE/'neural'/'pattern_support.csv',index=False,lineterminator='\n')
    print('All inputs match the original loader exactly before training-only feature selection.')
    print('All 20 partitions confirmed. The fit, validation and test sets have matched capture/class counts across both arms.')
    print(detail.query("protocol=='group' and subset=='test' and label=='scan'").to_string(index=False))
    print(detail.query("seed==0 and protocol=='group' and subset=='test'").to_string(index=False))
    print(cnt.query("seed==0 and protocol=='group' and label=='scan' and rows>0").to_string(index=False))
if __name__=='__main__':audit()

