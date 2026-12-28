"""Recompute group integrity and leakage diagnostics from generated splits, independent of scores."""
import sys,os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
from stream import split,scaling,oof_ids,D,META
import numpy as np
import pandas as pd

def IDs(x):
    x=np.ascontiguousarray(x.copy())
    x[x==0.]=0.
    return x.view(np.dtype((np.void,x.dtype.itemsize*x.shape[1]))).ravel()
def main():
    out=[]
    archive=pd.read_csv(OLD/'group/results/stream_partitions.csv')
    for i in range(10):
        ref=archive[archive.seed==i]
        for a in ['stream','row']:
            X,Y,G,meta=split(i,a)
            b=read(META/f'{a}_{i}.json')
            assert all(b[k]==v for k,v in meta.items())
            assert np.array_equal(ref.test_rows,np.bincount(Y[2]))
            if a=='stream':
                assert b['group_overlap']==[0]*3 and not any(b['fold_stream_intersection'])
                assert b['streams'][2]==ref.test_streams.tolist()
                assert sum(len(g) for g in b['train_val_test_groups'])==3381
            f=oof_ids(Y[0],G[0],i,a)
            assert mem(f)==b['fold_hash']
            j=b['features'].index('tcp.time_delta')
            Z=scaling(X,j)
            assert b['scaled_hashes']==list(map(mem,Z))
            seen=np.isin(G[2],np.concatenate(G[:2]))
            if a=='stream':assert not seen.any()
            for space,mat in [('unscaled',X),('scaled',Z)]:
                for cond,idx in [('all',np.arange(len(b['features']))),('no_time',np.delete(np.arange(len(b['features'])),j))]:
                    tr,va,te=[IDs(x[:,idx]) for x in mat]
                    m=np.isin(te,tr);n=m|np.isin(te,va)
                    if space=='unscaled':
                        k='novel_counts' if cond=='all' else 'new_pattern_counts'
                        assert b[k]==np.bincount(Y[2][~n],minlength=5).tolist()
                    for ix,c in enumerate(b['classes']+['all']):
                        t=Y[2]==ix if ix<5 else np.ones(len(te),bool)
                        out.append(dict(protocol=a,seed=i,space=space,columns=cond,label=c,
                             test_n=int(t.sum()),seen_stream_frac=seen[t].mean(),fit_overlap_frac=m[t].mean(),
                             fit_or_val_overlap_frac=n[t].mean(),novel_n=int((~n[t]).sum())))
        print('Split hash, count, fold, overlap checks passed',i,flush=True)
    frame=pd.DataFrame(out)
    frame.to_csv(D/'overlap_detail.csv',index=False,lineterminator='\n')
    means=frame.groupby(['protocol','space','columns','label'],sort=False)[['seen_stream_frac','fit_overlap_frac','fit_or_val_overlap_frac','novel_n']].mean()
    means.to_csv(D/'overlap_means.csv',lineterminator='\n')
    print(means.xs('all',level='label').round(6).to_string())
if __name__=='__main__':main()
