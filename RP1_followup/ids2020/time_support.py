"""Describe within-capture temporal support, without fitting a classifier."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[k]='1'

import argparse, json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
def filehash(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()

def audit(root):
    check=json.loads((HERE/'packet_audit.json').read_text(encoding='utf-8'))
    assert len(check['files'])==5
    assert check['script_sha256']==filehash(HERE/'packet_audit.py')
    rows=[]
    for item in check['files']:
        stem=item['capture']
        path=root/'biflow'/('biflow_'+stem+'.csv')
        assert filehash(path)==item['biflow_sha256']
        df=pd.read_csv(path)
        with np.load(HERE/('scratch_'+stem+'.npz'),allow_pickle=False) as q:
            good=q['good']
            first,last=q['first'],q['last']
        assert len(df)==len(good) and int(good.sum())==item['verified']
        assert np.all(last[good]>=first[good])
        cut=int(np.quantile(first[good],.70,method='higher'))
        for attack in sorted(df.is_attack.unique()):
            in_class=df.is_attack.to_numpy()==attack
            m=good&in_class
            if not m.any():
                rows.append(dict(capture=stem,is_attack=int(attack),rows=in_class.sum(),verified=0))
                continue
            # For any threshold t require latest_train < t <= earliest_test. The optimum
            # smaller side must be attained at one of the start times of the retained flows.
            starts=np.sort(first[m])
            ends=np.sort(last[m])
            n=len(starts)
            tr=np.searchsorted(ends,starts,side='left')
            te=n-np.searchsorted(starts,starts,side='left')
            counts=np.minimum(tr,te)
            j=int(np.argmax(counts))
            na=int((ends<cut).sum())
            nb=int((starts>=cut).sum())
            rows.append(dict(capture=stem,is_attack=int(attack),rows=in_class.sum(),verified=n,
                             median_duration_seconds=float(np.median((last[m]-first[m])/1e6)),
                             split70_train=na,split70_test=nb,split70_purge=n-na-nb,
                             max_smaller_side=int(counts[j]),maximin_train=int(tr[j]),
                             maximin_test=int(te[j]),maximin_purge=n-int(tr[j])-int(te[j])))
    table=pd.DataFrame(rows)
    table.to_csv(HERE/'time_support.csv',index=False,lineterminator='\n')
    print(table.to_string(index=False))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    audit(p.parse_args().root)

