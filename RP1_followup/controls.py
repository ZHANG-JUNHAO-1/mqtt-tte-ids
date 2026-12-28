"""Paired teacher-free controls for both six-class protocols. Run with python -I -B."""
import sys,os,argparse,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
D=HERE/'controls'
OUT=D/'runs'
BRANCHES={'normalized':'us','scaling':'sec'}
MODELS=['ple','supervised']
def run(branch,pr,seed,stamp):
    setup()
    import pandas as pd,numpy as np,data,encoders
    from sklearn.preprocessing import StandardScaler
    def canonical(root):
        out=[]
        for part in ['train70','test30']:
            raw=pd.read_csv(Path(root)/'Data/FINAL_CSV'/(part+'_reduced.csv'),low_memory=False)
            raw['mqtt.msg']=raw['mqtt.msg'].astype(str).str.replace(r'^([0-9]+)\.0$',r'\1',regex=True)
            out.append(data._encode(raw))
        return out
    loader=data.load_raw
    if branch=='normalized':data.load_raw=canonical
    try:s=data.make_split(str(BASE/'MQTTset'),pr,seed,cache={})
    finally:data.load_raw=loader
    unit=BRANCHES[branch]
    prefix=f'{pr}_{seed}_{unit}'
    old=OLD/branch/'results'
    ref=read(old/(prefix+'_tte_32.json'))
    splits={k:mem(s[k]) for p in PARTS for k in ['X'+p,'y'+p]}
    assert splits==ref['splits'] and ref['run']==sha(OLD/branch/'manifest.json')
    X,Y,Z=([s[q+p] for p in PARTS] for q in ('X','y','Z'))
    if unit=='us':
        j=s['feats'].index('tcp.time_delta')
        A=[np.sign(x[:,j:j+1])*np.log1p(np.abs(x[:,j:j+1])*np.float32(1e6)) for x in X]
        sc=StandardScaler().fit(A[0])
        for z,a in zip(Z,A):z[:,j:j+1]=sc.transform(a)
    extras=encoders.fit_transform(*X,Y[0],32,seed)
    tag=f'{branch}_{pr}_{seed}'
    for k in MODELS:
        dest=OUT/f'{tag}_{k}.json'
        if dest.exists():assert read(dest)['run']==stamp;continue
        *parts,meta=extras.pop(k)
        inputs=[np.ascontiguousarray(np.column_stack((z,b)),dtype=np.float32) for z,b in zip(Z,parts)]
        res,_=student(inputs,Y,6,seed)
        save(dest,dict(run=stamp,model=k,protocol=pr,seed=seed,branch=branch,unit=unit,
              classes=ref['classes'],rows=list(map(len,Y)),splits=splits,features=s['feats'],
              encoding=meta,reference_sha=sha(old/(prefix+'_tte_32.json')),**res))
        print(time.ctime(),tag,k,round(res['macro_f1'],6),round(res['seconds'],1),flush=True)
        del parts,inputs
    return tag
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--workers',type=int,choices=range(1,8),default=5)
    args=ap.parse_args()
    desc=dict(seeds=list(range(10)),branches=BRANCHES,protocols=['official','dedup'],models=MODELS,
        design='Append each training-only k=32 encoder to the original scaled inputs. Fixed original 64/32 network widths. Equal cap, not equal total parameters. Validate against archived split hashes. Revised normalized microseconds and historical seconds measured separately.',
        test='Exploratory; paired TTE minus PLE and TTE minus supervised. Exact two-sided signed-rank; Holm across eight contrasts (2 branches x 2 protocols x 2 controls).')
    lock,stamp=check(D,desc,['controls.py'])
    OUT.mkdir(exist_ok=True)
    todo=[(b,p,i) for i in range(10) for b in BRANCHES for p in ['official','dedup']
          if not all((OUT/f'{b}_{p}_{i}_{m}.json').exists() for m in MODELS)]
    launch(run,todo,args.workers,stamp)
    assert len(list(OUT.glob('*.json')))==80 and all(read(p)['run']==stamp for p in OUT.glob('*.json'))

