"""Check saved metrics against confusion matrices. Make paired, descriptive summaries."""
import hashlib, json, argparse
from pathlib import Path
import pandas as pd
import numpy as np
ap=argparse.ArgumentParser(description=__doc__)
ap.add_argument('--out',type=Path,default=Path(__file__).resolve().parent)
out=ap.parse_args().out
def read(path):return json.loads(path.read_text(encoding='utf-8'))
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def save(name,records):
    pd.DataFrame(records).to_csv(out/(name+'.csv'),index=False,lineterminator='\n')
mf=out/'manifest.json'
cfg=read(mf)
script=out/'run_ablation.py'
if not script.exists():
    root=Path(__file__).resolve().parent
    script=(root/'grouped' if (out/'split_0.json').exists() else root)/'run_ablation.py'
assert digest(script)==cfg['script']
names=cfg['classes']
results=[]
checks=[]
pairs=[]
for seed in cfg['seeds']:
    arms={}
    for arm in ('with_time','without_time'):
        r=read(out/'results'/f's{seed}_{arm}.json')
        assert r['seed']==seed and r['arm']==arm and r['manifest_sha256']==digest(mf) and r['classes']==names
        assert ('tcp.time_delta' in r['features'])==(arm=='with_time')
        assert all(min(part['counts'])>0 and sum(part['counts'])==part['n'] for part in r['split'].values())
        assert set(r['metrics'])==set(cfg['models'])
        for field,ov in r['overlap'].items():
            assert max(ov.values())==0
            checks.append(dict(seed=seed,arm=arm,representation=field,**ov))
        for name,rec in r['metrics'].items():
            c=np.asarray(rec['confusion'],dtype=np.int64)
            counts=c.sum(1)
            assert (c>=0).all() and counts.tolist()==r['split']['test']['counts']
            fs=2*c.diagonal()/(counts+c.sum(0))
            assert np.allclose(fs,rec['class_f1'],atol=1e-12,rtol=0)
            assert abs(rec['macro_f1']-fs.mean())<1e-12 and abs(rec['accuracy']-np.trace(c)/c.sum())<1e-12
            results.append(dict(seed=seed,arm=arm,model=name,macro_f1=rec['macro_f1'],accuracy=rec['accuracy'],**{'f1_'+k:v for k,v in zip(names,fs)}))
        arms[arm]=r
    assert arms['with_time']['split']==arms['without_time']['split']
    if (out/f'split_{seed}.json').exists():
        groups=read(out/f'split_{seed}.json')
        assert all(groups[p]['rows']==q['counts'] for p,q in arms['with_time']['split'].items())
        assert sum(groups[p]['groups'] for p in ('fit','val','test'))==82390
    assert [k for k in arms['with_time']['features'] if k!='tcp.time_delta']==arms['without_time']['features']
    def f(arm,model):return arms[arm]['metrics'][model]['macro_f1']
    for model in cfg['models']+['tte_minus_mlp']:
        def score(arm):
            if model=='tte_minus_mlp':return f(arm,'mlp_tte32_ce')-f(arm,'mlp_ce')
            return f(arm,model)
        left,right=score('with_time'),score('without_time')
        pairs.append(dict(seed=seed,model=model,with_time=left,without_time=right,with_minus_without=left-right))
save('scores',results)
save('overlap',checks)
save('pairs',pairs)
summary=[]
for model,g in pd.DataFrame(pairs).groupby('model',sort=False):
    mean=lambda col:float(g[col].mean())
    sd=lambda col:float(g[col].std(ddof=1))
    row=dict(model=model,n_seeds=len(g),with_time_mean=mean('with_time'),with_time_sd=sd('with_time'),
             without_time_mean=mean('without_time'),without_time_sd=sd('without_time'),
             delta_mean=mean('with_minus_without'),delta_sd=sd('with_minus_without'),
             positive=int((g.with_minus_without>0).sum()),zero=int((g.with_minus_without==0).sum()),
             negative=int((g.with_minus_without<0).sum()))
    summary.append(row)
save('summary',summary)
print('Verified',len(results),'confusion matrices, paired fit/validation/test indices and labels, all classes present, zero between-partition exact vector hits for float32, scaled and TTE-augmented inputs.')
print(pd.DataFrame(summary).to_string(index=False))
print('Results are descriptive only. The same population is reused across seeds.')

