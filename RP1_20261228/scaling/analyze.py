"""Paired scaling results, diagnostics and reanalysis of the main comparisons."""
from pathlib import Path
import json,argparse,hashlib,itertools
import numpy as np
import pandas as pd
from scipy.stats import rankdata
H=Path(__file__).resolve().parent
M=json.loads((H/'manifest.json').read_text())
def load(p):return [json.loads(s) for s in p.read_text(encoding="utf8").splitlines() if s.strip()]
def write(df,name):df.to_csv(H/(name+'.csv'),index=False,float_format='%.12g')
def paired(x,n,group,p):
    x=np.asarray(x,dtype=float)
    assert x.shape==(10,) and np.isfinite(x).all()
    # Discard zeros, use midranks, enumerate every sign assignment.
    y=x[x!=0]
    r=rankdata(abs(y))
    perms=np.asarray(list(itertools.product([-1,1],repeat=len(y))))
    pv=float(np.mean(abs(perms@r)>=abs(np.sign(y)@r)-1e-12))
    return dict(protocol=group,contrast=n,family=p,mean=x.mean(),sd=x.std(ddof=1),median=np.median(x),
         min=x.min(),max=x.max(),wins=sum(x>0),losses=sum(x<0),ties=sum(x==0),p=pv)
def adjust(lst):
    q=0
    for i,row in enumerate(sorted(lst,key=lambda x:x['p'])):
        q=min(1.,max(q,row['p']*(len(lst)-i)))
        row['holm']=q
    return lst
def main_stats(repo):
    main=pd.DataFrame([r for name in ['mqttset','ids2020'] for r in load(repo/'results/main'/(name+'.jsonl'))])
    assert len(main)==400
    tab=[]; extras=[]; means=[]
    for ds,pr,tag in [('mqttset','dedup','MQTT-D'),('mqttset','official','MQTT-O'),('ids2020','dedup','IDS-D'),('ids2020','naive','IDS-R')]:
        frame=main[(main.dataset==ds)&(main.protocol==pr)]
        table=frame.pivot(index='seed',columns='model',values='macro_f1').sort_index()
        assert table.index.tolist()==list(range(10)) and not table.isna().any().any()
        for model in table:
            means.append(dict(protocol=tag,model=model,mean=table[model].mean(),sd=table[model].std()))
        for a,b in [('mlp_kd','mlp_ce'),('mlp_tte32_ce','mlp_ce'),('mlp_tte32_kd','mlp_tte32_ce'),('mlp_tte32_ce','edge_dt_depth10'),('mlp_tte32_ce','teacher_lgbm')]:
            tab.append(paired(table[a]-table[b],a+' - '+b,tag,'Table 5, all 20'))
        extras.append(paired(table.mlp_tte32_ce-table.edge_lgbm_50x15,'TTE - small LightGBM',tag,'Additional comparisons, all 4'))
    write(pd.DataFrame(adjust(tab)+adjust(extras)),'main_tests')
    write(pd.DataFrame(means),'main_scores')
    print('Main analysis complete.')
def scale(repo):
    rows=[json.loads(f.read_text()) for f in sorted((H/'results').glob('*.json'))]
    D=pd.DataFrame(rows)
    assert len(D)==200 and set(D.run)=={hashlib.sha256((H/'manifest.json').read_bytes()).hexdigest()}
    assert set(itertools.product(M['protocols'],M['seeds'],M['models'],M['units']))==set(zip(D.protocol,D.seed,D.model,D.unit))
    for v in rows:
        cm=np.asarray(v['confusion'])
        f=2*np.diag(cm)/(cm.sum(axis=0)+cm.sum(axis=1))
        assert abs(f.mean()-v['macro_f1'])<1e-12 and cm.sum()==v['rows'][2] and np.allclose(f,v['per_class_f1'])
    for _,g in D.groupby(['protocol','seed']):
        assert g['splits'].map(str).nunique()==1
        assert g[g.model.isin(['raw','kd'])].init.nunique()==1
        for k,b in g.groupby('model'):
            assert b.init.nunique()==1 and b.params.nunique()==1
    score=D[['protocol','seed','unit','model','params','inputs','macro_f1','accuracy','epochs','seconds']].copy()
    for j,k in enumerate(rows[0]['classes']):score[k+'_f1']=D.per_class_f1.map(lambda a:a[j])
    write(score,'scale_runs')
    write(score.groupby(['protocol','unit','model']).macro_f1.agg(['count','mean','std','min','max']).reset_index(),'scale_summary')
    old=pd.DataFrame(load(repo/'supplementary_experiments/results/students.jsonl'))
    old=old[old.dataset=='mqttset']
    merged=score[score.unit=='sec'].merge(old,on=['protocol','seed','model'],validate='1:1',suffixes=['_new','_prior'])
    assert len(merged)==80
    merged['difference']=merged.macro_f1_new-merged.macro_f1_prior
    write(merged[['protocol','seed','model','macro_f1_prior','macro_f1_new','difference']],'reproduction')
    print('Max difference vs 80 prior CE controls:',abs(merged.difference).max())
    tests=[]
    for pr,g in score.groupby('protocol'):
        wide=g.pivot(index='seed',columns=['unit','model'],values='macro_f1').sort_index()
        S,U=wide['sec'],wide['us']
        gaps={'MLP change':U.raw-S.raw,'TTE advantage change':(U.tte_32-U.raw)-(S.tte_32-S.raw),
              'KD - MLP (us)':U.kd-U.raw, 'TTE - MLP (us)':U.tte_32-U.raw,
              'TTE - matched (us)':U.tte_32-U.matched_32,'TTE - independent (us)':U.tte_32-U.independent_32}
        tests+=adjust([paired(v,k,pr,'Six sensitivity contrasts within '+pr) for k,v in gaps.items()])
    write(pd.DataFrame(tests),'scale_tests')
    print(pd.read_csv(H/'scale_summary.csv').to_string(index=False))
    print(pd.DataFrame(tests)[['protocol','contrast','mean','wins','p','holm']].to_string(index=False))
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--repo',type=Path,default=Path.home()/'Desktop'/'RP1 sci'/'mqtt-tte-ids')
    ap.add_argument('--main-only',action='store_true')
    a=ap.parse_args()
    main_stats(a.repo)
    if not a.main_only:scale(a.repo)
