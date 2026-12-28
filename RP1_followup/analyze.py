"""Audit paired metrics and produce run-level contrasts. All inference is exploratory."""
from pathlib import Path
import json,hashlib,itertools,argparse,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import HERE,OLD,read,sha
import numpy as np
import pandas as pd
from scipy.stats import rankdata
def write(df,p):
    tmp=p.with_suffix('.part')
    df.to_csv(tmp,index=False,lineterminator='\n')
    tmp.replace(p)
def test(d,setting,model,peer):
    assert len(d)==10 and list(d.index)==list(range(10))
    x=np.round(np.array(d,dtype=float),12)
    assert np.isfinite(x).all()
    nz=x[x!=0]
    r=rankdata(abs(nz))
    p=1.0
    if len(nz):
        null=np.array(list(itertools.product([-1.,1.],repeat=len(nz))))@r
        p=float((abs(null)>=abs(np.sign(nz)@r)).mean())
    return dict(setting=setting,left=model,right=peer,n=len(d),mean=x.mean(),sd=x.std(ddof=1),
         median=np.median(x),minimum=x.min(),maximum=x.max(),wins=int((x>0).sum()),
         losses=int((x<0).sum()),ties=int((x==0).sum()),p=p)
def adjust(lst,family):
    q=0.
    for j,r in enumerate(sorted(lst,key=lambda x:x['p'])):
        q=min(1.,max(q,r['p']*(len(lst)-j)))
        r.update(holm=q,family=family)
    return lst
def check_metrics(rec,c,support=None):
    m=np.array(rec['confusion'])
    assert m.shape==(c,c) and (m>=0).all() and m.dtype.kind in 'iu'
    if support is not None:assert np.array_equal(m.sum(1),support)
    n=m.sum(axis=1)+m.sum(axis=0)
    f=np.divide(2*np.diag(m),n,out=np.zeros(c),where=n>0)
    assert abs(f.mean()-rec['macro_f1'])<1e-12 and np.allclose(f,rec['per_class_f1'],rtol=0,atol=1e-12)
    assert abs(np.trace(m)/max(1,m.sum())-rec['accuracy'])<1e-12
    return m.sum(1).tolist()
def init(part):
    d=HERE/part;mf=read(d/'manifest.json');stamp=sha(d/'manifest.json')
    for path,h in mf['paths'].items():assert h==sha(HERE/path)
    return d,mf,stamp
def summarize(d,stats,tests):
    a=pd.DataFrame(stats)
    assert not a.duplicated(['setting','seed','model']).any()
    by=a.groupby(['setting','model'],sort=False)
    assert (by.size()==10).all()
    out=by.agg(n=('macro_f1','count'),mean=('macro_f1','mean'),sd=('macro_f1','std'),median=('macro_f1','median'),
        minimum=('macro_f1','min'),maximum=('macro_f1','max'),inputs=('inputs','mean'),mean_params=('params','mean')).reset_index()
    write(a,d/'scores.csv');write(out,d/'summary.csv');write(pd.DataFrame(tests),d/'tests.csv')
    print(d.name,len(stats),'records,',len(tests),'contrasts checked',flush=True)
    print(out.pivot(index='model',columns='setting',values='mean').round(6).to_string())
    print(pd.DataFrame(tests)[['setting','left','right','mean','wins','p','holm']].round(6).to_string(index=False))
def controls():
    d,mf,stamp=init('controls')
    assert len(list((d/'runs').glob('*.json')))==80
    stats=[];tests=[]
    for branch,unit in mf['branches'].items():
        old=OLD/branch;refid=sha(old/'manifest.json')
        for pr in mf['protocols']:
            setting=f'{branch}_{unit}_{pr}'
            for seed in mf['seeds']:
                ref=old/'results'/f'{pr}_{seed}_{unit}_tte_32.json'
                base=read(ref)
                sup=check_metrics(base,6)
                for k in ['raw','kd','matched_32','tte_32','independent_32','ple','supervised']:
                    new=k in mf['models']
                    filename=(d/'runs'/f'{branch}_{pr}_{seed}_{k}.json' if new else old/'results'/f'{pr}_{seed}_{unit}_{k}.json')
                    r=read(filename)
                    assert r['seed']==seed and r['model']==k and r['protocol']==pr and r['unit']==unit
                    assert r['run']==(stamp if new else refid) and r['splits']==base['splits']
                    assert r['rows']==base['rows'] and r['classes']==base['classes']
                    if new:
                        assert r['reference_sha']==sha(ref) and r['encoding']['n_columns']+20==r['inputs']
                        assert r['encoding']['train_rows']==r['rows'][0] and max(r['encoding']['widths'])<=32
                    assert r['epochs']==len(r['val_f1']) and 1<=r['epochs']<=60
                    check_metrics(r,6,sup);assert sum(sup)==r['rows'][2]
                    stats.append(dict(setting=setting,seed=seed,model=k,macro_f1=r['macro_f1'],
                         params=r['params'],inputs=r['inputs'],accuracy=r['accuracy'],epochs=r['epochs'],
                         source='new' if new else 'archived',sha256=sha(filename)))
            s=pd.DataFrame([x for x in stats if x['setting']==setting]).pivot(index='seed',columns='model',values='macro_f1')
            for k in mf['models']:tests.append(test(s.tte_32-s[k],setting,'tte_32',k))
    summarize(d,stats,adjust(tests,'controls_8'))
def streams():
    d,mf,stamp=init('mqtt')
    assert len(list((d/'runs').glob('*.json')))==200
    stats=[];audit=[];scores=[];effects=[]
    for seed in range(10):
        for arm in mf['protocols']:
            split=d/'splits'/f'{arm}_{seed}.json'
            b=read(split)
            assert b['run']==stamp and b['seed']==seed and b['protocol']==arm
            assert all(min(c)>0 for c in b['counts'])
            assert sum(map(sum,b['counts']))==329700 and np.array_equal(np.sum(b['fold_counts'],axis=0),b['counts'][0])
            if arm=='stream':
                ref=b
                assert b['group_overlap']==[0]*3 and b['fold_stream_intersection']==[0]*5
                parts=b['train_val_test_groups']
                assert len(set().union(*parts))==sum(map(len,parts))==3381
            else:
                assert b['counts']==ref['counts'] and b['features']==ref['features']
            n=sum(b['counts'][2])
            audit.append(dict(setting=arm,seed=seed,training=sum(b['counts'][0]),validation=sum(b['counts'][1]),test=n,
                    shared_fit_test_streams=b['group_overlap'][1],overlap_fit_or_val=1-sum(b['novel_counts'])/n,
                    no_time_overlap_fit_or_val=1-sum(b['new_pattern_counts'])/n,
                    **{'novel_'+k:v for k,v in zip(b['classes'],b['novel_counts'])}))
            results={}
            for k in mf['models']:
                f=d/'runs'/f'{arm}_{seed}_{k}.json'
                r=read(f);results[k]=r
                assert r['run']==stamp and r['model']==k and r['split']==sha(split)
                assert r['protocol']==arm and r['seed']==seed and r['rows']==list(map(sum,b['counts']))
                if 'epochs' in r:assert len(r['val_f1'])==r['epochs'] and r['epochs']<=60
                check_metrics(r,5,b['counts'][2])
                for part,support in [('novel','novel_counts'),('new_pattern','new_pattern_counts')]:
                    check_metrics(r[part],5,b[support])
                    assert (np.array(r[part]['confusion'])<=np.array(r['confusion'])).all()
                stats.append(dict(setting=arm,seed=seed,model=k,macro_f1=r['macro_f1'],accuracy=r['accuracy'],
                      inputs=r['inputs'],params=r.get('params'),epochs=r.get('epochs'),sha256=sha(f),
                      **{'f1_'+key:val for key,val in zip(b['classes'],r['per_class_f1'])}))
                for ix,key in enumerate(b['classes']):
                    for part in ('novel','new_pattern'):
                        a=r[part];support=a['support'][ix]
                        scores.append(dict(setting=arm,seed=seed,model=k,subset=part,label=key,
                            support=support,f1=a['per_class_f1'][ix] if support else None))
            assert results['raw']['init']==results['kd']['init']
            assert abs(results['matched']['params']/results['tte']['params']-1)<=.01
            assert results['teacher']['config']==results['kd']['teacher']
    A=pd.DataFrame(stats)
    def wide(arm):return A[A.setting==arm].pivot(index='seed',columns='model',values='macro_f1')
    x,y=wide('stream'),wide('row')
    diffs=[test(x[k]-y[k],k,'stream','row') for k in mf['models']]
    pairs=[('tte',k) for k in ['raw','matched','independent','supervised','ple','small','tree']]+[('kd','raw')]
    tests=[test(x[l]-x[r],'stream',l,r) for l,r in pairs]
    write(pd.DataFrame(audit),d/'overlap.csv');write(pd.DataFrame(scores),d/'subsets.csv')
    summarize(d,stats,adjust(diffs,'split_10')+adjust(tests,'neural_8'))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('part',choices=['controls','streams','all'],default='all',nargs='?')
    a=ap.parse_args()
    if a.part!='streams':controls()
    if a.part!='controls':streams()
