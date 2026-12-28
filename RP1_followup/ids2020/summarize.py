"""Verify the IDS2020 runs and summarize paired, exploratory comparisons."""
from pathlib import Path
import argparse, itertools, json, csv, hashlib, statistics, math, time
from collections import Counter, defaultdict

HERE=Path(__file__).resolve().parent
D=HERE/'neural'
def read(path):
    return json.loads(path.read_text(encoding='utf8'))
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def read_csv(name):
    with (HERE/(name+'.csv')).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def save_csv(name,rows):
    dest=D/(name+'.csv')
    tmp=dest.with_suffix('.part')
    with tmp.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    tmp.replace(dest)
def metrics(cm):
    assert len(cm)==4 and all(len(row)==4 for row in cm)
    assert all(type(x)==int and x>=0 for r in cm for x in r)
    support=list(map(sum,cm))
    assert min(support)>0
    f1=[2*cm[i][i]/(support[i]+sum(p)) for i,p in enumerate(zip(*cm))]
    accuracy=sum(cm[i][i] for i in range(4))/sum(support)
    return f1,support,accuracy

def check_controls():
    rows=read_csv('scores')
    assert len(rows)==40
    classes=['normal','mqtt_bruteforce','sparta','scan']
    groups=defaultdict(dict)
    for r in rows:
        f,s,acc=metrics(json.loads(r['confusion_json']))
        assert s==[int(r['test_'+c]) for c in classes]
        assert math.isclose(acc,float(r['accuracy']),abs_tol=1e-12)
        assert abs(statistics.mean(f)-float(r['macro_f1']))<1e-12
        assert all(abs(v-float(r['f1_'+c]))<1e-12 for c,v in zip(classes,f))
        groups[r['dataset'],int(r['seed'])][r['mode']]=s
        if r['mode']=='group':
            assert float(r['exact_overlap'])==0 and float(r['non_iat_overlap'])==0
    assert set(groups)==set(itertools.product(('all','clean'),range(10)))
    for pair in groups.values():assert pair['group']==pair['row']
    print('Verified 40 DT10 scores, four-class support and overlap checks.',flush=True)
    meta=read(HERE/'neural_support.json')
    assert len(meta)==20
    assert sha(HERE/'pattern_study.py')==read(HERE/'manifest.json')['script_sha256']
    assert sha(HERE/'packet_audit.py')==read(HERE/'packet_audit.json')['script_sha256']
    by={(m['protocol'],m['seed']):m for m in meta}
    out=[]
    for seed in range(10):
        a,b=by['group',seed],by['row',seed]
        assert a['counts']==b['counts']
        assert all(not any(a[k]) for k in ['group_overlap','projected_non_time_hits','scaled_non_time_hits','scaled_full_hits'])
        for r in [a,b]:
            assert r['classes']==classes
            assert r['counts'][2]==groups['all',seed][r['protocol']]
            for j,split in enumerate(['fit','validation','test']):
                vals,ids=r['counts'][j],r['groups_per_class'][j]
                assert min(vals)>0 and min(ids)>0
                out.append(dict(protocol=r['protocol'],seed=seed,split=split,rows=sum(vals),
                                **dict(zip(classes,vals)),**dict(zip(['groups_'+k for k in classes],ids)),
                                index_sha256=r['indices'][j]))
    save_csv('split_support',out)
    print('Verified 20 neural partitions, matched support and zero pairwise overlap in grouped arms.',flush=True)
    return by

def paired(diff,family,key):
    # Use a shared numerical tolerance before computing midranks and excluding zero deltas.
    x=[round(delta,12) for delta in diff]
    y=[v for v in x if v!=0]
    mags=list(map(abs,y))
    r=[2*sum(a<b for a in mags)+sum(a==b for a in mags)+1 for b in mags]
    obs=abs(sum(v if d>0 else -v for v,d in zip(r,y)))
    k=sum(abs(sum(s*v for s,v in zip(sign,r)))>=obs for sign in itertools.product([-1,1],repeat=len(r)))
    return dict(family=family,contrast=key,mean=statistics.mean(diff),sd=statistics.stdev(diff),
                median=statistics.median(diff),minimum=min(diff),maximum=max(diff),
                wins=sum(v>0 for v in x),losses=sum(v<0 for v in x),ties=x.count(0),p=k/(2**len(y)))
def holm(family):
    previous=0
    for i,r in enumerate(sorted(family,key=lambda q:q['p'])):
        previous=max(previous,min(1.,r['p']*(len(family)-i)))
        r['p_holm']=previous
    return family

def main(allow_partial=False):
    by=check_controls()
    m=read(D/'manifest.json')
    run=sha(D/'manifest.json')
    for f,h in m['paths'].items():assert sha(HERE.parent/f)==h,f
    controls={(r['protocol'],r['seed'],r['model']):r for r in map(read,sorted((D/'runs').glob('*.json')))}
    expected=set(itertools.product(m['protocols'],m['seeds'],m['models']))
    assert set(controls)<=expected
    records=[]
    for (arm,i,k),r in controls.items():
        cm=r['confusion']
        f,s,acc=metrics(cm)
        info=by[arm,i]
        assert r['run']==run and r['indices']==info['indices']
        assert r['rows']==[sum(v) for v in info['counts']]
        assert r['support']==s==info['counts'][2]
        assert abs(acc-r['accuracy'])<1e-12 and abs(statistics.mean(f)-r['macro_f1'])<1e-12
        assert all(abs(a-b)<1e-12 for a,b in zip(r['per_class_f1'],f))
        d=len(info['features'])
        if k=='teacher':
            assert r['config']==max(r['grid'],key=r['grid'].get)
            assert r['inputs']==d and len(r['grid'])==3
            assert max(map(len,r['cuts'].values()))<=32
        else:
            assert len(r['val_f1'])==r['epochs'] and r['epochs']<=60
            assert r['params']==(r['inputs']+1)*64+65*32+33*4
            if k=='raw':assert d==r['inputs']
            if k=='tte':
                assert sha(D/'runs'/f'{arm}_{i}_teacher.json')==r['teacher_hash']
                assert r['inputs']==d+sum(map(len,controls[arm,i,'teacher']['cuts'].values()))
            if k in ('ple','supervised'):
                e=r['encoding']
                assert e['train_rows']==r['rows'][0] and e['method']==k
                assert r['inputs']==d+e['n_columns'] and max(e['widths'])<=32
        row={key:r.get(key) for key in ['protocol','seed','model','inputs','params','epochs','seconds','accuracy','macro_f1']}
        row.update({'f1_'+key:v for key,v in zip(info['classes'],f)})
        records.append(row)
    if set(controls)!=expected:
        if allow_partial:
            print('Preliminary checks passed for',len(controls),'of',len(expected),'records. No final statistics generated.')
            return
        raise ValueError(f'Incomplete run set: {len(controls)} of {len(expected)}')
    assert len(list((D/'runs').glob('*.json')))==100
    save_csv('scores',records)
    summary=[]
    def values(arm,key,metric='macro_f1'):
        return [controls[arm,i,key][metric] for i in m['seeds']]
    for arm in m['protocols']:
        for key in m['models']:
            x=values(arm,key)
            a=values(arm,key,'per_class_f1')
            mean_f=dict(zip(['f1_'+k for k in info['classes']],map(statistics.mean,zip(*a))))
            summary.append(dict(protocol=arm,model=key,runs=len(x),mean=statistics.mean(x),sd=statistics.stdev(x),
                                minimum=min(x),maximum=max(x),**mean_f))
            print(arm,key,round(statistics.mean(x),6),'+/-',round(statistics.stdev(x),6),flush=True)
    save_csv('summary',summary)
    sub=lambda x,y:[a-b for a,b in zip(x,y)]
    t1=holm([paired(sub(values('group',k),values('row',k)),'group_minus_row',k) for k in m['models']])
    t2=holm([paired(sub(values('group','tte'),values('group',k)),'group_tte_minus',k) for k in ['raw','supervised','ple']])
    save_csv('contrasts',t1+t2)
    for r in t1+t2:
        print(r['family'],r['contrast'],'mean',round(r['mean'],6),'p_holm',r['p_holm'],flush=True)
    print('Verified all 100 result records and eight paired comparisons.',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--partial',action='store_true')
    opts=parser.parse_args()
    main(opts.partial)

