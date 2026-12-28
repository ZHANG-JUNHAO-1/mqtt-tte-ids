"""Verify the saved statistics without fitting models. Standard library only."""
from pathlib import Path
import hashlib,csv,json,math,statistics,itertools
here=Path(__file__).resolve().parent
def read(p):
    with (here/p).open(encoding='utf-8-sig',newline='') as fp:return list(csv.DictReader(fp))
def js(p):return json.loads(p.read_text(encoding='utf8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def mean(v):return statistics.mean(v)
def near(a,b):assert abs(float(a)-float(b))<1e-9,(a,b)
def signs(d):
    # Enumerate positive-rank sums, with zero differences dropped and averaged ties.
    b=[u for u in d if u!=0]
    rank=[sum(abs(x)<abs(u) for x in b)+(sum(abs(x)==abs(u) for x in b)+1)*.5 for u in b]
    w=sum(v for v,u in zip(rank,b) if u>0)
    t=min(w,sum(rank)-w)
    sums=[0]
    for k in rank:sums += [x+k for x in sums]
    return sum(min(v,sum(rank)-v)<=t for v in sums)/len(sums)
def compare(g):
    a=here/g
    m=js(a/'manifest.json'); run=sha(a/'manifest.json')
    assert all(m['original_code_match'].values()) and m['library_match']
    assert sha(a/('run_scale.py' if g=='scaling' else 'run_normalized.py'))==m['script']
    raw=[js(p) for p in sorted((a/'results').glob('*.json'))]
    records={(r['protocol'],r['seed'],r['unit'],r['model']):r for r in raw}
    assert len(records)==len(raw)==200
    assert set(records)==set(itertools.product(m['protocols'],m['seeds'],m['units'],m['models']))
    for r in raw:
        assert r['run']==run and len(r['val_f1'])==r['epochs']<=60
        cm=r['confusion']; assert len(cm)==6
        f=[2*cm[i][i]/(sum(cm[i])+sum(row[i] for row in cm)) for i in range(len(cm))]
        near(mean(f),r['macro_f1'])
        for u,v in zip(f,r['per_class_f1']):near(u,v)
        assert sum(map(sum,cm))==r['rows'][2]
        near(r['accuracy'],sum(cm[i][i] for i in range(len(cm)))/r['rows'][2])
    tests=read(g+'/scale_tests.csv')
    for pr in m['protocols']:
        diffs=[[] for i in range(6)]
        for seed in m['seeds']:
            items=[x for k,x in records.items() if k[:2]==(pr,seed)]
            assert len(set(str(i['splits']) for i in items))==1
            def row(u,t):return records[pr,seed,u,t]
            for t in m['models']:
                for k in ('init','params','teacher_config','inputs'):assert row('sec',t)[k]==row('us',t)[k]
            assert row('sec','kd')['init']==row('sec','raw')['init']
            if g=='normalized':
                dt=js(a/'teachers'/f'{pr}_{seed}.json')
                assert dt['run']==run and dt['cfg']==row('sec','kd')['teacher_config']
                if pr=='official':
                    v=next(r for r in read('group/results/payload_scores.csv') if r['mode']=='decimal_suffix' and int(r['seed'])==seed)
                    near(dt['tree']['macro_f1'],v['macro_f1'])
            def gap(u):return row(u,'tte_32')['macro_f1']-row(u,'raw')['macro_f1']
            def us(t):return row('us',t)['macro_f1']
            values=[us('raw')-row('sec','raw')['macro_f1'],gap('us')-gap('sec'),us('kd')-us('raw'),gap('us'),us('tte_32')-us('matched_32'),us('tte_32')-us('independent_32')]
            for ds,val in zip(diffs,values):ds.append(val)
        sel=[r for r in tests if r['protocol']==pr]
        assert len(sel)==len(diffs)
        for ds,r in zip(diffs,sel):
            near(mean(ds),r['mean']);near(signs(ds),r['p'])
        prev=0
        for i,r in enumerate(sorted(sel,key=lambda r:float(r['p']))):
            prev=min(1,max(prev,(len(sel)-i)*float(r['p'])))
            near(prev,r['holm'])
        print(g,pr,'100 runs, matched inputs and initializations, confusion metrics, six signed-rank tests and Holm adjustments OK')
    return records
a=compare('scaling')
b=compare('normalized')
for key in a:
    for k in ['init','params']:
        if key[-1] in ['raw','kd']:assert a[key][k]==b[key][k]
    if key[0]=='official':
        for k in ['ytr','yva','yte']:assert a[key]['splits'][k]==b[key]['splits'][k]
z=read('scaling/reproduction.csv')
assert len(z)==80
print('Max difference in 80 archived controls',max(abs(float(x['difference'])) for x in z))
print('All normalized official tree scores match the independent payload experiment.')
print('All 400 training records and 24 contrasts verified.')
