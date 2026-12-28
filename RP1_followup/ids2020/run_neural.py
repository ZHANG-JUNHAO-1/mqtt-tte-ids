"""Four students plus a validation-selected teacher on the all-flow pattern holdout."""
from pathlib import Path
import sys, os, argparse, time, gc
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE.parent)]
import common as c
from neural_split import parts,partition,MODELS
import numpy as np
D=HERE/'neural'
OUT=D/'runs'

def run(mode,seed,stamp):
    c.setup()
    import train,encoders
    from sklearn.metrics import f1_score
    from tte import TeacherThresholdEncoder
    from alternative_encoders import augment
    tag=f'{mode}_{seed}'
    path=lambda m:OUT/(tag+'_'+m+'.json')
    print(time.ctime(),'start',tag,flush=True)
    ix=partition(seed)[mode]
    X,Y,Z,meta=parts(seed,mode,ix)
    assert meta==next(v for v in c.read(HERE/'neural_support.json') if v['seed']==seed and v['protocol']==mode)
    if mode=='group':
        assert all(not any(meta[k]) for k in ['group_overlap','projected_non_time_hits','scaled_non_time_hits','scaled_full_hits'])
    tr,va,te=X
    y,v,t=Y
    d=tr.shape[1]
    def emit(model,r):
        row=dict(run=stamp,protocol=mode,seed=seed,model=model,rows=list(map(len,Y)),indices=meta['indices'],**r)
        c.save(path(model),row)
        print(time.ctime(),tag,model,round(r['macro_f1'],6),round(r['seconds'],1),flush=True)
    def neural(key,zz,**kw):
        if not path(key).exists():
            r,_=c.student(zz,Y,4,seed)
            emit(key,dict(**r,**kw))
    neural('raw',Z)
    if not path('teacher').exists():
        start=time.monotonic()
        grid={};best=None
        for k,opts in train.LGBM_GRID.items():
            model=train.LGBMWrap(seed,train.LGBM_BIG,**opts).fit(tr,y)
            grid[k]=float(f1_score(v,model.predict(va),average='macro'))
            if best is None or grid[k]>best[0]:best=(grid[k],k,model)
            del model
        _,cfg,m=best
        pred=m.predict(te)
        cuts={str(j):a.tolist() for j,a in TeacherThresholdEncoder(32).fit(m,d).thresholds.items()}
        emit('teacher',dict(seconds=time.monotonic()-start,inputs=d,grid=grid,config=cfg,cuts=cuts,**c.evaluate(t,pred,4)))
        del best,m
        gc.collect()
    if not path('tte').exists():
        cuts={int(j):np.asarray(a) for j,a in c.read(path('teacher'))['cuts'].items()}
        neural('tte',[augment(a,b,cuts) for a,b in zip(X,Z)],teacher_hash=c.sha(path('teacher')))
    if not all(path(k).exists() for k in ['supervised','ple']):
        extra=encoders.fit_transform(*X,y,32,seed)
        for k in ['supervised','ple']:
            *block,desc=extra.pop(k)
            if not path(k).exists():
                neural(k,[np.column_stack((b,a)) for b,a in zip(Z,block)],encoding=desc)
            del block
            gc.collect()
    return tag

def main(workers):
    evidence=c.read(HERE/'neural_support.json')
    assert len(evidence)==20
    desc=dict(protocols=['group','row'],models=MODELS,seeds=list(range(10)),encoding_k=32,
        design='All 259379 IDS2020 biflows, no row removal. Match held-out and validation counts by capture and class. Use the external holdouts from the IDS2020 fixed-depth tree study. Validation groups are disjoint from fitting and testing groups on the pattern arm. Native timing units, signed log1p and training-only standardization. Train-only encoders. Choose teacher configuration and early stopping on validation Macro-F1.',
        tests='Exploratory paired signed-rank tests using Holm for five group-minus-row contrasts and separately for group TTE minus raw, supervised and PLE. Shared observations across runs limit inference.',
        data={s.split(',')[0]:s.split(',')[1] for s in (HERE/'capture_support.csv').read_text().splitlines()[1:]})
    files=['ids2020/'+v for v in ['run_neural.py','neural_split.py','pattern_study.py','scores.csv','capture_support.csv','neural_support.json']]
    lock,stamp=c.check(D,desc,files)
    OUT.mkdir(exist_ok=True)
    for f in OUT.glob('*.json'):assert c.read(f)['run']==stamp
    todo=[(arm,i) for i in range(10) for arm in ['group','row'] if not all((OUT/f'{arm}_{i}_{m}.json').exists() for m in MODELS)]
    c.launch(run,todo,workers,stamp)
    assert len(list(OUT.glob('*.json')))==100

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,choices=(1,2),default=2)
    main(p.parse_args().workers)

