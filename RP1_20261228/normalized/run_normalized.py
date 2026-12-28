"""Paired sensitivity analysis for MQTTset. Run from any directory with Python -I -B."""
import os,sys,time,argparse,json,hashlib,platform
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
for x in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[x]='1'
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
DEST=HERE/'results'
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def save(p,row):
    t=p.with_suffix('.tmp')
    t.write_text(json.dumps(row,indent=1,allow_nan=False),encoding='utf8')
    t.replace(p)
def config(base):
    root=base/'mqtt-tte-ids'/'supplementary_experiments'
    sys.path[:0]=[str(root/'original_src'),str(root)]
    return root
def manifest(base):
    import importlib.metadata as im
    root=config(base)
    old=read(root/'results/manifest.json')
    sources={n:digest(root/n) for n in ['original_src/data.py','original_src/train.py','original_src/models.py','matched_mlp.py','alternative_encoders.py','original_src/tte.py']}
    ds={n:digest(base/n) for n in old['data'] if n.startswith('MQTTset/')}
    if len(ds)!=2 or any(old['data'][k]!=v for k,v in ds.items()):raise ValueError('Unexpected input files')
    libs={k:im.version(k) for k in old['libs']}
    return dict(source=sources,original_code_match={n:h==old['sources'][n] for n,h in sources.items()},data=ds,
        script=digest(Path(__file__)),payload='Strip decimal suffix on all digit-only payload strings before feature encoding. Rebuild splits and teachers.',python=platform.python_version(),
        libs=libs,library_match=libs==old['libs'],protocols=['official','dedup'],seeds=list(range(10)),
        models=['raw','kd','matched_32','tte_32','independent_32'],units=['sec','us'],hyperparameters=old['training'],
        design='Change only signed log1p input units for tcp.time_delta before training-only z scoring. Reselect teacher on validation and refit thresholds using normalized training rows. Same seed before initialization and training. KD uses five-fold OOF teacher targets (alpha=0.5, T=2).',
        tests='Exploratory. Within each split protocol use one family of six two-sided signed-rank contrasts (Holm): MLP change, TTE-minus-MLP gap change, and on us: KD vs raw, TTE vs raw, TTE vs matched, TTE vs independent. Report all estimates. Seeds share data.')
def run(base,pr,seed,stamp):
    root=config(base)
    import torch,numpy as np,train,data,gc
    from sklearn.metrics import f1_score,accuracy_score,confusion_matrix
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import StandardScaler
    from models import MLPStudent,n_params
    from matched_mlp import params,match
    from alternative_encoders import augment,thresholds
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    train.N_JOBS=1
    tag=f'{pr}_{seed}'
    from tte import TeacherThresholdEncoder
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.metrics import f1_score
    import pandas as pd
    def canonical(root):
        outputs=[]
        for part in ['train70','test30']:
            raw=pd.read_csv(Path(root)/'Data'/'FINAL_CSV'/(part+'_reduced.csv'),low_memory=False)
            col=raw['mqtt.msg'].astype(str)
            raw['mqtt.msg']=col.str.replace(r'^([0-9]+)\.0$',r'\1',regex=True)
            outputs.append(data._encode(raw))
        return outputs
    data.load_raw=canonical
    s=data.make_split(str(base/'MQTTset'),pr,seed)
    parts=['tr','va','te']
    X,y=s['Xtr'],s['ytr']
    j=s['feats'].index('tcp.time_delta')
    d,c=X.shape[1],len(s['classes'])
    assert d==20 and sum(len(s['y'+p]) for p in parts)==(106672 if pr=='dedup' else 330936)
    teacher_path=HERE/'teachers'/(tag+'.json')
    if teacher_path.exists():
        tf=read(teacher_path)
        assert tf['run']==stamp
        v={int(k):np.asarray(a) for k,a in tf['cuts'].items()}
    else:
        print(tag,'selecting teacher on validation',flush=True)
        cfg,score,opts=train.select_lgbm(X,y,s['Xva'],s['yva'],seed)
        model=train.make_tree('lgbm',seed,c,cfg=opts).fit(X,y)
        v=TeacherThresholdEncoder(32).fit(model,d).thresholds
        tree=DecisionTreeClassifier(max_depth=10,random_state=seed).fit(X,y)
        def scores(m):
            pred=m.predict(s['Xte'])
            return dict(macro_f1=float(f1_score(s['yte'],pred,average='macro')),
                class_f1=f1_score(s['yte'],pred,average=None,labels=range(c)).tolist())
        tf=dict(run=stamp,seed=seed,protocol=pr,cfg=cfg,validation=float(score),rows=[len(s['y'+p]) for p in parts],
            features=s['feats'],classes=s['classes'],cuts={str(k):a.tolist() for k,a in v.items()},teacher=scores(model),tree=scores(tree))
        save(teacher_path,tf)
        del model,tree
        gc.collect()
    w=match(d,c,params(d+sum(map(len,v.values())),c))
    cuts={'tte_32':v,'independent_32':thresholds(X,'independent',32,seed)}
    def trans(p):
        a=s['X'+p][:,j:j+1]
        return np.sign(a)*np.log1p(np.abs(a)*np.float32(1e6))
    z=StandardScaler().fit(trans('tr'))
    us={}
    for p in parts:
        us[p]=s['Z'+p].copy(order='K')
        us[p][:,j:j+1]=z.transform(trans(p))
        assert np.isfinite(us[p]).all()
    splits={k:hashlib.sha256(s[k].tobytes()).hexdigest() for p in parts for k in ['X'+p,'y'+p]}
    for key in ['raw','tte_32','independent_32','matched_32','kd']:
        outputs=[DEST/f'{tag}_{unit}_{key}.json' for unit in ('sec','us')]
        if all(a.exists() for a in outputs):continue
        kw={}
        if key=='kd':
            print(tag,'OOF start',tf['cfg'],flush=True)
            oof=np.full((len(y),c),np.nan,dtype=np.float32)
            for a,b in StratifiedKFold(5,shuffle=True,random_state=seed).split(X,y):
                m=train.make_tree('lgbm',seed,c,cfg=train.LGBM_GRID[tf['cfg']]).fit(X[a],y[a])
                oof[np.ix_(b,m.classes_)]=m.predict_proba(X[b])
                del m
            assert np.allclose(oof.sum(1),1,atol=1e-5)
            kw=dict(soft=oof,alpha=.5,T=2.)
        widths=w if key=='matched_32' else (64,32)
        for unit,out in zip(['sec','us'],outputs):
            if out.exists():continue
            start=time.monotonic()
            Z=[augment(s['X'+p],us[p] if unit=='us' else s['Z'+p],cuts.get(key,{})) for p in parts]
            train.set_seed(seed)
            net=MLPStudent(Z[0].shape[1],c,hidden=widths)
            init=hashlib.sha256(b''.join(x.detach().numpy().tobytes() for x in net.parameters())).hexdigest()
            res=train.train_nn(net,Z[0],y,Z[1],s['yva'],c,seed,epochs=60,patience=12,lr=.002,wd=.0001,bs=512,**kw)
            pred=train.predict_logits(net,Z[2]).argmax(1)
            test=s['yte']
            row=dict(run=stamp,protocol=pr,seed=seed,unit=unit,model=key,teacher_config=tf['cfg'],rows=tf['rows'],classes=tf['classes'],
                 splits=splits,init=init,widths=widths,params=n_params(net),inputs=Z[0].shape[1],
                 macro_f1=float(f1_score(test,pred,average='macro')),accuracy=float(accuracy_score(test,pred)),
                 per_class_f1=f1_score(test,pred,average=None,labels=range(c),zero_division=0).tolist(),
                 confusion=confusion_matrix(test,pred,labels=range(c)).tolist(),val_f1=res['val_hist'],epochs=res['epochs_run'],
                 seconds=time.monotonic()-start)
            save(out,row)
            print(tag,unit,key,round(row['macro_f1'],6),round(row['seconds'],1),flush=True)
            del net,Z
        gc.collect()
    return tag
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',type=Path,default=Path.home()/'Desktop'/'RP1 sci')
    ap.add_argument('--workers',type=int,choices=range(1,9),default=6)
    a=ap.parse_args()
    base=a.root.resolve()
    DEST.mkdir(exist_ok=True)
    (HERE/'teachers').mkdir(exist_ok=True)
    lock=(HERE/'active.lock').open('a+b')
    if os.name=='nt':
        import msvcrt
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    else:
        import fcntl
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    mf=HERE/'manifest.json'
    info=manifest(base)
    if mf.exists():
        if info!=read(mf):raise ValueError('Changed run settings')
    else:save(mf,info)
    stamp=digest(mf)
    for f in DEST.glob('*.json'):
        if read(f)['run']!=stamp:raise ValueError('Unexpected prior record')
    jobs=[(p,i) for p in ['official','dedup'] for i in range(10) if len(list(DEST.glob(f'{p}_{i}_*.json')))!=10]
    print('Started',time.ctime(),len(jobs),'paired splits pending. Workers:',a.workers,flush=True)
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        todo=[pool.submit(run,base,p,i,stamp) for p,i in jobs]
        for fut in as_completed(todo):print('Complete:',fut.result(),len(list(DEST.glob('*.json'))),'/ 200',flush=True)
    print('Finished',time.ctime(),flush=True)
if __name__=='__main__':main()
