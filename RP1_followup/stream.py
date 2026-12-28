"""Matched five-class MQTTset stream and row protocols. Run with python -I -B."""
import argparse,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
D=HERE/'mqtt'
OUT=D/'runs'
META=D/'splits'
PANEL=HERE/'local_cache/panel.npz'
MODELS=['tree','small','teacher','raw','matched','tte','independent','supervised','ple','kd']
def split(seed,mode):
    """Outer test IDs identical to the previous sensitivity experiment. Reserve entire streams for validation."""
    import numpy as np
    with np.load(PANEL,allow_pickle=False) as z:
        x,y,g,names,cols=[z[v] for v in ['X','y','G','names','features']]
        allrows=np.arange(len(y))
        rest={k:np.setdiff1d(allrows,z[k+str(seed)]) for k in ['stream','row']}
        te=np.sort(z[mode+str(seed)])
    va=[]
    for j,name in enumerate(names):
        avail=rest['stream']
        pool=avail[y[avail]==j]
        ids,n=np.unique(g[pool],return_counts=True)
        # Try eight shuffled prefixes per class, by packet count only.
        # Keep at least four streams per class for OOF when validation is tiny.
        rng=np.random.default_rng([seed,j,2001])
        candidates=[]
        for _ in range(8):
            pp=rng.permutation(len(n))
            err=abs(np.cumsum(n[pp])[:-4]-.10*len(pool))
            v=1+np.argmin(err)
            candidates.append((err[v-1],ids[pp[:v]]))
        target=min(candidates,key=lambda item:item[0])[1]
        chosen=pool[np.isin(g[pool],target)]
        if mode=='row':
            rr=rest['row']
            chosen=np.random.default_rng([seed,j,2002]).choice(rr[y[rr]==j],size=len(chosen),replace=False)
        va.append(chosen)
    va=np.sort(np.concatenate(va))
    tr=np.setdiff1d(rest[mode],va)
    ix=[tr,va,te]
    assert np.array_equal(np.sort(np.concatenate(ix)),allrows)
    G=[g[a] for a in ix]
    Y=[y[a] for a in ix]
    assert all(np.bincount(v,minlength=5).min()>0 for v in Y)
    if mode=='stream':
        for a,b in [(0,1),(0,2),(1,2)]:assert not np.intersect1d(G[a],G[b]).size
    # Use fitted features only, never capture identity or TCP stream number.
    use=np.flatnonzero(np.ptp(x[tr],axis=0)>0)
    features=cols[use].tolist()
    assert 'tcp.stream' not in features and 'tcp.time_delta' in features
    X=[np.ascontiguousarray(x[a][:,use]) for a in ix]
    for A in X:A[A==0]=0.
    detail=dict(protocol=mode,seed=seed,classes=names.tolist(),features=features,
        counts=[np.bincount(v,minlength=5).tolist() for v in Y],
        indices=list(map(mem,ix)),hashes=list(map(mem,X)),labels=list(map(mem,Y)),
        streams=[[len(np.unique(A[B==i])) for i in range(5)] for A,B in zip(G,Y)],
        group_overlap=[int(np.intersect1d(G[a],G[b]).size) for a,b in [(0,1),(0,2),(1,2)]],
        train_val_test_groups=[np.unique(v).tolist() for v in G] if mode=='stream' else None)
    return X,Y,G,detail
def oof_ids(y,g,seed,mode):
    import numpy as np
    from sklearn.model_selection import StratifiedKFold
    if mode=='row':
        fold=np.full(len(y),-1,dtype=int)
        for i,(_,ho) in enumerate(StratifiedKFold(5,shuffle=True,random_state=seed).split(y,y)):
            fold[ho]=i
    else:
        # Greedy load balancing by class. Even if a held-out fold lacks one class,
        # its complementary fitting fold must retain every class.
        owner=np.full(int(g.max())+1,-1,dtype=int)
        total=np.zeros(5,int)
        for j in range(5):
            ids,counts=np.unique(g[y==j],return_counts=True)
            rng=np.random.default_rng([seed,j,2003])
            load=np.zeros(5,int)
            for u in np.lexsort((rng.random(len(ids)),-counts)):
                k=np.lexsort((rng.random(5),total,load))[0]
                assert owner[ids[u]]==-1
                owner[ids[u]]=k;load[k]+=counts[u];total[k]+=counts[u]
        fold=owner[g]
    assert set(fold)==set(range(5))
    for i in range(5):
        assert len(np.unique(y[fold!=i]))==5
        if mode=='stream':assert not np.intersect1d(g[fold!=i],g[fold==i]).size
    return fold
def scaling(X,j):
    import numpy as np
    from sklearn.preprocessing import StandardScaler
    T=[]
    for x in X:
        a=x.copy()
        a[:,j]*=np.float32(1e6)
        T.append(np.sign(a)*np.log1p(np.abs(a)))
    sc=StandardScaler().fit(T[0])
    return [np.ascontiguousarray(sc.transform(a),dtype=np.float32) for a in T]
def novel(X):
    import numpy as np
    def pack(x):
        x=np.ascontiguousarray(x)
        return x.view(np.dtype((np.void,4*x.shape[1]))).ravel()
    return ~np.isin(pack(X[2]),np.concatenate([pack(X[0]),pack(X[1])]))
def run(mode,seed,stamp):
    setup()
    import numpy as np,train,encoders,gc
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.metrics import f1_score
    from alternative_encoders import augment,thresholds
    from tte import TeacherThresholdEncoder
    from matched_mlp import params,match
    tag=mode+'_'+str(seed)
    print(time.ctime(),'starting',tag,flush=True)
    X,Y,G,meta=split(seed,mode)
    tr,va,te=X
    y,v,t=Y
    d=tr.shape[1]
    folds=oof_ids(y,G[0],seed,mode)
    j=meta['features'].index('tcp.time_delta')
    Z=scaling(X,j)
    novel_mask=novel(X)
    non_time=novel([np.delete(x,j,axis=1) for x in X])
    meta.update(fold_hash=mem(folds),fold_counts=[np.bincount(y[folds==i],minlength=5).tolist() for i in range(5)],
        fold_stream_intersection=[int(np.intersect1d(G[0][folds==i],G[0][folds!=i]).size) for i in range(5)],
        novel_counts=np.bincount(t[novel_mask],minlength=5).tolist(),new_pattern_counts=np.bincount(t[non_time],minlength=5).tolist(),
        scaled_hashes=list(map(mem,Z)),run=stamp)
    sp=META/(tag+'.json')
    if sp.exists():assert read(sp)==meta
    else:save(sp,meta)
    def dest(k):return OUT/(tag+'_'+k+'.json')
    def emit(k,r,pred):
        q=dict(run=stamp,protocol=mode,seed=seed,model=k,rows=list(map(len,Y)),split=sha(sp),
            novel=evaluate(t[novel_mask],pred[novel_mask],5),new_pattern=evaluate(t[non_time],pred[non_time],5),**r)
        save(dest(k),q)
        print(time.ctime(),tag,k,round(q['macro_f1'],6),round(r['seconds'],1),flush=True)
    def neural(k,inp,hidden=(64,32),soft=None,**kw):
        if dest(k).exists():return
        r,pred=student(inp,Y,5,seed,hidden,soft)
        emit(k,dict(**kw,**r),pred)
    if not dest('tree').exists():
        start=time.monotonic()
        dt=DecisionTreeClassifier(max_depth=10,random_state=seed).fit(tr,y)
        pred=dt.predict(te)
        emit('tree',dict(seconds=time.monotonic()-start,inputs=d,nodes=dt.tree_.node_count,**evaluate(t,pred,5)),pred)
    neural('raw',Z)
    for key,size in [('small',train.LGBM_SMALL),('teacher',train.LGBM_BIG)]:
        if dest(key).exists():continue
        start=time.monotonic()
        best=None;metrics={}
        for label,opt in train.LGBM_GRID.items():
            model=train.LGBMWrap(seed,size,**opt).fit(tr,y)
            val=float(f1_score(v,model.predict(va),average='macro'))
            metrics[label]=val
            if best is None or val>best[0]:best=(val,label,model)
            del model
        val,cfg,m=best
        pred=m.predict(te)
        cuts={}
        if key=='teacher':
            cuts={str(k):a.tolist() for k,a in TeacherThresholdEncoder(32).fit(m,d).thresholds.items()}
        emit(key,dict(seconds=time.monotonic()-start,inputs=d,grid=metrics,config=cfg,cuts=cuts,**evaluate(t,pred,5)),pred)
        del best,m;gc.collect()
    tf=read(dest('teacher'))
    cuts={int(k):np.asarray(v) for k,v in tf['cuts'].items()}
    target=params(d+sum(map(len,cuts.values())),5)
    for key in ['tte','independent']:
        if dest(key).exists():continue
        rules=cuts if key=='tte' else thresholds(tr,'independent',32,seed)
        neural(key,[augment(x,z,rules) for x,z in zip(X,Z)],cutpoints={str(k):a.tolist() for k,a in rules.items()})
    neural('matched',Z,match(d,5,target),target=target)
    if not all(dest(k).exists() for k in ['ple','supervised']):
        extra=encoders.fit_transform(*X,y,32,seed)
        for k in ['ple','supervised']:
            *b,desc=extra.pop(k)
            if not dest(k).exists():
                neural(k,[np.column_stack((z,a)) for z,a in zip(Z,b)],encoding=desc)
            del b
        gc.collect()
    if not dest('kd').exists():
        start=time.monotonic()
        soft=np.full((len(y),5),np.nan,dtype=np.float32)
        for k in range(5):
            a,b=folds!=k,folds==k
            m=train.make_tree('lgbm',seed,5,cfg=train.LGBM_GRID[tf['config']]).fit(tr[a],y[a])
            assert np.array_equal(m.classes_,np.arange(5))
            soft[b]=m.predict_proba(tr[b]);del m
        assert np.allclose(soft.sum(1),1,atol=1e-5)
        neural('kd',Z,soft=soft,teacher=tf['config'],oof_seconds=time.monotonic()-start,oof_hash=mem(soft))
    return tag
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--workers',type=int,default=6,choices=range(1,8))
    ap.add_argument('--preflight',action='store_true')
    a=ap.parse_args()
    if a.preflight:
        for seed in range(10):
            st=[]
            for mode in ['stream','row']:
                X,Y,G,meta=split(seed,mode);folds=oof_ids(Y[0],G[0],seed,mode)
                st.append(meta['counts'])
                if mode=='stream':print(seed,meta['streams'][0],list(map(len,Y)),X[0].shape[1],meta['group_overlap'],flush=True)
            assert st[0]==st[1]
        sys.exit(0)
    panel=read(D/'panel.json')
    assert sha(PANEL)==panel['panel_sha256']
    desc=dict(panel=panel,seeds=list(range(10)),protocols=['stream','row'],models=MODELS,
        design='Five-class capture panel. Ten fixed, matched test counts per class. Stream validation reserves the nearest prefix to 10 percent per class among eight random orders, leaving >=4 fitting streams per class. Row arm matches each validation count. Train only nonconstant features. Microseconds before signed log1p. k=32, 64/32, also parameter-matched plain model. KD OOF by stream on stream arm. No tuning using test. Novel exact vectors absent from fitting and validation pooled; subgroup diagnostics only.',
        tests='Exploratory two-sided exact signed-rank tests. Holm within two families: stream minus row for all 10 models; stream TTE minus raw/matched/independent/supervised/PLE/small/tree and KD minus raw. Rows and streams overlap across seeds. No cross-network claims.')
    lock,stamp=check(D,desc,['stream.py','prepare.py'])
    for f in [OUT,META]:f.mkdir(exist_ok=True)
    for p in OUT.glob('*.json'):assert read(p)['run']==stamp
    todo=[(b,i) for i in range(10) for b in ['stream','row'] if not all((OUT/f'{b}_{i}_{m}.json').exists() for m in MODELS)]
    launch(run,todo,a.workers,stamp)
    assert len(list(OUT.glob('*.json')))==200

