"""Shared, isolated harness. No original inputs or archived runs are edited."""
import sys,os,time,json,hashlib,platform,importlib.metadata as im
from pathlib import Path
for var in ('OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[var]='1'
HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'RP1_20261228'
BASE=Path(os.getenv('RP1_DATA_ROOT',Path.home()/'Desktop'/'RP1 sci')).resolve()
SRC=BASE/'mqtt-tte-ids/supplementary_experiments'
sys.path[:0]=[str(SRC/'original_src'),str(SRC),str(HERE/'encoding')]
PARTS=['tr','va','te']
OPTIONS=dict(epochs=60,lr=.002,wd=.0001,bs=512,patience=12)
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def mem(x):return hashlib.sha256(x.tobytes()).hexdigest()
def read(f):return json.loads(f.read_text(encoding='utf-8'))
def save(f,r):
    tmp=f.with_suffix('.part')
    tmp.write_text(json.dumps(r,indent=1,allow_nan=False),encoding='utf-8')
    tmp.replace(f)
def check(D,extra,files):
    D.mkdir(exist_ok=True)
    lock=(D/'job.lock').open('a+b')
    if os.name=='nt':
        import msvcrt
        lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    else:
        import fcntl
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    old=read(OLD/'normalized/manifest.json')
    assert old['source']=={p:sha(SRC/p) for p in old['source']}
    assert old['data']=={p:sha(BASE/p) for p in old['data']}
    assert old['libs']=={k:im.version(k) for k in old['libs']}
    assert old['hyperparameters']==OPTIONS
    desc=dict(paths={p:sha(HERE/p) for p in files+['common.py','encoding/encoders.py']},
        python=platform.python_version(),libs=old['libs'],sources=old['source'],reduced_data=old['data'],
        training=OPTIONS,**extra)
    manifest=D/'manifest.json'
    if manifest.is_file():assert read(manifest)==desc,'Check run identity before resuming'
    else:save(manifest,desc)
    return lock,sha(manifest)
def setup():
    import torch,train
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    train.N_JOBS=1
def evaluate(y,pred,c):
    import numpy as np
    m=np.bincount(c*y+pred,minlength=c*c).reshape(c,c)
    den=m.sum(0)+m.sum(1)
    f=np.divide(2*np.diag(m),den,out=np.zeros(c),where=den!=0)
    return dict(confusion=m.tolist(),macro_f1=float(f.mean()),per_class_f1=f.tolist(),
        accuracy=float(np.trace(m)/max(1,m.sum())),support=m.sum(1).tolist())
def student(Z,Y,c,seed,hidden=(64,32),soft=None):
    import train
    from models import MLPStudent,n_params
    t=time.monotonic()
    train.set_seed(seed)
    model=MLPStudent(Z[0].shape[1],c,hidden=hidden)
    init=hashlib.sha256(b''.join(x.detach().numpy().tobytes() for x in model.parameters())).hexdigest()
    opts={} if soft is None else dict(soft=soft,alpha=.5,T=2.)
    res=train.train_nn(model,Z[0],Y[0],Z[1],Y[1],c,seed,**OPTIONS,**opts)
    pred=train.predict_logits(model,Z[2]).argmax(1)
    return dict(seconds=time.monotonic()-t,inputs=Z[0].shape[1],params=n_params(model),
        widths=hidden,init=init,epochs=res['epochs_run'],val_f1=res['val_hist'],
        **evaluate(Y[2],pred,c)),pred
def launch(fn,jobs,workers,stamp):
    from concurrent.futures import ProcessPoolExecutor,as_completed
    print(time.ctime(),'jobs pending',len(jobs),'workers',workers,flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        fs=[pool.submit(fn,*args,stamp) for args in jobs]
        for i,f in enumerate(as_completed(fs),1):print(time.ctime(),f.result(),i,'/',len(fs),flush=True)
    print(time.ctime(),'FINISHED',flush=True)

