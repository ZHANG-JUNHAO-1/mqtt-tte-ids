"""Recreate the five-class sensitivity panel. Cache contains derived local arrays only."""
import os,sys,hashlib,argparse,json
from pathlib import Path
for v in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[v]='1'
HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'RP1_20261228'
CACHE=HERE/'local_cache'
D=HERE/'mqtt'
def digest(p):
    with p.open('rb') as handle:return hashlib.file_digest(handle,'sha256').hexdigest()
def prepare(base):
    import numpy as np, pandas as pd
    sys.path[:0]=[str(OLD/'group'),str(base/'mqtt-tte-ids/supplementary_experiments/original_src')]
    import stream_and_payload as sp,data
    assert digest(Path(sp.__file__))=='a903302a2047100f9f18fbaff4a776cca1c907702cc00b01374ebca7bcd48fc4'
    assert digest(Path(data.__file__))=='9fb770b4e3b61123ce8a7246754dfacd6cfa95e4da408dc5cd93938f8f09f148'
    CACHE.mkdir(exist_ok=True)
    D.mkdir(exist_ok=True)
    args=argparse.Namespace(root=base/'MQTTset',out=D)
    frames,groups=sp.load_capture(args,data)
    names=sp.CLASSES[:-1]
    df=pd.concat([frames[c] for c in names],ignore_index=True)
    y=np.repeat(np.arange(len(names)),[len(frames[c]) for c in names])
    G=np.concatenate([np.unique(groups[c],return_inverse=True)[1]+o for c,o in zip(names,np.cumsum([0]+[len(np.unique(groups[c])) for c in names[:-1]]))])
    assert len(y)==329700 and len(G)==len(df)==len(y)
    output=dict(X=np.ascontiguousarray(df.values,dtype=np.float32),y=y,G=G,names=np.asarray(names),features=np.array(list(df.columns)))
    records=[]
    for seed in range(10):
        stream,row,stats=sp.paired_indices(groups,seed)
        records.extend(stats)
        assert np.array_equal(np.bincount(y[stream]),np.bincount(y[row]))
        a=np.ones(len(G),bool);a[stream]=False
        assert not np.intersect1d(G[stream],G[a]).size
        output['stream'+str(seed)]=stream
        output['row'+str(seed)]=row
    pd.testing.assert_frame_equal(pd.DataFrame(records),pd.read_csv(OLD/'group/results/stream_partitions.csv'))
    print('All ten stream test partitions match the archived IDs.',flush=True)
    out=CACHE/'panel.npz'
    with out.with_suffix('.tmp').open('wb') as fp:np.savez_compressed(fp,**output)
    out.with_suffix('.tmp').replace(out)
    rec={'panel_sha256':digest(out),'source_script':digest(Path(sp.__file__)),'split_script':digest(Path(__file__)),
        'n':len(y),'inventory':digest(D/'capture_inventory.csv'),'counts':np.bincount(y).tolist(),
        'sha256':{s+'.csv':digest(base/'MQTTset/Data/CSV'/(s+'.csv')) for s in sp.FILES}}
    (D/'panel.json').write_text(json.dumps(rec,indent=2))
    print('Prepared',rec['n'],out.stat().st_size,flush=True)
if __name__=='__main__':
    pa=argparse.ArgumentParser()
    pa.add_argument('--root',type=Path,default=Path.home()/'Desktop'/'RP1 sci')
    prepare(pa.parse_args().root)

