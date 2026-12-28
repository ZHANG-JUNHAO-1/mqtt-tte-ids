"""Reconstruct biflow time support from streaming packet CSVs without publishing identifiers."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[k] = '1'
import sys, json, argparse, hashlib, zipfile, time
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
def sha(path):
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()

def endpoints(a,b,pa,pb,ips):
    # Bijective encoding within each capture, not a truncated hash.
    i = a.map(ips).fillna(0).to_numpy(dtype=np.int64)
    j = b.map(ips).fillna(0).to_numpy(dtype=np.int64)
    x = pa.fillna(-1).to_numpy(dtype=np.int64)
    y = pb.fillna(-1).to_numpy(dtype=np.int64)
    ok = (i>0)&(j>0)&(x>=0)&(y>=0)&(x<=65535)&(y<=65535)
    return np.where(ok,((i*65536+j)*65536+x)*65536+y,0)

def inspect(file,z):
    start=time.time()
    df=pd.read_csv(file)
    stem=file.stem[7:]
    src,dst,a,b=[df[c] for c in ['ip_src','ip_dst','prt_src','prt_dst']]
    ips={ip:k+1 for k,ip in enumerate(sorted(set(src)|set(dst)))}
    assert len(ips)<32768
    unique=pd.Index(np.r_[endpoints(src,dst,a,b,ips),endpoints(dst,src,b,a,ips)])
    assert unique.is_unique and 0 not in unique
    n=len(df)
    counts=np.zeros(n*2,dtype=np.int64)
    sizes=counts.copy()
    first=np.full(n,np.iinfo(np.int64).max,dtype=np.int64)
    last=np.full(n,np.iinfo(np.int64).min,dtype=np.int64)
    total=0
    repeated_headers=0
    with z.open(stem+'.csv') as h:
        for part in pd.read_csv(h,usecols=['timestamp','src_ip','dst_ip','src_port','dst_port','ip_len'],
                                chunksize=131072,low_memory=False,
                                na_values={k:[k] for k in ('src_port','dst_port','ip_len')}):
            meta=part.timestamp.eq('timestamp')
            if meta.any():
                assert part.src_ip[meta].eq('src_ip').all() and part.dst_ip[meta].eq('dst_ip').all()
                repeated_headers+=int(meta.sum())
                part=part.loc[~meta]
            index=unique.get_indexer(endpoints(part.src_ip,part.dst_ip,part.src_port,part.dst_port,ips))
            okay=index>=0
            idx=index[okay]
            dates=pd.to_datetime(part.timestamp[okay],format='%m/%d/%Y, %H:%M:%S:%f',errors='raise')
            assert not dates.isna().any()
            t=dates.to_numpy('datetime64[us]').astype(np.int64)
            counts+=np.bincount(idx,minlength=n*2)
            lengths=part.ip_len.to_numpy()[okay]
            assert np.isfinite(lengths).all()
            sizes+=np.bincount(idx,weights=lengths,minlength=n*2).astype(np.int64)
            np.minimum.at(first,idx%n,t)
            np.maximum.at(last,idx%n,t)
            total+=len(part)
    ct=(counts[:n]==df.fwd_num_pkts.to_numpy()) & (counts[n:]==df.bwd_num_pkts.to_numpy())
    sz=(sizes[:n]==df.fwd_num_bytes.to_numpy()) & (sizes[n:]==df.bwd_num_bytes.to_numpy())
    good=ct & sz & (last>=first)
    rows=dict(capture=stem,biflow_rows=n,biflow_sha256=sha(file),packets=total,
              repeated_headers=repeated_headers,packets_linked=int(counts.sum()),count_matches=int(ct.sum()),byte_matches=int(sz.sum()),
              verified=int(good.sum()),attack_verified=int((good & (df.is_attack.to_numpy()==1)).sum()),
              attack_total=int(df.is_attack.sum()),start_us=int(first.min()),end_us=int(last.max()))
    # Scratch contains only ordinal-aligned time windows. No endpoints or packet contents.
    np.savez_compressed(HERE/('scratch_'+stem+'.npz'),first=first,last=last,good=good)
    print(stem,rows,round(time.time()-start,2),'seconds',flush=True)
    return rows

def main(root):
    archive=root/'packet_features.zip'
    result=dict(archive_sha256=sha(archive),script_sha256=sha(Path(__file__)),
                python=sys.version,pandas=pd.__version__,numpy=np.__version__,files=[])
    with zipfile.ZipFile(archive) as z:
        for stem in ['scan_A','scan_sU','normal','mqtt_bruteforce','sparta']:
            path=root/'biflow'/('biflow_'+stem+'.csv')
            result['files'].append(inspect(path,z))
            (HERE/'packet_audit.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    main(p.parse_args().root)
