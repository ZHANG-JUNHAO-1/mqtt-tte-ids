"""Regression checks using the smoke test, never changing the original smoke records."""
from pathlib import Path
import os
import shutil
import tempfile
import subprocess
import sys
import numpy as np
from design import HERE, load, target, tasks, MODELS
from analyze_supplementary import signed_rank, holm, verify, aggregate
from alternative_encoders import thresholds, audit_bits


def check():
    assert signed_rank([0]*10)==1.
    assert signed_rank([1]*10)==2/1024
    assert np.allclose(holm([.02,.9,.01]),[.04,.9,.03])
    x = np.array([[0.,1.],[1.,1.],[2.,1.],[3.,1.]])
    a = thresholds(x,'independent',8,5)
    assert list(a)==[0] and audit_bits(x,a)['effective_bits']==3
    rows = verify(target(True),True)
    # Test the full analysis shape in memory only. These records are never exported.
    fake = [dict(r,seed=i) for r in rows for i in range(10)]
    summary,tests = aggregate(fake,False)
    assert len(tests)==40 and len(summary)==52
    assert len(tasks(False))*len(MODELS)==520
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)
        for f in HERE.glob('*.py'):
            shutil.copy2(f,p/f.name)
        shutil.copytree(HERE/'original_src',p/'original_src')
        root=p/'outputs/smoke'
        miss='ids2020/dedup/seed_00/matched_32.json'
        for f in target(True).rglob('*.json'):
            rel=f.relative_to(target(True))
            if rel.as_posix()==miss:
                continue
            q=root/rel
            q.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(f,q)
        before={f:f.stat().st_mtime_ns for f in root.rglob('*.json')}
        subprocess.run([sys.executable,'-B','run_supplementary.py','--smoke','--workers','1',
                        '--root', os.environ.get('RP1_ROOT', str(HERE.parent / 'data'))],cwd=p,check=True)
        assert all(f.stat().st_mtime_ns==t for f,t in before.items())
        a,b=load(root/miss),load(target(True)/miss)
        a.pop('seconds')
        b.pop('seconds')
        assert a==b
    print('PASS: replay, partial resume, dimensions, pairing, Holm, signed ranks and matrix size')


if __name__=='__main__':
    check()
