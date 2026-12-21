"""Summarize complete, homogeneous runs. Never infer from smoke-test numbers."""
import argparse
import csv
import io
import itertools
import json
import numpy as np
from scipy.stats import rankdata
from design import CELLS, METHODS, MODELS, tasks, target, cell, validate, load, atomic
from matched_mlp import params


def signed_rank(diff):
    """Exact two-sided Wilcoxon signed-rank test by sign enumeration.
    Discard zero differences, average tied ranks and include the observed value.
    """
    z = np.round(np.asarray(diff,dtype=float),12)
    z = z[z!=0]
    if not len(z):
        return 1.
    r = rankdata(abs(z))
    obs = abs(np.sign(z) @ r)
    signs = np.array(list(itertools.product([-1,1], repeat=len(z))))
    return float(np.mean(np.abs(signs @ r)>=obs))


def holm(p):
    order = np.argsort(p)
    result = np.empty(len(p))
    result[order] = np.minimum(1,np.maximum.accumulate(np.asarray(p)[order]*np.arange(len(p),0,-1)))
    return result


def csvfile(path, rows):
    buf = io.StringIO(newline='')
    w = csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    atomic(path,buf.getvalue())


def verify(root,smoke):
    m = load(root/'manifest.json')
    if m['mode'] != ('smoke' if smoke else 'full'):
        raise ValueError('Wrong run type')
    rows = []
    for job in tasks(smoke):
        folder = cell(root,*job)
        if not (folder/'teacher.json').exists():
            raise SystemExit(f'Incomplete study: missing {folder}')
        teacher = load(folder/'teacher.json')
        if teacher['run']!=m['run']:
            raise ValueError('Stale teacher')
        block = {}
        for model in MODELS:
            path = folder/(model+'.json')
            if not path.exists():
                raise SystemExit('Incomplete study: missing '+str(path))
            row = load(path)
            validate(row,job,model,m['run'])
            d,c = len(teacher['features']),len(teacher['classes'])
            if row['params']!=params(d+row['bits'],c,*row['widths']):
                raise ValueError('Parameter count mismatch')
            if row['effective_bits'] != row['bits']-row['constant_bits']-row['repeated_bits']:
                raise ValueError('Bad bit count')
            if len(row['per_class_f1'])!=c or not np.isclose(np.mean(row['per_class_f1']),row['macro_f1']):
                raise ValueError('Macro-F1 check failed')
            block[model] = row
            rows.append(row)
        for k in (8,32):
            ref = block[f'tte_{k}']
            for method in ('random','uniform','quantile'):
                alt = block[f'{method}_{k}']
                if alt['bits']!=ref['bits'] or alt['params']!=ref['params']:
                    raise ValueError('Unmatched encoding')
            if abs(block[f'matched_{k}']['params']/ref['params']-1)>.01:
                raise ValueError('Invalid capacity match')
    return rows


def aggregate(rows,smoke):
    summary,tests = [],[]
    for ds,pr in CELLS:
        subset = [r for r in rows if (r['dataset'],r['protocol'])==(ds,pr)]
        f1 = {}
        for name in MODELS:
            group = sorted((r for r in subset if r['model']==name), key=lambda r:r['seed'])
            if [r['seed'] for r in group]!=list(range(1 if smoke else 10)):
                raise ValueError('Seed pairing failure')
            f1[name] = np.array([r['macro_f1'] for r in group])
            summary.append(dict(dataset=ds,protocol=pr,model=name,n=len(group),
                macro_f1=f1[name].mean(),sd='' if smoke else f1[name].std(ddof=1),
                accuracy=np.mean([r['accuracy'] for r in group]),
                min_params=min(r['params'] for r in group),max_params=max(r['params'] for r in group),
                mean_bits=np.mean([r['bits'] for r in group]),
                mean_effective_bits=np.mean([r['effective_bits'] for r in group])))
        if smoke:
            continue
        for k in (8,32):
            family = []
            for method in METHODS[1:]:
                name = f'{method}_{k}'
                diff = f1[f'tte_{k}']-f1[name]
                family.append(dict(dataset=ds,protocol=pr,k=k,reference=f'tte_{k}',comparison=name,
                    n=len(diff),mean_delta=diff.mean(),median_delta=np.median(diff),
                    wins=int((diff>0).sum()),ties=int((diff==0).sum()),p=signed_rank(diff)))
            for row,padj in zip(family,holm([r['p'] for r in family])):
                row['p_holm_family5'] = padj
                tests.append(row)
    return summary,tests


def analyze(smoke, root=None):
    if root is None:
        root = target(smoke)
    if not (root/'manifest.json').exists():
        raise SystemExit('No run found for this mode. Run the experiment first.')
    rows = verify(root,smoke)
    summary,tests = aggregate(rows,smoke)
    out = root/'analysis'
    atomic(out/'students.jsonl',''.join(json.dumps(x)+'\n' for x in rows))
    csvfile(out/'summary.csv',summary)
    csvfile(out/'capacity.csv',[dict(dataset=r['dataset'],protocol=r['protocol'],seed=r['seed'],
        model=r['model'],target=r['target_params'],actual=r['params'],
        relative_error=abs(r['params']/r['target_params']-1)) for r in rows if r['model'].startswith('matched')])
    if tests:
        csvfile(out/'paired_tests.csv',tests)
    print('SMOKE ONLY - no inferential results' if smoke else 'Full study',len(rows),'records checked',out)
    return rows,summary,tests


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--smoke',action='store_true')
    analyze(p.parse_args().smoke)
