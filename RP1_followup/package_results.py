"""Write a concise evidence index and verify each archived byte. Requires completed runs."""
import csv,io,zipfile,re,sys,json,hashlib
from pathlib import Path
from collections import Counter
H=Path(__file__).resolve().parent
P=H.parent
O=P/'RP1_20261228'
def get(f):
    with (H/f).open(encoding='utf-8-sig',newline='') as a:return list(csv.DictReader(a))
def digest(b):return hashlib.sha256(b).hexdigest()
def show(x):return f'{float(x):.6f}'
def read(f):return json.loads(f.read_text(encoding='utf-8'))
def entry(r):return show(r['mean'])+' ('+show(r['sd'])+')'
def table(lines,h,rows):
    lines.extend(['','| '+' | '.join(h)+' |','|'+'|'.join(['---']*len(h))+'|'])
    for row in rows:
        assert len(row)==len(h)
        lines.append('| '+' | '.join(map(str,row))+' |')
    lines.append('')
def build():
    h=['# Experiment results | RP1 supplemental checks','',
       '500 new model evaluations. Main entries are test Macro-F1 means with sample standard deviations across ten seeds, except for the two five-seed ablations. See README.md for protocol limits and file locations. Scores from distinct populations cannot be directly pooled.','',
       '## 1. Stronger teacher-free controls on the six-class data','',
       'Each trained network uses 64 and 32 hidden units. Input width and trainable parameter counts differ. The two p-values in each row compare TTE to the named alternative. Positive signed differences favor TTE. Holm correction spans eight comparisons.']
    ref={(r['setting'],r['model']):r for r in get('controls/summary.csv')}
    tests={(r['setting'],r['right']):r for r in get('controls/tests.csv')}
    assert len(ref)==28 and len(tests)==8
    table(h,['Pipeline','TTE','PLE','Supervised bins','TTE minus PLE','Holm p','TTE minus supervised','Holm p'],
          [[desc]+[entry(ref[s,m]) for m in ['tte_32','ple','supervised']]+[show(tests[s,m][k]) for m in ['ple','supervised'] for k in ['mean','holm']]
            for s,desc in [('scaling_sec_official','Original, s, official'),('scaling_sec_dedup','Original, s, cleaned'),
               ('normalized_us_official','Normalized, microseconds, official'),('normalized_us_dedup','Normalized, microseconds, cleaned')]])
    h.extend(['The ordering depends on the input pipeline and split. In the historical official setting, PLE scored higher than TTE on all ten seeds. In the normalized cleaned setting, TTE and supervised binning each won five runs. Those results limit claims of a universal advantage specific to teacher thresholds.','',
            '## 2. Timing ablations with exact-overlap controls','',
            'The effect of time is examined using the same test rows in each pair with and without the time column. A drop in the TTE advantage is counted when the TTE-minus-MLP gap is larger with time.'])
    abrows=[]
    for a,label in [('ablation','Drop first, 82,360 representatives'),('ablation/grouped','Isolate non-time patterns, 107,773 rows')]:
        rec=get(a+'/summary.csv')
        assert len(get(a+'/scores.csv'))==40
        for z in rec:
            abrows.append([label,z['model'],show(z['with_time_mean']),show(z['without_time_mean']),
                           show(z['delta_mean']),show(z['delta_sd']),z['positive']+'/5'])
    table(h,['Population','Model or gap','With time','Without time','With minus without','Paired SD','Positive'],abrows)
    h.extend(['The strict sample has 21 legitimate, 20 brute-force and 14 SlowITe examples in total. In the grouped arm some test classes contain hundreds of rows from very few patterns. The two gap changes point in different directions.','',
              '## 3. Five-class stream sensitivity','',
              'Same class counts per split, different packet identities. All models reserve validation rows. The reference is the matched row arm in this table.'])
    sm={(r['setting'],r['model']):r for r in get('mqtt/summary.csv')}
    ts=get('mqtt/tests.csv')
    assert len(sm)==20 and len(ts)==18 and len(get('mqtt/scores.csv'))==200
    table(h,['Model','Row','Stream','Stream minus row','Wins','Holm p'],
          [[r['setting'],entry(sm['row',r['setting']]),entry(sm['stream',r['setting']]),show(r['mean']),r['wins']+'/10',show(r['holm'])] for r in ts if r['family']=='split_10'])
    table(h,['Stream comparison','Mean difference','Paired SD','Wins','Holm p'],
          [[r['left']+' minus '+r['right'],show(r['mean']),show(r['sd']),r['wins']+'/10',show(r['holm'])] for r in ts if r['family']=='neural_8'])
    ov=get('mqtt/overlap_means.csv')
    table(h,['Protocol','Representation','Columns','Test rows also in fit','Test rows also in fit or validation'],
        [[r['protocol'],r['space'],r['columns'],show(r['fit_overlap_frac']),show(r['fit_or_val_overlap_frac'])] for r in ov if r['label']=='all'])
    h.extend(['There were zero shared TCP streams between any of the three stream partitions or the KD out-of-fold train and held-out folds. Exact feature matches across distinct streams are still possible. The fractions above average ten per-seed proportions.','',
        '## 4. IDS2020 sensitivity to non-time feature grouping','',
        'The four-class data cannot support full four-class train and test splits by capture. The pattern-based test examines a different question. The scan class is extremely concentrated in a few feature patterns.'])
    ids={(r['dataset'],r['mode']):r for r in get('ids2020/summary.csv') if r['metric']=='macro_f1'}
    assert len(ids)==4 and len(get('ids2020/scores.csv'))==40
    table(h,['Fixed tree, no validation reserve','Row','Pattern holdout'],[[a,entry(ids[a,'row']),entry(ids[a,'group'])] for a in ['all','clean']])
    ns={(r['protocol'],r['model']):r for r in get('ids2020/neural/summary.csv')}
    assert len(ns)==10 and len(get('ids2020/neural/scores.csv'))==100
    table(h,['All flows, validation reserve','Row','Pattern holdout','Group scan F1'],[[a,entry(ns['row',a]),entry(ns['group',a]),show(ns['group',a]['f1_scan'])] for a in ['raw','teacher','tte','supervised','ple']])
    table(h,['Family','Contrast','Mean difference','Paired SD','Group or TTE wins','Holm p'],
          [[r['family'],r['contrast'],show(r['mean']),show(r['sd']),r['wins']+'/10',show(r['p_holm'])] for r in get('ids2020/neural/contrasts.csv')])
    h.extend(['## Interpretation of the primary checks','',
        'In the stream-held-out comparison, TTE scored higher than the plain MLP on eight of ten runs. The mean paired gap was 0.01850 and the Holm-adjusted p-value was 0.2930. TTE did not show a consistent advantage over PLE or supervised bins. Relative to the matched random-row split, its Macro-F1 fell on all ten splits. Stream separation removes shared streams, but 57.51% of test vectors on average were also found in fitting data before scaling. Including validation in the reference set raises the mean to 59.30%.',
        '',
        'On the IDS2020 grouped panel, supervised bins led TTE by 0.00195 on average (eight wins, two ties, Holm p = 0.02344). A single vector accounted for at least 98% of scan test rows in each grouped run. The repeated records provide limited evidence about the range of scanning patterns.',
        ''])
    h.append('These are benchmark stress tests. They do not provide chronological, cross-network or edge-device evidence. No prior scores have been replaced.')
    (H/'RESULTS.md').write_text('\n'.join(h)+'\n',encoding='utf-8')
def package():
    for loc,n in [('controls/runs',80),('mqtt/runs',200),('ids2020/neural/runs',100),('ablation/results',10),('ablation/grouped/results',10)]:
        assert len(list((H/loc).glob('*.json')))==n
    for prefix in ['mqtt','controls','ids2020/neural']:
        mf=read(H/prefix/'manifest.json')
        for k,v in mf['paths'].items():assert digest((H/k).read_bytes())==v,k
    files=[p for p in H.rglob('*') if p.is_file() and not any(t in p.parts for t in ['local_cache','__pycache__']) and p.suffix in ('.md','.json','.csv','.py','.log') and not p.name.startswith('scratch_')]
    files.extend([O/'group/stream_and_payload.py',O/'group/results/stream_partitions.csv'])
    for branch,unit in [('normalized','us'),('scaling','sec')]:
        files.append(O/branch/'manifest.json')
        for i in range(10):
            for pr in ['official','dedup']:
                for model in ['raw','kd','matched_32','tte_32','independent_32']:
                    files.append(O/branch/'results'/f'{pr}_{i}_{unit}_{model}.json')
    assert all(p.is_file() and not p.is_symlink() for p in files)
    dest=P/'RP1_Followup_500.zip'
    assert not dest.exists()
    hashes={}
    tmp=dest.with_suffix('.partial')
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as w:
        for p in sorted(files):
            path=p.relative_to(P).as_posix()
            b=p.read_bytes()
            if p.suffix=='.log':
                b=b.decode('utf-8-sig').replace(str(P),'[workspace]').replace(str(Path.home()),'[home]').encode('utf-8')
                assert b'Traceback (most recent call last)' not in b,path
            assert not re.search(rb'[A-Za-z]:\\Users\\[A-Za-z0-9]',b,re.I),path
            hashes[path]=digest(b)
            w.writestr(path,b)
        w.writestr('CHECKSUMS.sha256',''.join(f'{h}  {k}\n' for k,h in hashes.items()))
    with zipfile.ZipFile(tmp) as w:
        assert w.testzip() is None
        assert len(w.namelist())==len(files)+1==len(hashes)+1
        for k,v in hashes.items():assert digest(w.read(k))==v
    tmp.replace(dest)
    print(dest.name,len(hashes),'items',dest.stat().st_size,'bytes',digest(dest.read_bytes()))
if __name__=='__main__':
    build()
    package()
