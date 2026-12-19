"""Read-only audit. python3 -B verify.py [path/to/20261218-step652-l3]."""
from pathlib import Path
from collections import defaultdict,Counter
from statistics import mean,median
import csv,sys,hashlib
base=Path(sys.argv[1]) if len(sys.argv)>1 else Path('/Users/moblumen/Desktop/CoOverlap2/results/20261218-step652-l3')
here=Path(__file__).resolve().parent
def read(f):
    with f.open() as s:return list(csv.DictReader(s))
def write(n,rows):
    with (here/n).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]); w.writeheader();w.writerows(rows)
for manifest,tree in [('PINS.md5','code'),('code/MANIFEST.md5','code'),('PINS.md5','')]:
    files=[line.split(maxsplit=1) for line in (base/manifest).read_text().splitlines() if line.strip()]
    diff=[p for h,p in files if not (base/tree/p).exists() or hashlib.md5((base/tree/p).read_bytes()).hexdigest()!=h]
    print(manifest,tree,len(files),diff)
    assert diff==([] if tree else ['on_table.py'])
windows=[]
routes=Counter()
for m in read(base/'on_results.csv'):
    f=base/m['window']
    p=read(f/'periods_P180.csv');r=read(f/'refreshes_P180.csv')
    assert len(r)==250 and len(p)==int(m['periods'])
    seq=[float(s) for s in (base/m['sequence']).read_text().splitlines() if s and s[0]!='#']
    assert hashlib.sha256((base/m['sequence']).read_bytes()).hexdigest().startswith(m['sequence_sha256'])
    by=defaultdict(list)
    te=tj=0
    for j,t in enumerate(p):
        assert float(t['seq_ms'])==seq[8+j] and int(t['period'])==j
        e=float(t['expert_response_ms'])>180; h=float(t['period_response_wall_ms'])>180
        te+=e;tj+=h
        by[t['refresh']].append(e or h)
    clean=Counter();action=[];pub=[];n180=ok180=fiveq=0
    for x in r:
        a=by[x['refresh']]
        assert int(x['k'])==len(a) and x['layers']=='18' and x['status']=='complete'
        if not any(a):clean[len(a)]+=1
        release=180*int(x['release_period'])
        pub.append(release+float(x['t_publish_ms']))
        if x['t_action_ms']:action.append(float(x['t_action_ms']))
        if release+float(x['ready_wall_ms'])<=180000:
            n180+=1;ok180+=int(len(a)<=5 and not any(a))
        if len(a)==5 and not any(a):
            route=tuple((p[j]['edge'].split('/')[1]+'@'+p[j]['vlm_tpcs'] if p[j]['edge'] else 'pause') for j in range(int(x['release_period']),int(x['ready_period'])+1))
            routes[(m['round'],m['label'],' | '.join(route))]+=1
            fiveq+=any(p[j]['vlm_tpcs']=='1' for j in range(int(x['release_period']),int(x['ready_period'])+1))
    assert len(action)==249
    row=dict(pair=m['round'],policy=m['label'],ticks=len(p),E=te,J=tj,mean_k=len(p)/250,q1=sum(x['vlm_tpcs']=='1' for x in p),k5_only=clean[5],k5_only_q1=fiveq,**{f'ok{i}':sum(clean[j] for j in clean if j<=i) for i in range(4,11)},action_p50=median(action),action_mean=mean(action),gap_max=max(b-a for a,b in zip(pub,pub[1:])),first180s_done=n180,first180s_ok5=ok180)
    for value,col in [(row['ok4']*.4,'within_four_pct'),(row['ok5']*.4,'within_five_started_pct'),(row['action_p50'],'action_p50_ms'),(row['gap_max'],'kv_gap_max_ms')]:
        assert abs(value-float(m[col]))<=.0051
    windows.append(row)
assert len(windows)==8
write('windows.csv',windows)
write('five_paths.csv',[dict(pair=pair,policy=policy,path=path,count=n) for (pair,policy,path),n in sorted(routes.items())])
for k in ('Full-Q2','Full'):
    w=[r for r in windows if r['policy']==k]
    print(k,{key:round((mean if key in ('mean_k','action_mean') else sum)(r[key] for r in w),4) for key in w[0] if key not in ['pair','policy','action_p50','gap_max']})
for i in ['R2','R3','R4','R5']:
    f,b=[next(r for r in windows if r['pair']==i and r['policy']==k) for k in ('Full','Full-Q2')]
    print(i,'deltas',[(k,round(f[k]-b[k],3)) for k in ('action_mean','action_p50','first180s_done','first180s_ok5')])
