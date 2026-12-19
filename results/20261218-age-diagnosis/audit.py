"""Read-only trace analysis. No new loads, no replay, no board."""
import csv,json,statistics as st,sys
from pathlib import Path
from collections import defaultdict,Counter
root=Path(sys.argv[1]) if len(sys.argv)>1 else Path.home()/'Desktop/CoOverlap2/results'
out=Path(__file__).resolve().parent
batch=root/'20261218-step653-l2'
table=json.loads((batch/'table_P180.json').read_text())
P=table['period_ms']
assert P==180 and table['margin_ms']==3 and table['expert_margin_ms']==0
edges={e['id']:e for e in table['edges']}
by=defaultdict(list)
for key in table['allowed']['menu']:
    by[edges[key]['i']].append(edges[key])
def slack(e):
    return min(P-3-e['joint'],P-e['expert'])
def read(f):
    with f.open(newline='') as h: return list(csv.DictReader(h))
def write(f,rows):
    with (out/f).open('w',newline='') as h:
        w=csv.DictWriter(h,fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows: w.writerow({k:round(v,4) if isinstance(v,float) else v for k,v in r.items()})
def describe(x):
    return [st.mean(x),st.quantiles(x,n=100,method='inclusive')[-1],max(x)]
def scan(name,path):
    assert Path(str(path)+'.passed').exists()
    p=read(path/'periods_P180.csv')
    r=read(path/'refreshes_P180.csv')
    start={z['refresh']:int(z['release_period']) for z in r}
    first={z['refresh']:int(z['first_action_period']) for z in r if z['first_action_period']}
    first_run={}
    metric=defaultdict(list)
    c=Counter()
    for i,t in enumerate(p):
        assert int(t['period'])==i and t['on_time']==t['expert_on_time']==t['xt_ok']=='True'
        v=t['refresh']
        prefix=int(t['prefix'])
        d=float(t['d_ms'])
        options=[e for e in by[prefix] if slack(e)+1e-9>=d]
        if int(t['pause']):
            c['pauses']+=1
            c['pre_siglip']+=int(prefix==0)
            c['pause_with_option']+=bool(options)
        else:
            first_run.setdefault(v,i)
            e=edges[t['edge']]
            assert e['i']==prefix and e in options
            better=[b for b in options if b['j']>e['j']]
            if better:
                c['more_work']+=1
                c['same_quota']+=any(b['q']==e['q'] for b in better)
                c['no_more_expert_time']+=any(b['expert']<=e['expert'] for b in better)
        v=t['reader_refresh']
        if v not in first:
            assert v in ('warm','scratch')
            continue
        waiting=P*(first_run[v]-start[v])
        building=P*(first[v]-first_run[v])
        reuse=P*(i-first[v])
        expert=float(t['expert_response_ms'])
        age=float(t['obs_age_ms'])+expert
        assert abs(age-waiting-building-reuse-expert)<1e-5 and min(waiting,building,reuse)>=0
        for k,val in [('waiting',waiting),('building',building),('reuse',reuse),('expert',expert),
                      ('age',age),('fresh_at_first_run',age-waiting)]:
            metric[k].append(val)
    assert len(first)==len(r)-1
    row=dict(window=name,ticks=len(p),actions=len(metric['age']),completed=len(r),versions_with_wait=sum(first_run[v]>start[v] for v in first),
        **{k:c[k] for k in ['pauses','pre_siglip','pause_with_option','more_work','same_quota','no_more_expert_time']})
    for k,vals in metric.items():
        for m,val in zip(['mean','p99','max'],describe(vals)): row[k+'_'+m+'_ms']=val
    return row

windows=[scan('L0',root/'20261217-step65-random/s65-L0-Full-r1')]
windows.extend(scan('N'+str(n),batch/f's653-N{n}-Full') for n in range(1,4))
write('age_components.csv',windows)
# In a steady, identical k-tick plan with next-tick consumption, the age term
# before Expert is kP + (k-1)P/2. Minimise sum of predicted Expert times at each k.
paths={(0,0):(0,[])}
for i in range(19):
    for k in range(i+1):
        if (i,k) not in paths: continue
        cost,seq=paths[i,k]
        for e in by[i]:
            if slack(e)<-1e-9: continue
            key=(e['j'],k+1)
            if key not in paths or paths[key][0]>cost+e['expert']:
                paths[key]=cost+e['expert'],seq+[e]
def score(label,seq):
    k=len(seq)
    mean_e=st.mean(e['expert'] for e in seq)
    return dict(policy=label,k=k,sequence=' | '.join(e['id'] for e in seq),min_slack_ms=min(slack(e) for e in seq),
        avg_expert_ms=mean_e,avg_age_ms=(3*k-1)*P/2+mean_e)
orig=[edges[table['plan'][str(i)]] for i in sorted(map(int,table['plan']))]
plans=[score('reference',orig)]+[score('min_predicted_age_at_k',v[1]) for (j,k),v in sorted(paths.items()) if j==19]
write('steady.csv',plans)
print(plans[0],min(plans[1:],key=lambda x:x['avg_age_ms']))
def exact(i=0,seq=()):
    if len(seq)==len(orig):
        if i==19: yield seq
        return
    for e in by[i]:
        if slack(e)>=-1e-9:
            yield from exact(e['j'],seq+(e,))
all4=[score('four_tick',seq) for seq in exact()]
assert min(r['k'] for r in plans[1:])==4 and len(all4)==10
assert all(abs(r['avg_age_ms']-plans[0]['avg_age_ms'])<1e-6 for r in all4)
write('all_four.csv',all4)
