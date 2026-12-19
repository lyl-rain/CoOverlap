"""Offline audit, formal Step 6.5.3 windows only. No board required."""
import csv, hashlib, statistics as st, sys
from pathlib import Path
from collections import Counter

base = Path(sys.argv[1]) if len(sys.argv)>1 else Path.home()/'Desktop/CoOverlap2/results/20261218-step653-l2'
out = Path(__file__).resolve().parent
def read(p):
    with p.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))
def save(name, rows):
    with (out/name).open('w', encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def stats(vals):
    qs=st.quantiles(vals,n=100,method='inclusive')
    return dict(mean=st.mean(vals),p50=st.median(vals),p95=qs[94],p99=qs[98],maximum=max(vals))
def near(a,b,tol=0.006):
    assert abs(float(a)-float(b))<tol,(a,b)

windows=[]
trace=[]
ages={}
seq_ids={}
for x in read(base/'on_results.csv'):
    label=x['label']
    n=x['round']
    f=base/x['window']
    assert f.name=='s653-'+n+'-'+label.replace('-','') and x['check']=='PASS'
    assert (base/(f.name+'.passed')).exists()
    sp=base/x['sequence']
    h=hashlib.sha256(sp.read_bytes()).hexdigest()
    assert h.startswith(x['sequence_sha256']) and seq_ids.setdefault(n,h)==h
    seq=[float(l) for l in sp.read_text().splitlines() if l and not l.startswith('#')]
    p=read(f/'periods_P180.csv')
    r=read(f/'refreshes_P180.csv')
    uf=f/'incomplete_P180.csv'
    u=read(uf) if uf.exists() else []
    assert len(r)+len(u)==250 and len(p)==int(x['periods'])
    assert sorted(int(z['refresh']) for z in r+u)==list(range(250))
    layers=Counter()
    starts={z['refresh']:int(z['release_period']) for z in r}
    first={}
    aa={}
    for i,t in enumerate(p):
        assert i==int(t['period']) and float(t['seq_ms'])==seq[i+8] and float(t['release_ms'])==180*i
        assert float(t['expert_response_ms'])<=180 and float(t['period_response_wall_ms'])<=180
        assert t['on_time']==t['expert_on_time']==t['xt_ok']=='True'
        layers[t['refresh']]+=int(t['layers'])
        v=t['reader_refresh']
        if v in starts:
            near(t['obs_age_ms'],(i-starts[v])*180,1e-5)
            aa[i]=float(t['obs_age_ms'])+float(t['expert_response_ms'])
            first.setdefault(v,i)
        else:
            assert v in ('scratch','warm') and not t['obs_age_ms']
    ages[n,label]=aa
    if n=='N3':
        peak=max(aa,key=aa.get)
        assert peak==1913 and starts[p[peak]['reader_refresh']]==1879
        for z in sorted(r+u,key=lambda z:int(z['release_period'])):
            if 1879<=int(z['release_period'])<=peak:
                trace.append(dict(policy=label,refresh=z['refresh'],release=z['release_period'],k=z['k'],
                    status=z['status'],pauses=z['pauses'],layers=z['layers'],peak_tick=peak,
                    peak_reader=p[peak]['reader_refresh'],peak_age_ms=round(aa[peak],3)))
    for z in r+u:
        assert layers[z['refresh']]==int(z['layers']) and int(z['periods_late'])==0
    lost=sum(int(z['layers']) for z in u)
    assert 18*len(r)+lost==sum(layers.values())==int(x['layers_total'])
    acts=[]
    for z in r:
        v=z['refresh']
        k=int(z['k'])
        assert int(z['layers'])==18 and starts[v]+k==int(z['ready_period'])+1
        if v in first:
            i=first[v]
            assert int(z['first_action_period'])==i==starts[v]+k
            near(aa[i],z['t_action_ms'],1e-5)
            near(z['t_action_ms'],180*k+float(z['first_action_expert_response_ms']),1e-5)
            acts.append((float(z['t_action_ms']),k))
        else:
            assert not z['t_action_ms'] and starts[v]+k==len(p)
    acts.sort()
    middle=acts[(len(acts)-1)//2:len(acts)//2+1]
    action=stats([a for a,k in acts])
    for name in ['mean','p50','p95','p99']:
        near(action[name],x['action_'+name+'_ms'])
    pub=[starts[z['refresh']]*180+float(z['t_publish_ms']) for z in r]
    gaps=[b-a for a,b in zip(pub,pub[1:])]
    near(max(gaps),x['kv_gap_max_ms'])
    early=sum(a<=180000 for a in pub)
    early5=sum(a<=180000 and int(z['k'])<=5 for a,z in zip(pub,r))
    assert early==int(x['in_180s_completed']) and early5==int(x['in_180s_ontime_five'])
    counts={f'le{k}':sum(int(z['k'])<=k for z in r) for k in range(5,9)}
    near(100*counts['le5']/len(r),x['within_five_pct'])
    near(100*counts['le5']/250,x['within_five_started_pct'])
    row=dict(sequence=n,policy=label,ticks=len(p),started=250,completed=len(r),dropped=len(u),wasted_layers=lost,**counts,
             published_180s=early,le5_180s=early5,gap_max_ms=round(max(gaps),3),gaps_gt2520=sum(g>2520 for g in gaps),
             first_actions=len(acts),middle_action_ms_k=' | '.join(f'{a:.3f} ({k})' for a,k in middle),
             **{'first_'+key+'_ms':round(val,3) for key,val in action.items()})
    windows.append(row)
assert len(windows)==len(ages)==6 and len(set(seq_ids.values()))==3
extra=[]
for n in ('N1','N2','N3'):
    q=ages[n,'Full-Q2']
    a=ages[n,'Full']
    for scope in ('first180s','common'):
        indices=sorted(i for i in q.keys() & a.keys() if scope=='common' or i<1000)
        qs=stats([q[i] for i in indices])
        fs=stats([a[i] for i in indices])
        extra.append(dict(sequence=n,scope=scope,first=indices[0],last=indices[-1],paired_ticks=len(indices),
                    **{k+'_'+m+'_ms':round(d,3) for k in qs for m,d in [('q2',qs[k]),('full',fs[k]),('delta',fs[k]-qs[k])]}))
save('windows.csv',windows)
save('age.csv',extra)
save('n3_trace.csv',trace)
for label in ('Full-Q2','Full'):
    print(label,{k:sum(x[k] for x in windows if x['policy']==label) for k in ('ticks','completed','dropped','wasted_layers','le5','le6','le7','le8','published_180s','le5_180s')})
