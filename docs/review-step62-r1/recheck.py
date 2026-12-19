"""Offline audit of the 180 ms Step 6.2 first round. Writes only next to this file."""
from pathlib import Path
from statistics import median, quantiles
from collections import Counter
import hashlib, csv, sys
base=Path(sys.argv[1]) if len(sys.argv)>1 else Path('/Users/moblumen/Desktop/CoOverlap2/results/20261216-step62-online')
def read(p):
    with (base/p).open(newline='') as f: return list(csv.DictReader(f))
def p99(v): return round(quantiles(v,n=100,method='inclusive')[98],4)
def hist(v): return ' | '.join(f'{x} x{n}' for x,n in Counter(v).most_common())
def save(name,rows):
    with Path(__file__).with_name(name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
for line in (base/'on_frozen.sha256').read_text().splitlines():
    h,f=line.split()
    assert hashlib.sha256((base/f).read_bytes()).hexdigest()==h
published={r['window']:r for r in read('on_results.csv')}
out=[]; paths={}; firsts=[]
for w in read('on_windows_frozen.csv'):
    name=w['window']; cfg=w['policy']; x=int(w['loss_ms'])
    summary=published[name]
    assert summary['check']=='PASS' and (base/(name+'.passed')).exists()
    rows=read(Path(name)/'periods_P180.csv')
    refresh=read(Path(name)/'refreshes_P180.csv')
    assert len(refresh)==250 and len(rows)==int(summary['periods'])
    first=[r for r in rows if r['tick']=='1']
    assert len(first)==250 and all((r['loss_ms']!='')==(r['tick']=='1') for r in rows)
    assert all(int(r['period'])==i and float(r['release_ms'])==i*180 and r['xt_ok']=='True' and (r['expert_on_time']=='True')==(float(r['expert_response_ms'])<=180) and (r['on_time']=='True')==(float(r['period_response_wall_ms'])<=180) for i,r in enumerate(rows))
    E=sum(r['expert_on_time']=='False' for r in rows)
    J=sum(r['on_time']=='False' for r in rows)
    assert abs(E*100/len(rows)-float(summary['periods_expert_rate']))<1e-6
    assert abs(J*100/len(rows)-float(summary['periods_joint_rate']))<1e-6
    paths[cfg,x]=[(r['blocks'],r['execution'],r['vlm_tpcs'],r['expert_tpcs']) for r in rows]
    actions=[]; launch=[]; firston=[]; firstlabels=[]; timely4=0
    for f in refresh:
        t=int(f['release_period']); end=int(f['ready_period']); seq=rows[t:end+1]
        assert t+int(f['k'])==end+1 and sum(int(r['layers']) for r in seq)==18
        timely4+=int(f['k'])<=4 and all(r['on_time']=='True' and r['expert_on_time']=='True' for r in seq)
        if end+1==len(rows):continue
        b=rows[end+1]
        assert b['reader_version']==f['build_version'] and b['reader_refresh']==f['refresh']
        span=float(b['release_ms'])-float(rows[t]['release_ms'])
        launch.append(span+float(b['wake_late_ms']))
        actions.append(span+float(b['expert_response_ms']))
        assert abs(float(f['t_action_ms'])-actions[-1])<1e-5
    assert len(actions)==249
    firstlabels=[r['edge'].split('/')[1] if r['edge'] else r['status'] for r in first]
    expect=w['first_decision'].split()[0]
    jb=[float(r['period_response_wall_ms']) for r in first]
    eb=[float(r['expert_response_ms']) for r in first]
    # Previous host completion overrun at the next release, excluding the unobserved pre-window carry-in.
    inherited=[max(0,float(a['period_response_wall_ms'])+float(a['release_ms'])-float(b['release_ms'])) for a,b in zip(rows,rows[1:])]
    k=[int(r['k']) for r in refresh]
    out.append(dict(policy=cfg,X=x,ticks=len(rows),first_E=sum(a>180 for a in eb),first_J=sum(a>180 for a in jb),E=E,J=J,
        first_edges=hist(firstlabels),first_origin=hist(r['origin'] for r in first),k=hist(k),pauses=sum(int(r['pause']) for r in rows),timely4=timely4,
        first_edge_off=sum(a!=expect for a in firstlabels),k_off=sum(a!=int(w['k_expected']) for a in k),
        pause_off=sum(int(f['pauses'])!=int(w['pauses']) for f in refresh),
        E_pp=round(100*(E/len(rows)-float(w['expert_late_per_refresh'])/int(w['k_expected'])),4),
        J_pp=round(100*(J/len(rows)-float(w['joint_late_per_refresh'])/int(w['k_expected'])),4),
        first_E_max=round(max(eb),4),first_J_median=round(median(jb),4),first_J_p99=p99(jb),first_J_max=round(max(jb),4),
        wake_p99=p99([float(r['wake_late_ms']) for r in rows]),carry_p99=p99(inherited),carry_max=round(max(inherited),4),
        first_launch=round(median(launch),4),action=round(median(actions),4),action_p99=p99(actions),d_first=round(median(float(r['d_ms']) for r in first),4)))
assert len(out)==24
for x in [0,2,5,10,15,20]:
    assert paths['fixed',x]==paths['quota',x]
save('audit.csv',out)
for a in sorted(out,key=lambda a:(a['X'],a['policy'])):
    print(*[a[f] for f in ('X','policy','first_edges','first_origin','k','timely4','first_E_max','first_J_median','first_J_p99','first_J_max','carry_p99','carry_max','action','d_first')])
for key in ('ticks','E','J','first_edge_off','k_off','pause_off'):
    print(key,sum(a[key] for a in out))
for key in ('E_pp','J_pp'):
    print(key,[(a['X'],a['policy'],a[key]) for a in out if abs(a[key])>1])
