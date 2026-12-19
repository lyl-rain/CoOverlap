"""Offline only. Audit the two 6.2 rounds and the two 6.3 overhead measurements."""
from pathlib import Path
import csv, json, statistics as st, hashlib, collections
root=Path('/Users/moblumen/Desktop/CoOverlap2/results')
artifact=Path(__file__).resolve().parent
def read(p):
    with p.open(newline='') as f:return list(csv.DictReader(f))
def save(p,rows):
    with (artifact/p).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
out=[]
for i,name in enumerate(['20261216-step62-online','20261217-step62-r2'],1):
    d=root/name
    for conf in read(d/'on_windows_frozen.csv'):
        window=conf['window']
        p=d/window
        assert (d/(window+'.passed')).is_file()
        t=read(p/'periods_P180.csv'); r=read(p/'refreshes_P180.csv')
        assert len(r)==250 and sum(int(a['k']) for a in r)==len(t)
        first=[z for z in t if z['tick']=='1']
        def late(row,key):return float(row[key])>180
        def e(row):return late(row,'expert_response_ms')
        def j(row):return late(row,'period_response_wall_ms')
        assert all(e(z)==(z['expert_on_time']=='False') and j(z)==(z['on_time']=='False') and z['xt_ok']=='True' for z in t)
        assert len(first)==250
        k4=0;actions=[]
        for a in r:
            start=int(a['release_period']);end=int(a['ready_period'])
            k4+=int(a['k'])<=4 and all(not (e(z) or j(z)) for z in t[start:end+1])
            if end+1==len(t):continue
            b=t[end+1]
            assert b['reader_refresh']==a['refresh'] and b['reader_version']==a['build_version']
            value=(end+1-start)*180+float(b['expert_response_ms'])
            assert abs(value-float(a['t_action_ms']))<1e-5
            actions.append(value)
        assert len(actions)==249
        out.append(dict(window=window,policy=conf['policy'],X=int(conf['loss_ms']),starts=len(r),periods=len(t),E1=sum(map(e,first)),J1=sum(map(j,first)),E=sum(map(e,t)),J=sum(map(j,t)),k5=sum(int(a['k'])==5 for a in r),timely4=k4,action_median=round(st.median(actions),3)))
assert len(out)==60
save('step62.csv',out)
for arm in ('fixed','quota','layers','full'):
    group=[r for r in out if r['policy']==arm]
    for x in ('all',5,6,7,8,9,10,11):
        s=[r for r in group if x=='all' or r['X']==x]
        if s:print(arm,x,*(sum(r[k] for r in s) for k in ['starts','periods','E1','J1','E','J','k5','timely4']))
d=root/'20261217-step63-return'
for line in (d/'on_frozen.sha256').read_text().splitlines():
    sha,f=line.split();assert hashlib.sha256((d/f).read_bytes()).hexdigest()==sha
costs=[]; paths=[]
for P in (190,200):
    rules=json.loads((d/f'table_P{P}.json').read_text())['append']['R2']
    f=d/f'overhead-s63-R2-P{P}-r1'
    for file in ['leadin','periods']:
        rows=read(f/f'{file}_P{P}.csv')
        for z in rows:
            if not z['appended']:continue
            pref=z['edge'].split('/')[0].split('-')[1];n=len(z['appended'].split('+'))
            tail=dict(rules[pref])[n]
            used=float(z['period_response_wall_ms']);both=float(z['both_done_ms'])
            costs.append(dict(P=P,phase=file,period=z['period'],tick=z['tick'],n=n,both=both,wall=used,tail=tail,gap=z['append_gap_ms'],host=z['append_host_ms'],cost_minus_tail=round(used-both-tail,5),over_estimate=round(used-both-tail-1,5),slack=round(P-used,5)))
    for a in read(f/f'refreshes_P{P}.csv'):
        ticks=rows[int(a['release_period']):int(a['ready_period'])+1]
        path=' | '.join(z['edge']+'['+z['appended']+']' for z in ticks)
        paths.append(dict(P=P,refresh=a['refresh'],path=path,event=a['t_publish_ms'],action=a['t_action_ms']))
print('append',collections.Counter((c['P'],c['phase']) for c in costs))
print('over',[(c['P'],c['period'],c['over_estimate'],c['slack']) for c in costs if c['over_estimate']>0])
print('counts',collections.Counter(x['path'] for x in paths))
save('step63-costs.csv',costs);save('step63-paths.csv',paths)
