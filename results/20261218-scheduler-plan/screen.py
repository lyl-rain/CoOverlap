"""No hardware. Compare plans against the previous independent shortest-path oracle."""
import csv
from pathlib import Path
import sys
from collections import Counter
HERE=Path(__file__).resolve().parent
PREV=HERE.parent/'20261218-full-tpc'
sys.path.insert(0,str(PREV))
import pi05_full_tpc as ft
E=ft.load()
def greedy(g):
    i=0
    out=[]
    while i<19:
        if not g[i]:
            return None
        e=min(g[i],key=lambda x:(-x.j,x.publish if x.j==19 else 0,x.need,x.q))
        out.append(e)
        i=e.j
    return tuple(out)

def score(w):
    return (len(w),w[-1].publish,max(e.need for e in w))
def fmt(w):
    return '|'.join(e.id.split('/')[1]+'@'+('S' if e.q==8 else str(e.q)) for e in w)
def save(name,rows):
    with (HERE/name).open('w',newline='') as out:
        f=csv.DictWriter(out,fieldnames=list(rows[0]))
        f.writeheader()
        f.writerows(rows)

rows=[]
tally=Counter()
with (PREV/'scan.csv').open() as f:
    for r in csv.DictReader(f):
        if r['quotas']!='all':continue
        p=float(r['period'])
        g=ft.graph(E,p)
        w=ft.plan(g,p,objective='publish')
        a=greedy(g)
        assert bool(w)==bool(r['min_k'])
        if w:
            assert fmt(w)==r['publish_path']
            assert score(w)[0]==int(r['min_k']) and abs(score(w)[1]+(len(w)-1)*p-float(r['publish_pub']))<1e-6
            assert abs(p-score(w)[2]-float(r['publish_slack']))<1e-6
        # Each fixed policy may re-split and use serial, but can only use one co-run quota.
        fixed=[ft.plan(ft.graph(E,p,(q,)),p,objective='publish') for q in range(1,8)]
        single=min(filter(bool,fixed),key=score,default=None)
        assert bool(w)==bool(single)
        if not w:
            status='unavailable'
        elif len(single)>len(w):
            status='fewer_ticks'
        elif single[-1].publish-w[-1].publish>1e-8:
            status='earlier_publication'
        elif score(single)[2]-score(w)[2]>1e-8:
            status='more_slack'
        else:
            assert score(single)==score(w)
            status='equal'
        tally[status]+=1
        row={'period_ms':p,'vs_best_single_quota':status,'greedy_path_matches_dp':int(a==w) if w else '',
             'pub_gain_vs_best_single_ms':round((len(single)-len(w))*p+single[-1].publish-w[-1].publish,5) if w else ''}
        for name,t in [('serial',ft.plan(ft.graph(E,p,()),p)),('q2',fixed[1]),('single',single),('greedy',a),('dp',w)]:
            row.update({name+'_path':fmt(t) if t else '',name+'_k':len(t) if t else '',
                        name+'_publish_ms':round((len(t)-1)*p+t[-1].publish,5) if t else '',
                        name+'_slack_ms':round(p-score(t)[2],5) if t else ''})
        rows.append(row)
assert len(rows)==701
save('screen.csv',rows)
save('selected.csv',[x for x in rows if x['period_ms'] in [177,185,188,190,191,218,220]])
print(tally,'greedy matches',sum(x['greedy_path_matches_dp']==1 for x in rows))
