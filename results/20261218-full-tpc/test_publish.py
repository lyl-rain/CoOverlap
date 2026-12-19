"""Offline checks of Full's lexicographic table including boundary switches."""
from pathlib import Path
import csv
import json
import sys
from functools import lru_cache
import pi05_full_tpc as ft
if len(sys.argv)>1:
    sys.path.insert(0,str(Path(sys.argv[1])/'pi05'))
from online_policy import Policy

edges=ft.load()
nominal=changed=checks=early_switches=0
example=None
margin_wins=0
margin_example=None
def cost(head,tail,d):
    return (1+tail[0],tail[1] if tail[0] else head.publish+d,
            max(head.expert+d, head.joint+d+3, tail[2]))
def same(a,b):
    return a[0]==b[0] and abs(a[1]-b[1])<1e-7 and abs(a[2]-b[2])<1e-7

with (ft.HERE/'scan.csv').open() as stream:
    records=[r for r in csv.DictReader(stream) if r['quotas']=='all' and r['min_k']]
for rec in records:
    P=float(rec['period'])
    table=ft.compile_table(edges,P)
    assert table['objective']=='publish' and table['menu_quotas']==list(range(1,8))
    assert len(table['allowed']['menu'])==1520
    pol=Policy(table)
    assert pol.best_publish_suffix
    # Compute all first-step scores independently by backward recursion.
    adj=[[] for _ in range(20)]
    for e in edges:
        if e.joint+3<=P+1e-9 and e.expert<=P+1e-9:
            adj[e.i].append(e)
    @lru_cache(None)
    def ref(i):
        if i==19:
            return (0,0.,0.)
        return min((cost(e,ref(e.j),0) for e in adj[i] if ref(e.j)),default=None)

    for i,rows in pol.tables['menu'].items():
        candidates=[(e,ref(e.j)) for e in adj[i] if ref(e.j)]
        points={0.}
        lo=0.
        for end,action,head,path in rows:
            if end<1e299:
                points.update((end,(lo+end)/2,end+1e-6))
            lo=end
        # Compare against the first-still-admitted option from the old bin loop.
        # Advance to a new winner only once the incumbent expires.
        prior_head=None
        for d in sorted(points):
            best=min((cost(e,t,d) for e,t in candidates if e.joint+3+d<=P+1e-9 and e.expert+d<=P+1e-9),default=None)
            dec=pol.decide('full',i,d)
            checks+=1
            if not best:
                assert dec['status']!='RUN',(P,i,d)
                continue
            e=dec['edge']
            assert e is not None and pol.admitted(e,d) and same(cost(e,ref(e.j),d),best),(P,i,d,dec,best)
            if prior_head is None or not pol.admitted(prior_head,d):
                prior_head=e
            oldscore=cost(prior_head,ref(prior_head.j),d)
            if not same(oldscore,best):
                assert oldscore[0:2]==best[0:2] and oldscore[2]>best[2]
                margin_wins+=1
                if margin_example is None:
                    margin_example=(P,i,d,prior_head.id,e.id,oldscore[2]-best[2])
            if i in pol.plan:
                old=pol.edges[pol.plan[i]]
                if pol.admitted(old,d) and old.id!=e.id:
                    prior=cost(old,ref(old.j),d)
                    if not same(prior,best):
                        early_switches+=1
                        if example is None: example=(P,i,d,old.id,e.id,prior,best)
        # Actual nominal dispatch from every possible prefix, not only the initial plan.
        path=[]
        at=i
        while at<19:
            e=pol.decide('full',at,0.)['edge']
            assert e and e.i==at and e.j>at
            at=e.j
            path.append(e)
        score=(len(path),path[-1].publish,max(max(x.expert,x.joint+3) for x in path))
        assert same(score,ref(i))
        if i==0:
            nominal+=1
            changed+=int([e.id for e in path]!=list(table['plan'].values()))
            assert len(path)==int(rec['min_k'])
            assert abs((len(path)-1)*P+score[1]-float(rec['publish_pub']))<1e-6
            assert abs(P-score[2]-float(rec['publish_slack']))<1e-6
# A/B test on exactly the same table with an admitted 2/6 incumbent for the last four layers.
t=ft.compile_table(edges,180)
t['plan']['15']='15-19/4/2/Fixed'
t['plan_quotas']=[2]
v=Policy(t)
old=Policy({k:z for k,z in t.items() if k!='dispatch_rule'})
for q in (old,v):
    assert q.admitted(q.edges[t['plan']['15']],0.)
    assert q.decide('fixed',15,0.)['edge'].q==2
assert old.decide('full',15,0.)['edge'].q==2
assert v.decide('full',15,0.)['edge'].q==3
assert v.decide('full',15,1.)['edge'].q==2
assert v.decide('full',0,10.)['status']=='DEFER_ONE_TICK'
print('Nominal budget optima reproduced:',nominal)
print('Nominal paths changed vs freshly optimized publish plan:',changed)
print('Prefix and cutoff checks:',checks)
print('Strict improvements with prior edge still admissible at tested states:',early_switches)
print('Margin improvements vs keeping the first feasible choice at tested lookup states:',margin_wins)
print('First margin example (P, prefix, d, old, new, slack gain):',margin_example)
print('180 ms same table, same 2/6 incumbent, d=0: legacy Full Q2, adaptive Full Q3, Fixed Q2')
