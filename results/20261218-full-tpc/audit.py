"""Compare old sticky Full, guard DP and independent exhaustive shortest paths."""
import csv
import itertools
import sys
from pathlib import Path
import pi05_full_tpc as run

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'20261215-budget-policy'))
import schedule

EDGES=run.load()
IDS={e.id:e for e in EDGES}
HOME={(0,3),(3,9),(9,15),(15,19)}
OLD={e.i:e for e in EDGES if e.q==2 and (e.i,e.j) in HOME}
LIMITED=(1,2)
ALL=tuple(range(1,8))
EPS=1e-9


def exhaustive(p,qs):
    # Build the graph independently. Backwards breadth-first distances prune
    # only paths that cannot attain minimum k. Enumerate every remaining tie.
    adj=[[] for _ in range(20)]
    for e in EDGES:
        if (e.q==8 or e.q in qs) and e.expert<=p+EPS and e.joint+3<=p+EPS:
            adj[e.i].append(e)
    dist={19:0}
    depth=0
    while 0 not in dist:
        wave=[i for i in range(19) if i not in dist and any(e.j in dist for e in adj[i])]
        if not wave:
            return []
        depth+=1
        dist.update({i:depth for i in wave})
    def walk(i,path):
        if i==19:
            yield path
            return
        for e in adj[i]:
            if dist.get(e.j)==dist[i]-1:
                yield from walk(e.j,path+(e,))
    return list(walk(0,()))


def legacy(p,qs,sticky):
    allowed={e.id for e in EDGES if e.q==8 or e.q in qs}
    i=0
    path=()
    while i<19:
        if sticky and i in OLD and OLD[i].need<=p+EPS:
            e=OLD[i]
        else:
            suffix=schedule.plan(p,'guard',i,allowed=allowed)
            if not suffix:
                return None
            e=IDS[suffix.edges[0].id]
            if not sticky:
                return tuple(IDS[x.id] for x in suffix.edges)
        path+=(e,)
        i=e.j
    return path


def peak(path):
    return max(max(e.joint+3,e.expert) for e in path)


def label(path):
    return '|'.join(e.id.split('/')[1]+'@'+('S' if e.q==8 else str(e.q)) for e in path)


def row(p,qs):
    options=exhaustive(p,qs)
    best=min(options,key=lambda w:(peak(w),w[-1].publish),default=None)
    fast=min(options,key=lambda w:(w[-1].publish,peak(w)),default=None)
    joint=min(options,key=lambda w:(w[-1].joint,peak(w)),default=None)
    adj=run.graph(EDGES,p,qs)
    paths={'sticky':legacy(p,qs,True),'old_dp':legacy(p,qs,False),
           'guard':run.plan(adj,p,objective='guard'),'publish':run.plan(adj,p,objective='publish'),'joint':run.plan(adj,p,objective='joint')}
    r={'period':p,'quotas':'all' if qs==ALL else '1,2','shortest_paths':len(options),
       'min_k':len(best) if best else None,'feasible_edges':sum(map(len,adj))}
    for name,w in paths.items():
        assert bool(best)==bool(w),(p,name)
        if not w:
            continue
        assert all(e.q in qs or e.q==8 for e in w) and peak(w)<=p+EPS
        assert w[0].i==0 and w[-1].j==19 and all(e.j==f.i for e,f in zip(w,w[1:]))
        if name in ('guard','publish','joint'):
            ref={'guard':best,'publish':fast,'joint':joint}[name]
            field='joint' if name=='joint' else 'publish'
            assert len(w)==len(ref) and abs(peak(w)-peak(ref))<EPS and abs(getattr(w[-1],field)-getattr(ref[-1],field))<EPS
        pub=(len(w)-1)*p+w[-1].publish
        values=dict(k=len(w),ready=(len(w)-1)*p+w[-1].joint,path=label(w),slack=p-peak(w),pub=pub,extra_ticks=len(w)-len(best),
                    gap_fast=pub-((len(fast)-1)*p+fast[-1].publish),unseen=sum(1-e.known for e in w))
        r.update({name+'_'+k:round(v,6) if isinstance(v,float) else v for k,v in values.items()})
    return r


def save(file,rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with (HERE/file).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


if __name__=='__main__':
    save('plans180.csv',[dict(path=label(t),slack=180-peak(t),publish_ms=540+t[-1].publish,
                           ready_ms=540+t[-1].joint,unseen=sum(1-e.known for e in t))
                         for t in exhaustive(180.,ALL)])
    both=[]
    for qs in (LIMITED,ALL):
        rows=[row(j/10,qs) for j in range(1500,2201)]
        ok=[r for r in rows if r['min_k']]
        print(qs, len(ok),'old stab k diff',sum(r['sticky_extra_ticks']>0 for r in ok),
              'old dp k diff',sum(r['old_dp_extra_ticks']>0 for r in ok),
              'old dp secondary diff',sum(r['old_dp_slack']!=r['guard_slack'] or r['old_dp_pub']!=r['guard_pub'] for r in ok))
        for k,g in itertools.groupby(ok,key=lambda r:r['min_k']):
            v=list(g)
            print(k,v[0]['period'],v[-1]['period'],len(v),v[0]['guard_path'],v[-1]['guard_path'],max(z['shortest_paths'] for z in v))
        both.append(rows)
    save('scan.csv',both[0]+both[1])
    diff=[]
    for a,b in zip(*both):
        assert bool(a['min_k'])==bool(b['min_k'])
        if not b['min_k']:
            continue
        diff.append(dict(period=a['period'],old_k=a['sticky_k'],restricted_k=a['min_k'],full_k=b['min_k'],
              quota_gain_k=a['min_k']-b['min_k'],plan_gain_k=a['sticky_k']-a['min_k'],
              old_to_fast_ms=round(a['sticky_pub']-b['publish_pub'],6),
              old_to_guard_ms=round(a['sticky_pub']-b['guard_pub'],6),
              quota_gain_fast_ms=round(a['publish_pub']-b['publish_pub'],6),
              old_slack=a['sticky_slack'],guard_slack=b['guard_slack'],fast_slack=b['publish_slack'],
              old_ready=a['sticky_ready'],joint_ready=b['joint_ready'],
              old_to_joint_ms=round(a['sticky_ready']-b['joint_ready'],6),joint_path=b['joint_path'],
              old_path=a['sticky_path'],guard_path=b['guard_path'],fast_path=b['publish_path']))
    save('comparison.csv',diff)
    for key in ('quota_gain_k','plan_gain_k','old_to_joint_ms','old_to_fast_ms','old_to_guard_ms','quota_gain_fast_ms'):
        v=[x[key] for x in diff]
        print(key,'win / tie / worse',sum(i>0 for i in v),v.count(0),sum(i<0 for i in v),min(v),max(v))
    for r in diff:
        if r['period'] in [172,175,180,183,185,190,200,215,220]: print(r)
