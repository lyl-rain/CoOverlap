"""Budget-driven suffix planner. Offline reference for a precomputed dispatch table."""
import argparse
import csv
import json
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
END = 19
PROFILES = ('known', 'guard', 'paper')
EPS = 1e-9


@dataclass(frozen=True)
class Edge:
    id: str
    i: int
    j: int
    q: int
    known: bool
    expert: float
    joint: float
    publish: float
    tail: float

    @property
    def label(self):
        return self.id.split('/')[1]


@lru_cache(None)
def load(profile):
    if profile not in PROFILES:
        raise ValueError('unknown profile')
    col = '' if profile=='paper' else 'max_'
    with (HERE/'timing.csv').open(newline='') as f:
        return tuple(Edge(r['id'],int(r['i']),int(r['j']),int(r['q']),bool(int(r['known'])),
                          float(r[col+'expert']),float(r[col+'joint']),float(r[col+'publish']),
                          float(r['max_tail'] or 0)) for r in csv.DictReader(f)
                     if profile!='known' or int(r['known']))


@dataclass(frozen=True)
class PathPlan:
    edges: tuple = ()
    slack: float = math.inf
    publish: float = 0.0

    def key(self, profile):
        a,b = round(self.publish,9), -round(self.slack,9)
        # The paper ranks KV observation first. Guarded paths prefer more room.
        return (len(self.edges), (a,b) if profile=='paper' else (b,a),
                tuple((not e.known, int(e.i==0 and e.j>1), e.q!=8, e.q, e.j-e.i, e.i)
                      for e in self.edges))


def plan(period, profile='known', prefix=0, delay=0., margin=3., deadline=None,
         expert_margin=0., allowed=None):
    """prefix 0 = before SigLIP; 1+n = SigLIP and n PG layers done.
    delay is EXTRA beyond release overhead, applied to this dispatch only.
    allowed is an optional set of captured edge IDs.
    """
    de = period if deadline is None else deadline
    if (not 0<=prefix<=END or not isinstance(prefix,int) or
        not all(math.isfinite(x) and x>=0 for x in (period,delay,margin,de,expert_margin))
        or period==0 or de==0):
        raise ValueError('invalid timing or prefix')
    best = {prefix:PathPlan()}
    # Edges in timing.csv are in topological order.
    for edge in load(profile):
        prev = best.get(edge.i)
        if prev is None or (allowed is not None and edge.id not in allowed):
            continue
        extra = delay if edge.i==prefix else 0.
        slack = min(period-margin-edge.joint, de-expert_margin-edge.expert)-extra
        if slack < -EPS:
            continue
        old = best.get(edge.j)
        if old and len(old.edges)<=len(prev.edges):
            continue
        pub = len(prev.edges)*period+edge.publish+extra if edge.j==END else 0.
        new = PathPlan(prev.edges+(edge,), min(prev.slack,slack), pub)
        if not old or new.key(profile)<old.key(profile):
            best[edge.j] = new
    return best.get(END)


def dispatch(period, profile='known', prefix=0, delay=0., margin=3., deadline=None,
             expert_margin=0., allowed=None):
    args = dict(period=period,profile=profile,prefix=prefix,margin=margin,
                deadline=deadline,expert_margin=expert_margin,allowed=allowed)
    path = plan(delay=delay,**args)
    if path is not None:
        return ('RUN' if path.edges else 'COMPLETE'), path
    # Approximate solo admission using the full-GPU Expert of a serial edge.
    solo = next(e.expert for e in load('guard') if e.i==prefix and e.q==8)
    if solo+delay+expert_margin > (deadline or period)+EPS or solo+delay+margin+0.688>period+EPS:
        return 'EXPERT_AT_RISK', None
    if delay and plan(**args):
        return 'DEFER_ONE_TICK', None
    return 'NO_REFRESH_PATH', None


def bonus(period, prefix, elapsed, expert_done, block_done, captured_ends, overhead,
          margin=3., profile='guard', deadline=None, expert_margin=0., allowed=None):
    """Experimental: append ONE pre-captured full-GPU PG graph after BOTH events.
    overhead includes decision, graph launch, observation and join. No credit in plan().
    Only accept if a complete suffix needs fewer future periods. Return PG layer count.
    """
    if not (expert_done and block_done) or not 1<=prefix<END or profile!='guard':
        return 0
    if not all(math.isfinite(x) and x>=0 for x in (overhead, elapsed)):
        raise ValueError('invalid extra timing')
    def remaining(i):
        return plan(period,profile,i,margin=margin,deadline=deadline,
                    expert_margin=expert_margin,allowed=allowed)
    base = remaining(prefix)
    if not base:
        return 0
    choices = []
    for e in load(profile):
        if e.i!=prefix or e.q!=8 or e.j not in captured_ends:
            continue
        if elapsed+overhead+e.tail+margin > period+EPS:
            continue
        nxt = remaining(e.j)
        if nxt and len(nxt.edges)<len(base.edges):
            choices.append((len(nxt.edges),e.tail,e.j-prefix))
    return min(choices)[2] if choices else 0


def details(period,profile='known',prefix=0,delay=0.,margin=3.,deadline=None,expert_margin=0.):
    status, path = dispatch(period,profile,prefix,delay,margin,deadline,expert_margin)
    result = dict(period_ms=period,profile=profile,prefix=prefix,extra_ms=delay,status=status,
                  deadline_ms=deadline or period,margin_ms=margin,expert_margin_ms=expert_margin,
                  outside_study=not 150<=period<=220,cycles=[])
    if status!='RUN':
        return result
    result.update(k=len(path.edges),observation_ms=path.publish,earliest_next_release_ms=len(path.edges)*period,
                  min_slack_ms=path.slack,extrapolated=sum(not e.known for e in path.edges))
    for n,e in enumerate(path.edges):
        d = delay if n==0 else 0
        result['cycles'].append(dict(cycle=n+1,work=e.label,id=e.id,pg_start=max(0,e.i-1),pg_end_exclusive=e.j-1,
             vlm_tpc=e.q,expert_tpc=8 if e.q==8 else 8-e.q,serial=e.q==8,
             expert_ms=e.expert+d,joint_ms=e.joint+d,slack_ms=min(period-margin-e.joint,
             (deadline or period)-expert_margin-e.expert)-d,known=e.known,planned_return=False))
    return result


def export_replay(result, path):
    if result['prefix'] or result['extra_ms'] or result['status']!='RUN':
        raise ValueError('select export requires a complete on-time plan')
    rows, layers, takes = [], [], []
    for a in result['cycles']:
        n=a['pg_end_exclusive']-a['pg_start']
        names=(['siglip'] if a['cycle']==1 else [])+([f'pg{len(layers)}'] if n else [])
        if n:
            layers.append(n)
        takes.append(len(names))
        for name in names:
            rows.append((name,'serial' if a['serial'] else 'co-run',a['vlm_tpc'],a['expert_tpc']))
    with path.open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(('block','execution','vlm_tpcs','expert_tpcs'))
        w.writerows(rows)
    result['replay_args']=['--period-ms',str(result['period_ms']),'--steps','10','--lifecycle',
          '--block-layers',','.join(map(str,layers)),'--plan',','.join(map(str,takes)),
          '--arrive',str(len(takes)),'--co-run','select','--select-plan',str(path)]


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('period',type=float)
    ap.add_argument('--profile',choices=PROFILES,default='known')
    ap.add_argument('--prefix',type=int,default=0,help='0 before SigLIP, 1+n after SigLIP and n PG layers')
    ap.add_argument('--delay',type=float,default=0.,help='additional ms in current cycle only')
    ap.add_argument('--margin',type=float,default=3.)
    ap.add_argument('--deadline',type=float,help='relative Expert deadline in ms')
    ap.add_argument('--expert-margin',type=float,default=0.)
    ap.add_argument('--select',type=Path)
    opts=vars(ap.parse_args())
    select=opts.pop('select')
    try:
        result=details(**opts)
        if select:
            export_replay(result,select)
    except ValueError as ex:
        ap.error(str(ex))
    print(json.dumps(result,indent=2))
