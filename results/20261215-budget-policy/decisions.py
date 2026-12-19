"""Generate a small retention policy per budget, before the real-time loop."""
from schedule import HERE, PROFILES, END, EPS, load, dispatch
import argparse
import csv
import math
import sys


def compile_table(period, profile='known', margin=3., deadline=None, expert_margin=0., allowed=None):
    """Keep the current suffix until its first edge cannot be admitted.
    If the first edge fails, choose a fresh suffix just beyond the breakpoint.
    Every bin ends at the exact headroom of its selected first edge.
    """
    table={}
    for i in range(END):
        lo=0.
        rows=[]
        while True:
            state, path=dispatch(period, profile, i, lo, margin, deadline, expert_margin, allowed)
            if not path:
                solo=next(e.expert for e in load('guard') if e.i==i and e.q==8)
                limit=min((deadline or period)-solo-expert_margin,period-solo-margin-0.688)
                if state!='EXPERT_AT_RISK':
                    rows.append((limit,state,()))
                rows.append((math.inf,'EXPERT_AT_RISK',()))
                break
            e=path.edges[0]
            hi=min(period-margin-e.joint,(deadline or period)-expert_margin-e.expert)
            assert hi>=lo-EPS
            rows.append((hi,'RUN',path.edges))
            if hi+2*EPS==hi:
                lo=math.nextafter(hi, math.inf)
            else:
                lo=hi+2*EPS
        table[i]=rows
    return table


def lookup(table, prefix, delay):
    if not math.isfinite(delay) or delay<0:
        raise ValueError('invalid excess time')
    if prefix==END:
        return 'COMPLETE', ()
    for limit,state,edges in table[prefix]:
        if delay<=limit+EPS:
            return state,edges
    raise ValueError('missing fallback')


def write(table, stream):
    w=csv.writer(stream)
    w.writerow(['prefix','extra_up_to_ms','status','work','q_vlm','q_expert','suffix_ids'])
    for i,bins in table.items():
        for limit,status,edges in bins:
            a=edges[0] if edges else None
            w.writerow([i,limit,status,a.label if a else '',a.q if a else 0,
                        8 if not a or a.q==8 else 8-a.q,'|'.join(e.id for e in edges)])


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('period',type=float)
    ap.add_argument('--profile',choices=PROFILES,default='known')
    ap.add_argument('--margin',type=float,default=3.)
    ap.add_argument('--deadline',type=float)
    ap.add_argument('--expert-margin',type=float,default=0.)
    ap.add_argument('--allowed',type=argparse.FileType('r'),help='one captured candidate id per line')
    args=vars(ap.parse_args())
    if args['allowed'] is not None:
        args['allowed']={line.strip() for line in args['allowed'] if line.strip()}
    write(compile_table(**args),sys.stdout)
