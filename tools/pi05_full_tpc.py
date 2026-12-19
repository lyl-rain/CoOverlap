"""Compile a budget-specific Full table and optionally start the existing Pi0.5 replay."""
import argparse
import csv
import hashlib
import json
import math
import os
import shlex
from pathlib import Path
from dataclasses import asdict, dataclass

HERE = Path(__file__).resolve().parent
END, MARGIN, EPS = 19, 3.0, 1e-9
QUOTAS = tuple(range(1, 8))
DIGEST = 'd51b4a4c320f362c5272f47c8ca877f6243fd1df32ccee5a80114e1837b83abb'
BATCH = '20261218-step653-l2'
ROOT = HERE.parent if HERE.name == 'tools' else HERE.parents[1]


@dataclass(frozen=True)
class Edge:
    id: str
    i: int
    j: int
    q: int
    known: int
    expert: float
    joint: float
    publish: float
    tail: float

    @property
    def need(self):
        return max(self.expert, self.joint + MARGIN)


def load():
    paths = [HERE / 'timing.csv', HERE.parent / '20261215-budget-policy/timing.csv',
             ROOT / 'results' / BATCH / 'codex/timing.csv']
    src = next((p for p in paths if p.is_file()), None)
    if src is None or hashlib.sha256(src.read_bytes()).hexdigest() != DIGEST:
        raise ValueError('Expected frozen guard timing.csv (see DIGEST)')
    with src.open(newline='') as f:
        rows = [Edge(r['id'], int(r['i']), int(r['j']), int(r['q']), int(r['known']),
                     *[float(r['max_'+k] or 0) for k in ('expert','joint','publish','tail')])
                for r in csv.DictReader(f)]
    expected = {(i,j,q) for i in range(END) for j in range(i+1, END+1) for q in range(1,9)}
    if {(a.i,a.j,a.q) for a in rows} != expected or len(set(a.id for a in rows)) != len(rows) or len(rows)!=len(expected):
        raise ValueError('Invalid timing grid')
    return rows


def graph(edges, period, quotas=QUOTAS):
    if not math.isfinite(period) or period <= 0:
        raise ValueError('Period must be positive and finite')
    adj = [[] for _ in range(END+1)]
    for e in edges:
        if (e.q == 8 or e.q in quotas) and e.need <= period + EPS:
            adj[e.i].append(e)
    return adj


def plan(adj, period, start=0, extra=0., objective='publish'):
    """D = P. For each intermediate node keep the shortest, then lowest-peak prefix.
    Only the last edge contributes to the final-cycle completion or publication time. At equal cost prefer measured edges.
    """
    if objective not in ('guard', 'publish', 'joint'):
        raise ValueError(objective)
    best = {start: ((), (), 0.)}
    for i in range(start, END):
        if i not in best:
            continue
        _, path, peak = best[i]
        for e in adj[i]:
            d = extra if i == start else 0.
            load = max(peak, e.need+d)
            if load > period + EPS:
                continue
            n = len(path)+1
            if e.j in best and len(best[e.j][1]) < n:
                continue
            end = ((e.joint if objective=='joint' else e.publish)+d) if e.j == END else 0.
            costs = (load, end) if objective=='guard' else (end, load)
            candidate = path+(e,)
            key = (n, *costs, sum(1-x.known for x in candidate), tuple(x.id for x in candidate))
            if e.j not in best or key < best[e.j][0]:
                best[e.j] = key, candidate, load
    return best[END][1] if END in best else None


def publish_bins(heads, suffixes, period, original):
    """Exact suffix choices for Full, already filtered by both deadlines.

    For a fixed first edge, a best suffix at zero extra cost stays optimal:
    only the head is charged d. Between head expiry points, the ordering by
    (ticks, publication) is constant. Equal-tick one-edge options all add d
    to publication. A margin tie can change at head.need + d == tail_peak.
    """
    candidates = []
    crossings = set()
    for head in heads:
        tail = suffixes[head.j]
        if tail is None:
            continue
        path = (head,) + tail
        peak = max((e.need for e in tail), default=0.)
        expires = max(0., period-head.need)
        candidates.append((path, peak, expires))
        crossings.add(expires)
    if not candidates:
        return []
    for a, _, until_a in candidates:
        for b, peak_b, until_b in candidates:
            if len(a) == len(b) and a[-1].publish == b[-1].publish:
                d = peak_b-a[0].need
                if 0 <= d < min(until_a, until_b):
                    crossings.add(d)
    def pick(d):
        def rank(item):
            path, peak, _ = item
            head = path[0]
            # Common offsets to publication cancel between equal length paths.
            return (len(path), path[-1].publish, max(head.need+d,peak),
                    head.id != original, sum(1-e.known for e in path), head.id)
        return min((item for item in candidates if item[2] >= d), key=rank)[0]
    bins = []
    # Keep the nominal plan on a tie at d=0, including a switch immediately after 0.
    lo = 0.
    for hi in [0.] + sorted(x for x in crossings if x>0):
        path = pick((lo+hi)/2)
        ids = [e.id for e in path]
        if bins and bins[-1][3] == ids:
            bins[-1][0] = hi
        else:
            bins.append([hi, 'RUN', ids[0], ids])
        lo = hi
    return bins


def compile_table(edges, period, objective='publish'):
    adj = graph(edges, period)
    initial = plan(adj, period, objective=objective)
    if not initial:
        raise ValueError('NO_REFRESH_PATH: no complete plan passes both gates')
    if all(e.q==8 for e in initial):
        raise ValueError('Serial-only plan: use serial replay')
    original = {e.i:e.id for e in initial}
    serial = {(e.i,e.j): e for e in edges if e.q==8}
    rows, r2, r3 = {}, {}, {}
    suffixes = [plan(adj, period, i, objective=objective) for i in range(END+1)]
    for i in range(END):
        if objective == 'publish':
            bins = publish_bins(adj[i], suffixes, period, original.get(i))
            d = bins[-1][0] + 2*EPS if bins else 0.
        else:
            # Maintain the incumbent until its first edge stops passing both gates.
            bins, d = [], 0.
            while True:
                path = plan(adj, period, i, d, objective)
                if not path:
                    break
                until = period - path[0].need
                if bins and until <= bins[-1][0]:
                    raise ValueError('Non-increasing cutoff')
                bins.append([max(0.,until), 'RUN', path[0].id, [e.id for e in path]])
                d = max(0.,until) + 2*EPS
        solo = serial[i, i+1].expert
        cap = period - solo - MARGIN - 0.688
        if cap >= d-EPS:
            status = 'DEFER_ONE_TICK' if bins else 'NO_REFRESH_PATH'
            bins.append([cap, status, None, []])
        # Finite sentinel keeps the table compatible with strict JSON readers.
        bins.append([1e300,'EXPERT_AT_RISK',None,[]])
        rows[str(i)] = bins
        if i:
            fits = [[j-i,serial[i,j].tail] for j in range(i+1,END+1) if serial[i,j].tail+MARGIN<=period]
            r2[str(i)] = fits
            if suffixes[i]:
                good = [(len(suffixes[i+n]),t,n) for n,t in fits if suffixes[i+n] is not None
                        and len(suffixes[i+n])<len(suffixes[i])]
                r3[str(i)] = [[n,t] for _,t,n in sorted(good)]
    adaptive = {'dispatch_rule':'best_publish_suffix'} if objective=='publish' else {}
    return dict(**adaptive,step='full-tpc',period_ms=period,deadline_ms=period,margin_ms=MARGIN,
                expert_margin_ms=0.,profile='guard',objective=objective,
                plan={str(e.i):e.id for e in initial},plan_quotas=sorted({e.q for e in initial}),
                menu_quotas=list(QUOTAS),edges=[asdict(e) for e in edges],
                allowed={'menu':sorted(e.id for e in edges)},tables={'menu':rows},
                append={'R2':r2,'R3':r3},source={'timing_sha256':DIGEST,'timing_rows':len(edges)},
                overheads={'first_tick_ms':0.283283,'later_tick_ms':0.0935835,'join_ms':0.688})


def replay_args(table, file, out, refreshes):
    k = len(table['plan'])
    return ['--layout','contract','--steps','10','--num-steps','10','--lifecycle','--versions','2',
            '--co-run','online','--policy','full','--online-table',str(file),
            '--period-ms',str(table['period_ms']),'--online-quotas',','.join(map(str,table['menu_quotas'])),
            '--block-layers',','.join(['1']*18),'--append','none','--lead-in',str(k*math.ceil(8/k)),
            '--refreshes',str(refreshes),'--out',str(out)]


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--period-ms',required=True,type=float)
    ap.add_argument('--objective',choices=['guard','publish','joint'],default='publish')
    ap.add_argument('--out',type=Path,required=True,help='New or existing output directory')
    ap.add_argument('--refreshes',type=int,default=250)
    ap.add_argument('--run',action='store_true',help='Start GPU replay via tools/pi05_replay.sh')
    args=ap.parse_args()
    if args.refreshes<1 or not 150<=args.period_ms<=220:
        ap.error('Use 150–220 ms and positive refresh count for this timing grid')
    try:
        table=compile_table(load(),args.period_ms,args.objective)
    except ValueError as exc:
        ap.error(str(exc))
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=True)
    stem=f'P{args.period_ms}_{args.objective}' + ('_adaptive' if args.objective=='publish' else '')
    file=out/(stem+'.json')
    content=json.dumps(table,allow_nan=False,indent=1)+'\n'
    if file.exists() and file.read_text()!=content:
        ap.error('Different table exists: choose a fresh --out')
    if not file.exists():
        file.write_text(content)
    path=out/(stem+'_replay')
    cmd=['bash',str(ROOT/'tools/pi05_replay.sh'),*replay_args(table,file,path,args.refreshes)]
    print(' | '.join(table['plan'].values()))
    print(shlex.join(cmd),flush=True)
    if args.run:
        if path.exists() or not (ROOT/'tools/pi05_replay.sh').is_file():
            ap.error('Need a fresh replay directory and the CoOverlap2 board checkout')
        if table.get("dispatch_rule") == "best_publish_suffix":
            import importlib.util
            spec = importlib.util.spec_from_file_location("online_policy", ROOT/"pi05/online_policy.py")
            runtime = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(runtime)
            if not getattr(runtime.Policy(table), "best_publish_suffix", False):
                ap.error("The replay checkout requires the matching best_publish_suffix online_policy.py")
        os.execvp(cmd[0],cmd)


if __name__=='__main__':
    main()
