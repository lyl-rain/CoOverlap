"""Offline 180-ms planner. Import the original fits read-only. No board connection."""
import argparse
import csv
import json
import sys
from dataclasses import dataclass, asdict
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
P = 180
# Development reserves only, from the retrospective check in audit().
DEVICE, HOST = 6, 2


def read(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def save(name, rows):
    with (HERE / name).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def fit(root):
    sys.path.insert(0, str(root / '20261215-step51-serial-baseline'))
    import run_s51 as m
    m.calib.load_protocol()
    m.calib.load_train()
    spec = json.loads((m.S4 / 'PROTOCOL_FROZEN.json').read_text())['schemes']['Light-28']
    cfg = {'Light-28': (spec['solo_quotas'], spec['pair_quotas'], spec['pg_blocks'])}
    fits = []
    for run, scheme in m.RUNS:
        if scheme != 'Light-28':
            continue
        solo, pair = m.load_run(run+'-solo', run+'-pair')
        info = m.fit_run(solo, pair, scheme, cfg, (m.calib.SOLO, m.calib.PAIR))
        cells, order = m.full_gpu_cells(solo, cfg[scheme][2])
        fits.append((info, m.SerialBaseline('S1', cells=cells, order=order)))
    assert len(fits) == 3

    def predict(parts, q, mode='fixed'):
        preds = []
        for info, sb in fits:
            if q == 8:  # serial, Expert first
                preds.append(dict(te=sb.expert(), tv=sb.serial(parts), joint=sb.serial(parts)))
            else:
                preds.append(m.pm.simulate(info['models']['lin'], parts, q, info['solo'], mode=mode))
        return preds
    return predict


def audit(root):
    step = root / '20261215-step4-prospective'
    cells = {r['cell']: r for r in read(step / 'cells.csv')}
    rows = [r for r in read(HERE.parent/'20261215-step52-safety-margin'/'residuals.csv')
            if (r['dataset'], r['scheme'], r['model']) == ('step4_refit_s1', 'Light-28', 'lin')]
    assert len(rows) == 120 and len(cells) == 40
    errors = []
    for r in rows:
        c = cells[r['cell']]
        samples = [x for x in read(step/'board'/c['window']/'pairs.csv')
                   if x['mode'] == c['mode'] and x['launch'] == c['launch']
                   and (c['mode'] == 'serial' or x['quota'] == c['q'])]
        assert len(samples) == 30
        for k, field in [('te', 'expert_done_ms'), ('joint', 'makespan_ms')]:
            errors.append(dict(cell=r['cell'], calibration=r['calibration'], metric=k,
                               max_under_ms=max(float(x[field]) for x in samples)-float(r[k+'_pred_ms'])))
    save('errors.csv', errors)
    for k in ('te', 'joint'):
        print('max sample underprediction', max((x['max_under_ms'], x['cell']) for x in errors if x['metric']==k))
    for name in ('lv-fixed-P180', 'lv-fixed-mem-P180'):
        p = read(root/'20261212-lifecycle'/name/'periods_P180.csv')
        print(name, len(p), 'Expert/join misses', sum(x['expert_on_time']=='False' for x in p),
              sum(x['on_time']=='False' for x in p), 'max wall minus device span',
              max(float(x['period_response_wall_ms'])-float(x['period_response_ms'])+float(x['wake_late_ms']) for x in p))


@dataclass(frozen=True)
class Action:
    sig: bool
    layers: int
    q: int  # 8 means serial
    te: float
    tv: float

    @property
    def joint(self):
        return max(self.te, self.tv)

    def fits(self, reserve):
        return self.te + reserve <= P and self.joint + reserve <= P


def candidates(predict):
    actions, tests = [], []
    for sig in (True, False):
        for n in range(0 if sig else 1, 19):
            parts = [('sig', 1)]*sig + [('pg', n)]*bool(n)
            for q in range(1, 9):
                ds = predict(parts, q)
                a = Action(sig, n, q, max(d['te'] for d in ds), max(d['tv'] for d in ds))
                actions.append(a)
                if q == 8:
                    continue
                # A PG split or SigLIP | PG. Always require a viable no-return branch.
                for b in range(0 if sig else 1, n):
                    seg = [('sig', 1)]*sig + [('pg', b)]*bool(b) + [('pg', n-b)]
                    ret = predict(seg, q, 'return')
                    fixed = predict(seg, q)
                    no = max(d['joint'] for d in fixed)
                    yes = max(d['joint'] for d in ret)
                    tests.append(dict(sig=sig, pg=n, front_pg=b, q=q,
                                      triggers=sum(d['returned'] for d in ret),
                                      no_return_ms=no, simulated_ms=yes,
                                      both_fit_before_switch_cost=max(no, yes)+DEVICE+HOST <= P))
    save('return_screen.csv', tests)
    print('splits with both branches admitted and at least one predicted trigger:',
          sum(x['both_fit_before_switch_cost'] and x['triggers']>0 for x in tests))
    save('actions.csv', [dict(**asdict(a), joint=a.joint, admitted=a.fits(DEVICE+HOST)) for a in actions])
    return actions


def score(plan):
    # Same first binding period: prefer earlier publishing, then lower total demand.
    return (len(plan), plan[-1].tv, round(sum(x.joint for x in plan), 6),
            tuple(-x.layers for x in plan), tuple(x.q for x in plan))


def solve(actions, reserve=DEVICE+HOST, sig_pending=True, remaining=18, extra_now=0):
    """DP on the ordered suffix. If nothing fits this tick, defer VLM and run Expert alone."""
    @lru_cache(None)
    def best(sig, left, extra):
        if not sig and not left:
            return ()
        choices = []
        for a in actions:
            if a.sig != sig or a.layers > left or not a.fits(reserve+extra):
                continue
            suffix = best(False, left-a.layers, 0)
            if suffix is not None:
                choices.append((a,)+suffix)
        return min(choices, key=score, default=None)
    return best(sig_pending, remaining, extra_now)


def describe(plan):
    if not plan:
        return 'defer'
    return ' | '.join(('S+' if a.sig else '') + str(a.layers) + '@' + ('serial' if a.q==8 else str(a.q)) for a in plan)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    root = parser.parse_args().results.resolve()
    audit(root)
    actions = candidates(fit(root))
    plan = solve(actions)
    assert plan and sum(a.layers for a in plan) == 18 and sum(a.sig for a in plan) == 1
    assert all(a.fits(8) for a in plan)
    print('plan', describe(plan))
    for a in plan:
        print(a)
    pg, replay = 0, []
    for a in plan:
        for name in ['siglip']*a.sig + [f'pg{pg}']*bool(a.layers):
            replay.append(dict(block=name, execution='serial' if a.q==8 else 'co-run',
                               vlm_tpcs=a.q, expert_tpcs=8 if a.q==8 else 8-a.q))
        pg += bool(a.layers)
    save('select.csv', replay)
    print('--block-layers', ','.join(str(a.layers) for a in plan if a.layers), '--plan',
          ','.join(str(int(a.sig)+int(bool(a.layers))) for a in plan), '--arrive', len(plan))
    cases = []
    for margin in (6, 7, 8, 9, 10, 11, 12):
        p = solve(actions, margin)
        cases.append(dict(reserve=margin, plan=describe(p), k=len(p) if p else '',
                          publish_device_ms=(len(p)-1)*P+p[-1].tv if p else '',
                          first_use_device_ms=len(p)*P+p[0].te if p else ''))
    save('sensitivity.csv', cases)
    table = []
    for sig, left in [(True,18)] + [(False,n) for n in range(1,19)]:
        for delay in range(31):
            p = solve(actions, sig_pending=sig, remaining=left, extra_now=delay)
            table.append(dict(sig=sig, remaining=left, extra_ms=delay, suffix=describe(p)))
    save('policy.csv', table)


if __name__ == '__main__':
    main()
