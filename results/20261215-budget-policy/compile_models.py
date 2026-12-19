"""Rebuild the compact A3 timing table from the five Step 5.3 checks."""
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / '20261215-step53-model-planner'


def build(root):
    sys.path[:0] = [str(BASE), str(root / '20261215-step51-serial-baseline')]
    import model_plan_selector as p
    import run_s51 as m
    from candidate_generator import read_csv
    def fits():
        yield p.load_model(root, scheme='Full-72', family='abs')
        yield p.load_model(root, scheme='Light-28', family='lin')
        config = json.loads((m.S4/'PROTOCOL_FROZEN.json').read_text())['schemes']['Light-28']
        cfg = {'own': (config['solo_quotas'], config['pair_quotas'], config['pg_blocks'])}
        for i in range(1, 4):
            run = f'Light-28-r{i}'
            solo, pair = m.load_run(run+'-solo', run+'-pair')
            f = m.fit_run(solo, pair, 'own', cfg, (m.calib.SOLO, m.calib.PAIR))
            cells, order = m.full_gpu_cells(solo, config['pg_blocks'])
            yield m.pm, f['solo'], f['models']['lin'], m.SerialBaseline('S1', cells=cells, order=order)
    overheads, _ = p.load_overheads(root)
    evs = [p.Evaluator(*model, overheads, epsilon=2) for model in fits()]
    original = {r['candidate_id']:r for r in read_csv(BASE/'candidates.csv')}
    data = []
    for c in p.generate(p.board_evidence(root)):
        if c.mode not in (p.FIXED, p.SERIAL) or len(c.pg_parts)>1:
            continue
        ts = [e.evaluate(c) for e in evs]
        row = dict(id=c.id, i=c.start, j=c.end, q=c.vlm_tpc, known=int(bool(c.evidence)))
        for name in ('expert','joint','publish'):
            values = [getattr(x,'pred_'+name) for x in ts]
            assert abs(values[0] - float(original[c.id]['pred_'+name]))<1e-7
            row[name] = values[0]
            row['max_'+name] = max(values)
        if c.mode == p.SERIAL:
            row['max_tail'] = max(t.gpu_vlm-t.gpu_expert for t in ts)
        else:
            row['max_tail'] = ''
        data.append(row)
    assert len(data)==1520
    with (HERE/'timing.csv').open('w', newline='') as stream:
        w = csv.DictWriter(stream, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)
    print(len(data), 'A3 edges;',sum(r['known'] for r in data),'with matching evidence')


if __name__ == '__main__':
    build(Path(sys.argv[1]).resolve())
