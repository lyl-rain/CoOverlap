"""Cross-check the static planner, suffix decisions and the original replay CSV parser."""
import ast
import pathlib
import csv
from pathlib import Path
import sys
from plan import HERE, Action, read, solve, score, describe

root = Path(sys.argv[1])
actions = [Action(r['sig']=='True',int(r['layers']),int(r['q']),float(r['te']),float(r['tv']))
           for r in read(HERE/'actions.csv')]
ok = [a for a in actions if a.fits(8)]
assert len(actions)==296
assert max(a.layers for a in ok if a.sig)==1
assert max(a.layers for a in ok if not a.sig)==6
# Capacity bound rules out k <= 3, enumerate every four-tick path independently.
from itertools import product
paths = [p for p in product([a for a in ok if a.sig], *([[a for a in ok if not a.sig]]*3))
         if sum(a.layers for a in p)==18]
opt = solve(actions)
assert min(paths,key=score) == opt
assert solve([a for a in actions if a.q==2])==opt
assert describe(opt)=='S+1@2 | 6@2 | 6@2 | 5@2'
assert len(read(HERE/'return_screen.csv'))==2268
assert not any(int(r['triggers']) and r['both_fit_before_switch_cost']=='True'
               for r in read(HERE/'return_screen.csv'))
assert describe(solve(actions,sig_pending=False,remaining=17,extra_now=2))=='5@2 | 6@2 | 6@2'
assert solve(actions,extra_now=5) is None
for row in read(HERE/'policy.csv'):
    sig, rem, delay = row['sig']=='True', int(row['remaining']), int(row['extra_ms'])
    p = solve(actions, sig_pending=sig, remaining=rem, extra_now=delay)
    assert describe(p) == row['suffix']
    if p:
        assert sum(a.layers for a in p)==rem and p[0].sig==sig and not any(a.sig for a in p[1:])
        assert p[0].fits(8+delay) and all(a.fits(8) for a in p[1:])
    else:
        assert not any(a.sig==sig and a.layers<=rem and a.fits(8+delay) for a in actions)
# Extract just the parser to avoid importing CUDA/PyTorch on the local host.
src = root/'pi05/replay_run.py'
node = next(n for n in ast.parse(src.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='read_plan')
ns = dict(pathlib=pathlib, csv=csv, TPCS=8, PLAN_COLUMNS=['block','execution','vlm_tpcs','expert_tpcs'])
exec(compile(ast.Module(body=[node],type_ignores=[]),str(src),'exec'),ns)
assert ns['read_plan'](HERE/'select.csv')==[(b,'co-run',2,6) for b in ('siglip','pg0','pg1','pg2','pg3')]
print('PASS:', len(paths),'four-period paths, 589 states, return screen, select.csv')
