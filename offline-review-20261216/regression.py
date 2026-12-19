import os, sys, subprocess, shlex
from pathlib import Path

here = Path(__file__).resolve().parent
log = here/'logs'
log.mkdir(exist_ok=True)
jobs = ['tests/test_'+s+'.py'+(' pi05/replay_run.py' if s in ['replay_run','replay_corun','online_corun','online_replay'] else '')
        for s in 'perf_models fit_validate plan_select replay_run replay_corun online_policy online_replay online_corun online_glue m3 sweep'.split()]
jobs += ['results/20261215-budget-policy/verify.py','results/20261216-step61-static-plans/test_bp.py','results/20261216-step62-online/test_on.py',
         'results/20261215-step53-model-planner/test_model_plan_selector.py','tests/test_offline_review.py']
failed = []
for job in jobs:
    name = Path(job.split()[0]).stem
    if name=='verify': name='test_budget_policy'
    if sys.argv[1:] and name not in sys.argv[1:]:
        continue
    args = [sys.executable,'-B']+job.split()
    r = subprocess.run(args,cwd=here/'executor',stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,
         env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',MPLCONFIGDIR=str(log/'mpl')))
    (log/(name+'.log')).write_text('$ '+shlex.join(args)+'\n'+r.stdout+'\nexit='+str(r.returncode)+'\n')
    print(name, r.returncode, r.stdout.strip().splitlines()[-1][:155] if r.stdout.strip() else '',flush=True)
    if r.returncode:
        failed.append(name)
sys.exit(bool(failed))
