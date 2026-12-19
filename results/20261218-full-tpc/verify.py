"""Integration checks without CUDA, a clock lock or a live model."""
import csv
import json
from pathlib import Path
import sys
import pi05_full_tpc as ft

ROOT=Path(sys.argv[1]) if len(sys.argv)>1 else Path.home()/'Desktop/CoOverlap2'
src=ROOT/'pi05/replay_run.py'
sys.path[:0]=[str(ROOT/'tests'),str(ROOT/'pi05')]
import online_gpu_fake as gpu
import online_fake as fake
from online_policy import Policy

edges=ft.load()
world=fake.World(src)
gpu.classes_from(src.read_text())
for q in range(4,8):
    # Synthetic graph durations only to test execution routing, never used as model timings.
    gpu.FACTOR[q]=1.
    gpu.EXPERT[q]=160.
    gpu.VLM_SMS[q]=gpu.sms_of(range(q))
    gpu.EXPERT_SMS[q]=gpu.sms_of(range(q,8))
replay=gpu.make(quotas=ft.QUOTAS)
witness=replay.proof()
assert not witness['wrong'] and witness['coverage']['masked_vlm_graphs']==266
assert witness['coverage']['masked_job_graphs']==14
for q in ft.QUOTAS:
    m=replay.period_as(['pg1'],'co-run',q)
    assert m['plan_entry']==('co-run',q,8-q) and m['xt_ok']
print('Virtual graph coverage',witness['coverage'],flush=True)
with (ROOT/'results'/ft.BATCH/'table_P180.json').open() as f:
    old=Policy(json.load(f))
assert len(old.allowed['menu'])==570
assert old.decide('full',0,0)['edge'].id=='0-3/SigLIP+2/2/Fixed'
count=skips=bins=cycles=0
with (ft.HERE/'scan.csv').open() as f:
    for r in csv.DictReader(f):
        if r['quotas']!='all':
            continue
        period=float(r['period'])
        if not r['min_k']:
            try:
                ft.compile_table(edges,period)
            except ValueError as ex:
                assert 'NO_REFRESH_PATH' in str(ex)
                skips+=1
                continue
            raise AssertionError(period)
        for obj in ('guard','publish','joint'):
            table=ft.compile_table(edges,period,obj)
            policy=Policy(table)
            assert len(policy.allowed['menu'])==1520 and policy.menu==list(range(1,8))
            args=ft.replay_args(table,'t.json','out',4)
            assert args[args.index('--online-quotas')+1]=='1,2,3,4,5,6,7'
            assert int(args[args.index('--lead-in')+1])%len(policy.plan)==0
            assert policy.deadline==policy.period==period
            assert len(policy.plan)==int(r['min_k'])
            expected=[policy.edges[policy.plan[i]] for i in sorted(policy.plan)]
            for e in expected:
                assert policy.decide('full',e.i,0.)['edge'].id==e.id
            assert abs((len(expected)-1)*period+expected[-1].publish-float(r[obj+'_pub']))<1e-6
            assert abs((len(expected)-1)*period+expected[-1].joint-float(r[obj+'_ready']))<1e-6
            for i,entries in policy.tables['menu'].items():
                prev=-1.
                for limit,status,head,path in entries:
                    assert limit>prev
                    prev=limit
                    if status!='RUN':
                        continue
                    assert head==path[0]
                    j=i
                    for step,key in enumerate(path):
                        e=policy.edges[key]
                        assert e.i==j and policy.admitted(e,0 if step else limit)
                        j=e.j
                    assert j==19
                    bins+=1
            _,ticks,_,done,dropped,_=world.run(policy,'full',0.,refreshes=2,lead_in=int(args[args.index('--lead-in')+1]))
            assert not dropped and len(done)==2 and all(k['layers']==18 for k in done)
            assert [t['edge'] for t in ticks]==[e.id for e in expected]*2,(period,obj,ticks[0])
            cycles+=len(ticks)
            count+=1
print('Budget points without a complete path:',skips)
print('Validated tables:',count,'RUN rows:',bins,'virtual ticks:',cycles)
