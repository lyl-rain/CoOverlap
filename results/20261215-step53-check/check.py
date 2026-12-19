"""Retrospective matched planner sensitivity runs. python3 -B check.py [project/results]"""
import sys, csv, json, math
from pathlib import Path
from collections import defaultdict
from types import SimpleNamespace
out=Path(__file__).resolve().parent
base=out.parent/'20261215-step53-model-planner'
root=Path(sys.argv[1] if len(sys.argv)>1 else '/Users/moblumen/Desktop/CoOverlap2/results')
sys.path[:0]=[str(base),str(root/'20261215-step51-serial-baseline')]
import model_plan_selector as p
import run_s51 as m
def save(name, rows): p.export(out/name,rows)
def model(run):
    if run=='full': return p.load_model(root,scheme='Full-72',family='abs')
    if run=='frozen': return p.load_model(root,scheme='Light-28',family='lin')
    solo,pair=m.load_run(run+'-solo',run+'-pair')
    c=json.loads((m.S4/'PROTOCOL_FROZEN.json').read_text())['schemes']['Light-28']
    cfg={'own':(c['solo_quotas'],c['pair_quotas'],c['pg_blocks'])}
    fit=m.fit_run(solo,pair,'own',cfg,(m.calib.SOLO,m.calib.PAIR))
    cells,order=m.full_gpu_cells(solo,c['pg_blocks'])
    return m.pm,fit['solo'],fit['models']['lin'],m.SerialBaseline('S1',cells=cells,order=order)
args=SimpleNamespace(expert_deadline=None,expert_margin=0,selection_threshold=None,epsilon=2.)
cand=list(p.generate(p.board_evidence(root)))
overheads,_=p.load_overheads(root)
assert len(cand)==26456
plans=[];local=[];details=[];summ=[]
for run in ['full','frozen']+[f'Light-28-r{i}' for i in [1,2,3]]:
    ev=p.Evaluator(*model(run),overheads,epsilon=2.)
    edges=[ev.evaluate(c) for c in cand]
    # Any edge with joint+3 > 220 is infeasible for every scanned budget.
    elig=[e for e in edges if e.pred_joint+3<=220+p.TOL]
    selectors={key:p.make_selectors(elig,key=='measured') for key in ('all','measured')}
    ref=[e for e in edges if e.candidate.mode==p.SERIAL and len(e.candidate.pg_parts)<=1]
    rows=[]
    for b in list(range(150,221))+[i/10 for i in range(2101,2200) if i%10]:
        group=p.solve_all(selectors,ref,b,3.,args,'audit')
        rows.extend(dict(run=run,**x) for x in group)
    if run in ('full','frozen'):
        expected={(r['scope'],r['strategy'],int(r['budget_ms'])):r for r in m.read_csv((base if run=='full' else out/'frozen')/'budget_scan.csv')}
        for r in rows:
            if isinstance(r['budget_ms'],int):
                old=expected[r['scope'],r['strategy'],r['budget_ms']]
                assert r['candidate_ids']==old['candidate_ids'] and str(r['feasible'])==old['feasible']
                if r['feasible']:assert abs(float(old['publish_ms'])-r['publish_ms'])<1e-6
    plans.extend(rows)
    index={(r['scope'],r['strategy'],r['budget_ms']):r for r in rows}
    diff=sum(r['candidate_ids']!=index[r['scope'],st,r['budget_ms']]['candidate_ids'] for r in rows if r['strategy']=='A3' for st in ['A4','A5'])
    first=min((r['budget_ms'] for r in rows if r['scope']=='all' and r['strategy']=='A5' and r['k']==2),default=None)
    fix=defaultdict(list)
    for e in edges:
        c=e.candidate
        if c.mode==p.FIXED and len(c.pg_parts)<=1:fix[c.start,c.end].append(e)
    for e in elig:
        if not e.return_available:continue
        c=e.candidate
        opts=fix[c.start,c.end]
        fastest=min(opts,key=lambda x:x.pred_joint)
        # Dominance for all P under default expert deadline. At END require no later publication too.
        dominators=[x for x in opts if x.pred_joint<=e.pred_joint+p.TOL and (c.end!=p.END or x.pred_publish<=e.pred_publish+p.TOL)]
        local.append(dict(run=run,edge=c.id,return_joint=e.pred_joint,fastest_fixed=fastest.candidate.id,gain_over_best_joint_ms=fastest.pred_joint-e.pred_joint,
                          final=c.end==p.END,dominated=bool(dominators),example=dominators[0].candidate.id if dominators else ''))
    found=[r for r in local if r['run']==run]
    tail=[e for e in edges if e.candidate.mode==p.FIXED and e.candidate.start==15 and e.candidate.pg_parts==(4,) and e.candidate.vlm_tpc in (2,3)]
    for t in tail:details.append(dict(run=run,**t.export(185,3,None,0)))
    result=dict(run=run,first_two=first,changed_paths=diff,return_eligible=len(found),dominated=sum(x['dominated'] for x in found),max_gain_vs_best_fixed_joint=max(r['gain_over_best_joint_ms'] for r in found),delta_te=tail[1].pred_expert-tail[0].pred_expert,delta_kv=tail[1].pred_publish-tail[0].pred_publish)
    for b in (180,185,190):
        a2=index['all','A2',b]; a3=index['all','A3',b]
        result.update({str(b)+'_'+k:v for k,v in dict(plan=a3['partition'],q=a3['vlm_tpc'],a2=a2['publish_ms'],a3=a3['publish_ms'],slack=a3['min_slack_ms']).items()})
    summ.append(result); print(result,flush=True)
save('summary.csv',summ);save('plans.csv',plans);save('tail.csv',details);save('return_vs_fixed.csv',local)
