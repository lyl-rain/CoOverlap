"""Retrospective sensitivity check using Step 5.2 code and Step 4 timings."""
import sys, csv
from pathlib import Path
here=Path(__file__).resolve().parent
root=Path(sys.argv[1] if len(sys.argv)>1 else '/Users/moblumen/Desktop/CoOverlap2/results')
sys.path[:0]=[str(here.parent/'20261215-step52-safety-margin'),str(root/'20261215-step51-serial-baseline')]
import analyze as a
import run_s51 as m
m.calib.load_protocol()
m.calib.load_train()
rows=[r for r in a.step4_records(m) if r['scheme']=='Light-28' and r['model']=='lin' and r['dataset']=='step4_refit_s1' and r['decision_group']]
assert len(rows)==75
a.OUTPUT=here
a.BUDGETS=tuple(range(150,221))
s=[r for r in a.sweep(m,rows) if r['scheme']=='Light-28']
for r in a.read_csv(here.parent/'20261215-step52-safety-margin'/'margin_sweep.csv'):
    if (r['dataset'],r['scheme'],r['model'])==('step4_refit_s1','Light-28','lin'):
        match,=[q for q in s if str(q['budget_ms'])==r['budget_ms'] and str(q['margin_ms'])==r['margin_ms']]
        for k in ('safe_workload_cases','oracle_feasible','predicted_feasible','fp','fn','unique_selected_rounds','unique_selected_late_rounds'):
            assert (str(match[k]) if match[k]!=None else '')==r[k]
a.export('main_sweep.csv',s)
groups=a.grouping(rows,'decision_group','calibration')
bounds=[]
for (wl,cal),rs in sorted(groups.items()):
    w=min(rs,key=lambda r:r['joint_pred_ms'])
    assert w['joint_actual_ms']==min(r['joint_actual_ms'] for r in rs)
    pred=w['joint_pred_ms']
    mx=max(w['samples'])
    bounds.append(dict(workload=wl,run=cal,vlm_tpc=w['vlm_tpc'],pred_ms=pred,observed_p50_ms=w['joint_actual_ms'],max30_ms=mx,max30_minus_pred_ms=mx-pred))
    print(wl,cal,*(round(n,3) for n in (pred,w['joint_actual_ms'],mx,mx-pred)))
a.export('bounds.csv',bounds)
for margin in range(7):
    z=[r for r in s if r['margin_ms']==margin and r['unique_selected_late_rounds']]
    print(margin,[(r['budget_ms'],r['unique_selected_late_rounds'],r['unique_selected_rounds']) for r in z])
a.BUDGETS=tuple(i/10 for i in range(1500,2201))
fine=[r for r in a.sweep(m,rows) if r['scheme']=='Light-28']
assert len(fine)==701*7
a.export('fine_sweep.csv',fine)
a.export('late_only.csv',[r for r in fine if r['unique_selected_late_rounds']])
for margin in range(7):
    z=[r for r in fine if r['margin_ms']==margin and r['unique_selected_late_rounds']]
    print('fine',margin,len(z),[(r['budget_ms'],r['unique_selected_late_rounds'],r['unique_selected_rounds']) for r in z[:5]])
