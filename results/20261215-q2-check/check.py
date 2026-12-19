"""Retrospective matched refits on existing Step 4 repeats. No board calls, no writes upstream.
Usage: python3 -B check.py [path/to/original/results]
"""
import csv, sys, json
from pathlib import Path
from collections import defaultdict
root=Path(sys.argv[1] if len(sys.argv)>1 else '/Users/moblumen/Desktop/CoOverlap2/results').resolve()
dest=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'20261215-step51-serial-baseline'))
import run_s51 as m

def export(name,rows):
    with (dest/name).open('w',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

m.calib.load_protocol()
m.calib.load_train()
orig=m.calib.SOLO,m.calib.PAIR
cfg=json.loads((m.S4/'PROTOCOL_FROZEN.json').read_text())['schemes']
ref={(r['calibration'],r['model'],r['unit']):r for r in m.read_csv(m.OUT/'e1_step4.csv') if r['calibration']!='frozen'}
assert len(ref)==105
meas={}
for r in m.read_csv(m.S4/'out/decisions_frozen_measured.csv'):
    data={'serial':float(r['meas_serial']),**{q:float(r[f'meas_q{q}']) for q in m.QS4}}
    assert meas.setdefault(r['workload'],data)==data
details, summary=[],[]
checked=0
for run,source in m.RUNS:
    if source=='Full-72': continue
    solo,pair=m.load_run(run+'-solo',run+'-pair')
    cells,order=m.full_gpu_cells(solo,['pg0'])
    for use8 in [False,True]:
        for use2 in ([False,True] if source=='Light-28' else [False]):
            S=cfg['Light-28' if use8 else 'Light-23']['solo_quotas']
            P=cfg['Light-28' if use2 else 'Light-23']['pair_quotas']
            units=3*len(S)+2*len(P)
            s=[r for r in solo if r['q'] in S]
            p=[r for r in pair if r['q'] in P]
            assert len(s)+len(p)==units
            info=m.fit_run(s,p,'subset',{'subset':(S,P,['pg0'])},orig)
            native=units==cfg[source]['units']
            for fam in ('lin','abs','tab'):
                model=info['models'][fam]
                meta=dict(source=run,model=fam,fit_units=units,solo8_in_fit=use8,pair2_in_fit=use2,native=native)
                group=[]
                for wl,seg in m.STEP4:
                    co={q:m.pm.simulate(model,seg,q,info['solo'])['joint'] for q in m.QS4}
                    j=m.judge(seg,'S1',info['solo'],cells,order,co,meas[wl],m.CANDS4)
                    if native:
                        r=ref[run,fam,wl]
                        assert abs(float(r['S1_serial'])-j['serial'])<1e-6
                        assert abs(float(r['err_co2'])-(co[2]-meas[wl][2]))<1e-6
                        for sch in ('SEL-1','SEL-2'):
                            assert str(j[sch]['choice'])==r['S1_'+sch+'_choice']
                            assert abs(j[sch]['regret']-float(r['S1_'+sch+'_regret']))<1e-6
                        checked+=1
                    rec=dict(**meta,workload=wl,serial_S1=j['serial'],serial_obs=meas[wl]['serial'],
                             **{f'pred_q{q}':co[q] for q in m.QS4},**{f'obs_q{q}':meas[wl][q] for q in m.QS4},
                             pred_gap23=co[2]-co[3],obs_gap23=meas[wl][2]-meas[wl][3],
                             sel2=j['SEL-2']['choice'],obs_sel2=j['SEL-2']['measured_choice'],regret=j['SEL-2']['regret'],
                             sel1=j['SEL-1']['choice'],regret_sel1=j['SEL-1']['regret'])
                    group.append(rec)
                    details.append(rec)
                a=next(r for r in group if r['workload']=='D-sig3')
                # S4-return observations from Step 4 compare_report.txt, section on 6+2 at 2 TPC.
                t=m.pm.simulate(model,[('pg',6),('pg',2)],2,info['solo'],mode='return')
                summary.append(dict(**meta,sig3_pred_gap23=a['pred_gap23'],sig3_obs_gap23=a['obs_gap23'],
                                  sig3_choice=a['sel2'],misses=sum(r['regret']>1e-7 for r in group),
                                  max_regret=max(r['regret'] for r in group),max_regret_sel1=max(r['regret_sel1'] for r in group),
                                  s4_dt=t['front_end']-t['te'],s4_return=t['returned'],s4_obs_return=False,
                                  s4_pred_joint=t['joint'],s4_obs_joint=212.47))
assert checked==90 and len(details)==270
export('decisions.csv',details)
export('summary.csv',summary)
print('Native decision rows verified:', checked)
g=defaultdict(list)
for r in summary:
    g[r['source'][:-3],r['model'],r['fit_units']].append(r)
for k,rs in sorted(g.items()):
    print(k,'gaps',*(round(r['sig3_pred_gap23'],3) for r in rs),'misses',sum(r['misses'] for r in rs),'S4 triggers',sum(r['s4_return'] for r in rs),'S4 dt',*(round(r['s4_dt'],2) for r in rs))
