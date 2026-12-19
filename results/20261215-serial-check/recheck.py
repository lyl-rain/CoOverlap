"""Post-hoc change to the serial estimate only. No refit, no board access."""
from pathlib import Path
import sys,csv,statistics as st
home=Path(__file__).resolve().parent
base=Path('/Users/moblumen/Desktop/CoOverlap2/results')
step=base/'20261215-step4-prospective'
sys.path.insert(0,str(base/'20261214-perf-model'))
import perf_models as pm
def read(p):
    with p.open() as f:return list(csv.DictReader(f))
params=read(step/'out/parameters.csv')
rows=[]
for a in read(step/'out/decisions_own_models.csv'):
    rep=a['repeat']
    if '+8' in rep or 'Full' in rep:continue
    fam=a['model']
    par={r['parameter']:float(r[rep]) for r in params if r[rep] and r['model'] in ('A2',fam)}
    solo=pm.SoloModel({k:pm.SoloCurve(k,'A2',[par[i+' '+k] for i in 'abc']) for k in ('expert','sig','pg')})
    mo={'name':'M1a-'+fam,'expert':'abs' if fam=='abs' else 'rate'}
    if fam=='tab':
        mo['table']={(k,q):[par[f'{s} {k} q{q}'] for s in ['sV','sE']] for k in ('sig','pg') for q in range(1,8) if f'sV {k} q{q}' in par}
    else:
        mo['p']={k:[par[s+' '+k] for s in (['aV','gV'] if fam=='abs' else ['aV','gV','aE','gE'])] for k in ('sig','pg')}
        if fam=='abs':mo['d']={k:par['d '+k] for k in ('sig','pg')}
    wl=a['workload']
    seg=[('sig',1),('pg',3)] if wl=='D-sig3' else [('pg',int(wl[2]))]
    sc={r['block']:float(r['median']) for r in read(step/'board'/(rep+'-solo')/'quota.csv') if r['tpcs']=='8'}
    direct=sc['expert']*10+sum(n*(sc['siglip'] if k=='sig' else sc['pg0']/3) for k,n in seg)
    curve=solo.w_expert(8)+sum(solo.w_vlm(k,n,8) for k,n in seg)
    co={str(q):pm.simulate(mo,seg,q,solo)['joint'] for q in range(1,5)}
    meas={'serial':float(a['meas_serial']),**{q:float(a['meas_q'+q]) for q in co}}
    assert abs(curve-meas['serial']-float(a['serial_err']))<0.002
    assert abs(curve-min(co.values())-float(a['pred_gain']))<0.002
    row=dict(repeat=rep,model=fam,workload=wl,serial_ms=meas['serial'],q2_pred_ms=co['2'])
    for name,serial in [('curve',curve),('direct',direct)]:
        row[name+'_ms']=serial
        for s,q in [('SEL-1','2'),('SEL-2',min(co,key=co.get))]:
            choice=q if serial-co[q]>1 else 'serial'
            if name=='curve':assert choice==a[s+'_choice']
            best=min(meas['serial'],meas['2']) if s=='SEL-1' else min(meas.values())
            row[name+'_'+s]=choice
            row[name+'_'+s+'_loss']=meas[choice]-best
    rows.append(row)
assert len(rows)==90
with (home/'serial_check.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
for sch in ('Light-23','Light-28','all'):
    rs=[r for r in rows if sch=='all' or r['repeat'].startswith(sch)]
    for name in ('curve','direct'):
        err=[r[name+'_ms']-r['serial_ms'] for r in rs]
        print(sch,name,'serial min/max/mae',min(err),max(err),st.mean(map(abs,err)))
        for s in ['SEL-1','SEL-2']:
            loss=[r[name+'_'+s+'_loss'] for r in rs]
            print(s,'positive regret',sum(v>0 for v in loss),len(loss),'max',max(loss),'mean',st.mean(loss))
for r in rows:
    if r['curve_SEL-1']!=r['direct_SEL-1']: print(r['repeat'],r['model'],r['workload'],r['curve_SEL-1'],r['direct_SEL-1'])
