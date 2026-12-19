"""Read-only historical replay. Run with python -B, no -O."""
import csv, hashlib, json, os, sys
from pathlib import Path
from statistics import median as med, mean
from collections import Counter

HERE = Path(__file__).resolve().parent
R = Path('/Users/moblumen/Desktop/CoOverlap2/results')
S = R/'20261215-step4-prospective'
B = R/'20261216-step61-static-plans'
OLD = HERE.parent/'results/20261215-step52-safety-margin'
OUT = HERE/'tables'
OUT.mkdir(exist_ok=True)
inputs = set()


def audit(event, args):
    if event!='open' or not isinstance(args[0],str):
        return
    p = Path(args[0]).absolute()
    if p.is_relative_to(R.parent) or p.is_relative_to(HERE.parent):
        if args[2] & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC):
            if not p.is_relative_to(OUT):
                raise PermissionError(p)
        elif p.is_file() and not p.is_relative_to(OUT) and p.suffix!='.pyc':
            inputs.add(p)


sys.addaudithook(audit)
sys.path[:0] = list(map(str,[OLD,R/'20261215-step51-serial-baseline', HERE/'executor/results'/S.name,
                             HERE/'executor/results'/B.name]))
import analyze as a
import run_s51 as m
import design_v2 as design
from design_v2 import read
from analyze import grouping, entry


def save(name,rows):
    with (OUT/(name+'.csv')).open('w') as f:
        w = csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def mid(rows,k):
    return med(float(x[k]) for x in rows if x[k] not in ('',None))


def stage4():
    m.calib.load_protocol()
    m.calib.load_train()
    rows = list(a.step4_records(m))
    hist = design.history(R)
    cells = {c['cell']:c for c in read(S/'cells.csv')}
    measured = {r['cell']:r for r in rows}
    for name,c in cells.items():
        r = measured[name]
        k = design.key(c,False)
        prev,j = hist.get(k,('',None))
        skip = not design.valid_position(k[2],k[1],k[0])
        kind = ('two_'+c['mode'] if c['launch']=='stepwise' else 'serial' if c['mode']=='serial'
                else 'fixed_sig' if k[2] else 'fixed_single_pg')
        delta = r['actual_dt_ms']
        c.update(previous=prev,previous_ms=j,change_ms=r['joint_actual_ms']-j if j else None,
                 skip_pg0=skip,kind=kind,scope='repeat' if prev else 'local_only' if skip else 'new',
                 joint_p50=r['joint_actual_ms'],over180=sum(t>180 for t in r['samples']),
                 front_minus_expert=delta,returned=r['actual_return_count'],
                 actual_regime=('uncertain' if abs(delta)<=2 else 'expert_first' if delta>0 else 'front_first')
                    if c['regime'] else '')
    save('cells',list(cells.values()))
    save('boundaries',[c for c in cells.values() if c['regime']])
    # Preserve the original Step 3 decision medians, attach rounds from their actual grid windows.
    grid = [x for x in a.step3_records(m) if x['dataset']=='step3_grid']
    info = dict(cells)
    raw = {}
    for w in ['pair-a','pair-b']:
        folder = R/'20261213-pair-grid'/w
        folder.with_suffix('.passed').read_bytes()
        for r in read(folder/'pairs.csv'):
            if r['mode'] not in ('fixed','serial') or r['launch']!='pipeline':
                continue
            name = r['vlm_blocks']+':'+('serial' if r['mode']=='serial' else r['quota'])
            info[name] = dict(window=w,previous='Step3_grid',scope='grid')
            k = (w,name,r['iteration'])
            assert k not in raw
            raw[k] = float(r['makespan_ms'])
    for x in grid:
        x['samples'] = tuple(raw[info[x['cell']]['window'],x['cell'],str(i)] for i in range(x['n_timed']))
        assert abs(med(x['samples'])-x['joint_actual_ms'])<.006
    margin(rows+grid,info)
    frozen = {(x['scheme'],x['model'][4:],x['cell']):x for x in read(S/'predictions_frozen.csv')}
    for r in rows:
        if r['dataset']=='step4_frozen':
            for v in ['te','tv','joint']:
                r[v+'_pred_ms'] = float(frozen[r['scheme'],r['model'],r['cell']][v])
            r['e_ms'] = r['joint_actual_ms']-r['joint_pred_ms']
    save('predictions',[{k:r[k] for k in ['dataset','scheme','model','calibration','cell','te_pred_ms',
        'tv_pred_ms','joint_pred_ms','joint_actual_ms','e_ms']} for r in rows])
    errors = []
    for (ds,sc,model,run),g in grouping(rows,'dataset','scheme','model','calibration').items():
        sets = {'original_35':[], 'dedup_33':[], 'dedup_contiguous_26':[], 'preset_T1_T6':[]}
        for r in g:
            c = cells[r['cell']]
            if not c['retro']:
                sets['original_35'].append(r)
            if not c['previous']:
                sets['dedup_33'].append(r)
                sets.setdefault('dedup_'+c['kind'],[]).append(r)
                if not c['skip_pg0']:
                    sets['dedup_contiguous_26'].append(r)
            if c['cell'].split('_')[0] in {'T'+str(i) for i in range(1,7)}:
                sets['preset_T1_T6'].append(r)
        for label,b in sets.items():
            worst = max(b,key=lambda x:x['e_ms'])
            errors.append(dict(dataset=ds,scheme=sc,model='M1a-'+model,run=run,scope=label,n=len(b),
                mape_pct=mean(abs(x['e_ms'])/x['joint_actual_ms'] for x in b)*100,
                mae_ms=mean(abs(x['e_ms']) for x in b),worst_ms=max(0,worst['e_ms']),
                worst_cell=worst['cell'] if worst['e_ms']>0 else ''))
    save('errors',errors)
    decisions = []
    for d in read(S/'decisions_frozen.csv'):
        obs = {entry(r):r['joint_actual_ms'] for r in measured.values() if r['decision_group']==d['workload']}
        best = min(range(1,5),key=obs.get)
        gain = obs['serial']-obs[best]
        called = d['co_run_called']=='True'
        q = int(d['best_q'])
        decisions.append(dict(**d,actual_best_q=best,gain_ms=gain,fastest_corun=gain>0,
             agree_fastest=called==(gain>0),agree_rule=called==design.corun(gain),
             quota_hit=q==best,regret_ms=obs[q if called else 'serial']-min(obs.values()),
             local_only=d['workload']=='D-sig3'))
    save('decisions',decisions)
    review = []
    refits = [r for r in rows if r['dataset']=='step4_refit_s1' and r['decision_group']]
    for (run,fam,work),g in grouping(refits,'calibration','model','decision_group').items():
        obs = {entry(x):x['joint_actual_ms'] for x in g}
        pred = {entry(x):x['joint_pred_ms'] for x in g}
        gain = obs['serial']-min(obs[k] for k in range(1,5))
        q = a.select(m,pred,list(pred),1.0)
        review.append(dict(run=run,model=fam,workload=work,choice=q,actual_best=min(obs,key=obs.get),
                    regret_ms=obs[q]-min(obs.values()),gain_ms=gain,local_only=work=='D-sig3',
                    agree_fastest=(q!='serial')==(gain>0),agree_rule=(q!='serial')==design.corun(gain)))
    save('refit_decisions',review)


def margin(rows,cells):
    selected = [r for r in rows if r['decision_group']]
    groups = grouping(selected,'dataset','scheme','model')
    groups.update({(k,'ALL','ALL'):v for (k,),v in grouping(selected,'dataset').items()})
    cases = {key:[{entry(r):r for r in b} for b in grouping(g,'calibration','model','decision_group').values()]
             for key,g in groups.items()}
    out = []
    for old in read(OLD/'margin_sweep.csv'):
        p,d = int(old['budget_ms']),int(old['margin_ms'])
        choices = []
        for g in cases[old['dataset'],old['scheme'],old['model']]:
            pred = {k:v['joint_pred_ms'] for k,v in g.items()}
            q = a.select(m,pred,[k for k,t in pred.items() if t+d<=p],float(old['selection_threshold_ms']))
            if q is not None:
                choices.append(g[q])
        assert len(choices)==int(old['predicted_feasible'])
        z = dict(old)
        for scope,subset in [('all',choices),('nonrepeat',[r for r in choices if not cells[r['cell']]['previous']]),
                              ('new',[r for r in choices if cells[r['cell']]['scope']=='new'])]:
            unique = {(cells[r['cell']]['window'],r['cell']):r['samples'] for r in subset}
            values = [t for ts in unique.values() for t in ts]
            late = sum(t>p for t in values) if values else None
            if scope=='all' and old['dataset']!='step3_grid':
                assert len(values)==int(old['unique_selected_rounds'] or 0)
                assert (late or 0)==int(old['unique_selected_late_rounds'] or 0)
            for k,v in dict(selected=len(subset),workloads=len({r['decision_group'] for r in subset}),
                    configurations=len(unique),windows=len({w for w,c in unique}),rounds=len(values),
                    late=late,rate=late/len(values) if values else None,
                    coverage=len(subset)/int(old['decisions']),cells='|'.join(sorted(c for w,c in unique))).items():
                z[scope+'_'+k]=v
        if old['dataset']=='step3_grid':
            for key in z:
                if key.startswith(('new_','nonrepeat_')):
                    z[key]=None
        out.append(z)
    save('margin_sweep',out)
    save('margin_main',[x for x in out if x['scheme']=='ALL' and x['budget_ms'] in ('180','185')])


def baseline():
    data = []
    for arm in ('s2','c3'):
        paths = [R/'20261210-replay-corun'/(arm+'-P180'+s) for s in ('','-r2','-r3')]
        paths.append(R/'20261211-replay-interf'/(arm+'-none-P180'))
        for path in paths:
            t = read(path/'periods_P180.csv')
            r = read(path/'refreshes_P180.csv')
            k, = {int(x['k']) for x in r}
            assert len(t)==len(r)*k
            ready = [t[int(x['ready_period'])] for x in r]
            joined = mid(r,'ready_wall_ms')
            vlm = joined if arm=='s2' else med((k-1)*180+float(x['wake_late_ms'])+float(x['vlm_span_ms'])+
                        float(x['period_response_wall_ms'])-float(x['period_response_ms']) for x in ready)
            action = med(k*180+float(t[int(x['ready_period'])+1]['expert_response_ms']) for x in r[:-1])
            data.append(dict(window=path.name,arm=arm,k=k,ticks=len(t),late=sum(x['on_time']=='False' for x in t),
                refresh=len(r),vlm_proxy=vlm,joined=joined,first_action_proxy=action,
                max_wall=max(float(x['period_response_wall_ms']) for x in t)))
    save('baseline',data)
    out = []
    for (arm,),g in grouping(data,'arm').items():
        out.append(dict(arm=arm,windows=len(g),ticks=sum(x['ticks'] for x in g),late=sum(x['late'] for x in g),
                   **{k:mid(g,k) for k in ('vlm_proxy','joined','first_action_proxy')}))
    save('baseline_groups',out)


def static():
    import bp_table
    chain,windows,lifecycle = [],[],[]
    for cfg in read(B/'bp_windows_frozen.csv'):
        name,plan,p = cfg['window'],cfg['plan'],int(cfg['budget_ms'])
        (B/(name+'.passed')).read_bytes()
        w,_,ticks,refresh = bp_table.read_window(B/name,plan,p,name)
        assert len(ticks)==int(cfg['periods']) and len(refresh)==int(cfg['refreshes'])
        k = w['k']
        assert len(ticks)==len(refresh)*k
        quotas = [t['vlm_tpcs'] for t in ticks[:k]]
        late = Counter()
        for i,t in enumerate(ticks):
            assert int(t['period'])==i and t['vlm_tpcs']==quotas[i%k] and int(t['refresh'])==i//k
            if t['on_time']=='False':
                late[i%k+1]+=1
        records = []
        for i,r in enumerate(refresh):
            start,stop = int(r['release_period']),int(r['ready_period'])
            assert (int(r['refresh']),start,stop)==(i,i*k,(i+1)*k-1)
            assert all(t['build_version']==r['build_version'] for t in ticks[start:stop+1])
            rec = dict(window=name,refresh=i,version=r['build_version'],input=r['input'],
                       gpu=float(r['t_vlm_done_ms']),event=float(r['t_publish_ms']),joined=float(r['ready_wall_ms']),
                       t_swap_ms=None,censored=stop+1==len(ticks),reader=None,action=None,old_action=None,wake=None,
                       action_check=None)
            if not rec['censored']:
                f = ticks[stop+1]
                assert f['reader_version']==r['build_version'] and int(f['refresh'])==i+1
                launch = rec['event']+float(r['t_consume_ms'])
                check = float(f['release_ms'])-float(ticks[start]['release_ms'])+float(f['expert_response_ms'])
                rec.update(reader=launch,action=launch+float(f['expert_ms']),old_action=launch+float(f['expert_response_ms']),
                           wake=float(f['wake_late_ms']),action_check=check)
                assert abs(rec['action']-check)<1e-6
            else:
                assert r['t_consume_ms']==''
            records.append(rec)
        chain.extend(records)
        paired = records[:-1]
        assert w['chain_broken']==0 and w['chain_n']==len(paired) and abs(w['t_action_p50']-mid(paired,'action'))<1e-6
        lifecycle.append(dict(window=name,n=len(records),inputs='|'.join(sorted({r['input'] for r in records})),
            event=mid(records,'event'),joined=mid(records,'joined'),gap_p50_ms=med(r['joined']-r['event'] for r in records),
            read=mid(records,'reader'),n_read=len(paired)))
        windows.append(dict(window=name,budget_ms=p,plan=plan,periods=len(ticks),joint_late=w['violations'],
             expert_late=w['expert_violations'],late_refreshes=sum(int(x['periods_late'])>0 for x in refresh),
             late_ticks=str(dict(late)),quotas='|'.join(quotas),kv=mid(paired,'event'),
             **{x:mid(paired,x) for x in ('joined','reader','action','old_action','wake')},max_wall=w['wall_max']))
    save('lifecycle',lifecycle)
    save('chain',chain)
    save('windows',windows)
    groups = []
    for (p,plan,q),g in sorted(grouping(windows,'budget_ms','plan','quotas').items()):
        groups.append(dict(budget_ms=p,plan=plan,quotas=q,windows=len(g),
                **{k:sum(r[k] for r in g) for k in ('periods','joint_late','expert_late','late_refreshes')},
                **{k:mid(g,k) for k in ('kv','joined','reader','action','old_action','wake')},
                wall_max_ms=max(r['max_wall'] for r in g)))
    save('groups',groups)


def calibration():
    phases = read(S/'out/phases.csv')
    e = read(R/'20261215-step51-serial-baseline/out/e1_step4.csv')
    details = []
    for (run,),g in grouping(e,'calibration').items():
        if not run.startswith('Light'):
            continue
        for (work,),b in grouping(g,'unit').items():
            assert len({(x['S0_err'],x['S1_err']) for x in b})==1
            details.append(dict(run=run,work=work,**{k:abs(float(b[0][k+'_err'])) for k in ['S0','S1']}))
    save('serial',details)
    save('calibration',[dict(scheme=s,n=len(b),fit_units=b[0]['units'],measured=b[0]['cells_launched'],
             sum_walls_s=mid(b,'sum_walls'),span_s=mid(b,'span')) for (s,),b in grouping(phases,'scheme').items()])
    budget = []
    for p in (180,160,162):
        for rep in (1,2,3):
            for mode in ('F','SEL-2'):
                folder = (R/'20261213-m3-select'/f'plan-{mode}-P{p}-r{rep}' if p==180 else
                          R/'20261214-budget-expand'/f'exp-{mode}-D{p}-x250-r{rep}')
                ticks = read(folder/f'periods_P{p}.csv')
                sums = [sum(float(t['period_response_wall_ms']) for t in g) for g in grouping(ticks,'refresh').values()]
                budget.append(dict(period=p,repeat=rep,mode=mode,ticks=len(ticks),
                    joint_late=sum(t['on_time']=='False' for t in ticks),
                    expert_late=sum(t['expert_on_time']=='False' for t in ticks),cumulative=med(sums)))
    save('budget',budget)
    save('paired',[dict(period=p,repeat=i,**{k:f[k]-sel[k] for k in ('joint_late','expert_late','cumulative')})
         for (p,i),(f,sel) in grouping(budget,'period','repeat').items()])


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    stage4()
    baseline()
    static()
    calibration()
    inputs.add(Path(__file__).resolve())
    (OUT/'inputs.sha256').write_text(''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p)+'\n' for p in sorted(inputs)))

