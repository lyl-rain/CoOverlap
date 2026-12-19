"""Prepare data only. There is no launcher or transfer operation."""
from pathlib import Path
from recompute import R, S, B, HERE, OUT, inputs, save, design, med, read, a, m
from candidate_generator import Candidate, FIXED, SERIAL, board_evidence
from candidate_evaluator import load_model, load_overheads, Evaluator
import hashlib, sys, json, re
from datetime import datetime
sys.path.insert(0,str(HERE/'executor/results/20261216-step62-online'))
import on, on_tables as tab

def draft():
    m.calib.load_protocol()
    m.calib.load_train()
    models = {}
    for scheme,src in json.loads((S/'PROTOCOL_FROZEN.json').read_text())['schemes'].items():
        info = m.calib.fit_config(dict(S=src['solo_quotas'],P=src['pair_quotas'],B=src['pg_blocks']))
        for fam in m.FAMS:
            models[scheme+'/'+fam]=(info,fam)
    def dt(front,tail,q):
        x=a.predict(m,*models['Full-72/abs'],[('pg',front),('pg',tail)],q,'fixed')
        return x['front_end']-x['te']
    cells,slots,pool=design.generate(R,dt)
    save('C4_slots',slots)
    save('C4_pool',pool)
    save('C1_C4',cells)
    evidence=board_evidence(R)
    forecasts=[]
    for c in cells:
        _,parts,sig,q,*_=design.key(dict(c,mode=c['modes'].split(',')[0]))
        if sig:
            assert (0,sum(parts)+1,parts,q,SERIAL if q==8 else FIXED) not in evidence
        seg=([('sig',1)] if sig else [])+[('pg',v) for v in parts]
        for name,params in models.items():
            for mode in c['modes'].split(','):
                pred=a.predict(m,*params,seg,q,mode)
                delta = pred['front_end']-pred['te'] if not sig else None
                forecasts.append(dict(cell=c['name'],mode=mode,model=name,te=pred['te'],tv=pred['tv'],
                    joint=pred['joint'],delta=delta,guarded_return=delta>2 if mode=='return' else ''))
    save('C1_C4_predictions',forecasts)

    planner=Evaluator(*load_model(R),load_overheads(R)[0])
    arms=[]
    for name,q,widths,takes in [('serial',8,[4,4,4,4,2],[1]*6),('fixed',2,[2,6,6,4],[2,1,1,1])]:
        labels=['siglip']+['pg'+str(i) for i in range(len(widths))]
        save('C2_'+name,[dict(block=b,execution='serial' if q==8 else 'co-run',vlm_tpcs=q,expert_tpcs=8 if q==8 else 8-q)
                         for b in labels])
        seq = ([()] + [(n,) for n in widths]) if q==8 else [(n,) for n in widths]
        start=0
        for idx,parts in enumerate(seq):
            end=max(1,start)+sum(parts)
            t=planner.evaluate(Candidate(start,end,parts,q,SERIAL if q==8 else FIXED))
            arms.append(dict(arm=name,tick=idx+1,split=','.join(map(str,widths)),takes=','.join(map(str,takes)),
                lead_in=2*len(seq),refreshes=250,P=180,expert_ms=t.pred_expert,joint_ms=t.pred_joint,
                vlm_event_obs_ms=t.pred_publish,raw_slack_ms=180-t.pred_joint))
            start=end
        assert start==19
    save('C2',arms)
    paths=[]
    for period,loss,append in [(180,5,'none'),(180,10,'none'),(190,0,'R2'),(200,0,'R3'),(240,0,'R2')]:
        tab.PERIOD=period
        table,qa,ma=tab.build((1,2))
        pol=on.online_policy.Policy(table)
        pred=on.simulate(pol,'full',loss,append=append)
        path=OUT/f'C3_table_{period}.json'
        path.write_text(json.dumps(table,sort_keys=True))
        paths.append(dict(id=f'C3-P{period}-x{loss}',budget=period,loss=loss,policy='full',append=append,
            lead_in=8,refreshes=12,alternating_inputs=True,release='after',pred_k=pred['k'],
            trajectory=' | '.join((r['edge'] or r['status'])+' +'+str(r['appended']) for r in pred['periods']),
            table=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    save('C3',paths)
    times=[]
    for folder in sorted({x['window'] for x in read(S/'cells.csv')}):
        record=json.loads((S/'board'/folder/'timing.json').read_text())
        assert record['exit']==0
        times.append(dict(name=folder,kind='pair' if folder.startswith('S') else 'single',seconds=record['wall_s']))
    log=(B/'driver.log').read_text()
    starts={}
    attempts={}
    for line in log.splitlines():
        when=re.search(r'2026-12-16 \d\d:\d\d:\d\d',line)
        if not when: continue
        stamp=datetime.fromisoformat(when[0])
        begin=re.match('before (s61-[^,]+), attempt',line)
        end=re.match('(s61-[^:]+): exit 0 at',line)
        if begin: starts[begin[1]]=stamp
        if end and end[1] in starts and '180-' in end[1]:
            attempts[end[1]]=(stamp-starts[end[1]]).total_seconds()
    for name,seconds in attempts.items():
        (B/(name+'.passed')).read_bytes()
        times.append(dict(name=name,kind='static_attempt',seconds=seconds))
    save('board_time',times)
    for kind in ('single','pair','static_attempt'):
        z=[x['seconds'] for x in times if x['kind']==kind]
        print(kind,len(z),min(z),med(z),max(z))
    inputs.add(Path(__file__).resolve())
    (OUT/'planning_inputs.sha256').write_text(''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p)+'\n' for p in sorted(inputs)))

if __name__=='__main__':
    draft()

