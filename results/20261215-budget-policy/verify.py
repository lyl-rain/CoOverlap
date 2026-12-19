"""Cross-check Step 5.3, exercise real-valued budgets, event options and replay exports."""
from schedule import *
import tempfile


def verify():
    with (HERE.parent/'20261215-step53-model-planner'/'budget_scan.csv').open() as f:
        scans = [r for r in csv.DictReader(f) if r['scope']=='all' and r['strategy']=='A3']
    assert len(scans)==71
    for r in scans:
        p=plan(float(r['budget_ms']),'paper')
        assert bool(p)==(r['feasible']=='True')
        if p:
            assert [x.id for x in p.edges]==json.loads(r['candidate_ids']), r['budget_ms']
            assert abs(p.publish-float(r['publish_ms']))<1e-7
    for pr in PROFILES:
        prev=math.inf
        for b in [100,150,162.86,171.55,174.925,178.178,180,183.17,190,191.91,191.92,200,214.4,215,220,270,420]:
            x=details(b,pr)
            if x['status']!='RUN':
                assert prev==math.inf
                continue
            assert x['k']<=prev
            prev=x['k']
            assert x['cycles'][0]['work'].startswith('SigLIP')
            pos=0
            for a in x['cycles']:
                assert a['pg_start']==pos and a['slack_ms']>=-EPS
                pos=a['pg_end_exclusive']
                assert a['expert_ms']<=b+EPS and a['joint_ms']+3<=b+EPS
                assert a['known'] or pr!='known'
            assert pos==18
    assert details(180)['k']==4 and details(190)['k']==4 and details(192)['k']==3
    assert details(140)['status']=='EXPERT_AT_RISK'
    assert details(160)['status']=='NO_REFRESH_PATH'
    assert details(180,'known',3,6)['status']=='DEFER_ONE_TICK'
    assert details(180,'known',19)['status']=='COMPLETE'
    assert plan(180,allowed=set()) is None
    assert plan(180,deadline=130) is None
    assert plan(180,expert_margin=0,deadline=181)
    for val in (0,-1,math.nan,math.inf):
        try: plan(val)
        except ValueError: pass
        else: raise AssertionError(val)
    # Remaining seven layers. One full-GPU layer now avoids a second future cycle.
    assert bonus(180,12,166,True,True,[13],1)==1
    for done,front,elapsed,ends in [(False,True,166,[13]),(True,False,166,[13]),(True,True,167,[13]),(True,True,166,[])]:
        assert not bonus(180,12,elapsed,done,front,ends,1)
    for pr in PROFILES:
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/'plan.csv'
            r=details(180,pr)
            export_replay(r,out)
            with out.open() as f:
                assert [a['block'] for a in csv.DictReader(f)]==['siglip','pg0','pg1','pg2','pg3']
    from decisions import compile_table, lookup
    for pr in PROFILES:
        for b in (130,160,169.5,180,183.37,192,220,350):
            table=compile_table(b,pr)
            for i,bins in table.items():
                for limit,state,edges in bins:
                    if edges:
                        assert edges[0].i==i and edges[-1].j==END and edges[0].joint+3+limit<=b+1e-8
                    if math.isfinite(limit):
                        assert lookup(table,i,max(0,limit))[0]==state
                        assert lookup(table,i,limit+.0001)[1]!=edges or not edges
    print('PASS: 24 tables, 19 prefixes each')
    print('PASS: 71 A3 budgets, coverage, position, deadlines, suffixes, event and replay checks')


def examples():
    rows=[]
    for pr in PROFILES:
        for b in [160,170,172,175,178.2,180,183.75,185,190,191.9,192,195,200,210,214.3,215,220]:
            x=details(b,pr)
            rows.append({**{k:x.get(k) for k in ('profile','period_ms','status','k','observation_ms','earliest_next_release_ms','min_slack_ms','extrapolated')},
                        'work':'|'.join(a['work'] for a in x['cycles']),
                        'VLM_TPC':'|'.join('serial' if a['serial'] else str(a['vlm_tpc']) for a in x['cycles'])})
    with (HERE/'comparison.csv').open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


if __name__=='__main__':
    verify()
    examples()
