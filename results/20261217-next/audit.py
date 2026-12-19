"""Read-only retrospective audit plus synthetic trace screening using Step 6.2 code."""
import sys, csv, json
from collections import Counter,defaultdict
from pathlib import Path
here=Path(__file__).resolve().parent
root=Path(sys.argv[1] if len(sys.argv)>1 else '/Users/moblumen/Desktop/CoOverlap2/results')
r1=root/'20261216-step62-online'
r2=root/'20261217-step62-r2'
sys.path[:0]=[str(r2/'code/pi05'),str(r2/'codex')]
import online_policy as op, decisions
def write(name, data):
    with (here/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)
file=r2/'online_table.json'
assert file.read_bytes()==(r1/file.name).read_bytes()
full=op.Policy(file)
base=op.Policy(file)
allowed={eid for eid in base.table['allowed']['menu'] if base.edges[eid].q in (2,8)}
def compile_menu(ids):
    t=decisions.compile_table(180,'guard',3,None,0,ids)
    return {i:[[hi,st,p[0].id if p else None,[e.id for e in p]] for hi,st,p in rows] for i,rows in t.items()}
assert compile_menu(set(full.table['allowed']['menu']))==full.tables['menu']
base.tables['menu']=compile_menu(allowed)
base.menu=[2]
def decision(policy,i,d):
    ans=policy.decide('full',i,d)
    edge=ans['edge']
    return edge.id if edge else '',ans['status']
summary=[]
for directory in (r1,r2):
    with (directory/'on_windows_frozen.csv').open() as f:
        windows=[row[0] for row in csv.reader(f) if row[0].startswith('s62-full-')]
    for name in windows:
        p=directory/name/'periods_P180.csv'
        assert (directory/(name+'.passed')).exists()
        with p.open() as f: rows=list(csv.DictReader(f))
        c=Counter()
        for r in rows:
            i,d=int(r['prefix']),float(r['d_ms'])
            assert decision(full,i,d)==(r['edge'],r['status'])
            c['different']+=decision(base,i,d)!=decision(full,i,d)
            c['pauses']+=int(r['pause'])
            if r['edge']:c['q'+r['vlm_tpcs']]+=1
            c['expert_late']+=float(r['expert_response_ms'])>180
            c['joint_late']+=float(r['period_response_wall_ms'])>180
        summary.append(dict(window=p.parent.name,refreshes=len(set(r['refresh'] for r in rows)),ticks=len(rows),**{k:c[k] for k in ('q1','q2','q8','pauses','different','expert_late','joint_late')}))
assert len(summary)==17 and sum(r['ticks'] for r in summary)==19252
write('observed.csv',summary)
print(len(summary),{k:sum(r[k] for r in summary) for k in list(summary[0])[1:]})
def replay(policy,ds):
    i=0; seq=[]; slack=[]
    for tick in range(12):
        d=ds.get(tick+1,0)
        eid,status=decision(policy,i,d)
        if not eid:
            assert status=='DEFER_ONE_TICK'
            seq.append('pause');continue
        e=policy.edges[eid]
        assert e.i==i and policy.admitted(e,d)
        seq.append(f'{e.label}@{e.q}')
        slack.append(policy.slack(e,d))
        i=e.j
        if i==19:return len(seq),' | '.join(seq),round(min(slack),3)
    raise ValueError(ds)
screen=[]
for ticks in [(1,),(2,),(2,3)]:
    for d in range(0,31):
        a,b=[replay(policy,dict.fromkeys(ticks,d)) for policy in (base,full)]
        screen.append(dict(ticks='+'.join(map(str,ticks)),delay_ms=d,base_k=a[0],full_k=b[0],base_path=a[1],full_path=b[1],base_run_min_slack=a[2],full_run_min_slack=b[2]))
        if a[0]!=b[0] or d in (8,20):print(ticks,d,a,b)
write('screen.csv',screen)

# Max PG count on a pure PG tick, independent of how the online scheduler picks a suffix.
capacity=[]
for d in range(31):
    for name,qs in [('base',(2,8)),('full',(1,2,8))]:
        opts=[e for e in full.edges.values() if e.i==3 and e.q in qs and full.admitted(e,d)]
        capacity.append(dict(delay=d,policy=name,max_pg=max((e.layers for e in opts),default=0),
                             per_q=' '.join(str(q)+'='+str(max((e.layers for e in opts if e.q==q),default=0)) for q in qs)))
write('capacity.csv',capacity)
