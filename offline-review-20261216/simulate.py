"""Exercise draft launch paths using virtual events. Never connects to the board."""
from pathlib import Path
import ast,csv,json,statistics,sys,tempfile,time,hashlib
from unittest.mock import patch

here = Path(__file__).resolve().parent
data = here/'tables'
root = here/'executor'
sys.path[:0] = [str(root/'results/20261216-step62-online'),str(root/'tests')]
import on, on_fixture as fx, online_fake as fake

def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))

def dry_runs():
    replay=(root/'pi05/replay_run.py').read_text()
    ns = dict(pathlib=__import__('pathlib'),csv=csv)
    tree=ast.parse(replay)
    for node in tree.body:
        if ((isinstance(node,ast.FunctionDef) and node.name=='read_plan') or
                (isinstance(node,ast.Assign) and getattr(node.targets[0],'id','') in ('PLAN_COLUMNS','TPCS'))):
            exec(ast.get_source_segment(replay,node),ns)
    ns['TPCS']=8
    for arm in ('serial','fixed'):
        plan=ns['read_plan'](data/f'C2_{arm}.csv')
        cfg=next(x for x in read(data/'C2.csv') if x['arm']==arm)
        assert sum(map(int,cfg['takes'].split(',')))==len(plan)
        assert sum(map(int,cfg['split'].split(',')))==18
        print('C2 read_plan',arm,plan)
    for draft in read(data/'C3.csv'):
        w=dict(window=draft['id'],budget_ms=draft['budget'],loss_ms=draft['loss'],**{k:draft[k] for k in
             ('policy','append','release','alternating_inputs','refreshes','lead_in')})
        with tempfile.TemporaryDirectory() as tmp:
            temp=Path(tmp)
            payload=(data/draft['table']).read_bytes()
            assert hashlib.sha256(payload).hexdigest()==draft['sha256']
            (temp/'online_table.json').write_bytes(payload)
            with patch.object(on,'TABLES',[temp,*on.TABLES]),patch.object(on,'window',return_value=w):
                folder=temp/'fake'
                assert '--alternating-inputs' in on.arguments(w['window'])
                fx.write(folder,w['window'],refreshes=int(w['refreshes']))
                _,failed,stats=on.check(folder,w['window'])
                assert not failed,failed
                rows=read(folder/f"periods_P{draft['budget']}.csv")
                refresh=read(folder/f"refreshes_P{draft['budget']}.csv")
                assert [x['input'] for x in refresh]==list('AB'*6)
                append=[x for x in rows if x['appended']]
                end=sum(x['appended'].endswith('pg17') for x in append)
                pause=sum(x['pause']=='1' for x in rows)
                reduced=sum(x['tick']=='1' and x['blocks']=='siglip+pg0' for x in rows)
                print(w['window'],'refreshes',len(refresh),'paired',sum(not x['reader_censored']=='True' for x in refresh),
                      'k',stats['k'],'reduced',reduced,'pause',pause,'appends',len(append),'end',end)
                if draft['loss']=='5': assert reduced
                if draft['loss']=='10': assert pause
                if w['append']!='none': assert append
                if draft['budget']=='240': assert end

def bench():
    # Clock and serialization are excluded from the fake replay, so time the incremental operations directly.
    import online_policy
    ns={}
    tree=ast.parse(fx.REPLAY.read_text())
    for node in tree.body:
        if isinstance(node,ast.FunctionDef) and node.name in ('observe_swap','observe_reader'):
            exec(compile(ast.Module(body=[node],type_ignores=[]),'replay_run.py','exec'),ns)
    swap,reader=ns['observe_swap'],ns['observe_reader']
    lc=dict(published=0)
    rec=dict(refresh=1,build_version=0,t_publish_ms=0,ready_wall_ms=0)
    m=dict(reader_version=0)
    t=dict(period=1,release_ms=180)
    prev=dict(period=0,release_ms=0,period_response_wall_ms=170.)
    clock=time.perf_counter_ns
    for k in (4,6):
        samples=[]
        for repeat in range(17):
            begin=clock()
            for i in range(10000):
                base=clock()
                lc['swap_ns']=clock()
                swap(rec,lc,base)
                for j in range(k):
                    m['bind_ns']=clock()
                    m['launch']=clock()
                    online_policy.backlog(prev,t,180.)
                    if j==0:
                        reader(rec,m,1,base,1,160.)
            samples.append((clock()-begin)/10000/k/1000)
        print('CPU instrumentation incl. harness/backlog, us/tick, k',k,'median',round(statistics.median(samples),3),
              'min',round(min(samples),3),'max',round(max(samples),3),'17 batches of 10000 refreshes')

if __name__=='__main__':
    dry_runs()
    bench()

