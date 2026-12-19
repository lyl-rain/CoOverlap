"""Step 6.5 read-only recount of the 24 selected windows."""
import csv,sys,json,statistics as st
from collections import defaultdict
from pathlib import Path
out=Path(__file__).resolve().parent
root=Path(sys.argv[1] if len(sys.argv)>1 else '/Users/moblumen/Desktop/CoOverlap2/results/20261217-step65-random')
def read(p):
    with p.open() as f:return list(csv.DictReader(f))
def late(r):return float(r['period_response_wall_ms'])>180
def elate(r):return float(r['expert_response_ms'])>180
def gaps(x):
    return [y-z for z,y in zip(x,x[1:])]
records=[]
for x in read(root/'on_results_a1.csv'):
    a=x['check']=='PASS(A1)'
    folder=root/(x['window']+('.attempt1' if a else ''))
    p=read(folder/'periods_P180.csv')
    r=read(folder/'refreshes_P180.csv')
    u=read(folder/'incomplete_P180.csv') if (folder/'incomplete_P180.csv').exists() else []
    assert len(r)+len(u)==250 and len(p)==int(x['periods']) and len(u)==int(x['unfinished'])
    by=defaultdict(list)
    seq=[float(line) for line in (root/x['sequence']).read_text().splitlines() if line and not line.startswith('#')]
    for n,row in enumerate(p):
        assert int(row['period'])==n and float(row['seq_ms'])==seq[n+8]
        by[row['refresh']].append(row)
    assert len(by)==250
    for q in r+u:
        group=by[q['refresh']]
        assert len(group)==int(q['k']) and sum(int(z['layers']) for z in group)==int(q['layers'])
    assert all(int(q['layers'])==18 for q in r)
    partial=sum(int(q['layers']) for q in u)
    assert 18*len(r)+partial==json.loads((folder/'summary_replay.json').read_text())['runs']['P=180']['layers_completed']
    def good(q):return int(q['k'])<=5 and not any(late(z) or elate(z) for z in by[q['refresh']])
    ok=sum(map(good,r))
    assert abs(ok*100/len(r)-float(x['within_five_pct']))<.0051
    pub=[180*int(q['release_period'])+float(q['t_publish_ms']) for q in r]
    action=[float(q['t_action_ms']) for q in r if q['t_action_ms']]
    assert abs(st.median(action)-float(x['action_p50_ms']))<.0051
    assert abs(st.median([float(q['t_publish_ms']) for q in r])-float(x['kv_p50_ms']))<.0051
    forced=[q for q in p if q['origin']=='forced']
    def observed(t):return [q for q in r if int(q['ready_period'])<t]
    first=observed(1000)
    timed=[q for q in r if int(q['release_period'])*180+float(q['ready_wall_ms'])<=180000]
    records.append(dict(env=x['env'],label=x['label'],check=x['check'],starts=250,completed=len(r),partial_layers=partial,good=ok,good_pct_starts=ok*.4,good_pct_completed=100*ok/len(r),periods=len(p),expert_late=sum(map(elate,p)),joint_late=sum(map(late,p)),forced=len(forced),forced_late=sum(map(late,forced)),q1=sum(z['vlm_tpcs']=='1' for z in p),kv_gap_max=round(max(gaps(pub)),3),n_action=len(action),action_p50=round(st.median(action),3),action_mean=round(st.mean(action),3),action_p99=x['action_p99_ms'],first1000_done=len(first),first1000_good=sum(map(good,first)),first1000_late=sum(map(late,p[:1000])),first180s_done=len(timed),first180s_good=sum(map(good,timed))))
assert len(records)==24
with (out/'board.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(records[0])); w.writeheader();w.writerows(records)
