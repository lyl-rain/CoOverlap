"""Supplementary virtual clock experiments. Changes only the random inputs, in memory."""
import csv,sys,hashlib,statistics as st
from pathlib import Path
here=Path(__file__).resolve().parent
root=Path(sys.argv[1] if len(sys.argv)>1 else '/Users/moblumen/Desktop/CoOverlap2/results/20261217-step65-random')
sys.path[:0]=[str(root/'code/tests'),str(root)]
import on,make_sequences as ms
on.online_fake=sys.modules['online_fake']
ref={x['window']:x for x in csv.DictReader((root/'on_results_a1.csv').open())}
def one(env,label,values,seqseed):
    name=f's65-{env}-{label}-r1'
    w=on.window(name)
    pk=on.online_fake.World(on.REPLAY).run(on.policy(name),w['policy'],0.,refreshes=250,lead_in=8,jitter=0.,append=w['append'],append_overhead=float(w['overhead']),release_every=None,refresh_release=w['release'],loss_sequence={'values':values,'sha256':hashlib.sha256(repr(values).encode()).hexdigest(),'name':'synthetic'})[1:5]
    p,l,r,u=pk
    assert len(r)+len(u)==250
    a=[x['t_action_ms'] for x in r if x['t_action_ms'] not in (None,'')]
    v=[x['t_publish_ms'] for x in r]
    ok=sum(int(x['k'])<=5 and not int(x['periods_late']) for x in r)
    return dict(n=len(r),periods=len(p),good=ok,rate=100*ok/250,kv=st.median(v),action=st.median(a),mean_action=st.mean(a),mean_k=st.mean([x['k'] for x in r]))
base=ms.SEED
rows=[]
for env in ['L3','L2']:
    for idx in range(33):
        ms.SEED=base if not idx else 650000+idx*10
        v=ms.make(env)
        seed=ms.SEED+int(env[1])
        result={}
        for label in ('FullQ2','Full'):
            name=f's65-{env}-{label}-r1'
            got=one(env,label,v,seed)
            if not idx:
                assert v==on.sequence_values(name)
                for key,col in [('kv','exp_kv_p50_ms'),('action','exp_action_p50_ms')]:
                    assert abs(got[key]-float(ref[name][col]))<.006
                assert abs(got['good']*100/got['n']-float(ref[name]['exp_within_five_pct']))<.006
            result[label]=got
        rows.append(dict(env=env,seed=seed,original=idx==0,**{l+'_'+k:x for l,r in result.items() for k,x in r.items()},**{'delta_'+k:result['Full'][k]-result['FullQ2'][k] for k in result['Full']}))
    print(env,'done',flush=True)
with (here/'seeds.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]); w.writeheader();w.writerows(rows)
for env in ('L2','L3'):
    for k in ('rate','kv','action','mean_action','periods'):
        a=[x['delta_'+k] for x in rows if x['env']==env and not x['original']]
        print(env,k,'min med max mean, pos neg',min(a),st.median(a),max(a),st.mean(a),sum(x>0 for x in a),sum(x<0 for x in a))
