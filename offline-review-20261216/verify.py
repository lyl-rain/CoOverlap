from pathlib import Path
from csv import DictReader
from math import isclose
import hashlib
base=Path(__file__).resolve().parent
evidence=base.parent/'docs/review-20261216/evidence'
def read(p):
    with p.open() as f:
        return list(DictReader(f))
def equal(a,b):
    try:
        return isclose(float(a),float(b),abs_tol=.000051,rel_tol=0)
    except ValueError:
        return a==b
problems=[]
for file in sorted(evidence.glob('*.csv')):
    observed=read(base/'tables'/file.name)
    ref=read(file)
    cols={'errors':('scheme','model'),'budget':('period','repeat','mode'),'cells':('cell',),
          'groups':('plan','budget_ms')}.get(file.stem,('window',))
    def key(row):
        return tuple(row[k] for k in cols)
    if file.stem=='errors':
        out={}
        for x in observed:
            if x['dataset']!='step4_frozen':
                continue
            r=out.setdefault(key(x),dict(scheme=x['scheme'],model=x['model']))
            scope=x['scope']+('_10' if x['scope']=='dedup_fixed_single_pg' else '')
            r[scope]=x['mape_pct']
            for m in ('worst_ms','worst_cell'):
                r[scope+'_'+m]=x[m]
    else:
        out={key(r):r for r in observed}
    assert len(ref)==len(out) or file.stem=='lifecycle'
    n=0
    for expected in ref:
        row=out[key(expected)]
        for field,v in expected.items():
            z = row["block_layers" if field=="split" else field]
            if field=='previous':
                v=v.split(' ')[0]
            if field=="wall_max_ms": z=round(float(z),3)
            if not equal(z,v):
                problems.append((file.name,key(expected),field,z,v))
            n+=1
    print(file.name,len(ref),n,hashlib.sha256(file.read_bytes()).hexdigest())
assert not problems,(len(problems),problems[:4])
print("All matched")

