"""Create unified diff and digest lists. Source trees stay read-only."""
import ast, difflib, json, hashlib
from pathlib import Path

base = Path(__file__).resolve().parent
src = json.loads((base/'sources.json').read_text())
tree = base/'executor'
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
for name,(p,h) in src.items():
    if digest(Path(p))!=h:
        raise RuntimeError('snapshot changed: '+name)
for inputs in (base/'tables').glob('*.sha256'):
    for line in inputs.read_text().splitlines():
        h,p=line.split('  ',1)
        assert digest(Path(p))==h,p
diff=[]
for f in sorted(tree.rglob('*.py')):
    k=str(f.relative_to(tree))
    if k in src and digest(f)==src[k][1]:
        continue
    a=Path(src[k][0]).read_text() if k in src else ''
    b=f.read_text()
    ast.parse(b)
    if k=='pi05/replay_run.py':
        def waits(text):
            return sorted(ast.unparse(n) for n in ast.walk(ast.parse(text)) if isinstance(n,ast.Call)
                          and isinstance(n.func,ast.Attribute) and n.func.attr in ('synchronize','wait_event','wait_stream'))
        assert waits(a)==waits(b)
        print('GPU wait call sites unchanged:',len(waits(a)))
    diff.extend(difflib.unified_diff(a.splitlines(True),b.splitlines(True),'a/'+k if k in src else '/dev/null','b/'+k))
    print('modified' if a else 'added',k)
(base/'offline.patch').write_text(''.join(diff))
print('Source snapshots verified:',len(src))
files=[p for p in sorted(base.rglob('*')) if p.is_file() and p.name not in ('manifest.sha256','packaging.log')
       and '__pycache__' not in p.parts]
(base/'manifest.sha256').write_text(''.join(digest(p)+'  '+str(p.relative_to(base))+'\n' for p in files))


# Materialize a temporary baseline for a real patch round trip, never the source directories.
import re,subprocess,tempfile,shutil
for p in base.glob('*.md'):
    for link in re.findall(r'\]\(([^)]+)\)',p.read_text()):
        assert (base/link).exists(),link
with tempfile.TemporaryDirectory() as d:
    root=Path(d)
    for k,(source,sha) in src.items():
        if k.endswith('.py'):
            dest=root/k
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(source,dest)
    subprocess.run(['git','apply','--whitespace=error',str(base/'offline.patch')],cwd=root,check=True)
    for f in tree.rglob('*.py'):
        assert f.read_bytes()==(root/f.relative_to(tree)).read_bytes(),f
    print('All patched Python files verified in temporary copy.')
for line in (base/'manifest.sha256').read_text().splitlines():
    h,p=line.split('  ',1)
    assert digest(base/p)==h,p
print('Manifest & report links verified.')

