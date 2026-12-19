#!/usr/bin/env python3
"""The dry run's window (results/20261218-step73-acceptance): what a smoke of Step 7.3 writes, made on the fake GPU — the real
executor's main() through acc_run.py as tests/test_step73_acc.py runs it (the graphs of quotas 1–7, the wrapper's capture log,
its comparisons and its lookup timings) — so that dryrun_acc.sh's stub of acc_run.py can put a window where the driver says and
the driver's own check (acc.py) reads a full window back. Nothing here touches a GPU, the model or the clock lock.

Usage: acc_fixture.py <replay_run.py: the REAL source> <the batch folder (its acc.py, tables)> <window> <out folder> <refreshes> [--fault proof]
    --fault proof   the window's proof altered (a sub-block's graph of quota 5 seen outside its SMs): its check must refuse it"""
import json
import pathlib
import shutil
import sys

FAULT = "--fault" in sys.argv[1:]
argv = [a for a in sys.argv[1:] if a not in ("--fault", "proof")]
source, batch, window, out, refreshes = pathlib.Path(argv[0]).resolve(), pathlib.Path(argv[1]).resolve(), argv[2], pathlib.Path(argv[3]), int(argv[4])
sys.argv = ["test_step73_acc.py", str(source), str(batch)]     # as the test reads its paths at import
sys.path.insert(0, str(source.parent.parent / "tests"))     # the tree's tests/: test_step73_acc.py and the fake GPU
import test_step73_acc as T  # noqa: E402

T.gpu.classes_from(T.REPLAY.read_text())
ns = T.load()
T.reset()
T.acc_run.install(ns)
T.capture_like_the_constructor(ns, list(T.gpu.NAMES))
folder, printed = T.run_window(ns, window, refreshes)
out.mkdir(parents=True, exist_ok=True)
for f in folder.iterdir():
    shutil.copyfile(f, out / f.name)
if FAULT:
    path = out / "summary_replay.json"
    doc = json.loads(path.read_text())
    doc["environment"]["co_run"]["proof"]["sides"]["5"]["sms"]["pg3"] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 20]
    path.write_text(json.dumps(doc))
print(printed)
