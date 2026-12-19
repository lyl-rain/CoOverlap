#!/usr/bin/env python3
"""Run a command, prefix every output line with the wall-clock, and write the start and the end to timing.json.
usage: stamp.py <out-dir> <stamp-log> <command...>
The command's own output is not changed; this only reads its lines and stamps them (Step 4: initialisation / capture /
measurement phases of a calibration window are read off the tool's marker lines afterwards)."""
import json
import os
import subprocess
import sys
import time

out_dir, log, cmd = sys.argv[1], sys.argv[2], sys.argv[3:]
t0 = time.time()
with open(log, "a") as f:
    f.write(f"{t0:.3f} START {' '.join(cmd)}\n")
    f.flush()
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                         env={**os.environ, "PYTHONUNBUFFERED": "1"})
    for line in p.stdout:
        f.write(f"{time.time():.3f} {line}")
        f.flush()
    rc = p.wait()
    t1 = time.time()
    f.write(f"{t1:.3f} END exit {rc}\n")
with open(os.path.join(out_dir, "timing.json"), "w") as f:
    json.dump({"start": t0, "end": t1, "wall_s": t1 - t0, "exit": rc, "cmd": cmd}, f, indent=1)
sys.exit(rc)
