#!/usr/bin/env python3
"""The return-pair table (results/20261214-return-pair/return_pair_table.py) on a fixture CSV: the per-config
figures, the case A/B split of E4 with the witnesses' SMs, the four ablations, the per-run lines; a CSV with a
fault (a config missing) is named, not crashed on.

Usage: test_return_pair_table.py"""
import importlib.util
import pathlib
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
SCRIPT = ROOT / "results" / "20261214-return-pair" / "return_pair_table.py"
failures = []


def want(condition, message):
    print(("  ok   " if condition else "  FAIL ") + message)
    if not condition:
        failures.append(message)


def write(folder, rows, name="return_pairs.csv"):
    folder.mkdir(parents=True, exist_ok=True)
    marks = ["config", "iteration", "mode", "launch", "blocks", "quota", "expert_done_ms", "block6_done_ms",
             "tail_start_ms", "tail_done_ms", "joint_done_ms", "dt_ms", "returned", "restricted",
             "return_latency_ms"]
    with open(folder / name, "w", newline="") as f:
        writer = __import__("csv").DictWriter(f, fieldnames=marks + ["tail_sms", "block_sms", "expert_sms"])
        writer.writeheader()
        writer.writerows(rows)


def run(folder):
    return subprocess.run([sys.executable, str(SCRIPT), str(folder)], capture_output=True, text=True)


# a fixture batch: medians chosen so every ablation lands on a distinct round number. The rows' joint values
# oscillate ±0.4 around their config's median, so the medians are exact.
plan = {  # config: (median joint, expert, block6, tail_start, tail_done, dt = block6 − expert)
    "E0": (190.0, 170.0, 185.0, "", 190.0),
    "E1": (196.0, 170.0, 196.0, "", 196.0),          # the 7-layer reference
    "E2": (197.0, 170.0, 196.5, 196.5, 197.0),        # split: +1 over E1
    "E3": (198.0, 170.0, 196.5, 196.6, 198.0),        # stepwise: +1 over E2
    "E4": (182.0, 170.0, 196.5, 170.2, 182.0),        # return: −16 over E3, net −14 over E1
}
rows = []
for config, (joint, expert, block6, tstart, tdone) in plan.items():
    for i in range(5):
        wobble = (0.4, -0.4, 0.2, -0.2, 0.0)[i]
        returned = "True" if config == "E4" and i < 3 else ("False" if config == "E4" else "")
        dt = round(block6 - expert + wobble, 3)
        rows.append({"config": config, "iteration": i, "mode": "return" if config == "E4" else "fixed",
                     "launch": "stepwise" if config in ("E3", "E4") else "pipeline",
                     "blocks": "pg1+pg2" if config in ("E2", "E3", "E4") else "pg1", "quota": 2,
                     "expert_done_ms": expert + wobble, "block6_done_ms": block6 + wobble,
                     "tail_start_ms": (tstart + wobble) if tstart else "", "tail_done_ms": tdone + wobble,
                     "joint_done_ms": joint + wobble, "dt_ms": dt, "returned": returned,
                     "restricted": "11" if config == "E4" and returned == "False" else ("10" if config == "E4" else "1"),
                     "return_latency_ms": "", "tail_sms": "0 1 2 3" if returned == "False" else "0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15",
                     "block_sms": "0 1 2 3", "expert_sms": " ".join(map(str, range(4, 16)))})

with tempfile.TemporaryDirectory() as scratch:
    folder = pathlib.Path(scratch) / "run"
    write(folder, rows)
    first = run(folder)
    lines = first.stdout.splitlines()
    want(first.returncode == 0 and "missing configurations: none" in first.stdout, "the table runs over the fixture CSV"
         + ("" if first.returncode == 0 else " — " + (first.stdout + first.stderr)[-300:]))
    med_line = next(x for x in lines if x.startswith("E4"))
    want(med_line.split()[2:5] == ["182.00", "182.36", "182.39"], f"section 1: E4's joint p50/p95/p99 ({med_line.split()[2:5]})")
    want("Δt>0" in first.stdout and any(x.startswith("E1") and x.split()[-1] == "5/5" for x in lines),
         "section 1: each config's Δt median and its positive count (the fixture's block6 is after the Expert)")
    a = next(x for x in lines if "returned" in x and "5/5" not in x and "3/5" in x)
    want("returned 3/5" in first.stdout and "not returned 2/5" in first.stdout, "section 2: the case A/B split (3 returned, 2 not)")
    want(any("16 SMs" in x or "0 1 2 3 4" in x for x in lines if "尾块实际 SM" in x),
         "section 2: the tail's SMs as the witness saw them, per case")
    want(any("block6 的 SM" in x and "0 1 2 3" in x for x in lines), "section 2: block6's and the Expert's SM strings")
    ab = [x for x in lines if " = T_E" in x]
    want(len(ab) == 4, "section 3: the four ablations")
    want("= +1.00" in ab[0] and "切分开销" in ab[0], f"H_split = E2 − E1 = +1.00 ({ab[0][:60]}...)")
    want("= +1.00" in ab[1] and "逐块提交" in ab[1], "H_stepwise = E3 − E2 = +1.00")
    want("= +16.00" in ab[2] and "资源归还" in ab[2], "G_return = E3 − E4 = +16.00")
    want("= +14.00" in ab[3] and "最终净收益" in ab[3], "G_net = E1 − E4 = +14.00")
    after = lines[lines.index(next(x for x in lines if "4. 每次运行" in x)):]
    n_rows = sum(1 for x in after if x.lstrip().startswith(("E0", "E1", "E2", "E3", "E4")))
    want(n_rows == 25, f"section 4: one line a measured run ({n_rows})")
    (folder / "return_pairs.csv").write_text("config\nE0\n")   # a header that is not the runner's
    second = run(folder)
    want(second.returncode != 0 and "header is not the runner's" in second.stderr,
         "a CSV whose header is not the runner's is refused with a clear message")

print("all checks passed" if not failures else f"{len(failures)} FAILED:\n  " + "\n  ".join(failures))
sys.exit(1 if failures else 0)
