#!/usr/bin/env python3
"""Builds a synthetic board tree in rehearse/board from the frozen predictions and the 2026-12-13 calibration rows, in the
formats pair_run.py, layout_run.py and stamp.py write, so that every branch of compare.py can be run before the real
windows are here:
    python3 -B rehearse_compare.py  &&  python3 -B compare.py --rehearse
The synthetic numbers are NOT measurements: each is a prediction (Full-72 / M1a-abs, or the 2026-12-13 cell) times a
small deterministic perturbation, with a few deliberate departures so that a miss, a wrong deadline call, a wrong trigger
and a wrong return occur and are printed. The rehearsal report goes to rehearse/compare_report.txt and rehearse/out/.
"""
import csv
import hashlib
import json
import pathlib
import shutil
import sys

sys.dont_write_bytecode = True
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "20261215-calibration-cost"))
import calib  # noqa: E402

calib.load_protocol()
calib.load_train()
B = HERE / "rehearse" / "board"
if B.exists():
    shutil.rmtree(B)
(B / "rehearse").mkdir(parents=True)
P = {(r["cell"], r["scheme"], r["model"]): r for r in csv.DictReader((HERE / "predictions_frozen.csv").open())}
cells = list(csv.DictReader((HERE / "cells.csv").open()))
windows = [l.split("\t") for l in (HERE / "windows.txt").read_text().splitlines() if l.strip()]
SOLO = {(r["w"], r["q"]): r["unit"] for r in calib.SOLO if r["role"] == "train"}
PAIR = {(r["block"], r["q"]): r for r in calib.PAIR}
K8 = [3, 2, 3, 2, 3, 2, 3]
MARKS = ("expert_done_ms", "vlm_done_ms", "makespan_ms", "vlm_after_expert_ms", "vlm_gap_ms")
T0 = 1797309000.0
clock = [T0]


def u(key):
    """A deterministic number in [-0.5, 0.5]."""
    return int(hashlib.md5(key.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF - 0.5


def dev(key, amp=0.03):
    return 1.0 + amp * u(key)


# deliberate departures (the measured value against the prediction)
DEPART = {"D-8L_q2": 0.94,          # the measured best quota of 8L becomes 2, not the predicted 3
          "D-6L_serial": 1.045,     # the serial of 6L measured over 200 ms: a wrong, optimistic deadline call
          "S2-fixed": 0.97, "S2-return": 0.97,   # S2 (a near tie predicted +15 ms): the front block ends first in fact
          "T3_q4": 1.085, "T6_q1": 0.93, "T9_q3": 1.06, "D-sig3_serial": 1.05, "D-7L_q1": 0.95}


def stamp(name, phases, kind, n_graphs, iters, quota_list):
    """A stamp log in stamp.py's format: START, 'loaded', the capture line, (pair) the witness line, the summary line, END."""
    t = clock[0]
    init, capture, witness, measure, teardown = phases
    lines = [(t, f"START /home/lyl/jetson-torch-env/bin/python /home/lyl/CoOverlap/results/20261215-step4-prospective/code/pi05/{kind} --checkpoint C")]
    lines.append((t + 2.0, "/home/lyl/jetson-torch-env/lib/python3.12/site-packages/torch/cuda/__init__.py:384: UserWarning: Found GPU0 Orin which is of compute capability (CC) 8.7."))
    lines.append((t + init, "loaded; token layout contract: 561 positions computed, 561 live; prompt 49 tokens" + ("; noise (1, 50, 32)" if kind == "layout_run.py" else "")))
    tc = t + init + capture
    if kind == "layout_run.py":
        lines.append((tc, f"[phase] graphs captured; measuring {n_graphs // (len(quota_list) + 1)} block(s) at quotas 8 and {quota_list}"))
        lines.append((tc + measure, f"prompt 49 tokens; {iters} replays per cell, median ms"))
        lines.append((tc + measure, f"wrote /home/lyl/CoOverlap/results/20261215-step4-prospective/{name}/summary_quota.json"))
    else:
        lines.append((tc, "graphs captured; each graph alone ran on these SMs: pg1 full 16 SMs; expert full 16 SMs; pg1 @ [0, 1] [0, 1, 2, 3]; expert @ [0, 1] 12 SMs"))
        lines.append((tc + witness, "one fixed iteration, VLM 2 TPCs, witnesses read after it: Expert done 173.7 ms, sub-blocks ended ['112.5', '192.2'] ms"))
        lines.append((tc + witness + measure, "  iteration 34: siglip fixed/pipeline@1"))
        lines.append((tc + witness + measure, "  execution                                    expert done  vlm done  makespan  vlm after expert  block after the Expert   return latency"))
        lines.append((tc + witness + measure + 2.9, f"Expert unit 10 step(s); VLM quota(s) {quota_list} TPCs (the Expert gets the others); {iters} iterations after 5"))
    te = tc + witness + measure + teardown + (2.9 if kind != "layout_run.py" else 0.0)
    lines.append((te, "END exit 0"))
    (B / f"{name}.stamp.log").write_text("".join(f"{a:.3f} {b}\n" for a, b in lines))
    (B / name / "timing.json").write_text(json.dumps({"start": t, "end": te, "wall_s": te - t, "exit": 0, "cmd": ["python", kind]}, indent=1))
    clock[0] = te + 85.0                                      # the next window: 60 s of quiet board, 20 s, the run


def marks(te, tv, n):
    return {"expert_done_ms": {"n": n, "median": te, "min": te - 0.4, "max": te + 0.5}, "vlm_done_ms": {"n": n, "median": tv, "min": tv - 0.4, "max": tv + 0.6},
            "makespan_ms": {"n": n, "median": max(te, tv), "min": max(te, tv) - 0.4, "max": max(te, tv) + 0.6}}


# ---- the windows
for kind, name, *a in windows:
    (B / name).mkdir()
    rep = name.split("-solo")[0].split("-pair")[0]
    if kind == "cal_solo":
        tpcs = [int(x) for x in a[0].split(",")]
        only = a[1].split(",")
        layers = {"expert": 1, "siglip": 1, "pg0": 3, "pg1": 2, "pg2": 3, "pg3": 2, "pg4": 3}   # the Expert's row is one step
        rows = []
        for b in only:
            for q in [8, *tpcs]:
                med = SOLO[(b, q)] * layers[b] * dev(f"{rep}:{b}:{q}", 0.02)
                rows.append({"block": b, "tpcs": q, "sms": 2 * q, "n": 20, "median": med, "min": med - 0.1, "max": med + 0.1,
                             "seen_sms": " ".join(str(2 * q * i // (2 * q)) for i in range(2 * q))})
        with (B / name / "quota.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        stamp(name, (100.0 if name.endswith("r1-solo") else 17.5, 0.8 * len(rows), 0.0, 0.02 * len(rows) * 25 * 2.2, 1.9), "layout_run.py", len(rows), 20, a[0])
        continue
    groups = a[0].split(";") if kind == "cal_pair" else [a[1]]       # --groups: single-block groups, ';'-separated
    # windows.txt, a cell window: block_layers, group, modes, launch, quota; a calibration pair window: groups, quotas
    tpcs = [int(x) for x in (a[1] if kind == "cal_pair" else a[4]).split(",")]
    modes = ["fixed"] if kind == "cal_pair" else a[2].split(",")
    launch = "pipeline" if kind == "cal_pair" else a[3]
    if "serial" in modes:
        tpcs = [1]
    execs, rows = {}, []
    for g in groups:
        blocks = g.split(",")
        bl = [3, 2, 3, 2, 3, 2, 3] if kind == "cal_pair" else [int(x) for x in a[0].split(",")]
        seg = [("sig", 1) if b == "siglip" else ("pg", {"pg0": 3, "pg1": 2, "pg2": 3, "pg3": 2, "pg4": 3}.get(b, bl[1] if len(blocks) == 1 else 0)) for b in blocks]
        if kind != "cal_pair":
            seg = [("sig", 1) if b == "siglip" else ("pg", l) for b, l in zip(blocks, bl[1:])]
        for mode in modes:
            for q in ([None] if mode == "serial" else tpcs):
                if kind == "cal_pair":
                    pr = PAIR[(g, q)]
                    te, tv = pr["te"] * dev(f"{rep}:{g}:{q}:te", 0.02), pr["tv"] * dev(f"{rep}:{g}:{q}", 0.02)
                    front = tv
                else:
                    cell = next(c for c in cells if c["window"] == name and c["mode"] == mode and (mode == "serial" or int(c["q"]) == q))
                    p = P[(cell["cell"], "Full-72", "M1a-abs")]
                    d = DEPART.get(cell["cell"], 1.0)
                    te, tv = float(p["te"]) * d, float(p["joint"]) * d
                    front = float(p["front_end"]) * d if p["front_end"] else tv
                key = "/".join(x for x in ("+".join(blocks), mode, launch, "online" if mode == "return" else "", f"@{q} TPCs" if q else "") if x)
                execs[key] = {**marks(te, tv, 30), "vlm_after_expert_ms": {"n": 30, "median": tv - te, "min": tv - te - 0.5, "max": tv - te + 0.5},
                              "vlm_gap_ms": {"n": 35, "median": 0.001, "min": 0.0, "max": 0.002}, "return_latency_ms": None, "after_expert_block": {"None": 35},
                              "restricted": {"1" * len(blocks): 30}}
                for i in range(30):                                  # the tool writes its timed rounds only: 30 after 5 warm-ups
                    j = 0.4 * u(f"{key}:{i}")
                    r = {"iteration": i, "vlm_blocks": "+".join(blocks), "mode": mode, "launch": launch, "quota": "" if q is None else q,
                         "return_by": "online" if mode == "return" else "", "expert_done_ms": te + j, "vlm_done_ms": tv + j, "makespan_ms": max(te, tv) + j,
                         "vlm_after_expert_ms": tv - te, "after_expert_block": "", "restricted": "1" * len(blocks) if mode != "serial" else "0",
                         "return_latency_ms": "", "vlm_gap_ms": 0.001, "expert_step_end_ms": " ".join(f"{(te + j) * (k + 1) / 10:.3f}" for k in range(10)),
                         "vlm_block_start_ms": f"0.004 {front * 0.58:.3f}" if len(blocks) > 1 else "0.004",
                         "vlm_block_end_ms": f"{front * 0.58:.3f} {tv + j:.3f}" if len(blocks) > 1 else f"{tv + j:.3f}"}
                    if len(blocks) > 1 and mode == "return" and front > te:
                        r["return_latency_ms"] = f"{0.25 + 0.1 * u(f'{key}:rl:{i}'):.3f}"
                        r["restricted"] = "10"
                        r["vlm_block_start_ms"] = f"0.004 {te + float(r['return_latency_ms']):.3f}"
                    rows.append(r)
    (B / name / "summary_pairs.json").write_text(json.dumps({"executions": execs, "pair": {}, "marks": list(MARKS), "environment": {}}, indent=1))
    with (B / name / "pairs.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    n_it = 3 if name.startswith("smoke") else 35
    stamp(name, (17.5, 7.6 * len(tpcs) * len(groups) / max(1, len(groups)), 0.24, 0.242 * len(execs) * 35, 2.9), "pair_run.py", 3 * len(tpcs) * len(groups), 30, a[1] if kind == "cal_pair" else a[4])
(B / "driver.log").write_text("===== start (rehearsal) =====\n" + "".join(f"{name} passed\n" for _, name, *_a in windows) + "===== finished =====\n")
(HERE / "rehearse" / "README.txt").write_text("NOT MEASUREMENTS. rehearse/board is a synthetic board tree written by rehearse_compare.py from the frozen\n"
                                              "predictions and the 2026-12-13 cells, to run every branch of compare.py before the real windows are here. Nothing in this\n"
                                              "folder is a result of the board; the rehearsal report and its CSVs say REHEARSAL or live under rehearse/.\n")
print(f"rehearse/board: {len(windows)} synthetic windows, {sum(1 for _ in B.rglob('*.json'))} json files; not measurements")
