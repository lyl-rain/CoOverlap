#!/usr/bin/env python3
"""Step 4 design — the three calibration schemes fixed, the test cells deduplicated against every measurement so far,
the decision candidates, and the predictions of nine models (3 schemes x M1a-tab / -lin / -abs) frozen BEFORE any board
window. The user's Step 4 of 2026-12-15 (4.1 fixed schemes, 4.2 board calibration, 4.3 truly unseen test cells,
4.4 an independent scheduling-decision test).

Run:  python3 -B design.py        -> PROTOCOL_FROZEN.json (+ .sha256), cells.csv, predictions_frozen.csv,
                                   decisions_frozen.csv, windows.txt, design_report.txt; refuses to overwrite a freeze.
Fits: every scheme from the 2026-12-13 training rows through Step 3's calib.fit_config (its own rows only); Full-72 is
checked to be Step 1's frozen model. No held-out file is opened: the measured values quoted for the deduplication are the
ones Step 1's frozen records already published.
"""
import csv
import datetime
import hashlib
import json
import pathlib
import sys

sys.dont_write_bytecode = True
HERE = pathlib.Path(__file__).resolve().parent
CAL = HERE.parent / "20261215-calibration-cost"
sys.path.insert(0, str(CAL))
import calib  # noqa: E402
import fit_and_validate as fv  # noqa: E402
import perf_models as pm  # noqa: E402

calib.load_protocol()
calib.load_train()
sha = lambda p: hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()  # noqa: E731
now = lambda: datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")  # noqa: E731
if (HERE / "PROTOCOL_FROZEN.json").exists():
    raise SystemExit("PROTOCOL_FROZEN.json exists: this design is frozen; a change is a new, declared freeze (move the old files aside first)")

# ---- 4.1 the three schemes, fixed; nine models fitted from the 2026-12-13 training rows
SCHEMES = {"Full-72": ([1, 2, 4, 6, 7, 8], [1, 2, 4, 6, 7], ["pg0", "pg1", "pg2", "pg3", "pg4"]),
           "Light-23": ([1, 2, 4, 6, 7], [1, 4, 6, 7], ["pg0"]),
           "Light-28": ([1, 2, 4, 6, 7, 8], [1, 2, 4, 6, 7], ["pg0"])}
UNITS = {n: (2 + len(B)) * len(S) + (1 + len(B)) * len(P) for n, (S, P, B) in SCHEMES.items()}
assert UNITS == {"Full-72": 72, "Light-23": 23, "Light-28": 28}, UNITS
MODELS = {n: calib.fit_config({"S": S, "P": P, "B": B}) for n, (S, P, B) in SCHEMES.items()}
MODELS["Full-72"] = calib.full_checks(json.loads((calib.PM_DIR / "out/model_params.json").read_text()))   # = Step 1, bit for bit
FAMS = calib.FAMS
K8 = "3,2,3,2,3,2,3"                       # the k = 8 split the calibration cells are defined on
MARGIN = 1.0


def split(start, layers):
    """--block-layers for one PaliGemma block of `layers` layers starting at layer `start`: the blocks before, it, the rest."""
    return f"{start},{layers},{18 - start - layers}"


# ---- 4.3 / 4.4 the cells
# measured before (the inventory of every pairing batch of 2026-12-10..15; Step 1's public values): long PG blocks at
# start layer 2 — V6_L6_q3, V6_L7_q3, V6_L8_q2, V6_L8_q3, V6_L9_q3; PG_6L start 0 at q2; two-segment splits 1+4, 2+3,
# 3+1, 3+2, 4+1 at 1/7 and 6+1 at 2/6; the whole-VLM chain. Nothing else among long blocks, chains of SigLIP + PG, or 4/4.
V6 = {("pg", 6, 3): 178.2671890258789, ("pg", 7, 3): 181.00820922851562, ("pg", 8, 2): 211.59136962890625,
      ("pg", 8, 3): 183.89547729492188, ("pg", 9, 3): 187.95164489746094}
V4 = {("1+4", 1), ("2+3", 1), ("3+1", 1), ("3+2", 1), ("4+1", 1), ("6+1", 2)}
cells = []                                   # every measured pairing of the batch, one row a (cell, mode)


def add(name, segments, q, modes, launch, tags, group, block_layers, retro=None):
    for mode in modes.split(","):
        cells.append({"cell": name if len(modes.split(",")) == 1 else f"{name}-{mode}", "window": name, "mode": mode, "launch": launch,
                      "segments": segments, "q": q, "tags": tags, "group": group, "block_layers": block_layers,
                      "retro": (retro or {}).get(mode, "")})


T = [("T1", 5, 4), ("T2", 6, 4), ("T3", 7, 4), ("T4", 9, 2), ("T5", 9, 4), ("T6", 9, 1), ("T7", "sig3", 2), ("T8", "sig3", 3), ("T9", "sig4", 3), ("T10", "sig4", 4)]
D = [("D-6L", 6), ("D-7L", 7), ("D-8L", 8), ("D-9L", 9), ("D-sig3", "sig3")]
SEG = {n: ([("sig", 1), ("pg", 3)] if n == "sig3" else [("sig", 1), ("pg", 4)] if n == "sig4" else [("pg", n)]) for n in (5, 6, 7, 8, 9, "sig3", "sig4")}
def grp(layers):
    return "siglip,pg1" if isinstance(layers, str) else "pg1"


def L(layers):
    return 3 if layers == "sig3" else 4


def work(layers):
    return f"SigLIP+{L(layers)}L" if isinstance(layers, str) else f"PG {layers}L"


def wl_label(segments):
    """The workload of a cell's segments: 'PG 6L', 'SigLIP+3L', the two-segment split '3+4'."""
    if segments[0][0] == "sig":
        return f"SigLIP+{segments[1][1]}L"
    return f"PG {segments[0][1]}L" if len(segments) == 1 else "+".join(str(l) for _, l in segments)


# T6 of the user's list (PG 9L at 3/5) was measured as V6_L9_q3 — it cannot be a blind test; PG 9L at 1/7 takes its place
# and the V6 cell is re-measured as a labelled repeat. Every cell serves both 4.3 and 4.4 where it belongs to both.
for tag, layers, q in T:
    seg = SEG[layers]
    retro = None
    if (layers, q) == (9, 3):
        retro = {"fixed": f"V6_L9_q3 {V6[('pg', 9, 3)]:.2f}"}
    add(f"{tag}_q{q}", seg, q, "fixed", "pipeline", [tag] + [d for d, l in D if l == layers], grp(layers), split(2, L(layers) if isinstance(layers, str) else layers), retro)
for d, layers in D:
    seg = SEG[layers]
    for q in (1, 2, 3, 4):
        if any(l == layers and qq == q for _, l, qq in T):
            continue
        retro = None
        key = ("pg", layers, q) if not isinstance(layers, str) else None
        if key in V6:
            retro = {"fixed": f"V6_L{layers}_q{q} {V6[key]:.2f}"}
        add(f"{d}_q{q}", seg, q, "fixed", "pipeline", ["4.4"], grp(layers), split(2, L(layers) if isinstance(layers, str) else layers), retro)
    add(f"{d}_serial", seg, 8, "serial", "pipeline", ["4.4 serial"], grp(layers), split(2, L(layers) if isinstance(layers, str) else layers))

# ---- the two-segment cells, by the regime the Full-72 M1a-abs model predicts for the boundary (front end − Expert end)
solo = MODELS["Full-72"]["solo"]
cand = []
for total in (7, 8):
    for front in range(1, total):
        tail = total - front
        for q in (1, 2, 3, 4):
            if (f"{front}+{tail}", q) in V4:
                continue
            r = pm.simulate(MODELS["Full-72"]["models"]["abs"], [("pg", front), ("pg", tail)], q, solo)
            cand.append({"split": f"{front}+{tail}", "front": front, "tail": tail, "q": q, "dt": r["front_end"] - r["te"]})
pos = sorted((c for c in cand if c["dt"] > 0), key=lambda c: c["dt"])
neg = sorted((c for c in cand if c["dt"] < 0), key=lambda c: -c["dt"])
pick = [("S1 Expert ends first by the most", pos[-1]), ("S2 near tie, Expert just first", pos[0]), ("S3 Expert clearly first", min(pos, key=lambda c: abs(c["dt"] - 10))),
        ("S4 front ends clearly first", min(neg, key=lambda c: abs(c["dt"] + 10))), ("S5 near tie, front just first", neg[0]), ("S6 front ends first by the most", neg[-1])]
chosen, seen = [], set()
for label, c in pick:
    k = (c["split"], c["q"])
    if k in seen:
        alt = next((x for x in cand if (x["split"], x["q"]) not in seen and (x["dt"] > 0) == (c["dt"] > 0)), None)
        if alt is None:
            continue
        c = alt
    seen.add((c["split"], c["q"]))
    chosen.append((label, c))
for i, (label, c) in enumerate(chosen, 1):
    add(f"S{i}", [("pg", c["front"]), ("pg", c["tail"])], c["q"], "fixed,return", "stepwise", ["4.3 two-segment", label], "pg1,pg2",
        f"2,{c['front']},{c['tail']},{18 - 2 - c['front'] - c['tail']}")
    for row in cells[-2:]:
        row["regime"] = label
        row["pred_dt_full72_abs"] = round(c["dt"], 3)

# ---- predictions: nine models, every cell, before any window
preds = []
for c in cells:
    for scheme, info in MODELS.items():
        solo = info["solo"]
        for fam, model in info["models"].items():
            if c["mode"] == "serial":
                te = solo.w_expert(8)
                tv = te + sum(layers * solo.w_vlm(kind, layers if False else 1, 8) for kind, layers in c["segments"])
                row = {"te": te, "tv": tv, "joint": tv, "front_end": None, "returned": None}
            else:
                r = pm.simulate(model, c["segments"], c["q"], solo, mode=c["mode"])
                row = {"te": r["te"], "tv": r["tv"], "joint": r["joint"], "front_end": r["front_end"], "returned": r["returned"]}
            preds.append({"cell": c["cell"], "window": c["window"], "mode": c["mode"], "workload": wl_label(c["segments"]),
                          "q": c["q"], "scheme": scheme, "model": calib.FROZEN_NAME[fam], **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}})
decisions = []
for d, layers in D:
    seg = SEG[layers]
    for scheme, info in MODELS.items():
        solo = info["solo"]
        serial = solo.w_expert(8) + sum(l * solo.w_vlm(k, 1, 8) for k, l in seg)
        for fam, model in info["models"].items():
            co = {q: pm.simulate(model, seg, q, solo)["joint"] for q in (1, 2, 3, 4)}
            best = min(co, key=lambda q: (co[q], q))
            sch = {"F": [2], "SEL-1": ["serial", 2], "SEL-2": ["serial", 1, 2, 3, 4]}
            decisions.append({"workload": d, "scheme": scheme, "model": calib.FROZEN_NAME[fam], "serial": round(serial, 4),
                              **{f"q{q}": round(co[q], 4) for q in co}, "best_q": best, "best_gain": round(serial - co[best], 4),
                              "min_margin_slack": round(serial - co[best] - MARGIN, 4),
                              **{f"{s}_choice": fv.select_entry(serial, co, cands) for s, cands in sch.items()},
                              "co_run_called": serial - co[best] > MARGIN})

PF = ["cell", "window", "mode", "workload", "q", "scheme", "model", "te", "tv", "joint", "front_end", "returned"]
with (HERE / "predictions_frozen.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=PF)
    w.writeheader()
    w.writerows(preds)
DF = ["workload", "scheme", "model", "serial", "q1", "q2", "q3", "q4", "best_q", "best_gain", "min_margin_slack", "F_choice", "SEL-1_choice", "SEL-2_choice", "co_run_called"]
with (HERE / "decisions_frozen.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=DF)
    w.writeheader()
    w.writerows(decisions)
CF = ["window", "cell", "mode", "launch", "workload", "q", "tags", "group", "block_layers", "retro"] + ["regime", "pred_dt_full72_abs"]
with (HERE / "cells.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=CF)
    w.writeheader()
    w.writerows({k: r.get(k, "") for k in CF} for r in cells)

# ---- the board windows: the calibration repeats first, then the cells, then the Full-72 timing reference
windows = []


def win(kind, name, *a):
    windows.append("\t".join([kind, name, *a]))


for scheme, reps in (("Light-23", 3), ("Light-28", 3)):
    S, P, B = SCHEMES[scheme]
    for r in range(1, reps + 1):
        win("cal_solo", f"{scheme}-r{r}-solo", ",".join(map(str, sorted(set(S) - {8}))), ",".join(["expert", "siglip"] + B))
        win("cal_pair", f"{scheme}-r{r}-pair", ";".join(["siglip"] + B), ",".join(map(str, sorted(P))))   # --groups: single-block groups, ';'-separated
seenw = []
for c in cells:
    if c["window"] not in seenw:
        seenw.append(c["window"])
        # a serial window: pair_run.py refuses --vlm-tpcs 8 and its serial execution does not use the quota (the VLM group runs its full
        # graphs), so the launch flag is 1 there; the cell keeps q = 8 as its label (the whole GPU) in cells.csv and the predictions
        launch_q = 1 if all(x["mode"] == "serial" for x in cells if x["window"] == c["window"]) else c["q"]
        win("cell", c["window"], c["block_layers"], c["group"], ",".join(dict.fromkeys(x["mode"] for x in cells if x["window"] == c["window"])), c["launch"], str(launch_q))
S, P, B = SCHEMES["Full-72"]
win("cal_solo", "Full-72-ref-solo", ",".join(map(str, sorted(set(S) - {8}))), ",".join(["expert", "siglip"] + B))
win("cal_pair", "Full-72-ref-pair", ";".join(["siglip"] + B), ",".join(map(str, sorted(P))))
(HERE / "windows.txt").write_text("\n".join(windows) + "\n")

# ---- the protocol
# Every freeze of this design, oldest first. The predictions and the decisions have been the same bytes since the first freeze.
AMENDMENTS = [
    {"when": "2026-12-15 11:59:31", "what": "first freeze"},
    {"when": "2026-12-15 12:23:06", "what": "windows.txt: the calibration pair windows named their single-block groups with a comma, which pair_run.py reads as one chain; "
                                          "';' between the groups since. cells.csv and both prediction files byte for byte the same; no board window had run."},
    {"when": "2026-12-15 12:42", "what": "windows.txt: the five serial windows were launched with --vlm-tpcs 8, which pair_run.py refuses (a quota must leave a TPC to each side) "
                                          "and which its serial execution does not read (quota None there: the Expert, then the VLM group's full graphs); the launch flag is 1 since. "
                                          "The corrected file was in place on the board at 12:42:05 board time, after the four first smokes and before the fifth and before any window "
                                          "of windows.txt; the five smokes do not read windows.txt. cells.csv, predictions_frozen.csv and decisions_frozen.csv byte for byte the same; "
                                          "the serial cells keep q = 8 as their label."},
]
THIS_FREEZE_NOTE = AMENDMENTS[-1]["what"]
frozen = {
    "protocol_version": "2026-12-15-step4-v1", "written": now(), "predictions_and_decisions_frozen_before_any_board_window": True,
    "amendments": AMENDMENTS,
    "request": "The user's Step 4 of 2026-12-15: 4.1 three calibration schemes fixed in advance (Full-72, Light-23, Light-28; Light-28 is a post hoc candidate and must be validated by a new independent experiment); "
               "4.2 a real low-cost calibration on the board, launched as 23 or 28 cells directly, never a 72-cell run with a subset taken out, 3 independent repeats each, with initialisation / capture / solo / pair / fit / wall-clock times, "
               "the fitted parameters and their variation, identifiability and physical plausibility; 4.3 truly unseen test configurations, deduplicated against all earlier data first, predictions frozen before measuring, "
               "plus unseen two-segment splits covering the five boundary regimes; 4.4 an independent scheduling-decision test with the serial candidates included.",
    "schemes": {n: {"solo_quotas": S, "pair_quotas": P, "pg_blocks": B, "units": UNITS[n], "note": "SigLIP and the Expert are always calibrated"} for n, (S, P, B) in SCHEMES.items()},
    "models": "each scheme's M1a-tab / -lin / -abs fitted from the 2026-12-13 training rows (Step 3's calib.fit_config); Full-72 = Step 1's frozen model; no model designated; the user leans to abs (their words of 2026-12-15)",
    "board": {"hardware": "AGX Orin 64GB", "workload": "pi0.5, 561 contract layout, Expert = 10 denoise steps a cycle", "partition": "libsmctrl SM mask",
              "clocks": "tools/run_locked.sh as every locked batch (the 2026-12-13 pairing grid's clocks)", "solo": "5 warm-ups + 20 timed, blocks_run quota mode",
              "pair": "5 warm-ups + 30 timed, pair_run fixed mode, launch pipeline (two-segment cells: fixed and return, launch stepwise)", "repeats": {"Light-23": 3, "Light-28": 3, "Full-72": "one timing reference, same batch"},
              "interference": "none", "gates": "a window starts only after 60 s of quiet board (no other account's process at >= 15 % CPU or >= 1 GB, the GPU under 2 %); three foreign samples void a window"},
    "deduplication": {"inventory": "every pairing batch of 2026-12-10..15 (results/2026*/**/*.csv with a VLM quota), the unified dataset and Step 1's records",
                      "already measured": ["V6_L6_q3, V6_L7_q3, V6_L8_q2, V6_L8_q3, V6_L9_q3 (PG 6/7/8/9 layers from layer 2)", "PG_6L from layer 0 at q2", "two-segment 1+4, 2+3, 3+1, 3+2, 4+1 at 1/7 and 6+1 at 2/6", "the whole-VLM chain at 1..7/8, fixed and return"],
                      "the user's T6": "PG 9L at 3/5 is V6_L9_q3 — replaced by PG 9L at 1/7; the V6 cell is re-measured as a labelled repeat (retro column of cells.csv)",
                      "never measured": "every other cell of cells.csv: PG 5/6/7/9L at 4/4, 9L at 1/7 and 2/6, 8L at 1/7 and 4/4, SigLIP+3L and SigLIP+4L at 1..4 TPCs, the serial executions, the two-segment cells"},
    "cells": {"count_windows": len(windows), "count_cells": len(cells), "two_segment_rule": "splits of 7 or 8 layers from layer 2 at 1..4 TPCs, never measured; six picked by the regime the Full-72 M1a-abs model predicts for the boundary (front end − Expert end): the most positive, the least positive, about +10 ms, about −10 ms, the least negative, the most negative — the regime is a prediction, the measurement may land elsewhere",
              "start_layer": 2},
    "decisions": {"candidates": "serial and VLM quotas 1, 2, 3, 4 (the serial candidate is measured for every workload)", "rule": "plan_selector's rule through fit_and_validate.select_entry, margin 1.0 ms; F = [2], SEL-1 = [serial, 2], SEL-2 = [serial, 1..4]",
                  "deadline_call": "per candidate: predicted joint at or under a budget against the measured median's, for budgets of 180 and 200 ms (the workloads run 150–300 ms, so both sides occur)"},
    "acceptance_targets": {"status": "the user's suggested screen, not a task-book threshold", "calibration_units_reduction": ">= 50 %", "real_end_to_end_calibration_time_reduction": ">= 30 %",
                           "single_block_joint_mape_pct": "<= 2", "unseen_combination_joint_mape_pct": "<= 3", "mean_regret_ms": "<= 1", "max_regret_ms": "<= 5",
                           "best_quota_hit_rate": ">= 90 %", "return_trigger_accuracy": ">= 90 %", "max_underestimation": "reported on its own, never folded into a MAPE"},
    "files": {n: sha(HERE / n) for n in ("predictions_frozen.csv", "decisions_frozen.csv", "cells.csv", "windows.txt")},
    "code": {"design.py": sha(HERE / "design.py"), "calib.py (Step 3)": sha(CAL / "calib.py"), "perf_models.py": sha(calib.PM_DIR / "perf_models.py")},
}
with (HERE / "PROTOCOL_RUNS.log").open("a") as f:
    f.write(f"{now()}  frozen  design.py {sha(HERE / 'design.py')[:16]}  predictions_frozen.csv {sha(HERE / 'predictions_frozen.csv')[:16]}  windows {len(windows)}  cells {len(cells)}\n")
    f.write("  note: " + THIS_FREEZE_NOTE + "\n")
(HERE / "PROTOCOL_FROZEN.json").write_text(json.dumps(frozen, indent=1, ensure_ascii=False) + "\n")
(HERE / "PROTOCOL_FROZEN.sha256").write_text(sha(HERE / "PROTOCOL_FROZEN.json") + "  PROTOCOL_FROZEN.json\n")

# ---- a short report
L = [f"Step 4 design frozen {frozen['written']}: {len(windows)} windows, {len(cells)} cells (pairings), {len(preds)} frozen predictions, {len(decisions)} frozen decision rows",
     "units: " + ", ".join(f"{n} {UNITS[n]}" for n in UNITS), "",
     "cells (window, cell, workload, q, mode, launch, tags, measured before):"]
for c in cells:
    L.append(f"  {c['window']:12s} {c['cell']:16s} {'+'.join(('sig' if k == 'sig' else str(l)) for k, l in c['segments']):10s} q={c['q']}  {c['mode']:6s} {c['launch']:8s} {','.join(c['tags']):34s} {c['retro']}")
L += ["", "two-segment cells, the regime predicted by Full-72 M1a-abs (front end − Expert end, fixed mode) and the nine models' calls in return mode:"]
for c in cells:
    if c["mode"] == "return" and "regime" in c:
        calls = ", ".join(f"{p['scheme']}/{p['model'][4:]}: {'ret' if p['returned'] else 'no'}" for p in preds if p["cell"] == c["cell"])
        L.append(f"  {c['window']} split {'+'.join(str(l) for _, l in c['segments'])} q={c['q']}: predicted dt {c['pred_dt_full72_abs']:+.2f} ms ({c['regime']}); {calls}")
L += ["", "the frozen decisions (best quota, gain over serial in ms, whether co-run is called) — workload: Full-72 / Light-23 / Light-28 for tab, lin, abs:"]
for d, _ in D:
    rows = [r for r in decisions if r["workload"] == d]
    L.append(f"  {d:7s} " + " | ".join(f"{r['scheme'][:5]}/{r['model'][4:]}: q{r['best_q']} +{r['best_gain']:.2f}{' co' if r['co_run_called'] else ' SER'}" for r in rows))
L += ["", "frozen predictions for the T cells, joint ms (Full-72 / Light-23 / Light-28 x tab, lin, abs):"]
for c in cells:
    if c["tags"][0].startswith("T") and c["mode"] == "fixed":
        L.append(f"  {c['tags'][0]:4s} {wl_label(c['segments']):10s} q={c['q']}: " + " ".join(f"{p['joint']:7.2f}" for p in preds if p["cell"] == c["cell"]) + (f"   measured before: {c['retro']}" if c["retro"] else ""))
(HERE / "design_report.txt").write_text("\n".join(L) + "\n")
print("\n".join(L))
