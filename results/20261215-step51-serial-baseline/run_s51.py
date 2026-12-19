#!/usr/bin/env python3
"""Step 5.1 — the serial baseline corrected: S0 (the curves, the original) against S1 (the whole-GPU cells of the calibration
at hand), on every place a serial candidate was measured.

Run (the system python3 — the interpreter of Steps 1-4; the stage-A reproduction check is sensitive to another numpy/scipy):
    python3 -B run_s51.py freeze                    PROTOCOL_FROZEN.json, once (refuses to overwrite)
    python3 -B run_s51.py run [--again "reason"]    the evaluation: out/*.csv, out/s51_tables.txt, a line in RUNS.log
                                                    (a second run needs --again, which is logged)

What it reads (all read-only; hashes in PROTOCOL_FROZEN.json): Step 1's perf_models.py / fit_and_validate.py, Step 3's
calib.py (the fits), the dataset of 2026-12-13 (its train_core solo rows for S1, its measured serial and co-run cells of the
eight k = 8 blocks for the decisions), Step 4's batch (each calibration repeat's own solo window for S1 and pair window for
its models; the five workloads' measured joints).

Evaluation sets
  E1  Step 4's five workloads (PG 6 / 7 / 8 / 9 layers, SigLIP+3), candidates serial and the co-run at 1..4 TPCs:
      the nine frozen models (fitted on the 2026-12-13 rows; S1 from those rows' 8-TPC cells) and the ten calibrations
      as run on the board (Light-23 x3, Light-28 x3, Full-72 x1: each refitted from its own cells, S1 from its own cells).
  E3  the eight k = 8 blocks of 2026-12-13 (serial and the co-run at 1..7 TPCs all measured): the nine frozen models.
  E4  the same eight blocks: every configuration of Step 3 (3069; those with a fitted model), each with its own cells.
The co-run predictions, the rule (fit_and_validate.select_entry) and the margin (1.0 ms) are not changed; only the serial
number the rule is given. This is retrospective: S1 was conceived after these cells had been read (Step 4, section D).
"""
import collections
import csv
import datetime
import gzip
import hashlib
import json
import pathlib
import re
import statistics as st
import sys
import time

sys.dont_write_bytecode = True
HERE = pathlib.Path(__file__).resolve().parent
RES = HERE.parent
CAL, S4, PM = RES / "20261215-calibration-cost", RES / "20261215-step4-prospective", RES / "20261214-perf-model"
sys.path[:0] = [str(CAL), str(PM), str(HERE)]
import calib  # noqa: E402
import perf_models as pm  # noqa: E402
import fit_and_validate as fv  # noqa: E402
from serial_baseline import SerialBaseline, full_gpu_cells, regret_of  # noqa: E402

OUT = HERE / "out"
BOARD = S4 / "board"
SER_TE = {}                                                  # block -> the Expert's end (p50) of its measured serial execution of 2026-12-13
STEP4 = [("D-6L", [("pg", 6)]), ("D-7L", [("pg", 7)]), ("D-8L", [("pg", 8)]), ("D-9L", [("pg", 9)]), ("D-sig3", [("sig", 1), ("pg", 3)])]
RUNS = [("Light-23-r1", "Light-23"), ("Light-23-r2", "Light-23"), ("Light-23-r3", "Light-23"),
        ("Light-28-r1", "Light-28"), ("Light-28-r2", "Light-28"), ("Light-28-r3", "Light-28"), ("Full-72-ref", "Full-72")]
QS4 = (1, 2, 3, 4)
QS13 = tuple(range(1, 8))
CANDS4 = {"F": [2], "SEL-1": ["serial", 2], "SEL-2": ["serial", 1, 2, 3, 4]}
CANDS13 = {k: list(v) for k, v in calib.SCHEMES.items()}          # F / SEL-1 / SEL-2 with the co-run at 1..7 TPCs
FAMS = list(calib.FAMS)
METHODS = ("S0", "S1")
BUDGETS = (180, 200)


def now():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def sha(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def r2(x):
    return f"{x:.2f}"


def r3(x):
    return f"{x:.3f}"


def table(headers, rows):
    w = [max(len(h), *(len(str(r[i])) for r in rows)) if rows else len(h) for i, h in enumerate(headers)]
    line = lambda cs: "  ".join(str(c).ljust(w[i]) if i == 0 else str(c).rjust(w[i]) for i, c in enumerate(cs)).rstrip()  # noqa: E731
    return "\n".join([line(headers), "  ".join("-" * x if i == 0 else "-" * x for i, x in enumerate(w))] + [line(r) for r in rows])


def write_csv(name, rows):
    with (OUT / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


# ---- the models and their cells --------------------------------------------------------------------------

def load_run(solo_win, pair_win):
    """The rows of a Step 4 calibration repeat in the shape calib.fit_config reads (compare.py's reading, verbatim)."""
    sd, pd_ = BOARD / solo_win, BOARD / pair_win
    solo = []
    for r in read_csv(sd / "quota.csv"):
        cls = "expert" if r["block"] == "expert" else ("sig" if r["block"] == "siglip" else "pg")
        layers = 1 if cls != "pg" else calib.LAYERS[r["block"]]
        solo.append({"id": f"{r['block']}@q{int(r['tpcs'])}", "w": r["block"], "cls": cls, "layers": layers, "q": int(r["tpcs"]),
                     "n": int(r["n"]), "t": float(r["median"]), "unit": float(r["median"]) / layers, "role": "train"})
    pair = []
    doc = json.loads((pd_ / "summary_pairs.json").read_text())
    for key, e in doc["executions"].items():
        parts = key.split("/")
        m = re.search(r"@(\d+) TPCs", parts[-1])
        pair.append({"id": key, "block": parts[0], "kind": "sig" if parts[0] == "siglip" else "pg", "layers": calib.LAYERS[parts[0]],
                     "q": int(m.group(1)), "n": e["makespan_ms"]["n"], "te": e["expert_done_ms"]["median"],
                     "tv": e["vlm_done_ms"]["median"], "tj": e["makespan_ms"]["median"]})
    return solo, pair


def fit_run(solo, pair, scheme, cfg, orig):
    S, P_, B = cfg[scheme]
    calib.SOLO, calib.PAIR = solo, pair
    info = calib.fit_config({"S": list(S), "P": list(P_), "B": list(B)})
    calib.SOLO, calib.PAIR = orig
    return info


def cells_1213(B):
    """The whole-GPU cells of a 2026-12-13 configuration: the train_core solo rows at 8 TPCs of the Expert, SigLIP and its PG blocks."""
    return [r for r in calib.SOLO if r["role"] == "train" and r["q"] == 8 and (r["cls"] != "pg" or r["w"] in B)]


def load_decision_cells():
    """The decision grid of Step 3 (calib.load_heldout's last part, nothing else opened): the blocks whose serial cell and seven
    co-run cells are all measured in the 2026-12-13 pairing grid, with their measured joints."""
    spec, meas = {}, {}
    for r in calib.read("pair_k8_grid.csv"):
        if r["mode"] not in ("serial", "fixed") or r["block_id"] not in calib.DEC_BLOCKS:
            continue
        b = r["block_id"]
        if r["mode"] == "serial":
            SER_TE[b] = float(r["expert_done_p50"])         # the Expert's end inside the measured serial execution
        spec[b] = (calib.KIND[b], calib.LAYERS[b])
        meas[(b, "serial" if r["mode"] == "serial" else int(r["vlm_tpcs"]))] = float(r["joint_p50"])
    for b in calib.DEC_BLOCKS:
        if (b, "serial") in meas and all((b, q) in meas for q in range(1, 8)):
            calib.DEC_SPEC[b] = spec[b]
            calib.DEC_MEAS.update({(b, e): meas[(b, e)] for e in ["serial"] + list(range(1, 8))})
    assert len(calib.DEC_SPEC) == 8, calib.DEC_SPEC


# ---- one decision ----------------------------------------------------------------------------------------

def judge(seg, method, solo, cells, order, co, measured, cands):
    """One model on one workload under one serial method: the serial number, its error, every scheme's choice and Regret."""
    sb = SerialBaseline(method, solo=solo if method == "S0" else None, cells=cells if method == "S1" else None, order=order)
    serial = sb.serial(seg)
    rec = {"serial": serial, "serial_err": serial - measured["serial"]}
    for sch, cs in cands.items():
        ch = fv.select_entry(serial, co, cs)
        rec[sch] = {"choice": ch, "regret": regret_of(ch, measured, cs), "measured_choice": fv.select_entry(measured["serial"], {q: measured[q] for q in cs if q != "serial"}, cs)}
    return rec


def deadline_calls(serial, co, measured, qs):
    """The candidates whose 'at or under the budget' call is wrong, per budget: (wrong, optimistic)."""
    pred = {"serial": serial, **co}
    out = {}
    for D in BUDGETS:
        wrong = [e for e in pred if (pred[e] <= D) != (measured["serial"] if e == "serial" else measured[e]) <= D]
        out[D] = (len(wrong), sum(pred[e] <= D for e in wrong))
    return out


def flat(set_, name, scheme, fam, unit, note, best_pred, best_meas, co, measured, cands, res):
    """The record of one (model, workload) under both methods."""
    row = {"set": set_, "calibration": name, "scheme": scheme, "model": fam, "unit": unit, "s1_cells": note,
           "best_q_pred": best_pred, "best_q_meas": best_meas, "best_hit": best_pred == best_meas,
           "pred_gain_S0": res["S0"]["serial"] - min(co.values()), "meas_gain": measured["serial"] - min(measured[q] for q in co),
           "meas_serial": measured["serial"], "err_co1": co[1] - measured[1], "err_co2": co[2] - measured[2], "err_co_best": co[best_pred] - measured[best_pred],
           "gain1_meas": measured["serial"] - measured[1], "gain2_meas": measured["serial"] - measured[2]}
    for m in METHODS:
        r = res[m]
        row.update({f"{m}_serial": r["serial"], f"{m}_err": r["serial_err"], f"{m}_gain1": r["serial"] - co[1], f"{m}_gain2": r["serial"] - co[2]})
        for sch in cands:
            row[f"{m}_{sch}_choice"] = r[sch]["choice"]
            row[f"{m}_{sch}_regret"] = r[sch]["regret"]
            row[f"{m}_{sch}_agree"] = r[sch]["choice"] == r[sch]["measured_choice"]
        for D in BUDGETS:
            row[f"{m}_wrong{D}"], row[f"{m}_opt{D}"] = r.get("deadline", {}).get(D, ("", ""))
    return row


def evaluate(set_, name, scheme, fam, model, solo, cells, order, unit, note, seg, qs, measured, cands, deadline=True):
    co = {q: (pm.simulate(model, seg, q, solo)["joint"] if cands is CANDS4 else pm.predict_pair(model, seg[0][0], seg[0][1], q, solo)[2]) for q in qs}
    best_pred = min(co, key=lambda q: (co[q], q))
    best_meas = min(qs, key=lambda q: (measured[q], q))
    res = {m: judge(seg, m, solo, cells, order, co, measured, cands) for m in METHODS}
    if deadline:
        for m in METHODS:
            res[m]["deadline"] = deadline_calls(res[m]["serial"], co, measured, qs)
    return flat(set_, name, scheme, fam, unit, note, best_pred, best_meas, co, measured, cands, res)


# ---- summaries over records -----------------------------------------------------------------------------

def serial_summary(rows, m):
    errs = [r[f"{m}_err"] for r in rows]
    return {"n": len(errs), "mae": mean([abs(e) for e in errs]), "max_abs": max(map(abs, errs)), "max_under": -min(errs + [0.0]),
            "max_over": max(errs + [0.0]), "bias": mean(errs)}


def decision_summary(rows, m, sch):
    regs = [r[f"{m}_{sch}_regret"] for r in rows]
    return {"n": len(regs), "positive": sum(x > 1e-9 for x in regs), "mean": mean(regs), "max": max(regs + [0.0]),
            "disagree": sum(not r[f"{m}_{sch}_agree"] for r in rows)}


def group_rows(rows, key):
    by = {}
    for r in rows:
        by.setdefault(r[key], []).append(r)
    return by


# ---- the phases ------------------------------------------------------------------------------------------

def phase_freeze():
    path = HERE / "PROTOCOL_FROZEN.json"
    if path.exists():
        raise SystemExit("PROTOCOL_FROZEN.json exists: it is not overwritten (a changed definition is a new protocol version)")
    step4 = json.loads((S4 / "PROTOCOL_FROZEN.json").read_text())
    files = [CAL / "calib.py", PM / "perf_models.py", PM / "fit_and_validate.py", PM / "out/model_params.json", PM / "PROTOCOL_FROZEN.json",
             HERE / "serial_baseline.py", HERE / "run_s51.py", S4 / "PROTOCOL_FROZEN.json", S4 / "decisions_frozen.csv",
             S4 / "out/decisions_frozen_measured.csv", S4 / "out/decisions_own_models.csv", CAL / "PROTOCOL_FROZEN.json",
             CAL / "out/heldout/decisions.csv"]
    files += [calib.DS / n for n in ("solo_observations.csv", "pair_k8_grid.csv", "pair_granularity_heldout.csv", "pair_split_return_heldout.csv")]
    files += [BOARD / f"{run}-solo/quota.csv" for run, _ in RUNS] + [BOARD / f"{run}-pair/summary_pairs.json" for run, _ in RUNS]
    doc = {
        "protocol_version": "2026-12-15-step51-v1", "written": now(),
        "request": "The user's Step 5.1 of 2026-12-15: keep two ways of computing the serial time for comparison — S0 from the fitted curves "
                   "(T_E(8) + T_V(8, L) read off the curves), S1 from the 8-TPC cells the calibration already measured (a PG group of "
                   "unmeasured layer count rebuilt from the representative block's measured time per layer); an interface to choose, the "
                   "original model kept; every independent calibration uses only the whole-GPU cells of that run; recompute the serial "
                   "prediction of the existing configurations; compare the choices and Regret of SEL-1 and SEL-2; analyse the decisions "
                   "that are still wrong. Deliverable: the serial-baseline correction table. The user's preliminary check: serial MAPE "
                   "3.46 -> 0.59 ms.",
        "S0": "10 x the Expert's solo curve at 8 TPCs + sum(layers x the block's solo curve at 8 TPCs); the curves are the fitted stage-A A2 forms",
        "S1": "10 x the measured Expert step at 8 TPCs + the measured SigLIP + layers x the representative PG block's measured ms a layer at 8 TPCs; "
              "the representative is the first PG block of the configuration's own list in Step 3's order (pg0 for the three schemes)",
        "cells_of_a_calibration": "a Step 4 repeat: the 8-TPC rows of its own solo window (quota.csv; the solo tool always adds them); the nine frozen "
                                  "models and Step 3's configurations: the 2026-12-13 train_core solo rows at 8 TPCs of the Expert, SigLIP and the "
                                  "configuration's PG blocks — for Light-23's 23 units these are the three rows its board window adds (said beside the number)",
        "unchanged": "the co-run predictions (the fitted models of Step 3's calib.fit_config; Full-72 = Step 1's frozen model), the rule "
                     "(fit_and_validate.select_entry: serial is the incumbent, a co-run replaces it when its gain exceeds the margin) and the margin 1.0 ms",
        "candidates": {"Step 4": CANDS4, "2026-12-13": CANDS13},
        "evaluation_sets": {
            "E1": "Step 4's five workloads, the serial and the co-run cells at 1..4 TPCs measured on 2026-12-15: the nine frozen models "
                  "(fitted on the 2026-12-13 rows) and the ten calibrations as run (Light-23 x3, Light-28 x3, Full-72 x1), each refitted from its own cells",
            "E3": "the eight k = 8 blocks of 2026-12-13 whose serial and seven co-run cells are all measured: the nine frozen models",
            "E4": "the same eight blocks: every configuration of Step 3 with a fitted model, S0 and S1 from its own cells"},
        "metrics": "serial error = predicted - measured joint (ms): MAE, the largest under- and overestimation, bias; Regret = the chosen execution's "
                   "measured joint less the best measured joint among the scheme's candidates (ms); 'disagree' = the choice differs from the rule "
                   "applied to the measured joints; deadline calls at 180 and 200 ms (Step 4's budgets)",
        "self_checks_before_any_table": [
            "S0 and the co-run predictions reproduce Step 4's 45 frozen decision rows (decisions_frozen.csv) to 1e-4 ms and choice for choice",
            "S0 reproduces the 105 own-model rows of Step 4 without the +8 variants (out/decisions_own_models.csv): the serial error and the choices",
            "S0 reproduces Step 3's 8780 held-out decision rows (out/heldout/decisions.csv): agreement counts and Regret sums and maxima to 2e-3"],
        "retrospective": "S1 was conceived after Step 4's five serial cells and the 8-TPC cells beside them had been read (compare_report.txt section D) "
                         "and after Step 3's post hoc; nothing here is a blind test of S1 — a blind test needs serial cells measured after this protocol",
        "files": {str(p.relative_to(RES)): sha(p) for p in files},
    }
    path.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n")
    (HERE / "PROTOCOL_FROZEN.sha256").write_text(f"{sha(path)}  PROTOCOL_FROZEN.json\n")
    with (HERE / "RUNS.log").open("a") as f:
        f.write(f"{now()}  frozen  PROTOCOL_FROZEN.json {sha(path)[:16]}  ({len(files)} input files hashed)\n")
    print("frozen", sha(path)[:16])


CODE = ("serial_baseline.py", "run_s51.py")


def phase_amend(reason):
    """A change to this folder's two code files after the freeze, declared: the reason is logged, the protocol before it is kept in
    superseded/, the definitions must be byte for byte the same (only the code hashes move), every data file must be unchanged."""
    path = HERE / "PROTOCOL_FROZEN.json"
    if (HERE / "PROTOCOL_FROZEN.sha256").read_text().split()[0] != sha(path):
        raise SystemExit("PROTOCOL_FROZEN.json does not match its recorded hash")
    old = json.loads(path.read_text())
    new = json.loads(path.read_text())
    superseded = HERE / "superseded"
    superseded.mkdir(exist_ok=True)
    keep = superseded / f"PROTOCOL_FROZEN.{now().replace(' ', '-').replace(':', '')}.json"
    keep.write_text(path.read_text())
    moved = []
    for name in CODE:
        rel = f"{HERE.name}/{name}"
        h = sha(HERE / name)
        if h != old["files"][rel]:
            moved.append((name, old["files"][rel][:16], h[:16]))
        new["files"][rel] = h
    bad = [p for p, h in new["files"].items() if p not in [f"{HERE.name}/{c}" for c in CODE] and sha(RES / p) != h]
    if bad:
        raise SystemExit("a data file differs from its frozen hash; that is not a code amendment:\n  " + "\n  ".join(bad))
    if not moved:
        raise SystemExit("nothing to amend: both code files carry their frozen hash")
    new.setdefault("amendments", []).append({"when": now(), "reason": reason, "code": [{"file": n, "before": a, "after": b} for n, a, b in moved],
                                             "definitions": "byte for byte the same as the first freeze's (the keys except 'files' and 'amendments')"})
    for k in old:
        if k not in ("files", "amendments"):
            assert new[k] == old[k], k
    path.write_text(json.dumps(new, indent=1, ensure_ascii=False) + "\n")
    (HERE / "PROTOCOL_FROZEN.sha256").write_text(f"{sha(path)}  PROTOCOL_FROZEN.json\n")
    with (HERE / "RUNS.log").open("a") as f:
        f.write(f"{now()}  amendment {len(new['amendments'])}  PROTOCOL_FROZEN.json {sha(path)[:16]}  (the freeze before it: {keep.name})\n")
        f.write("               reason: " + reason.replace("\n", " ") + "\n")
        f.write("               code: " + "; ".join(f"{n} {a} -> {b}" for n, a, b in moved) + "\n")
    print("amended", sha(path)[:16])


def phase_run(again):
    frozen = json.loads((HERE / "PROTOCOL_FROZEN.json").read_text())
    if (HERE / "PROTOCOL_FROZEN.sha256").read_text().split()[0] != sha(HERE / "PROTOCOL_FROZEN.json"):
        raise SystemExit("PROTOCOL_FROZEN.json does not match its recorded hash")
    done = (OUT / "s51_tables.txt").exists()
    if done and not again:
        raise SystemExit("the evaluation was run once (out/s51_tables.txt exists); a second read needs --again \"reason\"")
    changed = [p for p, h in frozen["files"].items() if sha(RES / p) != h]
    if changed:
        raise SystemExit("an input differs from its frozen hash:\n  " + "\n  ".join(changed))
    with (HERE / "RUNS.log").open("a") as f:
        f.write(f"{now()}  run{' (again: ' + again + ')' if again else ''}  started\n")
    t0 = time.perf_counter()
    calib.load_protocol()
    calib.load_train()
    load_decision_cells()                                  # only the measured serial and co-run cells of the eight k = 8 blocks
    ORIG = (calib.SOLO, calib.PAIR)
    step4 = json.loads((S4 / "PROTOCOL_FROZEN.json").read_text())
    CFG = {n: (tuple(v["solo_quotas"]), tuple(v["pair_quotas"]), tuple(v["pg_blocks"])) for n, v in step4["schemes"].items()}
    REF = {n: calib.fit_config({"S": list(S), "P": list(P_), "B": list(B)}) for n, (S, P_, B) in CFG.items()}
    REF["Full-72"] = calib.full_checks(json.loads((PM / "out/model_params.json").read_text()))   # = Step 1, bit for bit
    meas4 = {}
    for r in read_csv(S4 / "out/decisions_frozen_measured.csv"):
        meas4.setdefault(r["workload"], {"serial": float(r["meas_serial"]), **{q: float(r[f"meas_q{q}"]) for q in QS4}})
    assert set(meas4) == {w for w, _ in STEP4} and len(read_csv(S4 / "out/decisions_frozen_measured.csv")) == 45
    L = []
    w = L.append

    # ---- self-checks: S0 is the original, number for number
    fam_of = {"M1a-tab": "tab", "M1a-lin": "lin", "M1a-abs": "abs"}
    n = 0
    for r in read_csv(S4 / "decisions_frozen.csv"):
        info, fam = REF[r["scheme"]], fam_of[r["model"]]
        seg = dict(STEP4)[r["workload"]]
        serial = SerialBaseline("S0", solo=info["solo"]).serial(seg)
        assert abs(serial - float(r["serial"])) < 6e-5, (r, serial)
        co = {q: pm.simulate(info["models"][fam], seg, q, info["solo"])["joint"] for q in QS4}
        assert all(abs(co[q] - float(r[f"q{q}"])) < 6e-5 for q in QS4), r
        parse = lambda s: "serial" if s == "serial" else int(s)  # noqa: E731
        assert all(fv.select_entry(serial, co, cs) == parse(r[f"{sch}_choice"]) for sch, cs in CANDS4.items()), r
        n += 1
    own_file = {(r["repeat"], r["model"], r["workload"]): r for r in read_csv(S4 / "out/decisions_own_models.csv") if "+8" not in r["repeat"]}
    OWN = {}
    n_own = 0
    for run, scheme in RUNS:
        solo_rows, pair = load_run(f"{run}-solo", f"{run}-pair")
        OWN[run] = (fit_run(solo_rows, pair, scheme, CFG, ORIG), solo_rows)
        for fam in FAMS:
            info = OWN[run][0]
            for wl, seg in STEP4:
                serial = SerialBaseline("S0", solo=info["solo"]).serial(seg)
                r = own_file[(run, fam, wl)]
                assert abs(serial - float(r["meas_serial"]) - float(r["serial_err"])) < 2e-3, (run, fam, wl)
                co = {q: pm.simulate(info["models"][fam], seg, q, info["solo"])["joint"] for q in QS4}
                assert all(fv.select_entry(serial, co, cs) == parse(r[f"{sch}_choice"]) for sch, cs in CANDS4.items()), (run, fam, wl)
                n_own += 1
    assert n == 45 and n_own == 105 and len(own_file) == 105, (n, n_own, len(own_file))

    # ---- E1: Step 4's five workloads
    E1 = []
    for scheme in CFG:
        info, B = REF[scheme], CFG[scheme][2]
        cells, order = full_gpu_cells(cells_1213(B), B)
        note = "the 2026-12-13 8-TPC rows of its own configuration" if 8 in CFG[scheme][0] else "the three 2026-12-13 8-TPC rows its board window adds (not among its 23 fitted units)"
        for fam in FAMS:
            for wl, seg in STEP4:
                E1.append(evaluate("E1", "frozen", scheme, fam, info["models"][fam], info["solo"], cells, order, wl, note, seg, QS4, meas4[wl], CANDS4))
    for run, scheme in RUNS:
        info, solo_rows = OWN[run]
        cells, order = full_gpu_cells(solo_rows, CFG[scheme][2])
        for fam in FAMS:
            for wl, seg in STEP4:
                E1.append(evaluate("E1", run, scheme, fam, info["models"][fam], info["solo"], cells, order, wl,
                                   "the 8-TPC rows of its own solo window", seg, QS4, meas4[wl], CANDS4))
    write_csv("e1_step4.csv", E1)

    # ---- E3: the eight k = 8 blocks of 2026-12-13, the nine frozen models
    def meas13(b):
        return {"serial": calib.DEC_MEAS[(b, "serial")], **{q: calib.DEC_MEAS[(b, q)] for q in QS13}}
    E3 = []
    for scheme in CFG:
        info, B = REF[scheme], CFG[scheme][2]
        cells, order = full_gpu_cells(cells_1213(B), B)
        for fam in FAMS:
            for b, (kind, layers) in calib.DEC_SPEC.items():
                E3.append(evaluate("E3", "frozen", scheme, fam, info["models"][fam], info["solo"], cells, order, b, "cfg", [(kind, layers)], QS13, meas13(b), CANDS13, deadline=False))
    write_csv("e3_frozen_1213.csv", E3)

    # ---- E4: every configuration of Step 3 on the eight blocks
    saved = {(r["key"], r["model"]): r for r in read_csv(CAL / "out/heldout/decisions.csv")}
    configs, _ = calib.enumerate_configs()
    full_params = json.loads((PM / "out/model_params.json").read_text())
    full_key = calib.key(*calib.FULL)
    E4, blocks, mism, seen, n_cfg = [], [], [], set(), 0
    for cfg in configs:
        info = calib.full_checks(full_params) if cfg["key"] == full_key else calib.fit_config({"S": list(cfg["S"]), "P": list(cfg["P"]), "B": list(cfg["B"])})
        if not info["solo_ok"]:
            continue
        n_cfg += 1
        cells, order = full_gpu_cells(cells_1213(cfg["B"]), cfg["B"])
        for fam, model in info["models"].items():
            agg = {m: {sch: {"agree": 0, "regret": []} for sch in CANDS13} for m in METHODS}
            hits = 0
            for b, (kind, layers) in calib.DEC_SPEC.items():
                row = evaluate("E4", cfg["key"], "cfg", fam, model, info["solo"], cells, order, b, "cfg", [(kind, layers)], QS13, meas13(b), CANDS13, deadline=False)
                blocks.append(row)
                hits += row["best_hit"]
                for m in METHODS:
                    for sch in CANDS13:
                        agg[m][sch]["agree"] += row[f"{m}_{sch}_agree"]
                        agg[m][sch]["regret"].append(row[f"{m}_{sch}_regret"])
            rec = {"key": cfg["key"], "model": fam, "tags": "+".join(cfg["tags"]), "units": len(cfg["S"]) * 2 + len(cfg["S"]) * len(cfg["B"]) + len(cfg["P"]) * (1 + len(cfg["B"])),
                   "B": "".join(x[2] for x in cfg["B"]), "has_8": int(8 in cfg["S"]), "best_hits": hits}
            for m in METHODS:
                errs = [r[f"{m}_err"] for r in blocks[-8:]]
                rec[f"{m}_serial_mae"] = mean([abs(e) for e in errs])
                rec[f"{m}_serial_max_under"] = -min(errs + [0.0])
                for sch in CANDS13:
                    rec[f"{m}_{sch}_agree"] = agg[m][sch]["agree"]
                    rec[f"{m}_{sch}_regret_sum"] = sum(agg[m][sch]["regret"])
                    rec[f"{m}_{sch}_regret_max"] = max(agg[m][sch]["regret"])
                    rec[f"{m}_{sch}_positive"] = sum(x > 1e-9 for x in agg[m][sch]["regret"])
            # self-check against Step 3's held-out decision rows (S0)
            k = (cfg["key"], fam)
            seen.add(k)
            if k not in saved:
                mism.append((k, "not in Step 3's decisions.csv"))
            else:
                s = saved[k]
                got = [hits, rec["S0_F_agree"], rec["S0_F_regret_sum"], rec["S0_F_regret_max"], rec["S0_SEL-1_agree"], rec["S0_SEL-1_regret_sum"],
                       rec["S0_SEL-1_regret_max"], rec["S0_SEL-2_agree"], rec["S0_SEL-2_regret_sum"], rec["S0_SEL-2_regret_max"]]
                want = [int(s["best_hits"])] + [v for sch in ("F", "SEL-1", "SEL-2") for v in (int(s[f"{sch}_agree"]), float(s[f"{sch}_regret_sum"]), float(s[f"{sch}_regret_max"]))]
                if any(abs(a - b) > 2e-3 for a, b in zip(got, want)):
                    mism.append((k, got, want))
            E4.append(rec)
    missing = sorted(set(saved) - seen)
    if mism or missing:
        raise SystemExit(f"the S0 self-check against Step 3 failed: {len(mism)} differing rows, {len(missing)} missing, e.g. {mism[:2]} {missing[:3]}")
    write_csv("e4_configs.csv", E4)
    with gzip.open(OUT / "e4_blocks.csv.gz", "wt", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(blocks[0]))
        wr.writeheader()
        wr.writerows(blocks)
    t_run = time.perf_counter() - t0

    # ---- the tables
    w("Step 5.1 — the serial baseline corrected: S0 (the curves) against S1 (the calibration's own whole-GPU cells)")
    w(f"written {now()} by run_s51.py; protocol {sha(HERE / 'PROTOCOL_FROZEN.json')[:16]}; the run took {t_run:.0f} s on this Mac")
    w("E1: Step 4's five workloads (the serial and the co-run cells at 1..4 TPCs measured 2026-12-15); E3 and E4: the eight k = 8 blocks of 2026-12-13 (serial and")
    w("the co-run at 1..7 TPCs measured). Retrospective: S1 was conceived after these cells had been read. Regret in measured ms.")
    w("")
    w("self-checks: S0 reproduces Step 4's 45 frozen decision rows, its 105 own-model rows (without the +8 variants) and Step 3's "
      f"{len(saved)} held-out decision rows — number for number, choice for choice")
    w("")
    w("1. The serial prediction — error = predicted - measured (ms): MAE, the largest underestimation (the model faster than the board), the")
    w("   largest overestimation, the bias")
    rows = []
    groups = [("E1 frozen", [r for r in E1 if r["calibration"] == "frozen" and r["scheme"] == s], s) for s in CFG]
    groups += [("E1 as run", [r for r in E1 if r["calibration"] != "frozen" and r["scheme"] == s], s) for s in CFG]
    groups += [("E3 frozen", [r for r in E3 if r["scheme"] == s], s) for s in CFG]
    for set_, rs, s in groups:
        for fam in FAMS:
            sub = [r for r in rs if r["model"] == fam]
            a, b = serial_summary(sub, "S0"), serial_summary(sub, "S1")
            rows.append([set_, s, fam, a["n"], r3(a["mae"]), r3(b["mae"]), f"{100 * (1 - b['mae'] / a['mae']):.0f} %", r2(a["max_under"]), r2(b["max_under"]), r2(a["bias"]), r2(b["bias"])])
    for set_, rs in (("E1 frozen", [r for r in E1 if r["calibration"] == "frozen"]), ("E1 as run", [r for r in E1 if r["calibration"] != "frozen"]), ("E3 frozen", E3)):
        for fam in FAMS:
            sub = [r for r in rs if r["model"] == fam]
            a, b = serial_summary(sub, "S0"), serial_summary(sub, "S1")
            rows.append([set_, "all three", fam, a["n"], r3(a["mae"]), r3(b["mae"]), f"{100 * (1 - b['mae'] / a['mae']):.0f} %", r2(a["max_under"]), r2(b["max_under"]), r2(a["bias"]), r2(b["bias"])])
    w(table(["set", "scheme", "model", "n", "MAE S0", "MAE S1", "MAE -", "max under S0", "max under S1", "bias S0", "bias S1"], rows))
    w("")
    w("   E4, every configuration of Step 3 with a fitted model — the configuration's serial MAE over the eight blocks: the median, the mean and the")
    w("   worst over the configurations, S0 against S1; then the configurations by serial MAE and by the sum of their eight blocks' Regret")
    rows = []
    for fam in FAMS:
        sub = [r for r in E4 if r["model"] == fam]
        a = [r["S0_serial_mae"] for r in sub]
        b = [r["S1_serial_mae"] for r in sub]
        tot = [(sum(r[f"S1_{s}_regret_sum"] for s in ("SEL-1", "SEL-2")), sum(r[f"S0_{s}_regret_sum"] for s in ("SEL-1", "SEL-2"))) for r in sub]
        rows.append([fam, len(sub), r3(st.median(a)), r3(st.median(b)), r3(mean(a)), r3(mean(b)), r3(max(a)), r3(max(b)),
                     r2(max(r["S0_serial_max_under"] for r in sub)), r2(max(r["S1_serial_max_under"] for r in sub)),
                     sum(y < x - 1e-9 for x, y in zip(a, b)), sum(abs(x - y) <= 1e-9 for x, y in zip(a, b)), sum(y > x + 1e-9 for x, y in zip(a, b)),
                     sum(n < o - 1e-9 for n, o in tot), sum(abs(n - o) <= 1e-9 for n, o in tot), sum(n > o + 1e-9 for n, o in tot)])
    w(table(["model", "configurations", "median S0", "median S1", "mean S0", "mean S1", "worst S0", "worst S1", "worst under S0", "S1",
             "serial MAE: S1 lower", "same", "higher", "Regret sum: lower", "same", "higher"], rows))
    w("   ('worst under': the largest underestimation of the serial prediction over all configurations; the last six columns count (configuration, model) pairs)")
    w("")

    def dec_table(title, sets_):
        w(title)
        rows = []
        for label, rs in sets_:
            for fam in FAMS + ["all"]:
                sub = [r for r in rs if fam == "all" or r["model"] == fam]
                if not sub:
                    continue
                for sch in ("SEL-1", "SEL-2", "F"):
                    a, b = decision_summary(sub, "S0", sch), decision_summary(sub, "S1", sch)
                    rows.append([label, fam, sch, a["n"], f"{a['positive']}", f"{b['positive']}", r3(a["mean"]), r3(b["mean"]), r2(a["max"]), r2(b["max"]),
                                 f"{a['disagree']}", f"{b['disagree']}"])
        w(table(["set", "model", "scheme", "n", "Regret > 0: S0", "S1", "mean S0", "mean S1", "max S0", "max S1", "disagree S0", "S1"], rows))
        w("")

    w("2. The decisions — SEL-1 (serial or the co-run at 2 TPCs), SEL-2 (serial or the co-run at 1..4 TPCs on Step 4, 1..7 on 2026-12-13), F (2 TPCs):")
    w("   the decisions with a positive Regret, the mean and the largest Regret, and the choices that differ from the rule applied to the measured joints")
    w("")
    dec_table("   E1 — Step 4's five workloads, the nine frozen models (S0 → S1 from the 2026-12-13 8-TPC cells)",
              [(f"{s}", [r for r in E1 if r["calibration"] == "frozen" and r["scheme"] == s]) for s in CFG] + [("all three schemes", [r for r in E1 if r["calibration"] == "frozen"])])
    dec_table("   E1 — the ten calibrations as run on the board (S0 → S1 from each run's own solo window)",
              [(f"{s}", [r for r in E1 if r["calibration"] != "frozen" and r["scheme"] == s]) for s in CFG] + [("all three schemes", [r for r in E1 if r["calibration"] != "frozen"])])
    dec_table("   E3 — the eight k = 8 blocks of 2026-12-13, the nine frozen models",
              [(f"{s}", [r for r in E3 if r["scheme"] == s]) for s in CFG] + [("all three schemes", E3)])

    w("   E4 — every configuration of Step 3 on the eight k = 8 blocks: over the (configuration, model) pairs — the decisions with a positive Regret")
    w("   (summed over the pairs), the pairs whose eight decisions are all free of Regret, and the pairs with a right best quota on all eight blocks but a")
    w("   wrong call (the count of Step 3's review)")
    rows = []
    for fam in FAMS:
        sub = [r for r in E4 if r["model"] == fam]
        row = [fam, len(sub)]
        for sch in ("SEL-1", "SEL-2"):
            row += [sum(r[f"S0_{sch}_positive"] for r in sub), sum(r[f"S1_{sch}_positive"] for r in sub),
                    sum(r[f"S0_{sch}_positive"] == 0 for r in sub), sum(r[f"S1_{sch}_positive"] == 0 for r in sub),
                    r3(mean([r[f"S0_{sch}_regret_sum"] for r in sub])), r3(mean([r[f"S1_{sch}_regret_sum"] for r in sub])),
                    r2(max(r[f"S0_{sch}_regret_max"] for r in sub)), r2(max(r[f"S1_{sch}_regret_max"] for r in sub))]
        row += [sum(r["best_hits"] == 8 for r in sub)]
        for sch in ("SEL-1", "SEL-2"):
            row += [sum(r["best_hits"] == 8 and r[f"S0_{sch}_agree"] < 8 for r in sub), sum(r["best_hits"] == 8 and r[f"S1_{sch}_agree"] < 8 for r in sub)]
        rows.append(row)
    w(table(["model", "pairs", "SEL-1 >0: S0", "S1", "SEL-1 all clear: S0", "S1", "SEL-1 Σ mean S0", "S1", "max S0", "max S1",
             "SEL-2 >0: S0", "S1", "SEL-2 all clear: S0", "S1", "SEL-2 Σ mean S0", "S1", "max S0", "max S1", "8/8 best quota", "right quota, wrong call SEL-1: S0", "S1", "SEL-2: S0", "S1"], rows))
    w("   ('Σ' = the sum of the eight blocks' Regret of one pair, averaged over the pairs; 'all clear' = no block with a positive Regret)")
    w("")

    # the user's preliminary check, reproduced
    w("3. The user's preliminary offline check, reproduced with the interface (their recheck.py: the six light repeats of Step 4, three forms, five")
    w("   workloads = 90 rows; S1 = the run's Expert step x 10, its SigLIP, its pg0 per layer)")
    rows = []
    light = [r for r in E1 if r["calibration"] != "frozen" and r["scheme"] != "Full-72"]
    for label, sub in (("Light-23", [r for r in light if r["scheme"] == "Light-23"]), ("Light-28", [r for r in light if r["scheme"] == "Light-28"]), ("both", light)):
        a, b = serial_summary(sub, "S0"), serial_summary(sub, "S1")
        d1a, d1b, d2a, d2b = decision_summary(sub, "S0", "SEL-1"), decision_summary(sub, "S1", "SEL-1"), decision_summary(sub, "S0", "SEL-2"), decision_summary(sub, "S1", "SEL-2")
        rows.append([label, a["n"], r3(a["mae"]), r3(b["mae"]), f"{d1a['positive']} → {d1b['positive']}", r2(d1a["max"]), r2(d1b["max"]), f"{d2a['positive']} → {d2b['positive']}", r2(d2a["max"]), r2(d2b["max"])])
    w(table(["rows", "n", "serial MAE S0", "S1", "SEL-1 Regret > 0", "its max S0", "S1", "SEL-2 Regret > 0", "its max S0", "S1"], rows))
    w("   (the user's figures: serial MAE 3.46 → 0.59 ms; SEL-1 9 → 0; SEL-2 2 remaining)")
    w("")

    # what S1 changes, one by one
    w("4. Every decision S1 changes — E1 and E3, one line each (the measured joints in brackets)")
    rows = []
    for r in E1 + E3:
        for sch in ("SEL-1", "SEL-2"):
            if r[f"S0_{sch}_choice"] != r[f"S1_{sch}_choice"]:
                rows.append([r["set"], r["calibration"], r["scheme"], r["model"], r["unit"], sch, r[f"S0_{sch}_choice"], f"Regret {r2(r[f'S0_{sch}_regret'])}",
                             r[f"S1_{sch}_choice"], f"Regret {r2(r[f'S1_{sch}_regret'])}", r2(r["S0_serial"]), r2(r["S1_serial"]), r2(r["meas_serial"])])
    w(table(["set", "calibration", "scheme", "model", "workload / block", "rule", "S0 chooses", "", "S1 chooses", "", "serial S0", "S1", "measured"], rows) if rows else "   none")
    w("")
    w("   E4: the (configuration, model) pairs whose SEL-1 / SEL-2 record over the eight blocks differs between S0 and S1")
    ch = [r for r in E4 if any(r[f"S0_{s}_agree"] != r[f"S1_{s}_agree"] or abs(r[f"S0_{s}_regret_sum"] - r[f"S1_{s}_regret_sum"]) > 1e-9 for s in ("SEL-1", "SEL-2"))]
    better = [r for r in ch if all(r[f"S1_{s}_regret_sum"] <= r[f"S0_{s}_regret_sum"] + 1e-9 for s in ("SEL-1", "SEL-2"))]
    worse = [r for r in ch if any(r[f"S1_{s}_regret_sum"] > r[f"S0_{s}_regret_sum"] + 1e-9 for s in ("SEL-1", "SEL-2"))]
    w(f"   {len(E4)} pairs; S1 changes the record of {len(ch)}: {len(better)} with no Regret sum larger under S1, {len(worse)} with one larger; {len(E4) - len(ch)} unchanged")
    rows = []
    for r in sorted(worse, key=lambda r: -max(r[f"S1_{s}_regret_sum"] - r[f"S0_{s}_regret_sum"] for s in ("SEL-1", "SEL-2")))[:5]:
        rows.append([r["key"], r["model"], r["tags"], r2(r["S0_SEL-1_regret_sum"]), r2(r["S1_SEL-1_regret_sum"]), r2(r["S0_SEL-2_regret_sum"]), r2(r["S1_SEL-2_regret_sum"]), r3(r["S0_serial_mae"]), r3(r["S1_serial_mae"])])
    w("   the five largest increases of the Regret sum:")
    w(table(["configuration", "model", "tags", "SEL-1 Σ S0", "S1", "SEL-2 Σ S0", "S1", "serial MAE S0", "S1"], rows) if rows else "   none")
    w("")
    w("   where S1's record is worse — the pairs by the solo quotas their configuration calibrates (quota 1, quota 2, quota 8 in S) and by the")
    w("   sum of their eight blocks' Regret over SEL-1 and SEL-2:")

    def quotas(key):
        S, P_ = key.split("|")[0][1:], key.split("|P")[1].split("|")[0]
        return {int(c) for c in S}, {int(c) for c in P_}
    by = {}
    for r in E4:
        S, P_ = quotas(r["key"])
        k = (1 in S, 2 in S, 8 in S)
        n, o = sum(r[f"S1_{s}_regret_sum"] for s in ("SEL-1", "SEL-2")), sum(r[f"S0_{s}_regret_sum"] for s in ("SEL-1", "SEL-2"))
        d = by.setdefault(k, [0, 0, 0, 0, 0, 0, 0])
        d[0] += 1
        d[1 if n > o + 1e-9 else 2 if n < o - 1e-9 else 3] += 1
        d[4 + (0 if r["model"] == "tab" else 1 if r["model"] == "lin" else 2)] += n > o + 1e-9
    rows = []
    for k in sorted(by):
        d = by[k]
        rows.append(["yes" if k[0] else "no", "yes" if k[1] else "no", "yes" if k[2] else "no", d[0], d[1], f"{100 * d[1] / d[0]:.0f} %", d[2], d[3], d[4], d[5], d[6]])
    w(table(["quota 1 in S", "quota 2 in S", "quota 8 in S", "pairs", "larger under S1", "share", "smaller", "unchanged", "larger: tab", "lin", "abs"], rows))
    w("")
    for m_ in ("S1", "S0"):
        if m_ == "S1":
            w("   every combination of S0's choice and S1's choice over the 70240 block decisions, and the Regret the S1 choices carry:")
        else:
            w("   the same transitions read the other way: the Regret they carried under S0")
        rows = []
        for sch in ("SEL-1", "SEL-2"):
            for a_, b_ in sorted({(r[f"S0_{sch}_choice"], r[f"S1_{sch}_choice"]) for r in blocks}, key=str):
                sub = [r for r in blocks if r[f"S0_{sch}_choice"] == a_ and r[f"S1_{sch}_choice"] == b_]
                rows.append([sch, a_, b_, len(sub), sum(r[f"{m_}_{sch}_regret"] <= 1e-9 for r in sub), sum(1e-9 < r[f"{m_}_{sch}_regret"] <= 1.0 for r in sub),
                             sum(r[f"{m_}_{sch}_regret"] > 1.0 for r in sub), r3(mean([r[f"{m_}_{sch}_regret"] for r in sub]))])
        w(table(["rule", "S0 chooses", "S1 chooses", "decisions", f"Regret 0 under {m_}", "within 1 ms", "above 1 ms", "mean"], rows))
    w("   why the record gets worse where it does — the flips from a co-run to serial and the decisions that stay serial: the serial error")
    w("   (predicted - measured) under S0 and S1, and the error of the predicted co-run at the quota the rule compares with (pred - meas); means")
    rows = []
    for sch, a_, b_, q in (("SEL-1", "2", "serial", 2), ("SEL-1", "serial", "serial", 2), ("SEL-1", "serial", "2", 2),
                           ("SEL-2", "2", "serial", 2), ("SEL-2", "1", "serial", 1), ("SEL-2", "serial", "serial", 2), ("SEL-2", "serial", "serial", 1)):
        sub = [r for r in blocks if r[f"S0_{sch}_choice"] == a_ and r[f"S1_{sch}_choice"] == b_]
        if not sub:
            continue
        rows.append([sch, a_, b_, f"{q} TPCs", len(sub), r3(mean([r["S0_err"] for r in sub])), r3(mean([r["S1_err"] for r in sub])),
                     r3(mean([r[f"err_co{q}"] for r in sub])), r3(mean([r[f"gain{q}_meas"] for r in sub]))])
    w(table(["rule", "S0 chooses", "S1 chooses", "the co-run", "decisions", "serial err S0", "S1", "co-run err", "measured gain of the co-run"], rows))
    w("   (the predicted gain is the serial time less the co-run's; a co-run predicted too slow is what keeps a model on serial — and under S0 a")
    w("   serial time that was too high made the same co-run look good)")
    w("")

    # what is still wrong under S1
    w("5. The decisions still wrong under S1 — E1 and E3: every choice with a positive Regret, with its cause read off the numbers")
    rows = []
    for r in E1 + E3:
        for sch in ("SEL-1", "SEL-2"):
            if r[f"S1_{sch}_regret"] <= 1e-9:
                continue
            ch_ = r[f"S1_{sch}_choice"]
            cause = ("co-run chosen, the measured best co-run is another quota" if ch_ != "serial" else "serial chosen")
            rows.append([r["set"], r["calibration"], r["scheme"], r["model"], r["unit"], sch, ch_, r2(r[f"S1_{sch}_regret"]), "yes" if r[f"S1_{sch}_agree"] else "no",
                         r2(r["best_q_pred"]), r2(r["best_q_meas"]), r2(r["S1_serial"] - r["meas_serial"]), cause])
    w(table(["set", "calibration", "scheme", "model", "workload / block", "rule", "S1 chooses", "Regret", "as measured rule", "best quota pred", "meas", "serial err", "cause"], rows) if rows else "   none")
    w("")
    w("   E4, under S1: every (configuration, model, block) decision with a positive Regret by cause — the predicted best quota against the measured one")
    w("   ('ranking': the co-run chosen is not the measured best co-run; 'call': serial chosen or a co-run chosen against the measured order of serial and")
    w("   the chosen co-run); and how many of them lie within the 1 ms margin")
    by = {}
    near = {}
    for r in blocks:
        for sch in ("SEL-1", "SEL-2"):
            x = r[f"S1_{sch}_regret"]
            if x <= 1e-9:
                continue
            ch_ = r[f"S1_{sch}_choice"]
            cs = CANDS13[sch]
            cause = "ranking" if ch_ != "serial" and r["best_q_meas"] in cs and ch_ != r["best_q_meas"] else "call"
            by[(r["model"], sch, cause)] = by.get((r["model"], sch, cause), 0) + 1
            near[(r["model"], sch, x <= 1.0)] = near.get((r["model"], sch, x <= 1.0), 0) + 1
    rows = []
    for fam in FAMS:
        for sch in ("SEL-1", "SEL-2"):
            npos = sum(v for (m_, s_, c_), v in by.items() if m_ == fam and s_ == sch)
            if not npos:
                rows.append([fam, sch, 0, 0, 0, 0.0, 0.0, 0, 0])
                continue
            sub = [r for r in blocks if r["model"] == fam and r[f"S1_{sch}_regret"] > 1e-9]
            rows.append([fam, sch, npos, by.get((fam, sch, "ranking"), 0), by.get((fam, sch, "call"), 0), r3(mean([r[f"S1_{sch}_regret"] for r in sub])),
                         r2(max(r[f"S1_{sch}_regret"] for r in sub)), near.get((fam, sch, True), 0), near.get((fam, sch, False), 0)])
    w(table(["model", "rule", "Regret > 0 under S1", "ranking", "call", "mean", "max", "within 1 ms", "above 1 ms"], rows))
    w("   the worst eight under S1 (SEL-2):")
    worst = sorted([r for r in blocks if r["S1_SEL-2_regret"] > 1e-9], key=lambda r: -r["S1_SEL-2_regret"])[:8]
    rows = [[r["calibration"], r["model"], r["unit"], r["S1_SEL-2_choice"], r2(r["S1_SEL-2_regret"]), r2(r["best_q_pred"]), r2(r["best_q_meas"]), r2(r["S1_err"])] for r in worst]
    w(table(["configuration", "model", "block", "S1 chooses", "Regret", "best quota pred", "meas", "serial err"], rows) if rows else "   none")
    w("")
    w("   the same count under S0, for the comparison:")
    rows = []
    for fam in FAMS:
        for sch in ("SEL-1", "SEL-2"):
            sub = [r for r in blocks if r["model"] == fam and r[f"S0_{sch}_regret"] > 1e-9]
            rows.append([fam, sch, len(sub), sum(r[f"S0_{sch}_choice"] != "serial" and r["best_q_meas"] in CANDS13[sch] and r[f"S0_{sch}_choice"] != r["best_q_meas"] for r in sub),
                         sum(not (r[f"S0_{sch}_choice"] != "serial" and r["best_q_meas"] in CANDS13[sch] and r[f"S0_{sch}_choice"] != r["best_q_meas"]) for r in sub),
                         r3(mean([r[f"S0_{sch}_regret"] for r in sub])) if sub else 0.0, r2(max(r[f"S0_{sch}_regret"] for r in sub)) if sub else 0.0,
                         sum(r[f"S0_{sch}_regret"] <= 1.0 for r in sub), sum(r[f"S0_{sch}_regret"] > 1.0 for r in sub)])
    w(table(["model", "rule", "Regret > 0 under S0", "ranking", "call", "mean", "max", "within 1 ms", "above 1 ms"], rows))
    w("")

    w("   the decisions with a Regret above 1 ms, S0 against S1, and where they sit — by the solo quotas and the pair quotas of the configuration")
    rows = []
    for fam in FAMS:
        for sch in ("SEL-1", "SEL-2"):
            a_ = [r for r in blocks if r["model"] == fam and r[f"S0_{sch}_regret"] > 1.0]
            b_ = [r for r in blocks if r["model"] == fam and r[f"S1_{sch}_regret"] > 1.0]
            cs = collections.Counter(r["calibration"].split("|")[0][1:] for r in b_)
            cp = collections.Counter(r["calibration"].split("|")[1][1:] for r in b_)
            rows.append([fam, sch, len(a_), len(b_), " ".join(f"S{k} {v}" for k, v in cs.most_common(6)), " ".join(f"P{k} {v}" for k, v in cp.most_common(6)),
                         " ".join(f"{c}:{v}" for c, v in collections.Counter(str(r[f"S1_{sch}_choice"]) for r in b_).most_common(4))])
    w(table(["model", "rule", "> 1 ms: S0", "S1", "solo sets of the S1 ones (largest first)", "pair sets of the S1 ones", "S1 chooses"], rows))
    w("   (the solo and pair sets are written as S / P followed by their quotas, each with its count; a configuration's eight blocks are eight decisions)")
    w("")
    w("6. S1's rebuild of a PG block it did not measure — the 2026-12-13 blocks against their own 8-TPC rows (ms): layers x the representative's")
    w("   ms a layer (pg0, 3 layers) against the block's measured whole-GPU time")
    own8 = {r["w"]: r for r in calib.SOLO if r["role"] == "train" and r["q"] == 8}
    per = own8["pg0"]["unit"]
    rows = [[b, calib.LAYERS[b], r2(own8[b]["t"]), r2(calib.LAYERS[b] * per), f"{100 * (calib.LAYERS[b] * per / own8[b]['t'] - 1):+.1f} %"] for b in calib.PG if b in own8]
    w(table(["block", "layers", "measured @8 TPCs", "rebuilt", "error"], rows))
    w("   the Expert's job and SigLIP on 2026-12-13: measured " + r2(10 * own8["expert"]["unit"]) + " and " + r2(own8["siglip"]["t"]) + " ms; the S0 curves at 8 TPCs give "
      + r2(REF["Full-72"]["solo"].w_expert(8)) + " and " + r2(REF["Full-72"]["solo"].w_vlm("sig", 1, 8))
      + f" (Full-72), {REF['Light-23']['solo'].w_expert(8):.2f} and {REF['Light-23']['solo'].w_vlm('sig', 1, 8):.2f} (Light-23, no 8-TPC row in its 23 units)")
    w("   where S1's remaining error on these blocks comes from: the measured serial execution against the sum of the parts (ms)")
    rows = []
    for b, (kind, layers) in calib.DEC_SPEC.items():
        part = own8["siglip"]["t"] if kind == "sig" else layers * per
        rows.append([b, r2(calib.DEC_MEAS[(b, "serial")]), r2(SER_TE[b]), r2(calib.DEC_MEAS[(b, "serial")] - SER_TE[b]), r2(part),
                     r2(10 * own8["expert"]["unit"] - SER_TE[b]), r2(part - (calib.DEC_MEAS[(b, "serial")] - SER_TE[b]))])
    w(table(["block", "measured serial", "the Expert's end in it", "the block's part in it", "the block alone (S1 part)", "Expert: 10 x solo step - in it", "block: alone - in it"], rows))
    w("   (the solo medians are taken one graph at a time; inside the serial execution the Expert's ten steps end a little earlier — S1's serial is")
    w("   therefore 0.3-0.9 ms high on these blocks, never low)")
    w("")

    w("7. The deadline calls of Step 4 at 180 and 200 ms — the wrong calls summed over the rows (frozen: 3 schemes x 5 workloads; as run: 7 calibrations x 5),")
    w("   each row five candidates; optimistic = predicted at or under the budget, measured over")
    rows = []
    for label, rs in (("frozen", [r for r in E1 if r["calibration"] == "frozen"]), ("as run", [r for r in E1 if r["calibration"] != "frozen"])):
        for fam in FAMS:
            sub = [r for r in rs if r["model"] == fam]
            rows.append([label, fam] + [f"{sum(r[f'{m}_wrong{D}'] for r in sub)} ({sum(r[f'{m}_opt{D}'] for r in sub)})" for m in METHODS for D in BUDGETS])
    w(table(["models", "form", "wrong@180 S0", "S1", "wrong@200 S0", "S1"], rows))
    w("")
    w(f"records: out/e1_step4.csv ({len(E1)} rows), out/e3_frozen_1213.csv ({len(E3)}), out/e4_configs.csv ({len(E4)}: {n_cfg} configurations with a fitted model), out/e4_blocks.csv.gz ({len(blocks)})")
    (OUT / "s51_tables.txt").write_text("\n".join(L) + "\n")
    with (HERE / "RUNS.log").open("a") as f:
        f.write(f"{now()}  run{' (again: ' + again + ')' if again else ''}  finished  {t_run:.0f} s  E1 {len(E1)}  E3 {len(E3)}  E4 {len(E4)} pairs / {len(blocks)} block decisions\n")
    print("\n".join(L))


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in ("freeze", "run", "amend"):
        raise SystemExit(__doc__)
    if sys.argv[1] == "freeze":
        phase_freeze()
    elif sys.argv[1] == "amend":
        if len(sys.argv) < 3 or not sys.argv[2].strip():
            raise SystemExit("amend needs a reason")
        phase_amend(" ".join(sys.argv[2:]))
    else:
        again = sys.argv[sys.argv.index("--again") + 1] if "--again" in sys.argv else None
        if "--again" in sys.argv and (sys.argv.index("--again") + 1 >= len(sys.argv) or len(sys.argv) < 4):
            raise SystemExit("--again needs a reason")
        phase_run(again)
