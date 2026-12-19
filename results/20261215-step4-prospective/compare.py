#!/usr/bin/env python3
"""Step 4 compare — the board's measurements against the predictions frozen before any window, the calibration repeats
refitted from their own rows, their times, and the user's suggested screen.

Run:  python3 -B compare.py              (after pull.sh has copied the batch folder from the board into board/)
      python3 -B compare.py --rehearse   (the synthetic tree of rehearse/board, written by rehearse_compare.py)
The interpreter is the system python3, the one Steps 1-3 and design.py were run with (the stage-A reproduction check in
calib.full_checks is sensitive to the numerics of another numpy / scipy).
Reads: the frozen files of this folder (hashes checked against PROTOCOL_FROZEN.json), board/<window>/{summary_pairs.json,
pairs.csv, quota.csv, timing.json}, board/*.stamp.log, board/driver.log. Step 3's calib.py (fit_config) and Step 1's
perf_models.py / fit_and_validate.py are imported read-only. The frozen predictions are never edited; a comparison is
rebuilt from the files. Writes compare_report.txt and out/*.csv beside it (rehearse/ in the rehearsal).
"""
import ast
import csv
import hashlib
import json
import pathlib
import re
import statistics as st
import sys
import time

sys.dont_write_bytecode = True
HERE = pathlib.Path(__file__).resolve().parent
REHEARSAL = "--rehearse" in sys.argv
BOARD = HERE / ("rehearse/board" if REHEARSAL else "board")
OUT = HERE / ("rehearse/out" if REHEARSAL else "out")
CAL = HERE.parent / "20261215-calibration-cost"
sys.path.insert(0, str(CAL))
import calib  # noqa: E402
import fit_and_validate as fv  # noqa: E402
import perf_models as pm  # noqa: E402

calib.load_protocol()
calib.load_train()
ORIG_SOLO, ORIG_PAIR = list(calib.SOLO), list(calib.PAIR)
sha = lambda p: hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()  # noqa: E731
PROTO = json.loads((HERE / "PROTOCOL_FROZEN.json").read_text())
for name, want in PROTO["files"].items():
    got = sha(HERE / name)
    if got != want:
        raise SystemExit(f"{name} is not the file the protocol froze: {got[:16]} against {want[:16]}")
FAMS = calib.FAMS
NAME = calib.FROZEN_NAME
NAME_INV = {v: k for k, v in NAME.items()}
MARGIN = 1.0
SCH = {"F": [2], "SEL-1": ["serial", 2], "SEL-2": ["serial", 1, 2, 3, 4]}
BUDGETS = (180, 200)
QS = (1, 2, 3, 4)
med = st.median


def rnd(x, n=2):
    if x is None:
        return "—"
    x = 0.0 if abs(x) < 0.5 * 10 ** -n else x                  # no "-0.00"
    return f"{x:.{n}f}"


def table(headers, rows, right_from=0):
    return calib.table(headers, rows, right_from)


def num(x):
    x = (x or "").strip() if isinstance(x, str) else x
    return None if x in ("", "None", None) else float(x)


def stats(preds, meas):
    """pred − meas: MAPE %, MAE, the largest underestimation (the model faster than the board) and overestimation, bias."""
    e = [p - m for p, m in zip(preds, meas)]
    if not e:
        return None
    under = [(-x, i) for i, x in enumerate(e) if x < 0] or [(0.0, -1)]
    return {"n": len(e), "mae": sum(abs(x) for x in e) / len(e), "mape": 100.0 * sum(abs(x) / m for x, m in zip(e, meas)) / len(e),
            "max_under": max(under)[0], "max_under_i": max(under)[1], "max_over": max(0.0, max(e)), "bias": sum(e) / len(e)}


def write_csv(name, rows, fields):
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


# ---- the frozen files
cells = list(csv.DictReader((HERE / "cells.csv").open()))
windows = [l.split("\t") for l in (HERE / "windows.txt").read_text().splitlines() if l.strip()]
preds = list(csv.DictReader((HERE / "predictions_frozen.csv").open()))
P = {(r["cell"], r["scheme"], r["model"]): r for r in preds}
decs = list(csv.DictReader((HERE / "decisions_frozen.csv").open()))
SCHEMES = {n: (v["solo_quotas"], v["pair_quotas"], v["pg_blocks"]) for n, v in PROTO["schemes"].items()}
SCHEMES = {n: (tuple(s), tuple(p), tuple(b)) for n, (s, p, b) in SCHEMES.items()}
CFG = {**SCHEMES, "Light-26": ((1, 2, 4, 6, 7, 8), (1, 4, 6, 7), ("pg0",))}   # Light-26 = Light-23 plus the 8-TPC solo rows its window launches anyway


def tags(c):
    return ast.literal_eval(c["tags"]) if c["tags"] else []


def wl_of(c):
    """The decision workload a cell belongs to (the D-… tag of a T cell, or the window's name for a D cell)."""
    for t in tags(c):
        if isinstance(t, str) and t.startswith("D-"):
            return t
    return c["window"].split("_")[0] if c["window"].startswith("D-") else None


def segments_of(row):
    """A cell's segments from cells.csv's block_layers and group (the design's own convention): block_layers = the lead-in,
    then each block's layer count, then the rest; group names the chain's sub-blocks, SigLIP first where it is measured."""
    bl = [int(x) for x in row["block_layers"].split(",")]
    out, j = [], 1
    for g in row["group"].split(","):
        if g == "siglip":
            out.append(("sig", 1))
        else:
            out.append(("pg", bl[j]))
            j += 1
    return out


def predict(model, solo, seg, q, mode):
    if mode == "serial":
        te = solo.w_expert(8)
        tv = te + sum(l * solo.w_vlm(k, 1, 8) for k, l in seg)
        return {"te": te, "tv": tv, "joint": tv, "front_end": None, "returned": None}
    r = pm.simulate(model, seg, q, solo, mode=mode)
    return {"te": r["te"], "tv": r["tv"], "joint": r["joint"], "front_end": r["front_end"], "returned": r["returned"]}


# the comparison's reading of the design must reproduce the frozen file: REF (the fit on the 2026-12-13 rows) against predictions_frozen.csv
REF = {n: calib.fit_config({"S": list(S), "P": list(P_), "B": list(B)}) for n, (S, P_, B) in SCHEMES.items()}
for (cell_id, scheme, model), row in P.items():
    c = next(x for x in cells if x["cell"] == cell_id)
    mine = predict(REF[scheme]["models"][NAME_INV[model]], REF[scheme]["solo"], segments_of(c), int(c["q"]), c["mode"])
    if abs(mine["joint"] - float(row["joint"])) > 2e-3:
        raise SystemExit(f"compare.py reads {cell_id} ({scheme}/{model}) as {mine['joint']:.4f} ms, the frozen file says {row['joint']}: the design is not reproduced")
for r in decs:
    seg = segments_of(next(c for c in cells if wl_of(c) == r["workload"] and c["mode"] == "fixed"))
    serial = predict(REF[r["scheme"]]["models"][NAME_INV[r["model"]]], REF[r["scheme"]]["solo"], seg, 8, "serial")["joint"]
    if abs(serial - float(r["serial"])) > 2e-3:
        raise SystemExit(f"compare.py reads the serial of {r['workload']} ({r['scheme']}/{r['model']}) as {serial:.4f} ms, the frozen file says {r['serial']}")


# ---- the measurements
def window_meas(name):
    """{mode: {...}} of a pair window from its summary and its rows: te, tv, joint (medians, ms), n; for a two-block group
    also front_end, tail_end, dt = front end − Expert end (median over the rows), dt_pos = the rows with a positive dt,
    returned_share = the rows where the tool launched a block unrestricted after the Expert's end (return_latency_ms set)."""
    d = BOARD / name
    if not (d / "summary_pairs.json").exists():
        return {}
    doc = json.loads((d / "summary_pairs.json").read_text())
    rows = list(csv.DictReader((d / "pairs.csv").open())) if (d / "pairs.csv").exists() else []
    out = {}
    for key, e in doc["executions"].items():
        parts = key.split("/")
        blocks, mode, launch = parts[0], parts[1], parts[2]
        m = re.search(r"@(\d+) TPCs", parts[-1])
        quota = int(m.group(1)) if m else None                       # a serial execution carries no quota
        m = {"key": key, "blocks": blocks, "launch": launch, "quota": quota, "n": e["makespan_ms"]["n"],
             "te": e["expert_done_ms"]["median"], "tv": e["vlm_done_ms"]["median"], "joint": e["makespan_ms"]["median"],
             "te_min": e["expert_done_ms"].get("min"), "te_max": e["expert_done_ms"].get("max"),
             "joint_min": e["makespan_ms"].get("min"), "joint_max": e["makespan_ms"].get("max")}
        rs = [r for r in rows if r["mode"] == mode and r["launch"] == launch and num(r["quota"]) == quota]
        m["rounds"] = len(rs)
        if rs:
            m["after_e"] = med(num(r["vlm_after_expert_ms"]) for r in rs)
        if "+" in blocks and rs:                         # a chain of sub-blocks: one end and one start per block
            ends = [[num(x) for x in r["vlm_block_end_ms"].split()] for r in rs]
            dts = [x[0] - num(r["expert_done_ms"]) for x, r in zip(ends, rs)]
            m["front_end"], m["tail_end"] = med(x[0] for x in ends), med(x[-1] for x in ends)
            m["dt"], m["dt_pos"] = med(dts), sum(x > 0 for x in dts)
            rets = [num(r["return_latency_ms"]) for r in rs]
            m["returned_share"] = sum(x is not None for x in rets) / len(rs)
            m["return_latency"] = med([x for x in rets if x is not None]) if any(x is not None for x in rets) else None
        out[mode] = m
    return out


MEAS = {w[1]: window_meas(w[1]) for w in windows if w[0] == "cell"}


def cell_meas(c):
    return MEAS.get(c["window"], {}).get(c["mode"])


T_CELL = lambda c: any(isinstance(t, str) and t.startswith("T") for t in tags(c))  # noqa: E731
TWO = lambda c: any(isinstance(t, str) and t.startswith("4.3 two-segment") for t in tags(c))  # noqa: E731
GROUPS = [("T1-T6 single PG blocks, never measured", lambda c: T_CELL(c) and c["mode"] == "fixed" and c["group"] == "pg1"),
          ("T7-T10 SigLIP chains, never measured", lambda c: T_CELL(c) and c["mode"] == "fixed" and c["group"] != "pg1"),
          ("4.4 co-run candidates, never measured before", lambda c: "4.4" in tags(c) and c["mode"] == "fixed" and not c["retro"]),
          ("4.4 co-run candidates measured on 2026-12-14 (labelled repeats of V6)", lambda c: "4.4" in tags(c) and c["mode"] == "fixed" and c["retro"]),
          ("serial executions", lambda c: c["mode"] == "serial"),
          ("two-segment, fixed", lambda c: TWO(c) and c["mode"] == "fixed"),
          ("two-segment, return", lambda c: TWO(c) and c["mode"] == "return"),
          ("every single-block co-run cell never measured before (T1-T10 and the new 4.4 cells)",
           lambda c: c["mode"] == "fixed" and not c["retro"] and not TWO(c)),
          ("every never-measured cell (the above and the serial and two-segment cells)", lambda c: not c["retro"])]
GTAG = {0: "T1-T6", 1: "T7-T10", 2: "4.4 new", 3: "4.4 repeats", 4: "serial", 5: "2-seg fixed", 6: "2-seg return", 7: "single-block new", 8: "all new"}
measured_cells = [c for c in cells if cell_meas(c)]
L = [f"Step 4 — the board against the frozen predictions (written {time.strftime('%Y-%m-%d %H:%M:%S')} by compare.py{' — REHEARSAL on a synthetic tree' if REHEARSAL else ''}; "
     f"the frozen files' hashes checked against PROTOCOL_FROZEN.json)",
     f"cell windows measured: {sum(1 for w in windows if w[0] == 'cell' and MEAS[w[1]])} of {sum(1 for w in windows if w[0] == 'cell')}; "
     f"cells measured: {len(measured_cells)} of {len(cells)}; "
     f"calibration windows: {sum(1 for w in windows if w[0] != 'cell' and (BOARD / w[1] / 'timing.json').exists())} of {sum(1 for w in windows if w[0] != 'cell')}", ""]

# ---- A. the cells against the nine frozen models
L += ["A. The joint time against the frozen predictions — MAPE %, MAE, the largest underestimation (the model faster than the board) and overestimation, ms"]


def model_rows(legend, pred_of, schemes=tuple(SCHEMES), fams=FAMS, tag="A"):
    """A table of joint-time statistics per group and model: pred_of(cell, scheme, fam) -> the predicted joint, or None."""
    rows, flat = [], []
    for gi, (g, f) in enumerate(GROUPS):
        cs = [c for c in cells if f(c) and cell_meas(c)]
        if not cs:
            continue
        for scheme in schemes:
            for fam in fams:
                ms = [cell_meas(c)["joint"] for c in cs]
                ps = [pred_of(c, scheme, fam) for c in cs]
                if any(x is None for x in ps):
                    continue
                st_ = stats(ps, ms)
                rows.append([GTAG[gi], f"{scheme}/{fam}", st_["n"], rnd(st_["mape"]), rnd(st_["mae"]), rnd(st_["max_under"]), rnd(st_["max_over"]), rnd(st_["bias"])])
                flat.append({"repeat": "" if tag == "A" else scheme, "group": GTAG[gi], "scheme": scheme, "model": fam, "n": st_["n"], "mape": round(st_["mape"], 4),
                             "mae": round(st_["mae"], 4), "max_under": round(st_["max_under"], 4), "max_over": round(st_["max_over"], 4), "bias": round(st_["bias"], 4),
                             "max_under_cell": cs[st_["max_under_i"]]["cell"] if st_["max_under_i"] >= 0 else ""})
    L.extend(legend)
    L.extend(table(["group", "scheme/model", "n", "MAPE", "MAE", "max under", "max over", "bias"], rows, 2).split("\n"))
    L.append("")
    return flat


frozen_pred = lambda c, scheme, fam: float(P[c["cell"], scheme, NAME[fam]]["joint"])  # noqa: E731
A_flat = model_rows(["   Full-72 = the three forms fitted on the 2026-12-13 rows; Light-23 and Light-28 = the same forms fitted from those rows' 23 or 28 cells (Step 3);",
                      "   the predictions of all nine were frozen before any window"], frozen_pred)
L.append("   cell by cell — measured joint, Expert end and VLM end (ms); then the error predicted − measured of Full-72, Light-23, Light-28 for tab, lin, abs (ms);")
L.append("   'before' = the same cell's measurement of 2026-12-14 (V6), dt = front end − Expert end, returned = the share of rounds with a block launched unrestricted")
for c in cells:
    m = cell_meas(c)
    if not m:
        continue
    errs = [float(P[c["cell"], s, NAME[f]]["joint"]) - m["joint"] for s in SCHEMES for f in FAMS]
    L.append(f"  {c['cell']:14s} {c['mode']:6s} q={c['q']}  joint {m['joint']:8.2f} (E {m['te']:7.2f} / V {m['tv']:8.2f})  n={m['n']}  " + " ".join(f"{e:+6.2f}" for e in errs)
             + (f"   before: {c['retro']}" if c["retro"] else "")
             + (f"   dt {m['dt']:+.2f} ({m['dt_pos']}/{m['rounds']} rounds), returned {100 * m['returned_share']:.0f} %" if TWO(c) and "dt" in m else "")
             + (f"   V after E {m['after_e']:+.2f}" if "after_e" in m else ""))
L.append("")
# a measurement to look at: the nine frozen predictions are independent of today's windows, so a joint far from all of them is not a model error
odd = []
for c in cells:
    m = cell_meas(c)
    if m:
        mean9 = st.mean(float(P[c["cell"], s_, NAME[f]]["joint"]) for s_ in SCHEMES for f in FAMS)
        odd.append((100 * (m["joint"] / mean9 - 1), c))
odd.sort(key=lambda x: -abs(x[0]))
if odd:
    L.append("   the measured joint against the mean of the nine frozen predictions, the six furthest first (a large gap on one cell points at the window, not at the models): "
             + "; ".join(f"{c['cell']} {x:+.2f} %" for x, c in odd[:6]) + f"; median |gap| {st.median(abs(x) for x, _ in odd):.2f} %")
L.append("")
rep_rows = []
for c in cells:
    if c["retro"] and cell_meas(c):
        before = float(c["retro"].split()[1])
        rep_rows.append([c["cell"], c["retro"].split()[0], rnd(before), rnd(cell_meas(c)["joint"]), f"{100 * (cell_meas(c)['joint'] / before - 1):+.2f}"])
if rep_rows:
    L += ["   the cells measured on 2026-12-14 (V6) and again today — the board against itself across two days (the median joint, ms):",
          table(["cell", "the 2026-12-14 cell", "then", "now", "change %"], rep_rows, 2),
          f"   mean |change| {st.mean(abs(float(r[4])) for r in rep_rows):.2f} %, largest {max(abs(float(r[4])) for r in rep_rows):.2f} %", ""]
ser = [c for c in cells if c["mode"] == "serial" and cell_meas(c)]
if ser:
    rows = []
    for scheme in SCHEMES:
        for fam in FAMS:
            es = [float(P[c["cell"], scheme, NAME[fam]]["te"]) - cell_meas(c)["te"] for c in ser]
            ev = [float(P[c["cell"], scheme, NAME[fam]]["tv"]) - cell_meas(c)["tv"] for c in ser]
            rows.append([f"{scheme}/{fam}", rnd(sum(abs(x) for x in es) / len(es)), rnd(max(-x for x in es)), rnd(sum(abs(x) for x in ev) / len(ev)), rnd(max(-x for x in ev)),
                         rnd(max(abs(x) for x in ev))])
    L += ["   the serial executions: the Expert's end and the VLM's end — MAE and the largest underestimation of each (ms)",
          table(["scheme/model", "Expert MAE", "Expert max under", "VLM MAE", "VLM max under", "VLM max |err|"], rows, 1), ""]
L += ["   the largest underestimation of each scheme/model on every never-measured cell, and where (ms; the measured joint in brackets):"]
for scheme in SCHEMES:
    for fam in FAMS:
        cs = [c for c in cells if not c["retro"] and cell_meas(c)]
        s = stats([frozen_pred(c, scheme, fam) for c in cs], [cell_meas(c)["joint"] for c in cs])
        if not s:
            continue
        c = cs[s["max_under_i"]]
        L.append(f"  {scheme:9s} {fam}: {s['max_under']:6.2f} ms on {c['cell']} ({cell_meas(c)['joint']:.2f}); MAPE {s['mape']:.2f} %, MAE {s['mae']:.2f}, largest overestimation {s['max_over']:.2f}")
L.append("")


# ---- B. the decisions
cand_cells = {}                            # workload -> {"serial": cell, 1..4: the co-run cell at that quota}
for c in cells:
    w = wl_of(c)
    if w is not None:
        cand_cells.setdefault(w, {})[("serial" if c["mode"] == "serial" else int(c["q"]))] = c


DHEAD = ["workload", "model", "pred serial", "meas serial", "pred best", "meas best", "quota", "pred gain", "meas gain", "call", "call right",
         "F", "regret", "SEL-1", "regret", "SEL-2", "regret", "wrong@180", "wrong@200", "serial err", "co max under", "max under",
         "Expert idle at best quota: predicted / measured"]


def decision_row(wl, scheme, fam, pr, pt, after_m, mser, mco, mbest, mv, r):
    """One model on one workload: pr = its five predicted joints (serial, 1..4 TPCs), pt = its predicted (Expert end, VLM end) per
    candidate, after_m = the measured VLM end − Expert end per candidate (the time the Expert's TPCs sit idle = a return's window),
    mser / mco / mbest the measured ones, r the decision record (best_q, best_gain, co_run_called, the choices of F, SEL-1, SEL-2).
    -> (the record, the printed row)."""
    called = r["co_run_called"] in (True, "True")
    rec = {"workload": wl, "scheme": scheme, "model": fam, "meas_serial": round(mser, 3), **{f"meas_q{q}": round(mco[q], 3) for q in QS},
           "meas_best": mbest, "pred_best": int(r["best_q"]), "best_hit": int(r["best_q"]) == mbest, "meas_gain": round(mser - mco[mbest], 3),
           "pred_gain": float(r["best_gain"]), "co_run_called": called, "co_call_right": called == (mser - min(mco.values()) > 0)}
    out = [wl, f"{scheme}/{fam}", rnd(pr["serial"]), rnd(mser), f"{int(r['best_q'])}", f"{mbest}", "hit" if rec["best_hit"] else "MISS",
           rnd(float(r["best_gain"])), f"{rec['meas_gain']:+.2f}", "co" if called else "serial", "right" if rec["co_call_right"] else "WRONG"]
    for s_, cands in SCH.items():
        ch = r[f"{s_}_choice"]
        ch = "serial" if ch == "serial" else int(ch)
        regret = mv(ch) - min(mv(e) for e in cands)
        out += [f"{ch}", f"{regret:.2f}"]
        rec.update({f"{s_}_choice": ch, f"{s_}_regret": round(regret, 3)})
    for D in BUDGETS:
        wrong = [e for e in pr if (pr[e] <= D) != (mv(e) <= D)]
        opt = [e for e in wrong if pr[e] <= D]                  # the model says it fits the budget, the board does not
        out.append(f"{len(wrong)}" + (f" ({len(opt)} opt.)" if opt else ""))
        rec.update({f"wrong_{D}": len(wrong), f"optimistic_{D}": len(opt), f"wrong_list_{D}": " ".join(map(str, wrong))})
    eser, eco = pr["serial"] - mser, [pr[q] - mco[q] for q in QS]
    rec.update({"serial_err": round(eser, 3), "co_max_under": round(max(-x for x in eco), 3), "max_under": round(max(-x for x in [eser, *eco]), 3)})
    out += [f"{eser:+.2f}", rnd(rec["co_max_under"]), rnd(rec["max_under"])]
    b = int(r["best_q"])
    ap, am = pt[b][1] - pt[b][0], after_m.get(b)
    rec.update({"idle_pred": round(ap, 3), "idle_meas": None if am is None else round(am, 3), "idle_sign_right": None if am is None else (ap > 0) == (am > 0)})
    out += [f"{ap:+.1f} / " + ("—" if am is None else f"{am:+.1f}")]
    return rec, out


def decision_block(title, per_wl, lines):
    """The decisions per workload, one table per workload. per_wl: workload -> [(scheme, fam, pr, pt, r)] of the models to print."""
    recs = []
    lines.append(title)
    for wl in sorted(per_wl, key=lambda w: (len(w), w)):
        cs = cand_cells[wl]
        if not all(k in cs and cell_meas(cs[k]) for k in ["serial", *QS]):
            continue
        mser = cell_meas(cs["serial"])["joint"]
        mco = {q: cell_meas(cs[q])["joint"] for q in QS}
        mbest = min(mco, key=lambda q: (mco[q], q))
        mv = lambda e: mser if e == "serial" else mco[e]  # noqa: E731
        after_m = {e: cell_meas(cs[e]).get("after_e") for e in QS}
        lines.append(f"  {wl}: measured serial {mser:.2f}; co-run at 1 / 2 / 3 / 4 TPCs {mco[1]:.2f} / {mco[2]:.2f} / {mco[3]:.2f} / {mco[4]:.2f}; "
                     f"the best is {mbest} TPCs, {mser - mco[mbest]:+.2f} ms against serial; the VLM after the Expert at 1 / 2 / 3 / 4 TPCs: "
                     + " / ".join("—" if after_m[q] is None else f"{after_m[q]:+.1f}" for q in QS) + " ms")
        rows = []
        for scheme, fam, pr, pt, r in per_wl[wl]:
            rec, out = decision_row(wl, scheme, fam, pr, pt, after_m, mser, mco, mbest, mv, r)
            recs.append(rec)
            rows.append(out)
        lines.extend("  " + x for x in table(DHEAD, rows, 2).split("\n"))
        lines.append("")
    return recs


def decision_agg(recs, key):
    """Per key (a scheme/model label): best-quota hits, right co-run calls, Regret mean / max per scheme, the wrong deadline calls."""
    rows = []
    for k in sorted({key(r) for r in recs}):
        rs = [r for r in recs if key(r) == k]
        rows.append([k, len(rs), f"{sum(r['best_hit'] for r in rs)}/{len(rs)}", f"{sum(r['co_call_right'] for r in rs)}/{len(rs)}"]
                    + [f"{st.mean(r[f'{s_}_regret'] for r in rs):.2f} / {max(r[f'{s_}_regret'] for r in rs):.2f}" for s_ in ("F", "SEL-1", "SEL-2")]
                    + [f"{sum(r['wrong_180'] for r in rs)} ({sum(r['optimistic_180'] for r in rs)})", f"{sum(r['wrong_200'] for r in rs)} ({sum(r['optimistic_200'] for r in rs)})",
                       f"{st.mean(r['serial_err'] for r in rs):+.2f}", rnd(max(r["max_under"] for r in rs)),
                       f"{sum(bool(r['idle_sign_right']) for r in rs)}/{sum(r['idle_sign_right'] is not None for r in rs)}"])
    return table(["scheme/model", "n", "best quota hit", "co-run call right", "F regret mean / max", "SEL-1 mean / max", "SEL-2 mean / max", "wrong@180 (optimistic)",
                  "wrong@200 (optimistic)", "serial baseline error", "largest underestimation", "Expert-idle sign right"], rows, 1)


L += ["B. The decisions (4.4) — per workload the measured serial and co-run joints at 1..4 TPCs against the calls frozen before any window.",
      "   quota: the predicted best quota against the measured best; pred gain / meas gain: of co-run over serial, predicted and measured (ms); call: serial or co-run,",
      "   and whether it agrees with which is measured faster; F, SEL-1, SEL-2: the frozen choice and its Regret (the measured joint of the chosen candidate minus the",
      "   best measured candidate of the scheme, ms); wrong@180 and wrong@200: the candidates whose 'at or under the budget' call is wrong (optimistic = predicted at",
      "   or under, measured over); serial err: the serial baseline's error (predicted − measured); co max under / max under: the largest underestimation among the",
      "   co-run candidates / among all five candidates (ms); Expert idle at best quota: the VLM end − Expert end at the predicted best quota, predicted and measured",
      "   (positive: the Expert's TPCs sit idle while the VLM still runs — the window a return would have).",
      "   frozen calls of Full-72/abs: " + "; ".join(f"{r['workload']}: best q{r['best_q']}, gain {float(r['best_gain']):.2f} ms, SEL-2 {r['SEL-2_choice']}"
                                                for r in decs if r["scheme"] == "Full-72" and r["model"] == "M1a-abs")]
FROZ_PER_WL = {}
FROZ_CELL = {(wl, e): c for wl, cs in cand_cells.items() for e, c in cs.items()}
for r in decs:
    FROZ_PER_WL.setdefault(r["workload"], []).append(
        (r["scheme"], r["model"][4:], {e: float(r["serial"] if e == "serial" else r[f"q{e}"]) for e in ["serial", *QS]},
         {e: (float(r["serial"]), float(r["serial"])) if e == "serial" else (float(P[(FROZ_CELL[(r["workload"], e)]["cell"], r["scheme"], r["model"])]["te"]),
                                                                           float(P[(FROZ_CELL[(r["workload"], e)]["cell"], r["scheme"], r["model"])]["tv"])) for e in QS}, r))
B_res = decision_block("", FROZ_PER_WL, L)
if B_res:
    L += ["   per scheme/model over the workloads (Regret in measured ms; the wrong deadline calls out of 5 candidates x 5 workloads):",
          "  " + decision_agg(B_res, lambda r: f"{r['scheme']}/{r['model']}").replace("\n", "\n  "), ""]
else:
    L.append("   (no workload has all five candidates measured yet)")
    L.append("")

# ---- C. the two-segment boundary: the trigger and the return
L += ["C. The two-segment cells — the trigger (does the front block end after the Expert?) and the return granted, called right; the time the return buys",
      "   measured: dt = front block end − Expert end (median over the rounds); a return is granted when the tool launched the tail block unrestricted after the",
      "   Expert's end (return_latency_ms set in that round)"]
trows, TRIG = [], {}
for scheme in SCHEMES:
    for fam in FAMS:
        trig = ret = ntr = nre = 0
        for c in cells:
            if not TWO(c):
                continue
            m = cell_meas(c)
            if not m or "dt" not in m:
                continue
            p = P[c["cell"], scheme, NAME[fam]]
            if c["mode"] == "fixed":
                ntr += 1
                trig += (float(p["front_end"]) > float(p["te"])) == (m["dt"] > 0)
            else:
                nre += 1
                ret += (p["returned"] == "True") == (m["returned_share"] > 0.5)
        if ntr or nre:
            trows.append([f"{scheme}/{fam}", f"{trig}/{ntr}", f"{ret}/{nre}"])
            TRIG[f"{scheme}/{fam}"] = (trig, ntr, ret, nre)
L += [table(["scheme/model", "trigger right", "return right"], trows, 1), ""]
for c in cells:
    if TWO(c) and cell_meas(c):
        m = cell_meas(c)
        L.append(f"  {c['window']} {'+'.join(str(l) for _, l in segments_of(c))} q={c['q']} {c['mode']:6s}: joint {m['joint']:.2f}; front end {m['front_end']:.2f}, Expert end {m['te']:.2f}, "
                 f"dt {m['dt']:+.2f} (positive in {m['dt_pos']}/{m['rounds']} rounds); tail end {m['tail_end']:.2f}; a return in {100 * m['returned_share']:.0f} % of the rounds"
                 + (f", latency {m['return_latency']:.2f} ms" if m.get("return_latency") is not None else "")
                 + f"; predicted dt Full-72/abs {float(c['pred_dt_full72_abs']):+.2f}; regime: {c['regime']}")
TWINS = [(next(x for x in cells if x["window"] == c["window"] and x["mode"] == "fixed"), c) for c in cells if TWO(c) and c["mode"] == "return" and cell_meas(c)]
if TWINS and all(cell_meas(f) for f, _ in TWINS):
    rows = []
    gains = [cell_meas(f)["joint"] - cell_meas(r)["joint"] for f, r in TWINS]
    for scheme in SCHEMES:
        for fam in FAMS:
            pg_ = [float(P[f["cell"], scheme, NAME[fam]]["joint"]) - float(P[r["cell"], scheme, NAME[fam]]["joint"]) for f, r in TWINS]
            rows.append([f"{scheme}/{fam}", " ".join(f"{x:+.2f}" for x in pg_), rnd(st.mean(abs(g - x) for g, x in zip(gains, pg_))), rnd(max(abs(g - x) for g, x in zip(gains, pg_)))])
    L += ["", "   what the return buys per split (fixed − return, ms; positive = the return made it faster): measured, then each scheme/model's predicted gain and its error (mean |err|, max |err|)",
          "   measured: " + " ".join(f"{'+'.join(str(l) for _, l in segments_of(r))}@{r['q']} {g:+.2f}" for (f, r), g in zip(TWINS, gains)),
          table(["scheme/model", "predicted gain per split", "mean |err|", "max |err|"], rows, 1), ""]
L.append("")


# ---- D. the calibration repeats: their own fit, its parameters, identifiability, plausibility, fit time, the phases
def load_run(solo_win, pair_win):
    """The rows of a calibration repeat in the shape calib.fit_config reads (calib.SOLO / calib.PAIR), or (None, None)."""
    sd, pd_ = BOARD / solo_win, BOARD / pair_win
    if not ((sd / "quota.csv").exists() and (pd_ / "summary_pairs.json").exists()):
        return None, None
    solo = []
    for r in csv.DictReader((sd / "quota.csv").open()):
        cls = "expert" if r["block"] == "expert" else ("sig" if r["block"] == "siglip" else "pg")
        layers = 1 if cls != "pg" else calib.LAYERS[r["block"]]
        solo.append({"id": f"{r['block']}@q{int(r['tpcs'])}", "w": r["block"], "cls": cls, "layers": layers, "q": int(r["tpcs"]), "n": int(r["n"]),
                     "t": float(r["median"]), "unit": float(r["median"]) / layers, "role": "train"})   # as calib.load_train: a unit = a PG layer, a SigLIP, an Expert step
    pair = []
    doc = json.loads((pd_ / "summary_pairs.json").read_text())
    for key, e in doc["executions"].items():
        parts = key.split("/")
        blocks = parts[0]
        m = re.search(r"@(\d+) TPCs", parts[-1])
        pair.append({"id": key, "block": blocks, "kind": "sig" if blocks == "siglip" else "pg", "layers": calib.LAYERS[blocks], "q": int(m.group(1)),
                     "n": e["makespan_ms"]["n"], "te": e["expert_done_ms"]["median"], "tv": e["vlm_done_ms"]["median"], "tj": e["makespan_ms"]["median"]})
    return solo, pair


def fit_run(solo, pair, scheme):
    S, P_, B = CFG[scheme]
    calib.SOLO, calib.PAIR = solo, pair
    t0 = time.perf_counter()
    info = calib.fit_config({"S": list(S), "P": list(P_), "B": list(B)})
    dt = time.perf_counter() - t0
    calib.SOLO, calib.PAIR = ORIG_SOLO, ORIG_PAIR
    return info, dt


def phases(name):
    """The phases of a window in seconds from its stamp log and timing.json. Solo: init (start → 'loaded'), capture (→ the
    graphs-captured line), measure (→ the results line), teardown (→ END). Pair: init, capture, witness (→ the first witness line),
    measure (→ the summary table's first line), probes (the CPU-cost and mask probes the tool runs after its iterations), teardown."""
    log = BOARD / f"{name}.stamp.log"
    tj = BOARD / name / "timing.json"
    if not log.exists() or not tj.exists():
        return None
    marks = {}
    for line in log.read_text().splitlines():
        m = re.match(r"(\d+\.\d+) (.*)", line, re.S)
        if not m:
            continue
        t, text = float(m.group(1)), m.group(2)
        key = ("start" if text.startswith("START") else "loaded" if text.startswith("loaded; token layout") else
               "captured" if text.startswith("graphs captured; each graph") or text.startswith("[phase] graphs captured") else
               "witness" if "witnesses read after it" in text else "results" if re.match(r"\s*execution\s+expert done", text) or re.match(r"prompt \d+ tokens; \d+ replays per cell", text) else
               "summary" if text.startswith("Expert unit") or text.startswith("wrote ") else "end" if text.startswith("END") else None)
        if key and key not in marks:
            marks[key] = t
        if re.match(r"\s*iteration \d+:", text):
            marks["last_iter"] = t
    need = {"start", "loaded", "captured", "results", "end"}
    if not need <= set(marks):
        return {"missing": sorted(need - set(marks))}
    tjv = json.loads(tj.read_text())
    m0 = marks.get("witness", marks["captured"])
    last = marks.get("last_iter", marks["results"])
    out = {"init": marks["loaded"] - marks["start"], "capture": marks["captured"] - marks["loaded"],
           "witness": m0 - marks["captured"], "measure": last - m0,
           "probes": (marks["results"] - last) if "witness" in marks else 0.0,       # the tool's CPU-cost and mask probes, after its last iteration
           "teardown": marks["end"] - marks.get("summary", marks["results"]), "wall": tjv["wall_s"], "start": tjv["start"], "end": tjv["end"]}
    return out


RUNS = [(scheme, f"{scheme}-r{r}") for scheme in ("Light-23", "Light-28") for r in (1, 2, 3)] + [("Full-72", "Full-72-ref")]
fits = {}                                   # repeat -> (info, fit seconds, solo rows, pair rows)
for scheme, rep in RUNS:
    solo, pair = load_run(rep + "-solo", rep + "-pair")
    if solo is not None:
        fits[rep] = (*fit_run(solo, pair, scheme), solo, pair)
ph = {rep: (phases(rep + "-solo"), phases(rep + "-pair")) for _, rep in RUNS}


L.append("D. The calibration repeats — every repeat launched as its own cells (the rows and executions its two windows hold are counted from the files), refitted from")
L.append("   those cells alone; the phases of its two processes in seconds (the stamp logs); the fit time measured on this Mac")
prows = []
for scheme, rep in RUNS:
    a, b = ph[rep]
    if a is None or b is None or "missing" in a or "missing" in b:
        L.append(f"  {rep}: not both windows here yet")
        continue
    ns, npair = len(fits[rep][2]), len(fits[rep][3])
    S, P_, B = SCHEMES[scheme]
    units = len(S) * (2 + len(B)) + len(P_) * (1 + len(B))          # the cells the scheme is fitted from (Step 3's count)
    want_s, want_p = len(set(S) | {8}) * (2 + len(B)), len(P_) * (1 + len(B))   # what its windows launch (the solo tool always adds the 8-TPC rows)
    prow = {"repeat": rep, "scheme": scheme, "solo_cells": ns, "solo_cells_wanted": want_s, "pair_cells": npair, "pair_cells_wanted": want_p, "cells_launched": ns + npair,
            "units": units, **{f"solo_{k}": round(a[k], 2) for k in ("init", "capture", "measure", "teardown", "wall")},
            **{f"pair_{k}": round(b[k], 2) for k in ("init", "capture", "witness", "measure", "teardown", "wall")},
            "sum_walls": round(a["wall"] + b["wall"], 1), "span": round(max(a["end"], b["end"]) - min(a["start"], b["start"]), 1),
            "fit_ms": round(fits[rep][1] * 1000, 2),
            "solo_n_min": min(r["n"] for r in fits[rep][2]), "pair_n_min": min(r["n"] for r in fits[rep][3])}
    prows.append(prow)
    L.append(f"  {rep}: solo window {ns} cells (wanted {prow['solo_cells_wanted']}), {prow['solo_n_min']} timed rounds a cell; pair window {npair} executions (wanted "
             f"{prow['pair_cells_wanted']}), {prow['pair_n_min']} timed rounds an execution; {'as wanted' if (ns, npair) == (want_s, want_p) else f'WANTED {want_s} and {want_p}'}; "
             f"fitted from {units} units; solo: init {a['init']:.1f}, capture {a['capture']:.1f}, measure {a['measure']:.1f}, teardown {a['teardown']:.1f}, wall {a['wall']:.1f}; "
             f"pair: init {b['init']:.1f}, capture {b['capture']:.1f}, witness {b['witness']:.2f}, measure {b['measure']:.1f}, probes {b['probes']:.1f}, teardown {b['teardown']:.1f}, "
             f"wall {b['wall']:.1f}; sum of the walls {prow['sum_walls']:.1f} s, span over the two windows {prow['span']:.1f} s"
             + (" (solo first)" if a["start"] < b["start"] else " (the pair window first: the solo window was run again after a restart of the driver)")
             + f"; fit {prow['fit_ms']:.2f} ms")
L.append("")
full = next((p for p in prows if p["scheme"] == "Full-72"), None)
if full:
    loads_full = full["solo_init"] + full["pair_init"]
    rows = []
    for p in prows:
        if p["scheme"] == "Full-72":
            continue
        loads = p["solo_init"] + p["pair_init"]
        rows.append([p["repeat"], p["units"], f"{100 * (1 - p['units'] / full['units']):.1f}", f"{p['cells_launched']} of {full['cells_launched']}",
                     rnd(p["sum_walls"], 1), f"{100 * (1 - p['sum_walls'] / full['sum_walls']):.1f}",
                     rnd(p["span"], 1) if p["span"] < 1800 else f"{p['span'] / 60:.0f} min", f"{100 * (1 - p['span'] / full['span']):.1f}" if p["span"] < 1800 and full["span"] < 1800 else "—",
                     rnd(p["solo_measure"] + p["pair_measure"], 1), rnd(loads, 1), rnd(p["sum_walls"] - loads, 1),
                     f"{100 * (1 - (p['sum_walls'] - loads) / (full['sum_walls'] - loads_full)):.1f}"])
    L += ["   the cost of a calibration against the Full-72 reference of this batch (one repeat): the units it is fitted from and the cells its windows launch",
          "   (the solo tool always adds the 8-TPC rows, so Light-23 launches 26 cells and fits 23); the sum of the two processes' walls; the span from the solo",
          "   window's start to the other's end (it includes the wait for a quiet board between the two windows; where the solo window was run again after a restart, the pair window came first and the span holds that gap); the measuring phases; the two model loads",
          "   (one read of the same checkpoint for every scheme: short when the file is in memory, long when another job has evicted it); and the walls without the loads",
          table(["repeat", "units", "units −%", "cells launched", "sum of walls", "time −%", "span", "span −%", "measuring s", "loading s", "without loads", "−%"], rows, 1), ""]
    for scheme in ("Light-23", "Light-28"):
        ps = [p for p in prows if p["scheme"] == scheme]
        if ps:
            mean_w = st.mean(p["sum_walls"] for p in ps)
            nl = st.mean(p["sum_walls"] - p["solo_init"] - p["pair_init"] for p in ps)
            L.append(f"  {scheme}: mean of the three repeats' walls {mean_w:.1f} s = {100 * mean_w / full['sum_walls']:.1f} % of Full-72's {full['sum_walls']:.1f} s "
                     f"(−{100 * (1 - mean_w / full['sum_walls']):.1f} %); without the loads {nl:.1f} s of {full['sum_walls'] - loads_full:.1f} s "
                     f"(−{100 * (1 - nl / (full['sum_walls'] - loads_full)):.1f} %); units −{100 * (1 - ps[0]['units'] / full['units']):.1f} %; "
                     f"cells launched −{100 * (1 - ps[0]['cells_launched'] / full['cells_launched']):.1f} %; the loads: solo {', '.join(f'{p['solo_init']:.0f}' for p in ps)} s, "
                     f"pair {', '.join(f'{p['pair_init']:.0f}' for p in ps)} s (Full-72 {full['solo_init']:.0f} and {full['pair_init']:.0f} s)")
    L.append("")
write_csv("phases.csv", prows, ["repeat", "scheme", "solo_cells", "solo_cells_wanted", "pair_cells", "pair_cells_wanted", "cells_launched", "units", "solo_init", "solo_capture",
                                "solo_measure", "solo_teardown", "solo_wall", "pair_init", "pair_capture", "pair_witness", "pair_measure", "pair_probes", "pair_teardown", "pair_wall",
                                "sum_walls", "span", "fit_ms", "solo_n_min", "pair_n_min"])


def flat_params(model):
    out = {}
    if "table" in model:
        for (k, q), (sv, se) in model["table"].items():
            out[f"sV {k} q{q}"], out[f"sE {k} q{q}"] = sv, se
    else:
        names = {"lin": ["aV", "gV", "aE", "gE"], "abs": ["aV", "gV"]}[model["name"][4:]]
        for k, p in model["p"].items():
            for nm, x in zip(names, p):
                out[f"{nm} {k}"] = x
        if "d" in model:
            out.update({f"d {k}": x for k, x in model["d"].items()})
    return out


L += ["   identifiability and plausibility of every repeat (Step 3's flags: the solo curves positive and monotone non-increasing on 1..8 TPCs = plausible; the",
      "      condition of the normal equations, clamps = predictions clamped at a slowdown of 1, floor hits), and its three solo curves a/q + b + c/q² (ms a unit; the Expert's a step)"]
irows = []
for scheme, rep in RUNS:
    if rep not in fits:
        continue
    info = fits[rep][0]
    flags = "; ".join(f"{f}: {d['why']}" for f, d in info["ident"].items() if d.get("why") or not d.get("fittable", True)) or "none"
    irows.append([rep, "yes" if info["solo_ok"] else "NO: " + info["a2_flag"], rnd(max((d.get("cond") or 0) for d in info["ident"].values()), 1),
                  sum((d.get("pred_clamp") or 0) for d in info["ident"].values()), sum((d.get("floor_hits") or 0) for d in info["ident"].values()), flags]
                 + [" ".join(f"{x:.3f}" for x in info["a2"].get(cls, [])) for cls in ("expert", "sig", "pg")])
L += [table(["repeat", "stage A plausible", "max cond", "clamped", "floor hits", "flags", "Expert a b c", "SigLIP a b c", "PG/layer a b c"], irows, 1), ""]
L += ["   the parameters of each repeat against the fit on the 2026-12-13 rows (the reference of its scheme), summarised per family here and listed one by one",
      "      in G: the spread is the repeats' range as a share of the reference and the drift the repeats' mean against the reference, both over the parameters of",
      "      |reference| >= 0.05 (the others are near zero: G gives their range in units)"]
param_rows = []
for scheme in ("Light-23", "Light-28", "Full-72"):
    reps = [rep for s, rep in RUNS if s == scheme and rep in fits and fits[rep][0]["solo_ok"]]
    if not reps:
        continue
    ref = REF[scheme]
    for cls in ("expert", "sig", "pg"):
        for j, nm in enumerate("abc"):
            param_rows.append({"scheme": scheme, "model": "A2", "parameter": f"{nm} {cls}", "reference": ref["a2"][cls][j], **{r: fits[r][0]["a2"][cls][j] for r in reps}})
    for fam in FAMS:
        if fam not in ref["models"] or not all(fam in fits[r][0]["models"] for r in reps):
            continue
        bb = flat_params(ref["models"][fam])
        for k in bb:
            param_rows.append({"scheme": scheme, "model": fam, "parameter": k, "reference": bb[k], **{r: flat_params(fits[r][0]["models"][fam])[k] for r in reps}})
write_csv("parameters.csv", param_rows, ["scheme", "model", "parameter", "reference", *[r for _, r in RUNS]])
vrows = []
for scheme in ("Light-23", "Light-28", "Full-72"):
    for what in ("A2", *FAMS):
        rs = [r for r in param_rows if r["scheme"] == scheme and r["model"] == what]
        if not rs:
            continue
        reps = [k for k in rs[0] if k not in ("scheme", "model", "parameter", "reference")]
        far = [r for r in rs if abs(r["reference"]) >= 0.05]
        dr = max((abs(st.mean(r[k] for k in reps) - r["reference"]) / abs(r["reference"]), r["parameter"]) for r in far)
        if len(reps) > 1:
            sp = max(((max(r[k] for k in reps) - min(r[k] for k in reps)) / abs(r["reference"]), r["parameter"]) for r in far)
            vrows.append([scheme, what, len(rs), len(rs) - len(far), f"{100 * sp[0]:.1f} % ({sp[1]})", f"{100 * dr[0]:.1f} % ({dr[1]})"])
        else:
            vrows.append([scheme, what, len(rs), len(rs) - len(far), "one repeat", f"{100 * dr[0]:.1f} % ({dr[1]})"])
L += [table(["scheme", "family", "parameters", "near zero", "largest spread across the repeats", "largest drift of the repeats' mean"], vrows, 2), ""]
# the solo curves at 8 TPCs against the 8-TPC cells of the same window: the serial baseline is a sum of 8-TPC solo times, so this is where its error comes from
c8 = []
for scheme, rep in RUNS:
    if rep in fits and fits[rep][0]["solo_ok"]:
        info, _, solo, _ = fits[rep]
        for cls, w, layers in (("expert", "expert", 1), ("sig", "siglip", 1), ("pg", "pg0", calib.LAYERS["pg0"])):
            cell = next((r for r in solo if r["w"] == w and r["q"] == 8), None)
            if cell is not None:
                c8.append([rep, "yes (in the fit)" if 8 in CFG[scheme][0] else "launched, not in the fit", cls, rnd(cell["unit"], 3), rnd(info["solo"].curves[cls].t(8), 3),
                           f"{100 * (info['solo'].curves[cls].t(8) / cell['unit'] - 1):+.2f} %"])
if c8:
    L += ["   every repeat's solo curves at 8 TPCs against the 8-TPC cells its own window measured (ms a unit: an Expert step, SigLIP, a PG layer). The serial baseline of",
          "      every model is the sum of these 8-TPC solo times read off the curves, so the last column is the serial baseline's error from the curves alone:",
          table(["repeat", "the 8-TPC rows", "class", "the cell", "the curve at 8 TPCs", "curve − cell"], c8, 2), ""]
CELLS8 = {cls: st.mean(r["unit"] for _, rep in RUNS if rep in fits for r in fits[rep][2] if r["w"] == w and r["q"] == 8)
          for cls, w in (("expert", "expert"), ("sig", "siglip"), ("pg", "pg0")) if any(r["w"] == w and r["q"] == 8 for _, rep in RUNS if rep in fits for r in fits[rep][2])}
if "expert" in CELLS8:
    rebuilt = []
    for wl, cs in sorted(cand_cells.items(), key=lambda kv: (len(kv[0]), kv[0])):
        if "serial" in cs and cell_meas(cs["serial"]):
            seg = segments_of(cs["serial"])
            x = 10 * CELLS8["expert"] + sum(CELLS8[k] * l for k, l in seg)
            rebuilt.append(f"{wl}: {x:.2f} / {cell_meas(cs['serial'])['joint']:.2f} ({x - cell_meas(cs['serial'])['joint']:+.2f})")
    L += ["   the serial joint rebuilt from the 8-TPC cells measured today (the mean over this batch's calibration windows: an Expert step, SigLIP and a PG layer at 8 TPCs; no curve)",
          "   against the measured serial joint of section B (rebuilt / measured, difference in ms): " + "; ".join(rebuilt), ""]
# the calibration cells themselves: every repeat against the 2026-12-13 cell it repeats
cell_rows = []
for scheme, rep in RUNS:
    if rep not in fits:
        continue
    _, _, solo, pair = fits[rep]
    S, P_, B = SCHEMES[scheme]
    for r in solo:
        o = next((x for x in ORIG_SOLO if x["role"] == "train" and x["w"] == r["w"] and x["q"] == r["q"]), None)
        if o and r["w"] in ["expert", "siglip", *B] and r["q"] in S:
            cell_rows.append({"repeat": rep, "scheme": scheme, "kind": "solo", "cell": r["id"], "before": o["unit"], "now": r["unit"], "change_pct": 100 * (r["unit"] / o["unit"] - 1)})
    for c in pair:
        o = next((x for x in ORIG_PAIR if x["block"] == c["block"] and x["q"] == c["q"]), None)
        if o:
            cell_rows.append({"repeat": rep, "scheme": scheme, "kind": "pair", "cell": c["id"], "before": o["tj"], "now": c["tj"], "change_pct": 100 * (c["tj"] / o["tj"] - 1),
                              "te_before": o["te"], "te_now": c["te"], "tv_before": o["tv"], "tv_now": c["tv"]})
write_csv("calibration_cells.csv", cell_rows, ["repeat", "scheme", "kind", "cell", "before", "now", "change_pct", "te_before", "te_now", "tv_before", "tv_now"])
if cell_rows:
    rows = []
    for scheme in ("Light-23", "Light-28", "Full-72"):
        for kind in ("solo", "pair"):
            rs = [x for x in cell_rows if x["scheme"] == scheme and x["kind"] == kind]
            if rs:
                rows.append([scheme, kind, len(rs), f"{st.mean(x['change_pct'] for x in rs):+.2f}", f"{max(abs(x['change_pct']) for x in rs):.2f}",
                             max(rs, key=lambda x: abs(x["change_pct"]))["cell"]])
    L += ["   the calibration cells themselves, every repeat against the 2026-12-13 cell it repeats (the median joint of 20 or 30 rounds): the mean and the largest",
          "      change in %, and the cell with the largest change — how much of a parameter's change is the board's repeat-to-repeat variation",
          table(["scheme", "kind", "cells", "mean change %", "largest |change| %", "cell"], rows, 1), ""]
    worst = sorted(cell_rows, key=lambda x: -abs(x["change_pct"]))[:12]
    L.append("   the twelve cells that moved most: " + "; ".join(f"{x['cell']} {x['before']:.2f} → {x['now']:.2f} ({x['change_pct']:+.2f} %, {x['repeat']})" for x in worst))
    L.append("")

# ---- E. every repeat's own models on the measured cells and decisions
for r_ in (1, 2, 3):                                                   # (not one of the user's three schemes; reported apart, labelled)
    if f"Light-23-r{r_}" in fits:
        fits[f"Light-23-r{r_}+8"] = (*fit_run(fits[f"Light-23-r{r_}"][2], fits[f"Light-23-r{r_}"][3], "Light-26"), fits[f"Light-23-r{r_}"][2], fits[f"Light-23-r{r_}"][3])
OWN = [(rep, rep) for _, rep in RUNS] + [(f"Light-23-r{r_}+8", f"Light-23-r{r_}+8") for r_ in (1, 2, 3)]
L += ["E. Every repeat's own models — fitted from that repeat's cells alone, on the cells measured later in this batch (never used for the fit),",
      "   and their decisions on the measured candidates. Full-72-ref is the full calibration measured again today; 'Light-23-rN+8' is Light-23 plus the",
      "   8-TPC solo rows its window launches anyway (26 units; the solo tool always adds them; shown apart, it is not one of the three schemes)."]
E_res, E_dec = [], []
for rep, cfg in OWN:
    if rep not in fits or not fits[rep][0]["solo_ok"] or not fits[rep][0]["models"]:
        continue
    info = fits[rep][0]
    E_res += model_rows([f"  -- {rep}: the joint time of its own three models on the measured cells"],
                        lambda c, s_, f, info=info: predict(info["models"][f], info["solo"], segments_of(c), int(c["q"]), c["mode"])["joint"],
                        schemes=(rep,), fams=tuple(info["models"]), tag="E")
    per_wl = {}
    for wl, cs in cand_cells.items():
        if not all(k in cs and cell_meas(cs[k]) for k in ["serial", *QS]):
            continue
        seg = segments_of(cs[QS[0]])
        for fam, model in info["models"].items():
            serial = predict(model, info["solo"], seg, 8, "serial")["joint"]
            sim = {q: predict(model, info["solo"], seg, q, "fixed") for q in QS}
            co = {q: sim[q]["joint"] for q in QS}
            best = min(co, key=lambda q: (co[q], q))
            r_ = {"best_q": best, "best_gain": serial - co[best], "co_run_called": serial - co[best] > MARGIN,
                  **{f"{s_}_choice": fv.select_entry(serial, co, cands) for s_, cands in SCH.items()}}
            per_wl.setdefault(wl, []).append((rep, fam, {"serial": serial, **co}, {**{q: (sim[q]["te"], sim[q]["tv"]) for q in QS}, "serial": (serial, serial)}, r_))
    if per_wl:
        L.append("     the decisions of its own models on the measured candidates:")
        recs = decision_block("", per_wl, [])
        for r_ in recs:
            r_["repeat"] = rep
        E_dec += recs
        rows = []
        for k in sorted({f"{r_['scheme']}/{r_['model']}" for r_ in recs}):
            rs = [r_ for r_ in recs if f"{r_['scheme']}/{r_['model']}" == k]
            rows.append([k] + [f"{st.mean(r_[f'{s_}_regret'] for r_ in rs):.2f} / {max(r_[f'{s_}_regret'] for r_ in rs):.2f}" for s_ in ("F", "SEL-1", "SEL-2")]
                        + [f"{sum(r_['best_hit'] for r_ in rs)}/{len(rs)}", f"{sum(r_['co_call_right'] for r_ in rs)}/{len(rs)}",
                           f"{sum(r_['wrong_180'] for r_ in rs)} ({sum(r_['optimistic_180'] for r_ in rs)}) / {sum(r_['wrong_200'] for r_ in rs)} ({sum(r_['optimistic_200'] for r_ in rs)})",
                           f"{st.mean(r_['serial_err'] for r_ in rs):+.2f}", rnd(max(r_["max_under"] for r_ in rs))])
        L.extend("     " + x for x in table(["model", "F regret mean / max", "SEL-1 mean / max", "SEL-2 mean / max", "best quota hit", "co-run call right",
                                              "wrong@180 (opt.) / wrong@200 (opt.)", "serial baseline error", "largest underestimation"], rows, 1).split("\n"))
        L.append("")
write_csv("cells_frozen.csv", A_flat, ["group", "scheme", "model", "n", "mape", "mae", "max_under", "max_over", "bias", "max_under_cell"])
write_csv("cells_own_models.csv", E_res, ["repeat", "group", "scheme", "model", "n", "mape", "mae", "max_under", "max_over", "bias"])
DFIELDS = ["workload", "scheme", "model", "meas_serial", "meas_q1", "meas_q2", "meas_q3", "meas_q4", "meas_best", "pred_best", "best_hit", "meas_gain", "pred_gain",
           "co_run_called", "co_call_right", "F_choice", "F_regret", "SEL-1_choice", "SEL-1_regret", "SEL-2_choice", "SEL-2_regret",
           "wrong_180", "optimistic_180", "wrong_list_180", "wrong_200", "optimistic_200", "wrong_list_200", "serial_err", "co_max_under", "max_under",
           "idle_pred", "idle_meas", "idle_sign_right", "repeat"]
write_csv("decisions_frozen_measured.csv", [{**r_, "repeat": "frozen"} for r_ in B_res], DFIELDS)
write_csv("decisions_own_models.csv", E_dec, DFIELDS)

# ---- F. the user's suggested screen
L += ["F. The user's suggested screen (their words of 2026-12-15: a screen to freeze before the board, not a task-book threshold) against the frozen predictions",
      "   (upper block) and against each repeat's own models (lower block); the largest underestimation stands on its own columns, never folded into a MAPE"]
srows = []
for scheme in SCHEMES:
    for fam in FAMS:
        get = lambda g: next((r for r in A_flat if r["group"] == g and r["scheme"] == scheme and r["model"] == fam), None)  # noqa: E731
        if get("T1-T6") is None:
            continue
        rs = [r for r in B_res if r["scheme"] == scheme and r["model"] == fam]
        ok = lambda r_, lim: "—" if r_ is None else (f"{r_['mape']:.2f} " + ("pass" if r_["mape"] <= lim else "OVER"))  # noqa: E731
        under = lambda r_: "—" if r_ is None else f"{r_['max_under']:.2f} ({r_['max_under_cell']})"  # noqa: E731
        reg = "—" if not rs else f"{st.mean(r['SEL-2_regret'] for r in rs):.2f} {'pass' if st.mean(r['SEL-2_regret'] for r in rs) <= 1 else 'OVER'}"
        regx = "—" if not rs else f"{max(r['SEL-2_regret'] for r in rs):.2f} {'pass' if max(r['SEL-2_regret'] for r in rs) <= 5 else 'OVER'}"
        hit = "—" if not rs else f"{sum(r['best_hit'] for r in rs)}/{len(rs)} {'pass' if sum(r['best_hit'] for r in rs) >= 0.9 * len(rs) else 'OVER'}"
        trig = TRIG.get(f"{scheme}/{fam}", (0, 0, 0, 0))
        trg = "—" if not (trig[1] or trig[2]) else (f"{trig[0]}/{trig[1]}, {trig[2]}/{trig[3]} " +
                                                     ("pass" if (not trig[1] or trig[0] >= 0.9 * trig[1]) and (not trig[2] or trig[2] >= 0.9 * trig[3]) else "OVER"))
        g2 = get("2-seg return")
        srows.append([f"{scheme}/{fam}", ok(get("T1-T6"), 2), ok(get("single-block new"), 2),
                      "—" if get("2-seg fixed") is None or g2 is None else f"{get('2-seg fixed')['mape']:.2f} / " + ok(g2, 3), ok(get("T7-T10"), 3), ok(get("all new"), 3),
                      reg, regx, hit, trg, under(get("all new")), under(get("single-block new"))])
L += [table(["scheme/model", "single-block T1-T6 MAPE ≤ 2 %", "every new single-block ≤ 2 %", "2-seg fixed / return ≤ 3 %", "SigLIP chains ≤ 3 %", "every new cell ≤ 3 %",
             "SEL-2 regret mean ≤ 1", "max ≤ 5", "best quota ≥ 90 %", "trigger, return ≥ 90 %", "largest underestimation on every new cell (ms, cell)",
             "on the new single-block cells (ms, cell)"], srows, 1), ""]
S3 = CAL / "out" / "heldout" / "summary.csv"
if S3.exists():                                # Step 3's one retrospective read of the same schemes, for reading beside the prospective numbers
    s3 = list(csv.DictReader(S3.open()))
    S3KEY = {"Light-23": "S12467|P1467|B0", "Light-28": "S124678|P12467|B0", "Full-72": "S124678|P12467|B01234", "Light-26": "S124678|P1467|B0"}
    rows = []
    for scheme, k in S3KEY.items():
        for fam in FAMS:
            g = lambda lev: next((r for r in s3 if r["key"] == k and r["model"] == fam and r["level"] == lev), None)  # noqa: E731
            if g("V1") is None:
                continue
            single = st.mean(float(g(lev)["tj_mape"]) for lev in calib.SINGLE)
            rows.append([scheme, fam, " / ".join(f"{float(g(lev)['tj_mape']):.2f}" for lev in calib.SINGLE), f"{single:.2f}", f"{float(g('two_segment')['tj_mape']):.2f}",
                         f"{float(g('chain')['tj_mape']):.2f}", rnd(max(float(r["tj_max_under"]) for r in s3 if r["key"] == k and r["model"] == fam))])
    L += ["   Step 3's retrospective read of the same schemes for comparison (their models on Step 1's eight held-out levels of 2026-12-13, 66 cells; joint MAPE %):",
          "   V1 unseen quotas / V2 unseen positions / V3 unseen granularities / V6 blind, their mean, the two-segment and the whole-chain cells, the largest underestimation over all levels",
          table(["scheme", "model", "V1 / V2 / V3 / V6", "mean", "two-segment", "chain", "max under"], rows, 1), ""]
if prows and full:
    L.append("   the two cost criteria against the Full-72 reference of this batch (≥ 50 % fewer units, ≥ 30 % less real time):")
    for p_ in prows:
        if p_["scheme"] == "Full-72":
            continue
        L.append(f"  {p_['repeat']}: units {p_['units']} of {full['units']} = −{100 * (1 - p_['units'] / full['units']):.1f} % ({'pass' if p_['units'] <= 0.5 * full['units'] else 'OVER'}); "
                 f"cells launched {p_['cells_launched']} of {full['cells_launched']}; sum of the walls {p_['sum_walls']:.1f} s of {full['sum_walls']:.1f} s = −{100 * (1 - p_['sum_walls'] / full['sum_walls']):.1f} % "
                 f"({'pass' if p_['sum_walls'] <= 0.7 * full['sum_walls'] else 'OVER'}); span {p_['span']:.1f} s of {full['span']:.1f} s"
                 + (f" = −{100 * (1 - p_['span'] / full['span']):.1f} %" if p_['span'] < 1800 and full['span'] < 1800 else " (not comparable: the two windows of a repeat or of the reference are more than half an hour apart)"))
    L.append("")
if E_res:
    rows = []
    for rep in sorted({r["repeat"] for r in E_res}):
        for fam in FAMS:
            g = lambda name: next((r for r in E_res if r["repeat"] == rep and r["model"] == fam and r["group"] == name), None)  # noqa: E731
            if g("all new") is None:
                continue
            ds = [r for r in E_dec if r["repeat"] == rep and r["model"] == fam]
            m = lambda name, key="mape": "—" if g(name) is None else (f"{g(name)[key]:.2f}" if isinstance(g(name)[key], float) else str(g(name)[key]))  # noqa: E731
            two = "—" if g("2-seg fixed") is None or g("2-seg return") is None else f"{g('2-seg fixed')['mape']:.2f} / {g('2-seg return')['mape']:.2f}"
            rows.append([rep, fam, m("T1-T6"), m("single-block new"), two,
                         m("T7-T10"), m("all new"), m("all new", "max_under"), m("all new", "max_under_cell"),
                         f"{sum(r['best_hit'] for r in ds)}/{len(ds)}" if ds else "—",
                         f"{st.mean(r['SEL-2_regret'] for r in ds):.2f} / {max(r['SEL-2_regret'] for r in ds):.2f}" if ds else "—",
                         f"{sum(r['wrong_180'] for r in ds) + sum(r['wrong_200'] for r in ds)} ({sum(r['optimistic_180'] for r in ds) + sum(r['optimistic_200'] for r in ds)})" if ds else "—"])
    L += ["   the same for each repeat's own models — joint MAPE %, the largest underestimation on every new cell (ms, cell), and their decisions (best-quota hits over the",
          "   five workloads; SEL-2 Regret mean / max in measured ms; wrong deadline calls at 180 and 200 together (optimistic)):",
          table(["repeat", "model", "T1-T6", "new single-block", "2-seg fixed / return", "SigLIP chains", "every new cell", "largest under", "cell", "best quota", "SEL-2 regret",
                 "wrong deadline calls"], rows, 1), ""]
L += ["G. The parameters of every repeat — the fit on the 2026-12-13 rows (the reference of the scheme), the repeats, the spread (the repeats' range as a share of",
      "   the reference; a parameter of |reference| < 0.05 is near zero and its range is in units) and the drift (the repeats' mean against the reference)"]
if param_rows:
    rows = []
    for r in param_rows:
        reps = [k for k in r if k not in ("scheme", "model", "parameter", "reference")]
        vals = [r[k] for k in reps]
        rng, drift = max(vals) - min(vals), st.mean(vals) - r["reference"]
        rows.append([r["scheme"], r["model"], r["parameter"], f"{r['reference']:.4f}", " ".join(f"{v:.4f}" for v in vals),
                     (f"{100 * rng / abs(r['reference']):.1f} %" if abs(r["reference"]) >= 0.05 else f"{rng:.4f}, near zero") if len(vals) > 1 else "one repeat",
                     (f"{100 * drift / abs(r['reference']):+.1f} %" if abs(r["reference"]) >= 0.05 else f"{drift:+.4f}")])
    L += [table(["scheme", "model", "parameter", "reference", "the repeats", "spread", "drift"], rows, 3), ""]
# ---- H. the board during the batch, from the driver's log
DLOG = BOARD / "driver.log"
if DLOG.exists():
    waited, foreign, clocks, walls = {}, {}, {}, {}
    for line in DLOG.read_text().splitlines():
        m = re.match(r"(\S+): the board has been quiet for \d+ s \((\d+) s waited here\)", line)
        if m:
            waited[m.group(1)] = int(m.group(2))
        m = re.match(r"(\S+): noted — another account's process in (\d+) sample", line)
        if m:
            foreign[m.group(1)] = int(m.group(2))
        m = re.match(r"(\S+): exit (\d+) at .*?; wall ([\d.]+) s; GPU clock seen during the run, Hz: (.*)$", line)
        if m:
            walls[m.group(1)] = float(m.group(3))
            clocks[m.group(1)] = sorted({x.strip() for x in re.split(r";\s*", m.group(4).strip("; ")) if x.strip()} and {p.split()[-1] for p in m.group(4).split(";") if p.strip()})
    L += ["H. The board during the batch (the driver's log): the wait for a quiet board before each window, another account's process noted during a window",
          "   (fewer than three samples of 5 s: the window is kept; three void it and it is run again), and the GPU clock values seen during a window",
          "   starts of the driver in this log: " + str(sum(1 for x in DLOG.read_text().splitlines() if x.startswith("===== start"))),
          "   windows that waited for a quiet board (seconds): " + (", ".join(f"{k} {v}" for k, v in sorted(waited.items(), key=lambda kv: -kv[1])[:12]) or "none"),
          "   windows with another account's process noted and kept: " + (", ".join(f"{k} ({v} sample(s))" for k, v in foreign.items()) or "none"),
          "   windows whose GPU clock was not one value: " + (", ".join(f"{k} {v}" for k, v in clocks.items() if len(v) != 1) or "none")
          + f"; the value seen in the others: {sorted({v[0] for v in clocks.values() if len(v) == 1})}", ""]
L.append("Notes. 'single-block new' = T1-T10 and the 4.4 co-run cells never measured before; 'all new' = those and the serial and the two-segment cells (the V6 repeats of")
L.append("2026-12-14 are left out of every error). The trigger and return rates count six cells, so 90 % means six of six; the best-quota rate counts five workloads.")
L.append("The fit time is measured on this Mac, not on the board. A calibration's time is the sum of its two processes' walls; the span also holds the wait for a quiet")
L.append("board between them. Full-72's one repeat is a timing reference in this batch, not a third calibration scheme.")
(OUT).mkdir(parents=True, exist_ok=True)
report = HERE / ("rehearse/compare_report.txt" if REHEARSAL else "compare_report.txt")
report.write_text("\n".join(L) + "\n")
print("\n".join(L))
