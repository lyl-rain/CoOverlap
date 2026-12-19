#!/usr/bin/env python3
"""Post hoc, 2026-12-15, after the user's review of Step 3: why a configuration that predicts the right best quota still
makes the wrong co-run decision — the serial baseline against the co-run time.

Reads: out/heldout/configs.csv (the outcomes of the one read, as recorded), the training rows (every joint-legal
configuration refitted from its own rows — no parameter of the full-data fit reused), and Step 1's public "measured"
decision rows (results/20261214-perf-model/out/validation/records.json). It is NOT a re-read of the held-out evaluation:
calib.py's heldout phase is not called, nothing is selected, no model is changed.

Run:  python3 -B posthoc_gain.py        -> out/heldout/posthoc_gain.txt, out/heldout/posthoc_gain.csv
"""
import csv
import json
import pathlib
import sys

sys.dont_write_bytecode = True
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import calib  # noqa: E402
import perf_models as pm  # noqa: E402

calib.load_protocol()
calib.load_train()
BLOCKS = [("siglip", "sig", 1), ("pg0", "pg", 3), ("pg1", "pg", 2), ("pg2", "pg", 3), ("pg3", "pg", 2), ("pg4", "pg", 3), ("pg5", "pg", 2), ("pg6", "pg", 3)]
frozen = json.loads((calib.PM_DIR / "out/validation/records.json").read_text())
MEAS = {r["block"]: r for r in frozen["dec"] if r["model"] == "measured"}
MARGIN = 1.0


def q(xs, p):
    return calib.quantile(xs, p)


def table(headers, rows, right_from=0):
    return calib.table(headers, rows, right_from)


# ---- the recorded outcomes (configs.csv of the read)
recs = [r for r in csv.DictReader((HERE / "out/heldout/configs.csv").open()) if r["legal"] == "True" and r["solo_ok"] == "True"]
full = ("S124678|P12467|B01234", [1, 2, 4, 6, 7, 8], [1, 2, 4, 6, 7], ["pg0", "pg1", "pg2", "pg3", "pg4"])

# ---- every joint-legal configuration refitted from its own training rows: predicted serial and co-run times a block
pred = {}                       # (key, model) -> {block: (serial, best_q, best_co, min_co)}
serial_err, gain_err = {}, {}   # (key, model) -> {block: ms}   predicted - measured
keys = [r["key"] for r in recs] + [full[0]]
for k in keys:
    r = next(x for x in recs if x["key"] == k)
    info = calib.fit_config({"S": [int(c) for c in r["S"]], "P": [int(c) for c in r["P"]], "B": r["B"].split(",")})
    solo = info["solo"]
    for fam, model in info["models"].items():
        d, se, ge = {}, {}, {}
        for b, kind, layers in BLOCKS:
            m = MEAS[b]
            serial = solo.w_expert(8) + solo.w_vlm(kind, layers, 8)
            co = {q: pm.predict_pair(model, kind, layers, q, solo)[2] for q in range(1, 8)}
            bq = min(co, key=lambda q: (co[q], q))
            d[b] = (serial, bq, co[bq], min(co.values()))
            se[b] = serial - m["serial"]
            ge[b] = (serial - co[bq]) - (m["serial"] - m[f"q{bq}"])       # the gain at the predicted best quota
        pred[k, fam], serial_err[k, fam], gain_err[k, fam] = d, se, ge

L3 = ["pg0", "pg2", "pg4", "pg6"]
L2 = ["pg1", "pg3", "pg5"]
has = lambda r, fam: r[fam + "_single"] != ""  # noqa: E731
L = ["Step 3 — post hoc (after the user's review): the decision against the prediction — the serial baseline and the co-run gain",
     f"written {calib.now()} by posthoc_gain.py. Not a re-read of the held-out evaluation: the outcomes are the read's records; the",
     "predictions are a refit of every joint-legal configuration from its own training rows; the measured serial and co-run times",
     "are Step 1's public 'measured' decision rows. Nothing is selected here. Post hoc: for reading.", ""]

# ---- 1. the recorded outcomes
L += ["1. The recorded outcomes over the configurations with a prediction of that model (the user's table, reproduced)",
      table(["model", "n", "best quota 8/8", "SEL-2 8/8", "quota right, SEL-2 wrong", "quota wrong"], [
          [calib.FROZEN_NAME[f], n := sum(has(r, f) for r in recs), a := sum(r[f + "_best_hits"] == "8" for r in recs if has(r, f)),
           b := sum(r[f + "_sel2"] == "8" for r in recs if has(r, f)), sum(r[f + "_best_hits"] == "8" and r[f + "_sel2"] != "8" for r in recs if has(r, f)), n - a]
          for f in calib.FAMS], 1),
      "", "   the configurations whose 'single' MAPE is at most 1 %:", "",
      table(["model", "n", "SEL-2 8/8", "share %"], [
          [calib.FROZEN_NAME[f], n := sum(has(r, f) and float(r[f + "_single"]) <= 1.0 for r in recs),
           b := sum(r[f + "_sel2"] == "8" for r in recs if has(r, f) and float(r[f + "_single"]) <= 1.0), f"{100.0 * b / n:.1f}"] for f in calib.FAMS], 1)]

# ---- 2. candidate 4
k4 = "S1246|P1246|B01234"
L += ["", "2. Candidate 4 (S1246|P1246|B01234): the predicted best quota is right on all eight blocks; M1a-tab calls serial on the four",
      "   3-layer blocks because the predicted gain of the best co-run over serial is under the 1.0 ms margin",
      table(["block", "measured serial", "measured best q / joint", "measured gain", "pred. serial (tab)", "pred. best q", "pred. gain", "SEL-2 (tab / lin / abs)", "regret tab"],
            [[b, f"{MEAS[b]['serial']:.3f}", f"{pred[k4, 'tab'][b][1]} / {MEAS[b]['q' + str(pred[k4, 'tab'][b][1])]:.3f}",
              f"{MEAS[b]['serial'] - MEAS[b]['q' + str(pred[k4, 'tab'][b][1])]:.3f}", f"{pred[k4, 'tab'][b][0]:.3f}", pred[k4, "tab"][b][1],
              f"{pred[k4, 'tab'][b][0] - pred[k4, 'tab'][b][2]:.3f}",
              " / ".join(("serial" if pred[k4, f][b][0] - pred[k4, f][b][2] <= MARGIN else str(pred[k4, f][b][1])) for f in calib.FAMS),
              f"{MEAS[b]['serial'] - min(MEAS[b]['q' + str(q)] for q in range(1, 8)):.3f}" if pred[k4, "tab"][b][0] - pred[k4, "tab"][b][2] <= MARGIN else "0.00"]
             for b, _, _ in BLOCKS], 1),
      "", "   the predicted gain of a 3-layer block's best co-run (serial − best co-run) when one quota is added to candidate 4, and the",
      "   serial baseline it rests on (Expert alone on 8 TPCs + 3 × PG alone on 8 TPCs); the measured serial 166.95–167.56, gain 5.96–6.81"]
for name, S, P in (["candidate 4", [1, 2, 4, 6], [1, 2, 4, 6]], ["+ pair quota 7", [1, 2, 4, 6], [1, 2, 4, 6, 7]],
                   ["+ solo quota 7", [1, 2, 4, 6, 7], [1, 2, 4, 6]], ["+ solo quota 8", [1, 2, 4, 6, 8], [1, 2, 4, 6]],
                   ["the full calibration", [1, 2, 4, 6, 7, 8], [1, 2, 4, 6, 7]]):
    info = calib.fit_config({"S": S, "P": P, "B": full[3]})
    solo = info["solo"]
    serial = solo.w_expert(8) + solo.w_vlm("pg", 3, 8)
    gains = [serial - min(pm.predict_pair(info["models"][f], "pg", 3, q, solo)[2] for q in range(1, 8)) for f in calib.FAMS]
    co = [pm.predict_pair(info["models"][f], "pg", 3, 2, solo)[2] for f in calib.FAMS]
    L.append(f"     {name:22s} serial {serial:.3f}  co-run 2/6 {' / '.join(f'{c:.3f}' for c in co)}  gain {' / '.join(f'{g:.3f}' for g in gains)}")
L += ["   tab's co-run time at 2/6 is predicted within 0.3 ms; the error is the serial baseline, 5.2–5.8 ms low. lin and abs keep",
      "   the decision because their co-run prediction is low by 3.4 and 1.0 ms — an error on the other side, not a better baseline.",
      ""]

# ---- 3. at scale: the outcome against the solo quotas, and the error of the gain
def share(rs, f, col="sel2", want="8"):
    return "—" if not rs else f"{100.0 * sum(r[f + '_' + col] == want for r in rs) / len(rs):.1f} %"


L += ["3. At scale — the SEL-2 outcome of the configurations whose best quota is right, by whether the serial baseline's solo",
      "   quotas were measured (8 = the full GPU the serial execution runs on, 7 = the Expert's quota beside a 1-TPC VLM)"]
rows = []
for f in calib.FAMS:
    for eight in ("in", "out"):
        for seven in ("in", "out"):
            rs = [r for r in recs if has(r, f) and r[f + "_best_hits"] == "8" and (("8" in r["S"]) == (eight == "in")) and (("7" in r["S"]) == (seven == "in"))]
            rows.append([calib.FROZEN_NAME[f], eight, seven, len(rs), share(rs, f)])
L += [table(["model", "solo quota 8", "solo quota 7", "n (best quota right)", "SEL-2 8/8"], rows, 1), ""]
rows = []
for f in calib.FAMS:
    for what, src, blocks in (("the serial baseline", serial_err, L3), ("the gain at the best quota", gain_err, L3),
                              ("the gain at the best quota", gain_err, L2), ("the gain at the best quota", gain_err, ["siglip"])):
        for eight in ("in", "out"):
            xs = [v for r in recs if has(r, f) and (("8" in r["S"]) == (eight == "in")) for v in (src[r["key"], f][b] for b in blocks)]
            rows.append([calib.FROZEN_NAME[f], what, {"pg0": "3-layer"}.get(blocks[0], "3-layer" if blocks is L3 else ("2-layer" if blocks is L2 else "SigLIP")),
                         eight, len(xs), f"{q(xs, 0.5):+.2f}", f"{q(xs, 0.1):+.2f}", f"{q(xs, 0.9):+.2f}", f"{min(xs):+.2f}", f"{max(xs):+.2f}",
                         f"{100.0 * sum(x < -3.0 for x in xs) / len(xs):.1f} %"])
L += ["   the error (predicted − measured, ms) over every configuration × block, by whether solo quota 8 was measured:",
      table(["model", "what", "blocks", "quota 8", "n", "median", "P10", "P90", "min", "max", "share < −3 ms"], rows, 1), ""]
rows = []
for f in calib.FAMS:
    rs = [r for r in recs if has(r, f) and float(r[f + "_single"]) <= 1.0]
    xs = [serial_err[r["key"], f][b] for r in rs for b in L3]
    gs = [gain_err[r["key"], f][b] for r in rs for b in L3]
    rows.append([calib.FROZEN_NAME[f], len(rs), f"{q(xs, 0.5):+.2f}", f"{min(xs):+.2f}", f"{q(gs, 0.5):+.2f}", f"{q(gs, 0.1):+.2f}", f"{min(gs):+.2f}",
                 f"{100.0 * sum(x < -3.0 for x in gs) / len(gs):.1f} %"])
L += ["   the configurations whose 'single' MAPE is at most 1 % — the serial baseline of a 3-layer block, and its gain, are not in that MAPE:",
      table(["model", "n", "serial error median", "serial error worst", "gain error median", "gain error P10", "gain error worst", "share of gains < −3 ms"], rows, 1),
      "", "   the measured gains over serial of the best co-run: " + ", ".join(f"{b} {MEAS[b]['serial'] - min(MEAS[b]['q' + str(q)] for q in range(1, 8)):.2f}" for b, _, _ in BLOCKS)
      + " ms — every one is above the 1.0 ms margin, so the measured rule co-runs every block and a failure is always a missed gain or a wrong quota.", ""]
rows = []
for f in calib.FAMS:
    miss = [r for r in recs if has(r, f) and r[f + "_best_hits"] == "8" and r[f + "_sel2"] != "8"
            and any(pred[r["key"], f][b][0] - pred[r["key"], f][b][2] <= MARGIN for b, _, _ in BLOCKS)]
    wrong_q = [r for r in recs if has(r, f) and r[f + "_best_hits"] != "8"]
    rows.append([calib.FROZEN_NAME[f], len(miss), sum("8" in r["S"] for r in miss), sum(("8" in r["S"] and "7" in r["S"]) for r in miss),
                 len(wrong_q), sum("8" in r["S"] for r in wrong_q)])
L += ["   the two kinds of failure per model: a real gain called away (the quota right, serial chosen) — and how many of those measured",
      "   solo quota 8 (and 7); a wrong best quota — and how many of those measured solo quota 8:",
      table(["model", "gain called away", "…with quota 8 measured", "…with 8 and 7 measured", "wrong best quota", "…with quota 8 measured"], rows, 1)]

# ---- 4. where a serial call on a block comes from: the baseline, the co-run time, or both
L += ["", "4. Every (configuration, block) on which the model predicted the right best quota and still called serial — the measured rule",
      "   co-runs every block — split by the error of the serial baseline and of the co-run time at that quota (predicted − measured, ms);",
      "   the three classes do not overlap: 'co-run too slow' = the co-run time more than 1 ms high with the baseline within 2 ms;",
      "   'both' = the co-run time more than 1 ms high and the baseline 2 ms or more low; 'baseline alone' = the rest"]
base = {"8": sum("8" not in r["S"] for r in recs) / len(recs), "7": sum("7" not in r["S"] for r in recs) / len(recs),
        "both": sum("8" not in r["S"] and "7" not in r["S"] for r in recs) / len(recs)}
rows = []
for f in calib.FAMS:
    pairs = []
    for r in recs:
        if not has(r, f) or r[f + "_best_hits"] != "8":
            continue
        for b, _, _ in BLOCKS:
            serial, bq, best_co, _ = pred[r["key"], f][b]
            if serial - best_co <= MARGIN:
                pairs.append((serial - MEAS[b]["serial"], best_co - MEAS[b]["q" + str(bq)], "8" not in r["S"], "7" not in r["S"]))
    slow = [x for x in pairs if x[1] > 1.0 and x[0] > -2.0]
    both = [x for x in pairs if x[1] > 1.0 and x[0] <= -2.0]
    alone = [x for x in pairs if x[1] <= 1.0]
    sh = lambda flag: 100.0 * sum(flag(x) for x in pairs) / len(pairs)  # noqa: E731
    rows.append([calib.FROZEN_NAME[f], len(pairs), len(alone), len(both), len(slow),
                 f"{q([x[0] for x in pairs], 0.5):+.2f}", f"{q([x[1] for x in pairs], 0.5):+.2f}",
                 f"{sh(lambda x: x[2]):.0f} %", f"{sh(lambda x: x[3]):.0f} %", f"{sh(lambda x: x[2] and x[3]):.0f} %"])
L += [table(["model", "serial calls", "baseline alone", "both", "co-run too slow", "median baseline error", "median co-run error",
             "without solo 8", "without solo 7", "without both"], rows, 1),
      f"   the shares over all 2890 configurations: without solo 8 {100 * base['8']:.0f} %, without solo 7 {100 * base['7']:.0f} %, "
      f"without both {100 * base['both']:.0f} % — a share above these is where the serial calls come from.", ""]

# ---- 5. the candidates: how far their predicted gains are from the margin
cands = [c["key"] for c in json.loads((HERE / "out/candidates.json").read_text())["candidates"] if c["key"]] + [full[0]]
L += ["5. The candidates and the full configuration: the predicted gain of the best co-run over serial (ms), the smallest over the eight",
      "   blocks and the block; the measured gains run 4.55 (pg1) to 11.15 (SigLIP) ms, the margin is 1.0; the decision is wrong on a",
      "   block when its predicted gain is at or under 1.0"]
rows = []
for k in cands:
    r = next(x for x in recs if x["key"] == k)
    cells = []
    for f in calib.FAMS:
        gains = {b: pred[k, f][b][0] - pred[k, f][b][2] for b, _, _ in BLOCKS}
        lo = min(gains, key=lambda b: (gains[b], b))
        cells += [f"{gains[lo]:.2f} ({lo})", f"{min(gains[b] for b in L3):.2f}", sum(g <= MARGIN for g in gains.values())]
    rows.append([k, r["units"], r["S"]] + cells)
L += [table(["configuration", "units", "S", "tab min gain", "3-layer", "serial calls", "lin min gain", "3-layer", "serial calls", "abs min gain", "3-layer", "serial calls"], rows, 1),
      "", "   the serial baseline (Expert alone on 8 TPCs + the block alone on 8 TPCs) of a 3-layer block, predicted and measured,",
      "   for the same configurations:"]
rows = []
for k in cands:
    r = next(x for x in recs if x["key"] == k)
    rows.append([k, r["S"]] + [f"{pred[k, f]['pg0'][0]:.2f} ({pred[k, f]['pg0'][0] - calib.mean([MEAS[b]['serial'] for b in L3]):+.2f})" for f in calib.FAMS]
                + [f"{calib.mean([MEAS[b]['serial'] for b in L3]):.2f}"])
L += [table(["configuration", "S", "tab", "lin", "abs", "measured (mean of the four)"], rows, 1)]

(HERE / "out/heldout/posthoc_gain.txt").write_text("\n".join(L) + "\n")
with (HERE / "out/heldout/posthoc_gain.csv").open("w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["key", "model", "units", "S", "single", "best_hits", "sel2"] + [f"serial_err_{b}" for b, _, _ in BLOCKS] + [f"gain_err_{b}" for b, _, _ in BLOCKS])
    for r in recs:
        for f in calib.FAMS:
            if has(r, f):
                w.writerow([r["key"], f, r["units"], r["S"], r[f + "_single"], r[f + "_best_hits"], r[f + "_sel2"]]
                           + [f"{serial_err[r['key'], f][b]:.4f}" for b, _, _ in BLOCKS] + [f"{gain_err[r['key'], f][b]:.4f}" for b, _, _ in BLOCKS])
print("\n".join(L))
