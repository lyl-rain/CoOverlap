#!/usr/bin/env python3
"""Checks of the evaluation pieces of results/20261214-perf-model/fit_and_validate.py on synthetic data (no dataset file is
opened): the mirrored plan_selector rule, the statistics, the feasibility classes, the V4/V5 arithmetic and the summaries.
Run: python3 tests/test_fit_validate.py"""
import importlib.util
import pathlib
import random
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "results/20261214-perf-model"))
import fit_and_validate as fv  # noqa: E402
import perf_models as pm  # noqa: E402

spec = importlib.util.spec_from_file_location("plan_selector", HERE.parent / "pi05" / "plan_selector.py")
ps = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ps)

checks = 0


def ok(cond, what):
    global checks
    checks += 1
    if not cond:
        raise SystemExit(f"FAILED after {checks} checks: {what}")


# 1. the mirrored rule is plan_selector.select
rng = random.Random(7)
blocks = ["siglip", "pg0", "pg1"]
for trial in range(300):
    cells = {}
    for b in blocks:
        s = rng.uniform(150, 180)
        cells[b, "serial"] = {"block_id": b, "mode": "serial", "joint_done_ms": s}
        for q in range(1, 8):
            r = rng.random()
            cells[b, f"co-run:{q}"] = {"block_id": b, "mode": "fixed", "vlm_tpcs": q, "joint_done_ms":
                                       s + rng.uniform(-3, 3) if r < 0.15 else rng.uniform(140, 200)}   # near ties and real ties
        if trial % 7 == 0:                                     # exact ties: the smaller quota must win
            cells[b, "co-run:3"]["joint_done_ms"] = cells[b, "co-run:5"]["joint_done_ms"] = s - 9.0
    for sch in ps.SCHEMES:
        cands = ps.SCHEMES[sch][1]
        want = ps.select(cells, blocks, cands, 1.0)
        for b in blocks:
            co = {q: cells[b, f"co-run:{q}"]["joint_done_ms"] for q in range(1, 8)}
            mine = fv.select_entry(cells[b, "serial"]["joint_done_ms"], co, [int(c.split(":")[1]) if c.startswith("co-run") else c for c in cands])
            got = "serial" if want[b] == "serial" else int(want[b].split(":")[1])
            ok(mine == got, f"rule differs from plan_selector ({sch}, {b}, trial {trial}): {mine} vs {got}")

# 2. the statistics
s = fv.timing_stats([100.0, 110.0, 90.0], [110.0, 100.0, 100.0])
ok(s["n"] == 3 and abs(s["mae"] - fv.mean([10, 10, 10])) < 1e-12, "MAE")
ok(abs(s["mape"] - fv.mean([100 * 10 / 110, 10.0, 10.0])) < 1e-12, "MAPE")
ok(abs(s["p95"] - 10.0) < 1e-12 and abs(s["max_under"] - 10.0) < 1e-12 and abs(s["bias"] + 10.0 / 3) < 1e-12, "P95, largest underestimation, bias")
s = fv.timing_stats([120.0, 120.0], [100.0, 100.0])
ok(s["max_under"] == -20.0, "an always-late model has a negative largest underestimation")
ok(fv.timing_stats([], [])["n"] == 0, "empty group")

# 3. the plans of the replay windows and the segments of the V4 cases
plans = {"S": {"siglip": "serial", "pg0": "serial"}, "F": {"siglip": 2, "pg0": 2}, "SEL-1": {"siglip": 2, "pg0": "serial"},
         "SEL-2": {"siglip": 2, "pg0": 1}}
for pol, sch, want, mode in (("8/8_shared", "Dual", None, None), ("serial", "S", plans["S"], "fixed"),
                             ("1/7", "F_q1", {"siglip": 1, "pg0": 1}, "fixed"), ("3/5", "F_q3", {"siglip": 3, "pg0": 3}, "fixed"),
                             ("7/1", "F_q7", {"siglip": 7, "pg0": 7}, "fixed"),
                             ("2/6", "F", plans["F"], "fixed"), ("2/6_return", "Return", plans["F"], "return"),
                             ("2/6+serial", "SEL-1", plans["SEL-1"], "fixed"), ("2/6+1/7", "SEL-2", plans["SEL-2"], "fixed")):
    got = fv.plan_of({"window": "w", "scheme": sch, "policy": pol}, plans)
    ok(got == (want, mode), f"plan_of {pol}: {got}")
for bad in ("F_q3", "8/8"):
    try:
        fv.plan_of({"window": "w", "scheme": "F", "policy": bad}, plans)
        raise SystemExit(f"plan_of accepted the unknown policy {bad}")
    except SystemExit as e:
        ok("no plan" in str(e), f"plan_of refuses {bad}")
ok(fv.split_segments({"type": "two_segment", "split": "6+1"}) == [("pg", 6), ("pg", 1)], "two segments")
ok(fv.split_segments({"type": "chain", "split": "siglip+3,2,3,2"}) == [("sig", 1), ("pg", 3), ("pg", 2), ("pg", 3), ("pg", 2)], "chain segments")

# 4. the evaluation pieces on a no-interference model whose predictions are closed forms
#    per unit: Expert step 40/q + 10, SigLIP 60/q + 15, PG layer 12/q + 3 (ms)
solo = pm.SoloModel({"expert": pm.SoloCurve("expert", "A1", (40.0, 10.0)), "sig": pm.SoloCurve("sig", "A1", (60.0, 15.0)),
                     "pg": pm.SoloCurve("pg", "A1", (12.0, 3.0))})
ctx = {"models": {"M0b": (pm.fit_m0("M0b", solo), solo)}}
fv.MODELS = ["M0b"]
fv.BUDGETS = [150, 160, 170]
fv.HOST_MS = 3.0
W_E6 = 10.0 * (40.0 / 6 + 10.0)                 # the Expert job on 6 TPCs
cell = {"id": "pg0:q2", "block": "pg0", "kind": "pg", "layers": 3, "mode": "fixed", "q": 2, "te": 150.0, "te99": 151.0,
        "tv": 60.0, "tv99": 61.0, "tj": 150.0, "tj99": 151.0, "role": "val_unseen_quota"}
rows = fv.eval_pairs(ctx, [cell])
ok(len(rows) == 1 and abs(rows[0]["te_pred"] - W_E6) < 1e-9 and abs(rows[0]["tv_pred"] - 27.0) < 1e-9, "pair prediction of M0b")
ok(rows[0]["level"] == "V1" and rows[0]["last_pred"] == "E" and rows[0]["last_meas"] == "E", "level and last finisher")
rows = fv.eval_feasibility(ctx, [cell], fv.BUDGETS)
ok([r["cell"] for r in rows] == ["FN", "FN", "TP"], f"feasibility classes {[r['cell'] for r in rows]}")
ok([r["actual_p99"] for r in rows] == [False, True, True], "the p99 side")
cell_late = dict(cell, tj=175.0, tj99=176.0)
ok([r["cell"] for r in fv.eval_feasibility(ctx, [cell_late], fv.BUDGETS)] == ["TN", "TN", "FP"], "a dangerous call is FP")
s = fv.feasibility_summary(rows)[0]
ok(s["TP"] == 1 and s["FN"] == 2 and abs(s["conservative_rate"] - 2 / 3) < 1e-12 and s["dangerous_rate"] == 0.0, "feasibility summary")
ok(s["margin_min"] == 20.0, "the margin of the TP cell")

# decisions: the model (no interference) prefers serial; the measured cells prefer the co-run at 2/6
grid = [{"id": "pg0:serial", "block": "pg0", "kind": "pg", "layers": 3, "mode": "serial", "q": None, "tj": 175.0},
        {"id": "pg0:dual", "block": "pg0", "kind": "pg", "layers": 3, "mode": "dual", "q": None, "tj": 180.0}]
grid += [{"id": f"pg0:q{q}", "block": "pg0", "kind": "pg", "layers": 3, "mode": "fixed", "q": q, "tj": t} for q, t in ((1, 170.0), (2, 130.0), (4, 160.0))]
dec = fv.eval_decisions(ctx, grid, ["pg0"])
by = {r["model"]: r for r in dec}
#    the model: serial 163.5; its co-run at 1/7 is 157.1 (gain 6.4 > margin) -> SEL-2 takes 1/7, its 2/6 is 166.7 -> SEL-1 stays serial
ok(by["M0b"]["SEL-2"] == 1 and by["M0b"]["SEL-1"] == "serial" and by["M0b"]["best_q"] == 1, "decision of the model")
ok(by["measured"]["SEL-2"] == 2 and by["measured"]["SEL-1"] == 2 and by["measured"]["best_q"] == 2, "the measured decision")
ok(by["M0b"]["SEL-2_meas"] == 170.0 and by["M0b"]["regret_SEL-2"] == 40.0 and by["measured"]["regret_SEL-2"] == 0.0, "regret in measured ms")
ok(by["M0b"]["quotas"] == "1,2,4" and abs(by["M0b"]["serial"] - 163.5) < 1e-9, "only the grid's quotas are candidates; the serial joint")
summ = fv.decision_summary(dec + [dict(r, set="all") for r in dec])[0]
ok(summ["set"] == "train6" and summ["n_blocks"] == 1 and summ["SEL-2_agree"] == 0 and summ["meas_Dual_sum"] == 180.0
   and summ["meas_best_sum"] == 130.0 and summ["SEL-2_regret_sum"] == 40.0 and summ["SEL-1_regret_sum"] == 45.0
   and abs(summ["SEL-2_sum_meas"] - 170.0) < 1e-9 and abs(summ["SEL-2_sum_pred"] - 10.0 * (40.0 / 7 + 10.0)) < 1e-9, "decision summary")

# 5. V5 arithmetic: the plan's joints over its blocks; t_publish = 7P + the last block's VLM completion + host
spec8 = {"siglip": ("sig", 1), "pg0": ("pg", 3)}
win = {"window": "fake/w-S", "name": "w-S", "batch": "fake", "scheme": "S", "policy": "serial", "P": 180.0, "busy": 2000.0, "tpub": 1500.0, "miss": 0.0, "slope": -1.0,
       "foreign": 0, "calibre": "fake", "role": "validation"}
r = fv.eval_v5(ctx, [win], plans, spec8, fv.HOST_MS, fv.BUDGETS)
ok(len(r) == 1, "one record per window and model")
s_sig, s_pg = 150.0 + 22.5, 150.0 + 13.5          # serial: the Expert job on 8 TPCs, then the block on 8 TPCs
ok(abs(r[0]["demand_pred"] - (s_sig + s_pg) / 2) < 1e-9 and abs(r[0]["demand_meas"] - 1000.0) < 1e-9, "demand")
ok(abs(r[0]["tpub_pred"] - (7 * 180.0 + s_pg + 3.0)) < 1e-9, "t_publish")
ok(r[0]["meas_bounded"] and r[0]["sus_170"] and not r[0]["sus_160"] and not r[0]["sush_170"], "the sustainable calls")
ok(fv.eval_v5(ctx, [dict(win, scheme="Dual", policy="8/8_shared")], plans, spec8, 3.0, fv.BUDGETS) == [], "Dual: no model")
w2 = dict(win, window="w-SE2", scheme="SEL-2", policy="2/6+1/7", busy=1200.0)
r2 = fv.eval_v5(ctx, [w2], plans, spec8, 3.0, fv.BUDGETS)[0]
ok(abs(r2["demand_pred"] - (W_E6 + 10.0 * (40.0 / 7 + 10.0)) / 2) < 1e-9, "SEL-2 plan: siglip at 2/6, pg0 at 1/7")

# 6. V4: a two-segment case and its return twin; the trigger, the grant and G_return
tab = {"name": "t", "expert": "rate", "table": {(k, q): (1.3, 1.1) for k in pm.KINDS for q in range(1, 8)}}
solo_short = pm.SoloModel({"expert": pm.SoloCurve("expert", "A1", (1.0, 1.0)), "sig": solo.curves["sig"], "pg": solo.curves["pg"]})
ctx2 = {"models": {"M1a-tab": (tab, solo_short)}}
fv.MODELS = ["M1a-tab"]
case = {"id": "F", "type": "two_segment", "split": "3+1", "q": 2, "mode": "fixed", "launch": "x", "te": 120.0, "front": 150.0,
        "tv": 195.0, "dt": 30.0, "returned": 0, "tj": 195.0}
ret = dict(case, id="R", mode="return", tv=170.0, returned=30, tj=180.0)
chain = {"id": "C", "type": "chain", "split": "siglip+3,1", "q": 2, "mode": "fixed", "launch": "x", "te": 175.0, "front": None,
         "tv": 500.0, "dt": None, "returned": 0, "tj": 500.0}
rows = fv.eval_v4(ctx2, [case, ret, chain])
ok(len(rows) == 3 and "trigger_pred" in rows[0] and "trigger_pred" not in rows[2], "V4 rows")
one = pm.simulate(tab, [("pg", 3), ("pg", 1)], 2, solo_short, mode="fixed")
ok(abs(rows[0]["joint_pred"] - one["joint"]) < 1e-9 and rows[0]["trigger_pred"] is True and rows[0]["trigger"] is True, "fixed case")
ok(rows[1]["returned"] is True and rows[1]["returned_pred"] is True, "the measured and the predicted grant")
ok(rows[0]["returned_pred"] is False, "no grant in the fixed run")
v4s, pairs = fv.v4_summary(rows, [case, ret, chain])
ok(len(pairs) == 1 and abs(pairs[0]["G_meas"] - 15.0) < 1e-9 and "G_M1a-tab" in pairs[0], "G_return pair")
ok(v4s[0]["set"] == "two_segment" and v4s[0]["n"] == 2 and v4s[0]["returned_agree"] == 2 and v4s[0]["trigger_agree"] == 2
   and v4s[1]["set"] == "chain", "V4 summary")

# 7. the V5 summary: measured boundary from the slopes, predicted from the demand
fv.MODELS = ["M0b"]
recs = []
for D, slope in ((150, 900.0), (160, -2.0), (170, -1.0)):
    w = dict(win, window=f"w{D}", P=float(D), busy=640.0, slope=slope)
    recs += fv.eval_v5(ctx, [w], plans, spec8, 3.0, fv.BUDGETS)
summ = fv.v5_summary(recs, 3.0, fv.BUDGETS)
meas = next(r for r in summ if r["model"] == "measured")
pred = next(r for r in summ if r["model"] == "M0b")
demand = (s_sig + s_pg) / 2
ok(meas["sus_min_D"] == 160 and meas["call160"] == "bounded" and abs(meas["demand"] - 320.0) < 1e-9, f"measured boundary {meas}")
ok(pred["sus_min_D"] == 170 and pred["sus_min_D_host"] is None and pred["call160"] == "diverging", "predicted boundary by demand")
ok(abs(pred["demand"] - demand) < 1e-9 and pred["slope160"] == -2.0, "predicted demand carries the measured slope")

print(f"fit_and_validate: {checks} checks passed")
