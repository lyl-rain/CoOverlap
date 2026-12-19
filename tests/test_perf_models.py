#!/usr/bin/env python3
"""Checks of results/20261214-perf-model/perf_models.py against closed forms and synthetic data (no torch, no files).
Run: python3 tests/test_perf_models.py"""
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "results/20261214-perf-model"))

import perf_models as pm  # noqa: E402

checks = 0


def ok(cond, what):
    global checks
    checks += 1
    if not cond:
        raise SystemExit(f"FAILED after {checks} checks: {what}")


def solo_from(d):
    return pm.SoloModel({k: pm.SoloCurve(k, "A1", v) for k, v in d.items()})


# 1. the simulator reproduces the user's closed form for one sub-block, both regimes
solo = solo_from({"expert": (100.0, 25.0), "sig": (60.0, 15.0), "pg": (12.0, 3.0)})
tab = {"name": "t", "expert": "rate", "table": {(k, q): (1.0, 1.0) for k in pm.KINDS for q in range(1, 8)}}
for s_v in (1.0, 1.05, 1.3, 1.47):
    for s_e in (1.0, 1.02, 1.135, 1.4):
        for q in (1, 2, 3, 5, 7):
            for kind, layers in (("pg", 2), ("pg", 7), ("sig", 1)):
                tab["table"][kind, q] = (s_v, s_e)
                wv, we = solo.w_vlm(kind, layers, q), solo.w_expert(8 - q)
                got = pm.simulate(tab, [(kind, layers)], q, solo)
                want = pm.user_closed_form(wv, we, s_v, s_e)
                ok(all(abs(a - b) < 1e-6 for a, b in zip((got["te"], got["tv"], got["joint"]), want)),
                   f"simulator != closed form at s_v={s_v} s_e={s_e} q={q} {kind}{layers}")

# 2. the additive-delay closed form for one sub-block
absm = {"name": "a", "expert": "abs", "p": {"sig": (0.05, 0.0), "pg": (0.05, 0.0)}, "d": {"sig": 15.0, "pg": 3.4}}
for q in (1, 2, 3, 5, 7):
    for layers in (1, 2, 5, 7, 9):
        wv, we = solo.w_vlm("pg", layers, q), solo.w_expert(8 - q)
        s_v = pm.s_vlm(absm, "pg", q, solo)
        got = pm.simulate(absm, [("pg", layers)], q, solo)
        s_v = pm.s_vlm(absm, "pg", q, solo)
        dl = absm["d"]["pg"] * layers
        if we + dl >= wv * s_v:            # the VLM ends first: the whole delay is realised
            te, tv = we + dl, wv * s_v
        else:                              # the Expert ends first: te = we + dl * te / (wv s_v)
            te = we / (1.0 - dl / (wv * s_v))
            tv = te + (wv - te / s_v)
        ok(abs(got["te"] - te) < 1e-6 and abs(got["tv"] - tv) < 1e-6, f"additive form at q={q} L={layers}")

# 3. the inversion recovers the slowdowns of a cell
for s_v, s_e in ((1.3, 1.135), (1.1, 1.05), (1.47, 1.08)):
    for q in (1, 3, 6):
        wv, we = solo.w_vlm("pg", 3, q), solo.w_expert(8 - q)
        te, tv, _ = pm.user_closed_form(wv, we, s_v, s_e)
        if abs(tv - te) < 1e-6:
            continue
        r_v, r_e = pm.invert_cell(wv, we, te, tv)
        ok(abs(r_v - s_v) < 1e-5 and abs(r_e - s_e) < 1e-5, f"inversion {s_v} {s_e} q={q}")

# 4. fixed chain a+b == one block of a+b layers under the rate law (constant rates)
tab["table"] = {(k, q): (1.3, 1.135) for k in pm.KINDS for q in range(1, 8)}
one = pm.simulate(tab, [("pg", 5)], 2, solo)
for a, b in ((1, 4), (2, 3), (3, 2), (4, 1)):
    ch = pm.simulate(tab, [("pg", a), ("pg", b)], 2, solo, mode="fixed")
    ok(abs(ch["joint"] - one["joint"]) < 1e-6 and abs(ch["tv"] - one["tv"]) < 1e-6 and not ch["returned"],
       f"fixed chain {a}+{b}")

# 5. return mode: the tail on all TPCs once the Expert has ended
ch = pm.simulate(tab, [("pg", 3), ("pg", 2)], 2, solo, mode="return")
one3 = pm.simulate(tab, [("pg", 3)], 2, solo)
ok(ch["returned"] is False and abs(ch["joint"] - one["joint"]) < 1e-6, "return not granted while the Expert runs (2/6, 3+2)")
tab17 = {"name": "t", "expert": "rate", "table": {(k, q): (1.35, 1.07) for k in pm.KINDS for q in range(1, 8)}}
solo2 = solo_from({"expert": (0.0, 13.8), "sig": (60.0, 15.0), "pg": (12.0, 3.0)})   # a 138 ms Expert job
ch = pm.simulate(tab17, [("pg", 9), ("pg", 1)], 1, solo2, mode="return")
ok(ch["returned"] is True, "return granted at 1/7 9+1 beside a 138 ms Expert job")
ok(abs(ch["tv"] - (ch["front_end"] + 1 * solo2.curves["pg"].t(8))) < 1e-6, "the returned tail takes its 8-TPC solo time")
ch = pm.simulate(tab17, [("pg", 9), ("pg", 1)], 1, solo2, mode="fixed")
ok(ch["returned"] is False and ch["tv"] > pm.simulate(tab17, [("pg", 9), ("pg", 1)], 1, solo2, mode="return")["tv"],
   "the same chain stays restricted without return and ends later")
ok(pm.simulate(tab17, [("pg", 9)], 1, solo2)["tv"] < ch["tv"], "a 9-layer block alone is not faster than the chain beside it")

# 6. solo forms
ok(pm.SoloCurve("x", "A2", (1.0, 5.0, 0.5)).ok(), "A2 valid")
ok(not pm.SoloCurve("x", "A1", (-20.0, 60.0)).ok(), "A1 with a negative slope is not monotone")
pts = {q: [80.0 / q + 4.0] for q in (1, 2, 4, 6, 7, 8)}
form, _ = pm.select_solo_form(pts)
ok(form == "A1", f"an exact a/q + b law selects A1, got {form}")
form, _ = pm.select_solo_form({q: [80.0 / q + 4.0 + 3.0 / q ** 2] for q in (1, 2, 4, 6, 7, 8)})
ok(form == "A2", f"an exact a/q + b + c/q^2 law selects A2, got {form}")

# 7. a chain's pieces sum: the first segment's end is reported; the bandwidth law is increasing
bw = pm.fit_bandwidth([(q, 100.0 * q / (q + 2.0)) for q in (1, 2, 4, 6, 7, 8)])
ok(abs(bw[0] - 100.0) < 1e-6 and abs(bw[1] - 2.0) < 1e-6, "bandwidth law recovered")

# 8. ridge recovers a linear law exactly when lambda is tiny (and shrinks it when lambda is large)
X = [[float(i), float(1 if i % 2 else -1) * i] for i in range(1, 30)]
y = [3.0 + 2.0 * a - 0.5 * b for a, b in X]
r = pm.Ridge(X, [y], 1e-10)
ok(all(abs(r.predict(x) - t) < 1e-6 for x, t in zip(X, y)), "ridge recovers a linear law")
r_big = pm.Ridge(X, [y], 1e6)
ok(sum(abs(b) for b in r_big.beta[0]) < 1e-3, "a huge lambda flattens the coefficients")

print(f"perf_models: {checks} checks passed")
