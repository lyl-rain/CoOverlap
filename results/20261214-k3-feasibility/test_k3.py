#!/usr/bin/env python3
"""Checks of the k = 3 batch's own pieces (results/20261214-k3-feasibility): k3.py's options and its check on stub
windows (k3_fixture.py), and the two plan files and the frozen predictions as files. No GPU, no torch, no board.

    python3 test_k3.py            (on the Mac and on the board, the system python)
"""
import csv
import hashlib
import json
import pathlib
import shutil
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import k3  # noqa: E402
import k3_fixture as fx  # noqa: E402

m3 = k3.m3
checks = 0


def ok(cond, what):
    global checks
    checks += 1
    if not cond:
        raise SystemExit(f"FAIL: {what}")


def failed_names(rows, failed):
    return [r[1] for r in rows if r in failed]


def main():
    root = pathlib.Path(tempfile.mkdtemp(prefix="k3-test-"))
    try:
        # ---- what a k = 3 window is built from --------------------------------------------------------------------
        ok(k3.SPLIT == [2, 8, 8] and sum(k3.SPLIT) == 18 and k3.PERIODS == [2, 1, 1] and sum(k3.PERIODS) == len(k3.BLOCKS) == 4,
           "the split and the plan")
        ok(k3.CYCLE == [["siglip", "pg0"], ["pg1"], ["pg2"]], f"the periods' sub-blocks {k3.CYCLE}")
        ok(m3.K == 3 and m3.SPLIT == k3.SPLIT and m3.WORK == {"layers": 18, "expert_jobs": 3, "denoise_steps": 30}, "m3's three rows as set")
        for name in ("C", "D"):
            opts = k3.arguments(HERE / "plans" / f"plan_{name}.csv", 185)
            text = " ".join(opts)
            for piece in ("--block-layers 2,8,8", "--plan 2,1,1", "--co-run select", "--lifecycle --versions 2", "--layout contract",
                          "--steps 10", "--num-steps 10", "--period-ms 185",
                          f"--select-plan {HERE / 'plans' / f'plan_{name}.csv'}", "--expect-clocks 2201600,1300500000,3199000000"):
                ok(piece in text, f"the options of plan {name} carry {piece!r}: {text}")
            ok("--expect-clocks" not in " ".join(k3.arguments(HERE / "plans" / f"plan_{name}.csv", 185, locked=False)),
               "an unlocked smoke carries no --expect-clocks")
            ok(text.count("--block-layers") == 1, "the split is named once (a second one would be the one argparse keeps)")
        try:
            k3.arguments(HERE / "plans" / "plan_E.csv", 185)
            ok(False, "a plan that is not there is refused")
        except (SystemExit, FileNotFoundError):
            ok(True, "a plan that is not there is refused (m3.py reads the plan before a window starts)")

        # ---- the plan files ------------------------------------------------------------------------------------------
        plans = {n: m3.plan_of(HERE / "plans" / f"plan_{n}.csv") for n in ("C", "D")}
        for n, plan in plans.items():
            ok([e["block"] for e in plan] == k3.BLOCKS, f"plan {n} names the split's sub-blocks in chain order")
            ok(all(e["execution"] == "co-run" and e["vlm_tpcs"] + e["expert_tpcs"] == 8 for e in plan), f"plan {n}: co-run rows that add up")
        ok([e["vlm_tpcs"] for e in plans["C"]] == [3, 3, 3, 3], "plan C: 3/5 in every period")
        ok([e["vlm_tpcs"] for e in plans["D"]] == [2, 2, 3, 3], "plan D: SigLIP + pg0 at 2/6, the 8-layer blocks at 3/5")

        # ---- the check on stub windows ----------------------------------------------------------------------------
        for name, plan in plans.items():
            for budget in (185, 190):
                out = root / f"k3-{name}-{budget}"
                fx.write(out, HERE / "plans" / f"plan_{name}.csv", budget, 100, 9)      # a lead-in of whole plan cycles
                rows, failed, kinds = k3.check(out, HERE / "plans" / f"plan_{name}.csv", budget)
                ok(not failed, f"{out.name}: a clean stub window passes (failed: {failed_names(rows, failed)})")
                ok(len(rows) == 30 and [r[1] for r in rows[-3:]] == ["周期组成", "预热段（lead-in）", "查: 各周期的 GPU 工作量"], "m3's 27 rows, then the batch's three")
                ok(set(kinds) == {"siglip+pg0", "pg1", "pg2"} and all(v["n"] == 100 for v in kinds.values()), f"{out.name}: the three kinds of period, 100 each")
        out = root / "k3-C-185"
        rows, failed, _ = k3.check(out, HERE / "plans" / "plan_C.csv", 185, untimed=True)
        ok(not failed, "the same window read as untimed passes as well")
        rows, failed, _ = k3.check(out, HERE / "plans" / "plan_D.csv", 185)
        ok("计划" in failed_names(rows, failed), "a C window read against plan D fails its plan row")
        rows, failed, _ = k3.check(out, HERE / "plans" / "plan_C.csv", 190)
        ok("初始测量周期" in failed_names(rows, failed), "a window read at another budget fails its period row")
        for fault, want in (("composition", "周期组成"), ("work", "查: 各周期的 GPU 工作量"), ("quota", "查: 各周期按计划执行"),
                            ("witness", "查: 分区的见证"), ("k", "k")):
            out = root / f"fault-{fault}"
            fx.write(out, HERE / "plans" / "plan_D.csv", 185, 6, 3, fault=fault)
            rows, failed, _ = k3.check(out, HERE / "plans" / "plan_D.csv", 185)
            names = failed_names(rows, failed)
            ok(want in names, f"fault {fault}: {want} fails (failed: {names})")
        out = root / "fault-k"
        fx.write(out, HERE / "plans" / "plan_D.csv", 185, 6, 3, change={"environment.k": 8})
        rows, failed, _ = k3.check(out, HERE / "plans" / "plan_D.csv", 185)
        ok("k" in failed_names(rows, failed), "a summary that says k = 8 fails the k row")
        out = root / "smoke"
        fx.write(out, HERE / "plans" / "plan_D.csv", 185, 2, 3, locked=False)
        rows, failed, _ = k3.check(out, HERE / "plans" / "plan_D.csv", 185)
        ok({"GPU", "CPU 频率"} <= set(failed_names(rows, failed)), "an unlocked window read as locked fails its frequency rows")

        # ---- the gate against the measured references (pg1 at 3/5 against V6_L8_q3) ------------------------------
        def shifted(d_cycle, d_expert):                  # a stub window whose pg1 periods are d_cycle / d_expert ms over
            out = root / "gate"
            fx.write(out, HERE / "plans" / "plan_D.csv", 190, 4, 3)
            path = out / "periods_P190.csv"
            header = next(csv.reader(open(path)))
            rows_ = list(csv.DictReader(open(path)))
            for r in rows_:
                if r["blocks"] == "pg1":
                    r["period_response_ms"] = float(r["period_response_ms"]) + d_cycle
                    r["expert_ms"] = float(r["expert_ms"]) + d_expert
            fx.write_csv(path, rows_, header)
            rows, failed, _ = k3.check(out, HERE / "plans" / "plan_D.csv", 190)
            return "查: 各周期的 GPU 工作量" in failed_names(rows, failed)
        ok(not shifted(0.5, 0.0), "pg1 half a ms over its reference: inside the gate")
        ok(not shifted(5.9, 5.9), "pg1 and its Expert 5.9 ms over: inside the gate (-1...+6 ms, +-5 %)")
        ok(shifted(7.0, 7.0), "pg1 7 ms over its reference: outside the gate's +6 ms, its Expert 3.8 % over being inside 5 %")
        ok(shifted(5.0, 10.0), "pg1's Expert 10 ms over (5.4 %): outside the gate's 5 %, the cycle 5 ms over being inside")
        ok(shifted(-1.5, 0.0), "pg1 1.5 ms under its reference: outside the gate's -1 ms")

        # ---- a lead-in that is not a whole number of plan cycles is refused (the first run's flaw of 2026-12-14) --------------
        for lead_in, refused in ((8, True), (2, True), (1, True), (3, False), (6, False), (9, False), (12, False)):
            out = root / f"lead-{lead_in}"
            fx.write(out, HERE / "plans" / "plan_D.csv", 190, 3, lead_in)
            rows, failed, _ = k3.check(out, HERE / "plans" / "plan_D.csv", 190)
            ok(("预热段（lead-in）" in failed_names(rows, failed)) == refused, f"a lead-in of {lead_in} periods: {'refused' if refused else 'accepted'}")

        # ---- the frozen predictions as files -----------------------------------------------------------------------
        pred = HERE / "k3_predictions_frozen.csv"
        digest = hashlib.sha256(pred.read_bytes()).hexdigest()
        ok(digest == (HERE / "k3_predictions_frozen.sha256").read_text().split()[0], f"k3_predictions_frozen.csv sha256 {digest[:16]}")
        windows = HERE / "k3_windows_frozen.csv"
        ok(hashlib.sha256(windows.read_bytes()).hexdigest() == (HERE / "k3_windows_frozen.sha256").read_text().split()[0], "k3_windows_frozen.csv sha256")
        rows = list(csv.DictReader(open(pred)))
        ok(len(rows) == 3 * 3 * 7, f"{len(rows)} period rows: 3 plans x 3 periods x 7 models")
        joint = {(r["plan"], int(r["period"]), r["model"]): float(r["joint_pred_ms"]) for r in rows if r["joint_pred_ms"]}
        for (plan, period, model), want in ((("D", 1, "M1a-abs"), 171.85), (("C", 1, "M1a-abs"), 183.20),
                                            (("C", 2, "M1a-abs"), 188.13), (("B", 2, "M1a-abs"), 208.68)):
            ok(abs(joint[plan, period, model] - want) < 0.006, f"{plan} period {period} {model}: {joint[plan, period, model]:.2f} = the user's {want}")
        ok(all(r["joint_pred_ms"] == "" for r in rows if r["model"] == "M2" and r["period"] == "1"), "M2 has no chain simulator: no first period")
        ok(all(r["joint_pred_ms"] != "" for r in rows if r["model"] == "M2" and r["period"] != "1"), "M2 predicts the one-block periods")
        ok(all(abs(joint["C", 2, m] - joint["D", 2, m]) < 1e-9 and abs(joint["C", 3, m] - joint["C", 2, m]) < 1e-9 for m in
               sorted({r["model"] for r in rows if r["model"] != "M2"})), "periods 2 and 3 are the same prediction in C and D: the plans differ in the first period only, the models have no layer position")
        w = {(r["plan"], int(r["budget"]), r["model"]): r for r in csv.DictReader(open(windows))}
        ok(w["C", 185, "M1a-abs"]["feasible_pred"] == "no" and w["D", 185, "M1a-abs"]["feasible_pred"] == "no", "185 ms: neither plan feasible by the frozen model")
        ok(w["C", 190, "M1a-abs"]["feasible_pred"] == "yes" and w["D", 190, "M1a-abs"]["feasible_pred"] == "yes", "190 ms: both plans feasible by the frozen model")
        tpub = w["D", 190, "M1a-abs"]["tpub_pred_ms"]
        ok(abs(float(tpub) - (380.0 + float([r for r in rows if r["plan"] == "D" and r["period"] == "3" and r["model"] == "M1a-abs"][0]["tv_pred_ms"])
                              + json.loads((HERE / "k3_predictions_frozen.meta.json").read_text())["host_ms"])) < 1e-6,
           f"t_publish at 190: 2 D + T_V(pg2) + the host overhead = {float(tpub):.2f}")
        ok(w["C", 185, "M1a-abs"]["tpub_pred_ms"] == "diverging" and w["C", 185, "M2"]["feasible_pred"].startswith("n/a"), "diverging, and M2's n/a, as written")
    finally:
        shutil.rmtree(root, ignore_errors=True)
    print(f"test_k3.py: {checks} checks, pass")


if __name__ == "__main__":
    main()
