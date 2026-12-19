#!/usr/bin/env python3
"""Checks of Step 6.1's own pieces (results/20261216-step61-static-plans): bp.py's options and its check on stub windows
(bp_fixture.py) for the six plans, the lead-in rule per k, the gate against the measured references, the plan files
and the frozen tables as files. No GPU, no torch, no board.

    python3 -B test_bp.py [Codex results root]      (on the Mac and on the board, the system python; with the root
                                                      the frozen predictions are compared with the scheduler's timing.csv)
"""
import csv
import hashlib
import pathlib
import shutil
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bp  # noqa: E402
import bp_fixture as fx  # noqa: E402

m3 = bp.m3
checks = 0
BUDGETS = {"k4_ref": (180, 185, 190, 200), "k4_tail3": (180, 185), "s200_A2": (200,), "s200_A3": (200,), "k3_D": (190, 192), "k2_33": (214, 216)}
QUOTAS = {"k4_ref": [2, 2, 2, 2, 2], "k4_tail3": [2, 2, 2, 2, 3], "s200_A2": [3, 3, 3, 3], "s200_A3": [3, 3, 3, 4], "k3_D": [2, 2, 3, 3],
          "k2_33": [3, 3, 3]}
FIVE = ("Full-72/abs", "Light-28/lin", "Light-28-r1/lin", "Light-28-r2/lin", "Light-28-r3/lin")


def ok(cond, what):
    global checks
    checks += 1
    if not cond:
        raise SystemExit(f"FAIL: {what}")


def failed_names(rows, failed):
    return [r[1] for r in rows if r in failed]


def main():
    root = pathlib.Path(tempfile.mkdtemp(prefix="bp-test-"))
    try:
        # ---- the plans: files, splits, takes, lead-ins ----------------------------------------------------------------------------
        plans = bp.plans()
        ok(list(plans) == list(QUOTAS), f"the six plans, in bp_plans.csv's order: {list(plans)}")
        for name, one in plans.items():
            rows = m3.plan_of(bp.plan_file(name))
            ok([e["block"] for e in rows] == bp.blocks_of(name), f"{name}: the plan names the split's sub-blocks in chain order")
            ok(all(e["execution"] == "co-run" and e["vlm_tpcs"] + e["expert_tpcs"] == 8 for e in rows), f"{name}: co-run rows that add up")
            ok([e["vlm_tpcs"] for e in rows] == QUOTAS[name], f"{name}: the quotas {QUOTAS[name]}")
            ok(sum(one["split"]) == 18 and sum(one["takes"]) == len(rows) and one["k"] == len(one["takes"]), f"{name}: 18 layers, the takes cover the sub-blocks")
            ok(one["lead_in"] % one["k"] == 0, f"{name}: the lead-in {one['lead_in']} is a multiple of k = {one['k']}")
            ok(hashlib.sha256(bp.plan_file(name).read_bytes()).hexdigest() == one["sha256"], f"{name}: the plan file is the frozen bytes")
        ok(plans["k4_ref"]["split"] == plans["k4_tail3"]["split"] == [2, 6, 6, 4], "the 180/185 ms pair: one split, SigLIP+2 | 6 | 6 | 4")
        ok(plans["s200_A2"]["split"] == plans["s200_A3"]["split"] == [6, 10, 2], "the 200 ms pair: one split, SigLIP+6 | 10 | 2")
        # a plan file that is not the frozen bytes is refused
        stray = root / "stray"
        (stray / "plans").mkdir(parents=True)
        shutil.copy(HERE / "bp_plans.csv", stray / "bp_plans.csv")
        (stray / "plans" / "k4_ref.csv").write_text((HERE / "plans" / "k4_ref.csv").read_text().replace("pg3,co-run,2,6", "pg3,co-run,3,5"))
        try:
            bp.plan_file("k4_ref", bases=(stray,))
            ok(False, "an edited plan file is refused")
        except SystemExit:
            ok(True, "an edited plan file is refused (sha256)")

        # ---- the options ---------------------------------------------------------------------------------------------------------------
        for name, budgets in BUDGETS.items():
            one = plans[name]
            for budget in budgets:
                text = " ".join(bp.arguments(name, budget))
                for piece in ("--layout contract", "--num-steps 10", "--steps 10", f"--block-layers {','.join(map(str, one['split']))}",
                              f"--period-ms {budget}", "--lifecycle --versions 2", "--co-run select",
                              f"--select-plan {bp.plan_file(name)}", f"--plan {','.join(map(str, one['takes']))}",
                              "--expect-clocks 2201600,1300500000,3199000000"):
                    ok(piece in text, f"the options of {name} at {budget} carry {piece!r}: {text}")
                ok(text.count("--block-layers") == 1, f"{name}: the split is named once (a second one would be the one argparse keeps)")
            ok("--expect-clocks" not in " ".join(bp.arguments(name, budgets[0], locked=False)), f"{name}: an unlocked smoke carries no --expect-clocks")
        try:
            bp.arguments("nope", 185)
            ok(False, "a plan that is not in the table is refused")
        except KeyError:
            ok(True, "a plan that is not in the table is refused")

        # ---- the check on stub windows ---------------------------------------------------------------------------------------------
        for name, budgets in BUDGETS.items():
            for budget in budgets:
                out = root / f"{name}-{budget}"
                fx.write(out, name, budget, 6)                        # the plan's own lead-in: whole plan cycles
                rows, failed, kinds = bp.check(out, name, budget)
                ok(not failed, f"{out.name}: a clean stub window passes (failed: {failed_names(rows, failed)})")
                ok(len(rows) == 31 and [r[1] for r in rows[-4:]] == ["周期组成", "预热段（lead-in）", "查: 各周期的 GPU 工作量", "查: Expert 任务的尾"],
                   "m3's 27 rows, then the batch's four")
                ok(all(v["n"] == 6 for v in kinds.values()) and len(kinds) == plans[name]["k"], f"{out.name}: k kinds of period, 6 each")
        out = root / "k4_tail3-185"
        rows, failed, _ = bp.check(out, "k4_tail3", 185, untimed=True)
        ok(not failed, "the same window read as untimed passes as well")
        rows, failed, _ = bp.check(out, "k4_ref", 185)
        ok("计划" in failed_names(rows, failed), "a k4_tail3 window read against k4_ref fails its plan row")
        rows, failed, _ = bp.check(out, "k4_tail3", 180)
        ok("初始测量周期" in failed_names(rows, failed), "a window read at another budget fails its period row")
        rows, failed, _ = bp.check(root / "k3_D-190", "k4_ref", 190)
        ok("VLM 切分" in failed_names(rows, failed), "a k3 window read as a k4 plan fails its split row")
        rows, failed, _ = bp.check(root / "s200_A2-200", "s200_A3", 200)
        ok("计划" in failed_names(rows, failed), "an A2 window read against A3 fails its plan row")
        # faults, each caught by its row
        for name, budget, fault, want in (("k4_tail3", 185, "composition", "周期组成"), ("k4_ref", 185, "work", "查: 各周期的 GPU 工作量"),
                                          ("k3_D", 190, "quota", "查: 各周期按计划执行"), ("k4_tail3", 185, "witness", "查: 分区的见证"),
                                          ("k3_D", 190, "k", "k"), ("k4_ref", 180, "tail", "查: Expert 任务的尾"),
                                          ("k2_33", 215, "composition", "周期组成"), ("s200_A3", 200, "witness", "查: 分区的见证")):
            out = root / f"fault-{fault}-{name}"
            fx.write(out, name, budget, 6, fault=fault)
            rows, failed, _ = bp.check(out, name, budget)
            names = failed_names(rows, failed)
            ok(want in names, f"fault {fault} on {name}: {want} fails (failed: {names})")
        out = root / "fault-k"
        fx.write(out, "k3_D", 190, 6, change={"environment.k": 8})
        rows, failed, _ = bp.check(out, "k3_D", 190)
        ok("k" in failed_names(rows, failed), "a summary that says k = 8 fails the k row")
        out = root / "smoke"
        fx.write(out, "k3_D", 190, 2, locked=False)
        rows, failed, _ = bp.check(out, "k3_D", 190)
        ok({"GPU", "CPU 频率"} <= set(failed_names(rows, failed)), "an unlocked window read as locked fails its frequency rows")

        # ---- the gate against the measured references ------------------------------------------------------------------------------
        def shifted(d_cycle, d_expert):                  # a stub window whose 8-layer periods are d_cycle / d_expert ms over
            out = root / "gate"
            fx.write(out, "k3_D", 190, 4)
            path = out / "periods_P190.csv"
            header = next(csv.reader(open(path)))
            rows_ = list(csv.DictReader(open(path)))
            for r in rows_:
                if r["blocks"] == "pg1":
                    r["period_response_ms"] = float(r["period_response_ms"]) + d_cycle
                    r["expert_ms"] = float(r["expert_ms"]) + d_expert
            fx.write_csv(path, rows_, header)
            rows, failed, _ = bp.check(out, "k3_D", 190)
            return "查: 各周期的 GPU 工作量" in failed_names(rows, failed)
        ok(not shifted(0.5, 0.0), "pg1 half a ms over its reference: inside the gate")
        ok(not shifted(5.9, 5.9), "pg1 and its Expert 5.9 ms over: inside the gate (-2...+6 ms, +-5 %)")
        ok(not shifted(-1.5, 0.0), "pg1 1.5 ms under its reference: inside the gate's -2 ms")
        ok(shifted(-2.5, 0.0), "pg1 2.5 ms under its reference: outside the gate's -2 ms")
        ok(shifted(7.0, 7.0), "pg1 7 ms over its reference: outside the gate's +6 ms, its Expert 3.8 % over being inside 5 %")
        ok(shifted(5.0, 10.0), "pg1's Expert 10 ms over (5.4 %): outside the gate's 5 %, the cycle 5 ms over being inside")

        # ---- a lead-in that is not a whole number of plan cycles is refused -----------------------------------------------------------
        for name, budget in (("k3_D", 190), ("k2_33", 215), ("k4_ref", 180), ("s200_A2", 200)):
            for lead_in in range(1, 13):
                out = root / f"lead-{name}-{lead_in}"
                fx.write(out, name, budget, 3, lead_in)
                rows, failed, _ = bp.check(out, name, budget)
                aligned = lead_in % plans[name]["k"] == 0
                ok(("预热段（lead-in）" in failed_names(rows, failed)) == (not aligned),
                   f"{name} with a lead-in of {lead_in}: {'accepted' if aligned else 'refused'}")

        # ---- the frozen tables as files ---------------------------------------------------------------------------------------------
        for line in (HERE / "bp_frozen.sha256").read_text().splitlines():
            digest, name = line.split()
            ok(hashlib.sha256((HERE / name).read_bytes()).hexdigest() == digest, f"{name} sha256 {digest[:16]}")
        windows = bp.windows()
        ok(len(windows) == 36, f"{len(windows)} windows")
        ok(windows[0]["window"] == "s61-k4_ref-185-r1" and windows[1]["window"] == "s61-k4_tail3-185-r1", "the 185 ms pair runs first")
        ok(len({w["window"] for w in windows}) == 36, "the windows' names are distinct")
        for w in windows:
            one = plans[w["plan"]]
            ok(int(w["lead_in"]) == one["lead_in"] and int(w["periods"]) == int(w["refreshes"]) * one["k"], f"{w['window']}: lead-in and periods as the plan's")
            ok((int(w["expert_lo"]), int(w["expert_hi"])) == one["expert"], f"{w['window']}: the Expert gate as the plan's")
            ok(int(w["first_read_ms"]) == one["k"] * int(float(w["budget_ms"])), f"{w['window']}: the first read at k*P")
        tail, ref = bp.predictions("k4_tail3"), bp.predictions("k4_ref")
        advance = ref[4]["Full-72/abs"][2] - tail[4]["Full-72/abs"][2]
        delay = tail[4]["Full-72/abs"][0] - ref[4]["Full-72/abs"][0]
        ok(abs(advance - 33.139) < 0.01 and abs(delay - 11.346) < 0.01,
           f"the tail swap by Full-72/abs: the KV event {advance:.3f} ms earlier, the last period's Expert {delay:.3f} ms later")
        a2, a3 = bp.predictions("s200_A2"), bp.predictions("s200_A3")
        ok(abs(a2[3]["Full-72/abs"][2] - a3[3]["Full-72/abs"][2] - 7.713) < 0.01, "200 ms, A2 against A3: the last period's KV event 7.713 ms earlier")
        for plan in plans:
            for tick, by in bp.predictions(plan).items():
                for col in range(3):
                    ok(abs(by["five-max"][col] - max(by[mdl][col] for mdl in FIVE)) < 1e-6, f"{plan} tick {tick}: five-max is the maximum of the five fits")
        if len(sys.argv) > 1:     # the scheduler's own numbers, where its folder is (the Mac): Full-72/abs and the five fits' maximum
            timing = {r["id"]: r for r in csv.DictReader(open(pathlib.Path(sys.argv[1]) / "20261215-budget-policy" / "timing.csv"))}
            for r in csv.DictReader(open(HERE / "bp_predictions_frozen.csv")):
                if r["model"] not in ("Full-72/abs", "five-max"):
                    continue
                row = timing[r["edge"]]
                for col, name in enumerate(("expert", "joint", "publish")):
                    ok(abs(float(r["EJU"[col]]) - float(row[("max_" if r["model"] == "five-max" else "") + name])) < 1e-5,
                       f"{r['plan']} tick {r['tick']} {r['model']} {name}: as the scheduler's timing.csv")
    finally:
        shutil.rmtree(root, ignore_errors=True)
    print(f"test_bp.py: {checks} checks, pass")


if __name__ == "__main__":
    main()
