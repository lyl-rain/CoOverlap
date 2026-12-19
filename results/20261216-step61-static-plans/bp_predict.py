#!/usr/bin/env python3
"""Step 6.1's predictions, frozen on the Mac BEFORE the board runs (results/20261216-step61-static-plans): what the
five model fits of Step 5.3's planner predict for every tick of every window, through Codex's own evaluator
(results/20261215-step53-model-planner: candidate_evaluator.Evaluator with the measured overheads, the S1 serial
baseline and the frozen Full-72/abs and Light-28/lin models with their three refits — the five fits whose maximum is
the budget-policy scheduler's `known` profile). The same fits, the same evaluator and the same overheads as
compile_models.py of results/20261215-budget-policy; every edge's Full-72/abs figure and its five-fit maximum are
checked here against that folder's timing.csv, so these predictions are the scheduler's own numbers, read tick by
tick. Nothing is fitted and nothing is measured here.

    bp_predict.py <Codex results root> <this tree's results root> <the batch folder>
                     ~/Documents/ChatGPT/CoOverlap2/results   ~/Desktop/CoOverlap2/results

Writes, and hashes, in the batch folder:
    bp_plans.csv                the six plans: file (and its sha256), the split, the periods' sub-blocks, k, the lead-in
                                (a multiple of k: replay_run.py indexes the plan by (index - lead-in) mod k), the
                                Expert-time gate of the warm-up (lo, hi) and the sub-blocks' Expert times it is built of
    bp_predictions_frozen.csv   a row per (plan, tick, model): the Expert's end E (release -> the Expert job done on
                                the GPU), the joint completion J (release -> the host's notice of both), the observation
                                U (release -> the host's seeing the last VLM event), ms — for the five fits, their
                                maximum (`five-max`: the scheduler's known profile) and `Full-72/abs` (the paper's)
    bp_windows_frozen.csv       the batch's windows in their running order: plan, budget, refreshes, lead-in, the gate,
                                and per model the observation time (k-1)P + U_last and the smallest joint slack against
                                P - 3 ms; the first read of the new KV (k*P: the reader binds at a period's release)
    bp_frozen.meta.json         when, by what code (hashes), with which overheads;  bp_frozen.sha256 the four hashes
Run it with a Python that has numpy (the fitting code's), -B so that no cache is written into Codex's tree.
"""
import csv
import datetime
import hashlib
import json
import sys
from pathlib import Path

CODEx, ROOT, OUT = (Path(a).resolve() for a in sys.argv[1:4])
BASE = CODEx / "20261215-step53-model-planner"
sys.path[:0] = [str(BASE), str(ROOT / "20261215-step51-serial-baseline")]
import model_plan_selector as p  # noqa: E402
import run_s51 as m  # noqa: E402
from candidate_generator import read_csv  # noqa: E402

PLANS = [  # name, file, the split (--block-layers), the periods' sub-blocks (--plan)
    ("k4_ref", "plans/k4_ref.csv", [2, 6, 6, 4], [2, 1, 1, 1]),
    ("k4_tail3", "plans/k4_tail3.csv", [2, 6, 6, 4], [2, 1, 1, 1]),
    ("s200_A2", "plans/s200_A2.csv", [6, 10, 2], [2, 1, 1]),
    ("s200_A3", "plans/s200_A3.csv", [6, 10, 2], [2, 1, 1]),
    ("k3_D", "plans/k3_D.csv", [2, 8, 8], [2, 1, 1]),
    ("k2_33", "plans/k2_33.csv", [7, 11], [2, 1]),
]
WINDOWS = [  # (name, plan, budget ms, refreshes) in the running order — 185 ms first (the user's "尤其建议先做")
    ("s61-k4_ref-185-r1", "k4_ref", 185, 250), ("s61-k4_tail3-185-r1", "k4_tail3", 185, 250),
    ("s61-k4_tail3-185-r2", "k4_tail3", 185, 250), ("s61-k4_ref-185-r2", "k4_ref", 185, 250),
    ("s61-k4_ref-185-r3", "k4_ref", 185, 250), ("s61-k4_tail3-185-r3", "k4_tail3", 185, 250),
    ("s61-k4_tail3-180-r1", "k4_tail3", 180, 250), ("s61-k4_ref-180-r1", "k4_ref", 180, 250),
    ("s61-k4_ref-180-r2", "k4_ref", 180, 250), ("s61-k4_tail3-180-r2", "k4_tail3", 180, 250),
    ("s61-k4_tail3-180-r3", "k4_tail3", 180, 250), ("s61-k4_ref-180-r3", "k4_ref", 180, 250),
    ("s61-k3_D-190-r1", "k3_D", 190, 250), ("s61-k4_ref-190-r1", "k4_ref", 190, 250),
    ("s61-k4_ref-190-r2", "k4_ref", 190, 250), ("s61-k3_D-190-r2", "k3_D", 190, 250),
    ("s61-k3_D-191-r1", "k3_D", 191, 250), ("s61-k4_ref-191-r1", "k4_ref", 191, 250),
    ("s61-k4_ref-191-r2", "k4_ref", 191, 250), ("s61-k3_D-191-r2", "k3_D", 191, 250),
    ("s61-k3_D-192-r1", "k3_D", 192, 250), ("s61-k4_ref-192-r1", "k4_ref", 192, 250),
    ("s61-k4_ref-192-r2", "k4_ref", 192, 250), ("s61-k3_D-192-r2", "k3_D", 192, 250),
    ("s61-k4_ref-200-r1", "k4_ref", 200, 250), ("s61-s200_A2-200-r1", "s200_A2", 200, 250),
    ("s61-s200_A3-200-r1", "s200_A3", 200, 250), ("s61-s200_A3-200-r2", "s200_A3", 200, 250),
    ("s61-s200_A2-200-r2", "s200_A2", 200, 250), ("s61-k4_ref-200-r2", "k4_ref", 200, 250),
    ("s61-k2_33-214-r1", "k2_33", 214, 250), ("s61-k2_33-214-r2", "k2_33", 214, 250),
    ("s61-k2_33-215-r1", "k2_33", 215, 250), ("s61-k2_33-215-r2", "k2_33", 215, 250),
    ("s61-k2_33-216-r1", "k2_33", 216, 250), ("s61-k2_33-216-r2", "k2_33", 216, 250),
]
MODELS = ["Full-72/abs", "Light-28/lin", "Light-28-r1/lin", "Light-28-r2/lin", "Light-28-r3/lin"]
LEAD_IN = {4: 8, 3: 9, 2: 8}   # a multiple of k (replay_run.py: plan[(index - lead-in) mod k])
GATE = 10.0                   # the Expert-time gate of the warm-up: the model's median - GATE ... + GATE ms


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def plan_rows(plan_file):
    lines = [l for l in plan_file.read_text().splitlines() if l.strip() and not l.lstrip().startswith("#")]
    return [{"block": r["block"], "execution": r["execution"], "vlm_tpcs": int(r["vlm_tpcs"]),
             "expert_tpcs": int(r["expert_tpcs"])} for r in csv.DictReader(lines)]


def ticks(plan_file, split, takes):
    """A plan's ticks from its rows: (the sub-blocks, the VLM's TPCs, the edge's id in the planner's candidates)."""
    rows, at = plan_rows(plan_file), 0
    for take in takes:
        names = [e["block"] for e in rows[at:at + take]]
        quotas = {e["vlm_tpcs"] for e in rows[at:at + take]}
        assert len(quotas) == 1, f"{plan_file}: a tick's sub-blocks must share one entry: {names}"
        q = quotas.pop()
        layers = sum(split[int(n[2:])] for n in names if n != "siglip")
        if names[0] == "siglip":                     # the first tick: SigLIP, with or without layers
            i, j, label = 0, 1 + layers, "SigLIP" if layers == 0 else f"SigLIP+{layers}"
        else:                                         # a PG block of `layers` layers (the models have no layer position)
            i, j, label = 1, 1 + layers, str(layers)
        yield names, q, f"{i}-{j}/{label}/{q}/Fixed"
        at += take


def fits():
    """The five fits, as compile_models.py of results/20261215-budget-policy builds them."""
    yield p.load_model(ROOT, scheme="Full-72", family="abs")
    yield p.load_model(ROOT, scheme="Light-28", family="lin")
    config = json.loads((m.S4 / "PROTOCOL_FROZEN.json").read_text())["schemes"]["Light-28"]
    cfg = {"own": (config["solo_quotas"], config["pair_quotas"], config["pg_blocks"])}
    for i in range(1, 4):
        run = f"Light-28-r{i}"
        solo, pair = m.load_run(run + "-solo", run + "-pair")
        f = m.fit_run(solo, pair, "own", cfg, (m.calib.SOLO, m.calib.PAIR))
        cells, order = m.full_gpu_cells(solo, config["pg_blocks"])
        yield m.pm, f["solo"], f["models"]["lin"], m.SerialBaseline("S1", cells=cells, order=order)


def main():
    overheads, sizes = p.load_overheads(ROOT)
    evs = [p.Evaluator(*model, overheads, epsilon=2) for model in fits()]
    by_id = {c.id: c for c in p.generate(p.board_evidence(ROOT))}
    original = {r["candidate_id"]: r for r in read_csv(BASE / "candidates.csv")}
    timing = {r["id"]: r for r in csv.DictReader(open(CODEx / "20261215-budget-policy" / "timing.csv"))}

    def one(edge_id):
        """An edge's (E, J, U) per fit, checked against Step 5.3's candidates.csv and the scheduler's timing.csv."""
        c = by_id[edge_id]
        values = [(t.pred_expert, t.pred_joint, t.pred_publish) for t in (e.evaluate(c) for e in evs)]
        for k, name in enumerate(("expert", "joint", "publish")):
            assert abs(values[0][k] - float(original[edge_id]["pred_" + name])) < 1e-7, (edge_id, name)
            assert abs(values[0][k] - float(timing[edge_id][name])) < 1e-6, (edge_id, name, "timing.csv, Full-72/abs")
            assert abs(max(v[k] for v in values) - float(timing[edge_id]["max_" + name])) < 1e-6, (edge_id, name, "timing.csv, five-max")
        return values, bool(c.evidence)

    pred_rows, plan_of, gates = [], {}, {}
    for name, file, split, takes in PLANS:
        rows = plan_rows(OUT / file)
        assert [r["block"] for r in rows] == ["siglip"] + [f"pg{i}" for i in range(len(split))], file
        assert sum(takes) == len(rows) and sum(split) == 18 and all(r["execution"] == "co-run" for r in rows), file
        k = len(takes)
        plan_of[name] = dict(file=file, split=split, takes=takes, k=k)
        for n, (names, q, edge_id) in enumerate(ticks(OUT / file, split, takes), 1):
            values, known = one(edge_id)
            top = [max(v[col] for v in values) for col in range(3)]
            for model, (e, j, u) in list(zip(MODELS, values)) + [("five-max", top)]:
                pred_rows.append(dict(plan=name, tick=n, blocks="+".join(names), layers=sum(split[int(x[2:])] for x in names if x != "siglip"),
                                      vlm_tpcs=q, expert_tpcs=8 - q, edge=edge_id, edge_known=int(known), model=model,
                                      E=f"{e:.6f}", J=f"{j:.6f}", U=f"{u:.6f}"))
        # the Expert-time gate of the warm-up: one period a sub-block under its entry, the job's GPU time by Full-72/abs
        times = []
        for r in rows:
            layers = 0 if r["block"] == "siglip" else split[int(r["block"][2:])]
            label = "SigLIP" if layers == 0 else str(layers)
            c = by_id[f"0-1/SigLIP/{r['vlm_tpcs']}/Fixed" if layers == 0 else f"1-{1 + layers}/{label}/{r['vlm_tpcs']}/Fixed"]
            times.append(evs[0].evaluate(c).pred_expert - overheads.release_first_ms)
        times.sort()
        median = times[len(times) // 2] if len(times) % 2 else (times[len(times) // 2 - 1] + times[len(times) // 2]) / 2
        gates[name] = dict(warm_expert=[round(t, 3) for t in times], median=round(median, 3),
                           lo=int(median - GATE), hi=int(median + GATE) + 1)

    plan_table = [dict(plan=n, file=d["file"], sha256=sha(OUT / d["file"]), split=",".join(map(str, d["split"])),
                       takes=",".join(map(str, d["takes"])), k=d["k"], lead_in=LEAD_IN[d["k"]],
                       expert_lo=gates[n]["lo"], expert_hi=gates[n]["hi"], warm_median=gates[n]["median"],
                       warm_expert=" ".join(map(str, gates[n]["warm_expert"]))) for n, d in plan_of.items()]
    win_rows = []
    for wname, plan, budget, refreshes in WINDOWS:
        d, g = plan_of[plan], gates[plan]
        row = dict(window=wname, plan=plan, budget_ms=budget, refreshes=refreshes, lead_in=LEAD_IN[d["k"]], periods=refreshes * d["k"],
                   expert_lo=g["lo"], expert_hi=g["hi"], warm_median=g["median"])
        mine = [r for r in pred_rows if r["plan"] == plan]
        for model in MODELS + ["five-max"]:
            ticks_m = [r for r in mine if r["model"] == model]
            row[f"{model}:observation_ms"] = f"{(d['k'] - 1) * budget + float(ticks_m[-1]['U']):.3f}"
            row[f"{model}:min_slack_ms"] = f"{budget - 3 - max(float(r['J']) for r in ticks_m):.3f}"
        row["first_read_ms"] = d["k"] * budget
        win_rows.append(row)
    meta = dict(when=datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), models=MODELS, margin_ms=3, gate_pm_ms=GATE,
                lead_in=LEAD_IN, windows=len(win_rows),
                overheads={k: v for k, v in overheads.__dict__.items()}, overhead_sample_sizes=sizes,
                sources={str(x.relative_to(CODEx)): sha(x) for x in (
                    BASE / "candidate_evaluator.py", BASE / "candidate_generator.py", BASE / "model_plan_selector.py",
                    BASE / "candidates.csv", CODEx / "20261215-budget-policy" / "timing.csv")})
    files = {}
    for name, rows_ in (("bp_plans.csv", plan_table), ("bp_predictions_frozen.csv", pred_rows), ("bp_windows_frozen.csv", win_rows)):
        with (OUT / name).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows_[0]))
            w.writeheader()
            w.writerows(rows_)
        files[name] = sha(OUT / name)
    meta["files"] = files
    (OUT / "bp_frozen.meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    with (OUT / "bp_frozen.sha256").open("w") as f:
        for name in ("bp_plans.csv", "bp_predictions_frozen.csv", "bp_windows_frozen.csv", "bp_frozen.meta.json"):
            f.write(f"{sha(OUT / name)}  {name}\n")
    print(f"{len(pred_rows)} prediction rows, {len(win_rows)} windows, {len(plan_table)} plans; "
          f"bp_frozen.sha256 sha256 {sha(OUT / 'bp_frozen.sha256')[:16]}")


if __name__ == "__main__":
    main()
