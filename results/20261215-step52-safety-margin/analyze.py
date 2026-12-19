"""Reproduce Step 5.2 from the original result tree, using Python's standard library."""
import argparse
import ast
import csv
import gzip
import hashlib
import json
import math
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

BUDGETS = tuple(range(150, 221, 5))
MARGINS = range(7)
EPSILONS = (0, 0.25, 0.5, 1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20)
SELECTION_MS = 1.0
OUTPUT = Path(__file__).resolve().parent


def read_csv(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="") as file:
        yield from csv.DictReader(file)


def export(name, rows):
    with (OUTPUT / name).open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def close(a, b, tolerance=0.00011):
    assert math.isclose(a, b, rel_tol=0, abs_tol=tolerance), (a, b)


def step4_segments(cell):
    layers = iter(map(int, cell["block_layers"].split(",")[1:-1]))
    return [("sig", 1) if block == "siglip" else ("pg", next(layers))
            for block in cell["group"].split(",")]


def step4_workload(cell):
    for tag in ast.literal_eval(cell["tags"]):
        if tag.startswith("D-"):
            return tag
    if cell["window"].startswith("D-"):
        return cell["window"].split("_")[0]
    return ""


def measure_step4(step4, cell, window_rows):
    window = cell["window"]
    q = "" if cell["mode"] == "serial" else cell["q"]
    samples = [r for r in window_rows[window]
               if (r["mode"], r["launch"], r["quota"]) == (cell["mode"], cell["launch"], q)]
    assert len(samples) == 30 and len({r["iteration"] for r in samples}) == 30, cell
    te = [float(r["expert_done_ms"]) for r in samples]
    tv = [float(r["vlm_done_ms"]) for r in samples]
    joint = tuple(float(r["makespan_ms"]) for r in samples)
    front = [float(r["vlm_block_end_ms"].split()[0]) for r in samples]
    dt = [f - e for f, e in zip(front, te)]
    summary = json.loads((step4 / "board" / window / "summary_pairs.json").read_text())
    execution, = [r for k, r in summary["executions"].items()
                  if k.split("/")[1:3] == [cell["mode"], cell["launch"]]]
    for name, values in (("expert_done_ms", te), ("vlm_done_ms", tv), ("makespan_ms", joint)):
        close(execution[name]["median"], st.median(values))
    return dict(te=st.median(te), tv=st.median(tv), joint=st.median(joint),
                front=st.median(front), dt=st.median(dt),
                returned=sum(bool(r["return_latency_ms"]) for r in samples),
                n=len(samples), samples=joint)


def predict(m, info, fam, segments, q, mode, serial=None):
    if mode == "serial":
        sb = serial or m.SerialBaseline("S0", solo=info["solo"])
        te, joint = sb.expert(), sb.serial(segments)
        return dict(te=te, tv=joint, joint=joint, front_end=None, returned=None)
    return m.pm.simulate(info["models"][fam], segments, q, info["solo"], mode=mode)


def record(dataset, scheme, run, fam, level, cell, decision_group, comparison_group,
           mode, launch, segments, quota, pred, obs, repeated=False):
    pg = [n for kind, n in segments if kind == "pg"]
    sig = any(kind == "sig" for kind, _ in segments)
    split = "+".join("SigLIP" if kind == "sig" else str(n) for kind, n in segments)
    dt = pred["front_end"] - pred["te"] if pred["front_end"] is not None else None
    count = obs["returned"]
    return dict(dataset=dataset, scheme=scheme, calibration=run, model=fam, level=level,
                cell=cell, decision_group=decision_group, comparison_group=comparison_group,
                mode=mode, launch=launch, block_type="SigLIP+PG" if sig and pg else "SigLIP" if sig else "PG",
                split=split, pg_layers=sum(pg), vlm_tpc=quota, expert_tpc=8 if mode == "serial" else 8 - quota,
                repeated_in_prior_batch=repeated, n_timed=obs["n"],
                te_actual_ms=obs["te"], te_pred_ms=pred["te"], te_error_ms=obs["te"] - pred["te"],
                tv_actual_ms=obs["tv"], tv_pred_ms=pred["tv"], tv_error_ms=obs["tv"] - pred["tv"],
                joint_actual_ms=obs["joint"], joint_pred_ms=pred["joint"], e_ms=obs["joint"] - pred["joint"],
                actual_front_ms=obs["front"], pred_front_ms=pred["front_end"], actual_dt_ms=obs["dt"],
                pred_dt_ms=dt, actual_return_count=count,
                actual_return_rate=count / obs["n"] if count is not None else None,
                pred_returned=pred["returned"], quota_top2_pair=None, quota_top2_gap_ms=None,
                serial_minus_best_corun_ms=None, fixed_minus_return_ms=None, samples=obs.get("samples", ()))


def step4_records(m):
    step4 = m.S4
    protocol_path = step4 / "PROTOCOL_FROZEN.json"
    assert hashlib.sha256(protocol_path.read_bytes()).hexdigest() == (step4 / "PROTOCOL_FROZEN.sha256").read_text().split()[0]
    protocol = json.loads(protocol_path.read_text())
    for name, digest in protocol["files"].items():
        assert hashlib.sha256((step4 / name).read_bytes()).hexdigest() == digest, name

    cells = list(read_csv(step4 / "cells.csv"))
    window_rows = {name: list(read_csv(step4 / "board" / name / "pairs.csv"))
                   for name in {c["window"] for c in cells}}
    observed = {c["cell"]: measure_step4(step4, c, window_rows) for c in cells}
    assert len(cells) == 40 and len(window_rows) == 34
    preds = {(r["scheme"], r["model"][4:], r["cell"]): r for r in read_csv(step4 / "predictions_frozen.csv")}
    decision_truth = {(r["workload"], r["scheme"], r["model"]): r
                      for r in read_csv(step4 / "out" / "decisions_frozen_measured.csv")}
    cfg = {n: (v["solo_quotas"], v["pair_quotas"], v["pg_blocks"])
           for n, v in protocol["schemes"].items()}
    originals = m.calib.SOLO, m.calib.PAIR
    fits = []
    for scheme, (solo_q, pair_q, blocks) in cfg.items():
        info = m.calib.fit_config(dict(S=solo_q, P=pair_q, B=blocks))
        fits.append(("step4_frozen", scheme, scheme, info, None))
    for run, scheme in m.RUNS:
        solo, pair = m.load_run(run + "-solo", run + "-pair")
        info = m.fit_run(solo, pair, scheme, cfg, originals)
        gpu_cells, order = m.full_gpu_cells(solo, cfg[scheme][2])
        fits.append(("step4_refit_s1", scheme, run, info, m.SerialBaseline("S1", cells=gpu_cells, order=order)))

    for dataset, scheme, run, info, serial in fits:
        for fam in m.FAMS:
            for c in cells:
                cell, q, mode, launch = c["cell"], int(c["q"]), c["mode"], c["launch"]
                seg = step4_segments(c)
                pred = predict(m, info, fam, seg, q, mode, serial)
                if dataset == "step4_frozen":
                    f = preds[scheme, fam, cell]
                    for field in ("te", "tv", "joint", "front_end"):
                        if pred[field] is not None:
                            close(pred[field], float(f[field]))
                workload = step4_workload(c)
                obs = observed[cell]
                if workload:
                    truth = decision_truth[workload, scheme, fam]["meas_serial" if mode == "serial" else f"meas_q{q}"]
                    close(obs["joint"], float(truth), 0.00051)
                group = workload or (c["window"] if launch == "stepwise" else c["group"] + str(seg))
                level = ("two_segment" if launch == "stepwise" else
                         "serial" if mode == "serial" else "repeat" if c["retro"] else "new_fixed")
                yield record(dataset, scheme, run, fam, level, cell, workload, group,
                             mode, launch, seg, q, pred, obs, bool(c["retro"]))


def step3_records(m):
    cal = m.calib
    cal.load_heldout()
    steps = m.CAL / "out"
    config_path = steps / "candidates.json"
    assert hashlib.sha256(config_path.read_bytes()).hexdigest() == (steps / "candidates.sha256").read_text().split()[0]
    labels = {r["key"]: f"C{r['units']:.0f}" for r in json.loads(config_path.read_text())["candidates"] if r["key"]}
    labels.update({"S124678|P12467|B01234": "Full-72", "S12467|P1467|B0": "Light-23",
                   "S124678|P12467|B0": "Light-28"})
    saved = {(r["key"], r["model"], r["level"], r["id"]): r
             for r in read_csv(steps / "heldout" / "cells.csv.gz") if r["key"] in labels}
    pair_grid = {(r["block_id"], r["mode"], int(r["vlm_tpcs"])): r
                 for r in cal.read("pair_k8_grid.csv") if r["mode"] in ("fixed", "serial")}
    split_grid = {r["case_id"]: r for r in cal.read("pair_split_return_heldout.csv")}
    granular = {r["workload_id"]: r for r in cal.read("pair_granularity_heldout.csv")}
    all_configs, _ = cal.enumerate_configs()
    configs = {r["key"]: r for r in all_configs if r["key"] in labels}
    assert set(configs) == set(labels)
    for key, label in labels.items():
        info = cal.fit_config(configs[key])
        for fam in m.FAMS:
            for level in cal.LEV:
                for c in cal.HELD[level]:
                    cell, q, mode = c["id"], c["q"], c["mode"]
                    seg = cal.segments(c)
                    pred = predict(m, info, fam, seg, q, mode)
                    saved_row = saved[key, fam, level, cell]
                    for field, column in (("te", "te_pred"), ("tv", "tv_pred"), ("joint", "tj_pred")):
                        close(pred[field], float(saved_row[column]))
                    if level in ("V1", "V2"):
                        group = cell.split(":")[0]
                        meta = pair_grid[group, mode, q]
                    elif level in ("V3", "V6"):
                        group = cell.rsplit("_q", 1)[0]
                        meta = granular[cell] if level == "V3" else {"n": 30}
                    else:
                        meta = split_grid[cell]
                        group = "|".join(meta[field] for field in ("source_batch", "split", "start_layer", "launch"))
                    obs = dict(te=c["te"], tv=c["tv"], joint=c["tj"], dt=c.get("dt"), n=int(meta["n"]),
                               front=float(meta["front_done_p50"]) if meta.get("front_done_p50") else None,
                               returned=int(meta.get("returned_count", 0)))
                    yield record("step3_holdout", label, key, fam, level, cell, "", group,
                                 mode, meta.get("launch", ""), seg, q, pred, obs)

            for block, seg in cal.DEC_SPEC.items():
                for entry in ("serial", *range(1, 8)):
                    mode, q = ("serial", 8) if entry == "serial" else ("fixed", entry)
                    meta = pair_grid[block, mode, q]
                    pred = predict(m, info, fam, [seg], q, mode)
                    obs = dict(te=float(meta["expert_done_p50"]), tv=float(meta["vlm_done_p50"]),
                               joint=float(meta["joint_p50"]), n=int(meta["n"]), returned=0,
                               front=None, dt=None)
                    yield record("step3_grid", label, key, fam, meta["split_role"], f"{block}:{entry}",
                                 block, block, mode, "", [seg], q, pred, obs)


def entry(row):
    return "serial" if row["mode"] == "serial" else row["vlm_tpc"]


def grouping(rows, *keys):
    result = defaultdict(list)
    for row in rows:
        result[tuple(row[k] for k in keys)].append(row)
    return result


def add_gaps(rows):
    for group in grouping(rows, "dataset", "calibration", "model", "comparison_group").values():
        co = sorted((r for r in group if r["mode"] == "fixed"),
                    key=lambda r: (r["joint_pred_ms"], r["vlm_tpc"]))
        serial = next((r for r in group if r["mode"] == "serial"), None)
        if len({r["vlm_tpc"] for r in co}) != len(co):
            raise ValueError([r["cell"] for r in co])
        for r in group:
            if len(co) >= 2:
                r["quota_top2_pair"] = f"{co[0]['vlm_tpc']}|{co[1]['vlm_tpc']}"
                r["quota_top2_gap_ms"] = co[1]["joint_pred_ms"] - co[0]["joint_pred_ms"]
            if serial and co:
                r["serial_minus_best_corun_ms"] = serial["joint_pred_ms"] - co[0]["joint_pred_ms"]
            twin = {x["mode"]: x for x in group if x["vlm_tpc"] == r["vlm_tpc"]}
            if "return" in twin and "fixed" in twin:
                r["fixed_minus_return_ms"] = twin["fixed"]["joint_pred_ms"] - twin["return"]["joint_pred_ms"]


def under_stats(values, quantile):
    under = [v for v in values if v > 0]
    return dict(n=len(values), n_positive=len(under),
                **{f"p{p}_ms": quantile(under, p / 100) if under else None for p in (50, 95, 99)},
                max_ms=max(under, default=None))


def residual_summary(rows, quantile):
    for (dataset, scheme, model), batch in grouping(rows, "dataset", "scheme", "model").items():
        for dimension in ("all", "level", "block_type", "pg_layers", "vlm_tpc", "mode", "return_observed"):
            groups = (grouping(batch, dimension) if dimension != "all" else {("all",): batch})
            for (value,), group in groups.items():
                yield dict(dataset=dataset, scheme=scheme, model=model, dimension=dimension, value=value,
                           unique_cells=len({r["cell"] for r in group}),
                           **under_stats([r["e_ms"] for r in group], quantile))


def classify(predicted_ok, actual_ok):
    tp = sum(p and a for p, a in zip(predicted_ok, actual_ok))
    fp = sum(p and not a for p, a in zip(predicted_ok, actual_ok))
    fn = sum(not p and a for p, a in zip(predicted_ok, actual_ok))
    tn = len(actual_ok) - tp - fp - fn
    return tp, fp, fn, tn


def ratio(a, b):
    return a / b if b else None


def select(m, pred, allowed, threshold):
    if not allowed:
        return None
    return m.fv.select_entry(pred["serial"], {q: t for q, t in pred.items() if q != "serial"},
                             allowed, margin=threshold)


def sweep(m, rows, threshold_test=False):
    chosen = [r for r in rows if r["decision_group"]]
    batches = grouping(chosen, "dataset", "scheme", "model")
    batches.update({(dataset, "ALL", "ALL"): batch for (dataset,), batch in grouping(chosen, "dataset").items()})
    for (dataset, scheme, model), batch in batches.items():
        groups = grouping(batch, "calibration", "model", "decision_group")
        pred = [{entry(r): r["joint_pred_ms"] for r in g} for g in groups.values()]
        obs = [{entry(r): r["joint_actual_ms"] for r in g} for g in groups.values()]
        candidates = [{entry(r): r for r in g} for g in groups.values()]
        qset = set(range(1, 8 if dataset == "step3_grid" else 5))
        assert all(set(p) == set(o) == qset | {"serial"} for p, o in zip(pred, obs))
        for budget in BUDGETS:
            for delta, threshold in ([(0, tau) for tau in (0, 0.5, 1, 2, 5, 10)] if threshold_test
                                     else [(delta, SELECTION_MS) for delta in MARGINS]):
                accepted = [[k for k, v in p.items() if v + delta <= budget] for p in pred]
                feasible = [[k for k, v in o.items() if v <= budget] for o in obs]
                tp, fp, fn, tn = classify([k in a for p, a in zip(pred, accepted) for k in p],
                                          [k in f for p, f in zip(pred, feasible) for k in p])
                executed = safe = missed = hit = n_hit_pool = 0
                late_rounds = n_rounds = 0
                regrets, safe_regrets = [], []
                safe_workloads, sampled_cells = {}, {}
                safe_pg_layers = 0
                for (_, _, workload), p, o, cells, a, f in zip(groups, pred, obs, candidates, accepted, feasible):
                    choice = select(m, p, a, threshold)
                    executed += choice is not None
                    safe += choice in f
                    missed += bool(f) and choice is None
                    qs = [q for q in f if q != "serial"]
                    if qs:
                        n_hit_pool += 1
                        hit += choice == min(qs, key=lambda q: (o[q], q))
                    if choice is not None:
                        row = cells[choice]
                        values = row["samples"]
                        sampled_cells[row["cell"]] = values
                        n_rounds += len(values)
                        late_rounds += sum(ms > budget for ms in values)
                        regrets.append(o[choice] - min(o.values()))
                        if choice in f:
                            safe_regrets.append(o[choice] - min(o[q] for q in f))
                            safe_pg_layers += row["pg_layers"]
                            safe_workloads[workload] = row["pg_layers"]
                yield dict(dataset=dataset, scheme=scheme, model=model, budget_ms=budget,
                           margin_ms=delta, selection_threshold_ms=threshold,
                           unique_workloads=len({wl for _, _, wl in groups}), decisions=len(groups),
                           tp=tp, fp=fp, fn=fn, tn=tn, false_accept_rate=ratio(fp, fp + tn),
                           false_reject_rate=ratio(fn, fn + tp), fp_per_accepted=ratio(fp, fp + tp),
                           fn_per_rejected=ratio(fn, fn + tn), oracle_feasible=sum(map(bool, feasible)),
                           predicted_feasible=executed, safe_workload_cases=safe,
                           safe_unique_workloads=len(safe_workloads), missed_feasible=missed,
                           safe_pg_layers=safe_pg_layers, safe_unique_pg_layers=sum(safe_workloads.values()),
                           selected_violations=executed - safe, selected_violation_rate=ratio(executed - safe, executed),
                           quota_hits=hit, quota_hit_cases=n_hit_pool, quota_hit_rate=ratio(hit, n_hit_pool),
                           regret_n=len(regrets), regret_mean_ms=st.mean(regrets) if regrets else None,
                           regret_max_ms=max(regrets, default=None), safe_regret_n=len(safe_regrets),
                           safe_regret_mean_ms=st.mean(safe_regrets) if safe_regrets else None,
                           safe_regret_max_ms=max(safe_regrets, default=None),
                           selected_rounds=n_rounds or None, selected_late_rounds=late_rounds if n_rounds else None,
                           unique_selected_rounds=sum(map(len, sampled_cells.values())) if n_rounds else None,
                           unique_selected_late_rounds=sum(ms > budget for v in sampled_cells.values() for ms in v) if n_rounds else None,
                           selected_round_violation_rate=ratio(late_rounds, n_rounds))


def boundaries(rows):
    groups = grouping(rows, "dataset", "calibration", "model", "comparison_group", "vlm_tpc")
    for group in groups.values():
        fixed = next((r for r in group if r["mode"] == "fixed"), None)
        returned = next((r for r in group if r["mode"] == "return"), None)
        if fixed is None or returned is None or returned["level"] not in ("two_segment", "2seg_return"):
            continue
        close(fixed["pred_dt_ms"], returned["pred_dt_ms"])
        for eps in EPSILONS:
            dt = returned["pred_dt_ms"]
            status = "return" if dt > eps else "no_return" if dt < -eps else "uncertain"
            t = returned["joint_pred_ms"] if status == "return" else fixed["joint_pred_ms"]
            obs = returned["joint_actual_ms"]
            yield {**{k: returned[k] for k in ("dataset", "scheme", "calibration", "model", "cell",
                                               "split", "vlm_tpc", "pred_dt_ms", "actual_dt_ms",
                                               "actual_return_count", "n_timed", "actual_return_rate")},
                   "epsilon_ms": eps, "status": status,
                   "false_return_claim": status == "return" and returned["actual_return_rate"] <= 0.5,
                   "observed_return_without_credit": status != "return" and returned["actual_return_rate"] > 0.5,
                   "base_pred_joint_ms": returned["joint_pred_ms"], "fixed_pred_joint_ms": fixed["joint_pred_ms"],
                   "plan_pred_joint_ms": t, "actual_joint_ms": obs, "e_ms": obs - t,
                   "base_e_ms": returned["e_ms"], "predicted_return_gain_ms": returned["fixed_minus_return_ms"],
                   "observed_return_gain_ms": fixed["joint_actual_ms"] - obs,
                   **{f"M{d}_false_accept_budget_width_ms": max(0, obs - (t + d)) for d in MARGINS}}


def boundary_summary(rows, quantile):
    for (dataset, eps), group in grouping(rows, "dataset", "epsilon_ms").items():
        for budget in BUDGETS:
            actual_ok = [r["actual_joint_ms"] <= budget for r in group]
            for delta in MARGINS:
                predicted_ok = [r["plan_pred_joint_ms"] + delta <= budget for r in group]
                tp, fp, fn, tn = classify(predicted_ok, actual_ok)
                yield dict(dataset=dataset, epsilon_ms=eps, budget_ms=budget, margin_ms=delta,
                           unique_cells=len({r["cell"] for r in group}),
                           uncertain=sum(r["status"] == "uncertain" for r in group),
                           false_return_claims=sum(r["false_return_claim"] for r in group),
                           observed_returns_without_credit=sum(r["observed_return_without_credit"] for r in group),
                           **under_stats([r["e_ms"] for r in group], quantile),
                           tp=tp, fp=fp, fn=fn, tn=tn, false_accept_rate=ratio(fp, fp + tn),
                           false_reject_rate=ratio(fn, fn + tp))


def verify_sweep(m, rows):
    grid = [r for r in rows if r["decision_group"] and r["dataset"].startswith("step4")]
    decisions = {(r["workload"], r["scheme"], r["model"][4:]): r
                 for r in read_csv(m.S4 / "decisions_frozen.csv")}
    repeats = {(r["unit"], r["calibration"], r["model"]): r
               for r in read_csv(m.OUT / "e1_step4.csv") if r["calibration"] != "frozen"}
    for (dataset, run, model, workload), group in grouping(grid, "dataset", "calibration", "model", "decision_group").items():
        pred = {entry(r): r["joint_pred_ms"] for r in group}
        obs = {entry(r): r["joint_actual_ms"] for r in group}
        choice = select(m, pred, list(pred), SELECTION_MS)
        if dataset == "step4_frozen":
            expected = decisions[workload, run, model]
            assert str(choice) == expected["SEL-2_choice"]
            for q, value in pred.items():
                close(value, float(expected["serial" if q == "serial" else f"q{q}"]))
        else:
            expected = repeats[workload, run, model]
            assert str(choice) == expected["S1_SEL-2_choice"]
            close(pred["serial"], float(expected["S1_serial"]))
            close(obs[choice] - min(obs.values()), float(expected["S1_SEL-2_regret"]), 0.0011)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="path to the original project's results directory")
    args = parser.parse_args()
    sys.path.insert(0, str(args.results.resolve() / "20261215-step51-serial-baseline"))
    import run_s51 as m

    m.calib.load_protocol()
    m.calib.load_train()
    rows = [*step4_records(m), *step3_records(m)]
    assert {ds: len(rs) for (ds,), rs in grouping(rows, "dataset").items()} == {
        "step4_frozen": 360, "step4_refit_s1": 840, "step3_holdout": 1386, "step3_grid": 1344}
    for row in rows:
        count = row["actual_return_count"]
        row["return_observed"] = "unknown" if count is None else "none" if count == 0 else "all" if count == row["n_timed"] else "mixed"
    add_gaps(rows)
    verify_sweep(m, rows)
    residuals = [{k: v for k, v in r.items() if k != "samples"} for r in rows]
    boundary = list(boundaries(rows))
    reports = {
        "residuals.csv": residuals,
        "underestimation.csv": list(residual_summary(rows, m.pm.quantile)),
        "margin_sweep.csv": list(sweep(m, rows)),
        "selection_threshold_sweep.csv": list(sweep(m, rows, threshold_test=True)),
        "return_boundary.csv": boundary,
        "return_boundary_summary.csv": list(boundary_summary(boundary, m.pm.quantile)),
    }
    for name, records in reports.items():
        export(name, records)
        print(f"{name}: {len(records)} rows")


if __name__ == "__main__":
    main()
