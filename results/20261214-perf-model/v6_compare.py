#!/usr/bin/env python3
"""V6 — the blind test: the frozen predictions against the board's measurements.

    python3 v6_compare.py            # after results/20261214-v6-prospective has been synced from the board

Reads out/v6/v6_predictions_frozen.csv (refused unless its sha256 is the recorded one), the batch folder's cells
(<cell>/pairs.csv of pair_run.py, the same rows and quantiles as the modelling dataset) and the driver's log; writes
out/v6/v6_results.csv and out/v6/v6_summary.txt and appends to out/v6/RUNS.log. The predictions file is never written.
What the comparison means is the student's.
"""
import csv
import hashlib
import json
import pathlib
import statistics
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
import fit_and_validate as fv  # noqa: E402

MODELS = fv.MODELS
BATCH = ROOT / "results/20261214-v6-prospective"


def quantile(values, q):
    s = sorted(values)
    pos = q * (len(s) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def p3(values):
    return quantile(values, 0.50), quantile(values, 0.95), quantile(values, 0.99)


def main():
    out = HERE / "out" / "v6"
    frozen = out / "v6_predictions_frozen.csv"
    got = hashlib.sha256(frozen.read_bytes()).hexdigest()
    want = (out / "v6_predictions_frozen.sha256").read_text().split()[0]
    if got != want:
        raise SystemExit(f"{frozen.name}: sha256 {got} is not the recorded {want} — the frozen predictions were changed")
    meta = json.loads((out / "v6_predictions_frozen.meta.json").read_text())
    on_board = BATCH / frozen.name
    if on_board.exists() and hashlib.sha256(on_board.read_bytes()).hexdigest() != want:
        raise SystemExit("the copy of the predictions on the board is not the frozen file")
    stamp = time.strftime("%Y-%m-%d %H:%M:%S %Z")
    log = (BATCH / "driver.log").read_text() if (BATCH / "driver.log").exists() else ""
    problems = []
    if "sha256 " + want not in log:
        problems.append("the driver's log does not name the frozen predictions' hash")
    start = next((l for l in log.splitlines() if l.startswith("===== start")), "")
    if not (BATCH / "done").exists():
        problems.append("the batch folder has no 'done' file: the driver has not finished")

    preds = list(csv.DictReader(open(frozen)))
    configs = []
    for r in preds:
        if r["config_id"] not in [c["id"] for c in configs]:
            configs.append({"id": r["config_id"], "layers": int(r["layers"]), "q": int(r["vlm_tpcs"]), "split": r["block_layers_arg"]})
    meas, rows = {}, []
    for c in configs:
        path = BATCH / c["id"] / "pairs.csv"
        if not path.exists():
            problems.append(f"{c['id']}: no pairs.csv")
            continue
        with open(path, newline="") as f:
            rs = list(csv.DictReader(f))
        n = len(rs)
        if n != 30:
            problems.append(f"{c['id']}: {n} rounds, wanted 30")
        if any(r["mode"] != "fixed" or int(r["quota"]) != c["q"] or r["vlm_blocks"] != "pg1" or str(r["restricted"]).strip('"') != "1" for r in rs):
            problems.append(f"{c['id']}: a round is not the all-restricted fixed cell at quota {c['q']}")
        e50, e95, e99 = p3([float(x["expert_done_ms"]) for x in rs])
        v50, v95, v99 = p3([float(x["vlm_done_ms"]) for x in rs])
        j50, j95, j99 = p3([float(x["makespan_ms"]) for x in rs])
        meas[c["id"]] = {"n": n, "te": e50, "te95": e95, "te99": e99, "tv": v50, "tv95": v95, "tv99": v99, "tj": j50, "tj95": j95, "tj99": j99}
        for r in (x for x in preds if x["config_id"] == c["id"]):
            m = meas[c["id"]]
            te, tv, tj = float(r["te_pred_ms"]), float(r["tv_pred_ms"]), float(r["joint_pred_ms"])
            rows.append({"config_id": c["id"], "layers": c["layers"], "vlm_tpcs": c["q"], "model": r["model"],
                         "te_pred": te, "tv_pred": tv, "joint_pred": tj, "te_meas": m["te"], "tv_meas": m["tv"], "joint_meas": m["tj"],
                         "joint_meas_p95": m["tj95"], "joint_meas_p99": m["tj99"],
                         "te_err": te - m["te"], "tv_err": tv - m["tv"], "joint_err": tj - m["tj"],
                         "joint_err_pct": 100.0 * (tj - m["tj"]) / m["tj"], "te_err_pct": 100.0 * (te - m["te"]) / m["te"],
                         "tv_err_pct": 100.0 * (tv - m["tv"]) / m["tv"],
                         "last_pred": r["ends_last"], "last_meas": "E" if m["te"] >= m["tv"] else "V"})
    if problems:
        print("\n".join(problems))
        raise SystemExit("not compared: fix the above (or the batch is not finished)")
    fv.write_csv(out / "v6_results.csv", rows)

    sel = meta["m1a_selected"]
    L = [f"V6 — the blind test: predictions frozen {meta['written']} (sha256 {want}), measured on the board after that",
         f"compared {stamp} by v6_compare.py from results/20261214-v6-prospective (pair_run.py, 10 step graphs behind the StartGate,",
         f"CUDA events, clocks locked; {sum(m['n'] for m in meas.values())} rounds in {len(meas)} cells)", "",
         "the board's run, from the driver's log:"]
    L += ["   " + l[:170] for l in log.splitlines() if any(k in l for k in ("start", "sha256", "passed", "quiet for", "noted", "foreign", "failed", "finished"))]
    L += ["", "1. Per configuration: the measured cell (median; p95 - median and p99 - median as its spread), then each model's",
          "   prediction of the joint and its error (predicted - measured, ms and %)"]
    for c in configs:
        m = meas[c["id"]]
        L.append(f"   {c['id']}: {c['layers']} PG layers from layer 2 (split {c['split']}), VLM {c['q']} / Expert {8 - c['q']} TPCs, n = {m['n']}")
        L.append(f"      measured   T_E {m['te']:7.2f}   T_V {m['tv']:7.2f}   joint {m['tj']:7.2f}   (joint p95 +{m['tj95'] - m['tj']:.2f}, p99 +{m['tj99'] - m['tj']:.2f};"
                 f" the {'Expert' if m['te'] >= m['tv'] else 'VLM'} ends last)")
        for r in (x for x in rows if x["config_id"] == c["id"]):
            mark = "  <- M1a (selected)" if r["model"] == sel else ""
            L.append(f"      {r['model']:10s} joint {r['joint_pred']:7.2f}   err {r['joint_err']:+6.2f} ({r['joint_err_pct']:+5.2f} %)"
                     f"   T_E {r['te_err']:+6.2f}   T_V {r['tv_err']:+7.2f}   last {r['last_pred']}{'  ok' if r['last_pred'] == r['last_meas'] else '  WRONG'}{mark}")
    L += ["", "2. Per model over the five configurations (error = predicted - measured; 'under' = the largest measured - predicted)"]
    table_rows = []
    for name in MODELS:
        g = [r for r in rows if r["model"] == name]
        st = fv.timing_stats([r["joint_pred"] for r in g], [r["joint_meas"] for r in g])
        se = fv.timing_stats([r["te_pred"] for r in g], [r["te_meas"] for r in g])
        sv = fv.timing_stats([r["tv_pred"] for r in g], [r["tv_meas"] for r in g])
        table_rows.append([name + (" (sel)" if name == sel else ""), len(g), fv.fmt(st["mae"]), fv.fmt(st["mape"]), fv.fmt(st["max_under"], sign=True),
                           fv.fmt(se["mape"]), fv.fmt(sv["mape"]), f"{sum(r['last_pred'] == r['last_meas'] for r in g)}/{len(g)}",
                           ", ".join(f"{r['joint_err']:+.1f}" for r in g)])
    L.append(fv.table(["model", "n", "joint MAE", "joint MAPE %", "max under", "T_E MAPE %", "T_V MAPE %", "last ok", "joint errors, ms"], table_rows, right_from=1))
    L += ["", "3. The reference target of V6: the predictions were frozen before the measurement (they were: the driver's log names the",
          "   frozen hash and started after the file was written). Whether the errors above count as a pass is the student's call.",
          "   Retrospective levels V1-V3 of the same models are in out/validation/summary.txt."]
    text = "\n".join(L) + "\n"
    (out / "v6_summary.txt").write_text(text)
    with open(out / "RUNS.log", "a") as f:
        f.write(f"{stamp}  compared with the board's measurements: v6_results.csv, v6_summary.txt (predictions sha256 {want})\n")
    print(text)


if __name__ == "__main__":
    main()
