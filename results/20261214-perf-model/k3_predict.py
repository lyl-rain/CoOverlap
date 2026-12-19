#!/usr/bin/env python3
"""The predictions for the k = 3 windows (results/20261214-k3-feasibility), written and hashed BEFORE the board run.

    python3 k3_predict.py --preview  # on the Mac: the predictions printed, nothing written
    python3 k3_predict.py            # writes out/k3/ and refuses to overwrite it

The user's step of 2026-12-14 ("第一步：验证 k=3 是否可行"): the split --block-layers 2,8,8 (SigLIP + 2 PaliGemma
layers | 8 | 8) with --plan 2,1,1, so one refresh is three periods — SigLIP + pg0 in the first, pg1 in the second,
pg2 in the third — replayed at 185 and 190 ms under two plans: C, a co-run at 3/5 in every period; D, SigLIP + pg0
at 2/6 and the two 8-layer blocks at 3/5. (B, every period at 2/6, is predicted here as well: the user's negative
example, not run.)

The models are the frozen ones: refitted here on train_core exactly as --v6 does it, and the script stops unless
the fit equals out/model_params.json. No held-out file and no window of the batch is opened. Per model:
  period 1  SigLIP + 2 layers beside one Expert job — the chain simulator on [("sig", 1), ("pg", 2)] (M2 has no
            chain simulator: not applicable there);
  period 2  pg1, the 8 layers from layer 2 — at 3/5 the cell V6_L8_q3, measured after the V6 predictions were frozen;
  period 3  pg2, the 8 layers from layer 10 — the models have no layer position: the same prediction as period 2.
Per plan and budget (185, 190 ms):
  wall_pred_ms     a period's main mark as predicted: its joint + WALL_MS (the host's notice after the last event:
                   0.667 ms, the median of results/20261212-lifecycle/lv-fixed-P185)
  within_pred      wall_pred_ms <= D
  feasible_pred    every period within the budget
  demand_pred_ms   (J1 + J2 + J3) / 3, the mean demand of the V5 evaluation
  tpub_pred_ms     2 D + T_V(period 3) + HOST_MS (the protocol's 0.8531 ms) — only when every period is within the
                   budget; otherwise the backlog grows and there is no finite prediction ("diverging")
These predictions were written after the V6 comparison (2026-12-14 17:54) by the same models; nothing in them was
changed after it. What they mean is the student's.
"""
import json
import pathlib
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fit_and_validate as fv  # noqa: E402
import perf_models as pm  # noqa: E402

SPLIT = [2, 8, 8]
PERIODS = [2, 1, 1]
WALL_MS = 0.667   # lv-fixed-P185: period_response_wall_ms - period_response_ms, median over 2000 periods (p99 1.066)
BUDGETS = [185, 190]
PLANS = {   # sub-block -> VLM TPCs (the Expert job has the rest); every period a co-run
    "C": {"siglip": 3, "pg0": 3, "pg1": 3, "pg2": 3},
    "D": {"siglip": 2, "pg0": 2, "pg1": 3, "pg2": 3},
    "B": {"siglip": 2, "pg0": 2, "pg1": 2, "pg2": 2},
}
RUN = {"C": "yes", "D": "yes", "B": "no (the user's negative example: the 8-layer periods are measured at 211.59 ms)"}
BLOCKS = ["siglip", "pg0", "pg1", "pg2"]


def periods_of(plan):
    """[(the period's sub-blocks, its VLM TPCs)] in plan order."""
    out, at = [], 0
    for take in PERIODS:
        names = BLOCKS[at:at + take]
        quotas = {plan[n] for n in names}
        assert len(quotas) == 1, names            # one entry a period, as the replay tool requires
        out.append((names, quotas.pop()))
        at += take
    return out


def layers_of(block):
    """A PG sub-block's PaliGemma layers: pg i is the (i + 1)th entry of --block-layers."""
    return SPLIT[BLOCKS.index(block) - 1]


def predict_period(ctx, name, names, q):
    """(T_E, T_V, joint, VLM solo, Expert solo) or None where the model has no chain simulator."""
    if len(names) == 1:
        kind, layers = ("sig", 1) if names[0] == "siglip" else ("pg", layers_of(names[0]))
        segments = [(kind, layers)]
    else:
        segments = [("sig", 1)] + [("pg", layers_of(n)) for n in names[1:]]
    if name == "M2" and len(segments) > 1:
        return None
    if name == "M2":                                      # the per-cell ridge: no simulator
        te, tv, tj = fv.predict_cell(ctx, "M2", segments[0][0], segments[0][1], q)
        r = {"te": te, "tv": tv, "joint": tj}
    else:
        r = pm.simulate(ctx["models"][name][0], segments, q, ctx["models"][name][1])
    solo_name = "M2-solo" if name == "M2" else "roof" if name == "M0a" else ctx["form"]
    wv = sum(fv.predict_solo(ctx, solo_name, k, l, q) for k, l in segments)
    we = 10.0 * fv.predict_solo(ctx, solo_name, "expert", 1, 8 - q)
    return r["te"], r["tv"], r["joint"], wv, we


def main():
    fv.PROTO, amendments, ds, host_ms = fv.load_protocol()     # the fit reads fv.PROTO (the train cells' manifests)
    HOST_MS = host_ms
    folder = HERE / "out" / "k3"
    target = folder / "k3_predictions_frozen.csv"
    preview = sys.argv[1:] == ["--preview"]
    if not preview and target.exists():
        raise SystemExit(f"{target} exists (sha256 {fv.sha256(target)}): the predictions are frozen; a new prediction"
                         " file needs a new name and a note in out/k3/RUNS.log")
    solo_train = [r for r in fv.solo_rows(fv.read("solo_observations.csv", ds)) if r["role"] == "train_core"]
    pair_train = [r for r in fv.pair_rows(fv.read("pair_k8_grid.csv", ds)) if r["role"] == "train_core"]
    ctx = fv.fit_all(solo_train, pair_train, lambda s: None)
    params = fv.model_params(ctx)
    saved = json.loads((HERE / "out" / "model_params.json").read_text())
    if json.dumps(saved, sort_keys=True) != json.dumps(params, sort_keys=True):
        raise SystemExit("the refit differs from out/model_params.json — the models here are not the train-only ones")
    stamp = time.strftime("%Y-%m-%d %H:%M:%S %Z")

    period_rows, joints = [], {}
    for plan, quotas in PLANS.items():
        for index, (names, q) in enumerate(periods_of(quotas), 1):
            for name in fv.MODELS:
                p = predict_period(ctx, name, names, q)
                base = {"plan": plan, "run": RUN[plan], "period": index, "blocks": "+".join(names), "vlm_tpcs": q,
                        "expert_tpcs": 8 - q, "model": name}
                if p is None:
                    period_rows.append({**base, "te_pred_ms": "", "tv_pred_ms": "", "joint_pred_ms": "", "ends_last": "n/a",
                                        "vlm_solo_pred_ms": "", "expert_solo_pred_ms": ""})
                    continue
                joints[plan, index, name] = p[:3]
                period_rows.append({**base, "te_pred_ms": p[0], "tv_pred_ms": p[1], "joint_pred_ms": p[2],
                                    "ends_last": "E" if p[0] >= p[1] else "V", "vlm_solo_pred_ms": p[3],
                                    "expert_solo_pred_ms": p[4]})

    window_rows = []
    for plan in ("C", "D"):
        for budget in BUDGETS:
            for name in fv.MODELS:
                have = [joints.get((plan, i, name)) for i in (1, 2, 3)]
                row = {"plan": plan, "budget": budget, "model": name, "wall_pred_ms": "", "within_pred": "",
                       "feasible_pred": "", "demand_pred_ms": "", "demand_within_pred": "", "tpub_pred_ms": ""}
                if any(h is None for h in have):
                    row.update({"feasible_pred": "n/a (no chain simulator for the first period)"})
                    window_rows.append(row)
                    continue
                walls = [j + WALL_MS for _, _, j in have]
                within = [w <= budget for w in walls]
                demand = sum(j for _, _, j in have) / 3.0
                row.update({"wall_pred_ms": "/".join(f"{w:.2f}" for w in walls),
                            "within_pred": "/".join("yes" if w else "no" for w in within),
                            "feasible_pred": "yes" if all(within) else "no",
                            "demand_pred_ms": demand, "demand_within_pred": demand + WALL_MS <= budget,
                            "tpub_pred_ms": 2.0 * budget + have[2][1] + HOST_MS if all(within) else "diverging"})
                window_rows.append(row)

    show(ctx, period_rows, window_rows)
    if preview:
        return
    folder.mkdir(exist_ok=True)
    fv.write_csv(folder / target.name, period_rows)
    fv.write_csv(folder / "k3_windows_frozen.csv", window_rows)
    digest = fv.sha256(target)
    (folder / "k3_predictions_frozen.sha256").write_text(f"{digest}  {target.name}\n")
    (folder / "k3_windows_frozen.sha256").write_text(f"{fv.sha256(folder / 'k3_windows_frozen.csv')}  k3_windows_frozen.csv\n")
    (folder / "k3_predictions_frozen.meta.json").write_text(json.dumps({
        "written": stamp, "protocol_sha256": fv.sha256(HERE / "PROTOCOL_FROZEN.json"),
        "amendments": [list(a) for a in amendments], "model_params_sha256": fv.sha256(HERE / "out" / "model_params.json"),
        "m1a_selected": ctx["selection"]["m1a_selected"], "stage_a_form": ctx["form"],
        "split": SPLIT, "periods": PERIODS, "plans": PLANS, "run": RUN, "budgets": BUDGETS, "wall_ms": WALL_MS, "host_ms": HOST_MS,
        "statement": "Predictions for the k = 3 windows of results/20261214-k3-feasibility, written and hashed before the"
                     " board run by the models of the frozen protocol (unchanged since the V6 comparison). Period 3 is"
                     " predicted as period 2: the models have no layer position. The comparison goes to other files and"
                     " never edits these."}, indent=1) + "\n")
    with open(folder / "RUNS.log", "a") as f:
        f.write(f"{stamp}  predictions written: {target.name} sha256 {digest}; k3_windows_frozen.csv sha256 "
                f"{fv.sha256(folder / 'k3_windows_frozen.csv')} (split {SPLIT}, plan {PERIODS}, budgets {BUDGETS})\n")
    print(f"wrote {folder}: k3_predictions_frozen.csv sha256 {digest}, k3_windows_frozen.csv, .sha256, .meta.json")


def show(ctx, period_rows, window_rows):
    """The predictions of the M1a forms, M1b and M0b per period; the selected model's calls per plan and budget."""
    for r in period_rows:
        if r["model"] in ("M0b", "M1a-abs", "M1a-lin", "M1a-tab", "M1b"):
            print(f"  {r['plan']} period {r['period']} {r['blocks']:12s} {r['vlm_tpcs']}/{8 - r['vlm_tpcs']}  {r['model']:8s}"
                  f" T_E {float(r['te_pred_ms']):7.2f}  T_V {float(r['tv_pred_ms']):7.2f}  joint {float(r['joint_pred_ms']):7.2f}"
                  f"  ({r['ends_last']} ends last)")
    for r in window_rows:
        if r["model"] == ctx["selection"]["m1a_selected"]:
            print(f"  {r['plan']} @ {r['budget']}: walls {r['wall_pred_ms']}  within {r['within_pred']}  feasible {r['feasible_pred']}"
                  f"  demand {r['demand_pred_ms']:.2f}  tpub {r['tpub_pred_ms']}")


if __name__ == "__main__":
    main()
