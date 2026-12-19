#!/usr/bin/env python3
"""Fit the pre-registered performance models on train_core and read the held-out levels once.

    python3 fit_and_validate.py --train-only    fits and selections on the train_core rows only; writes
                                                out/model_params.json, out/model_selection.json,
                                                out/train_residuals.csv, out/train_cv.csv, out/train_only.txt
    python3 fit_and_validate.py --rehearse      the evaluation code paths on TRAIN rows and synthetic V4/V5 rows, so that
                                                the one validation read is not a debugging run; writes out/rehearse/
    python3 fit_and_validate.py --validate      the read of V1-V5; refuses to overwrite out/validation/ unless
                                                --again "reason" is given; every run is appended to out/validation/RUNS.log
    python3 fit_and_validate.py --v6            the blind predictions of the five V6 configurations, then hashed
    python3 fit_and_validate.py --check         loads the five files and compares their ID manifests with the protocol's;
                                                nothing else (run this before the read)
    python3 fit_and_validate.py --report        rebuilds out/validation/summary.txt from out/validation/records.json:
                                                the saved rows again, no held-out file re-read

What keeps the held-out rows out of the fits: the column allowlists below (the derived columns of the CSVs — overlap,
slowdowns, co-run DRAM — are never loaded); --train-only / --rehearse / --v6 open the two files they need and keep the
train_core rows only; every fitter in perf_models.py is handed train cells. The models are refitted identically in every
mode, and --validate / --v6 stop if they differ from out/model_params.json.
The reading of what comes out is the student's.
"""
import argparse
import csv
import hashlib
import json
import pathlib
import re
import statistics
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
import perf_models as pm  # noqa: E402

MODELS = ["M0a", "M0b", "M1a-abs", "M1a-lin", "M1a-tab", "M1b", "M2"]
SOLO_MODELS = ["roof", "A0", "A1", "A2", "M2-solo"]
M1A_ORDER = ["M1a-abs", "M1a-lin", "M1a-tab"]            # fewest free parameters first
N_FREE = {"M1a-abs": 6, "M1a-lin": 8, "M1a-tab": 20, "M1b": 7, "M2": 26}   # M2: 13 features x 2 targets
TRAIN_Q = [1, 2, 4, 6, 7]
ALL_Q = [1, 2, 3, 4, 5, 6, 7]
MARGIN_MS = 1.0                                          # plan_selector.py's
M1A_PARSIMONY_PP = 0.25
SLOPE_TOL_US = 1.0      # a window is BOUNDED when the median backlog slope at that budget is <= this (us per period = ms per 1000
                        # periods); the frozen text names the sustainable boundary without defining its measured side — this
                        # definition was fixed at report time, from the saved records, and is disclosed in the text
SCHEMES = {"S": ["serial"], "F": [2], "SEL-1": ["serial", 2], "SEL-2": ["serial"] + ALL_Q}
CLASSES = ("expert", "sig", "pg")
PLANS_DIR = ROOT / "results/20261213-m3-select/plans"

ALLOW = {
    "solo_observations.csv": ["workload_id", "component", "block_kind", "layers", "tpcs", "solo_ms_p50",
                              "dram_gpu_gbps", "dram_mb_per_replay", "split_role"],
    "pair_k8_grid.csv": ["block_id", "block_kind", "layers", "mode", "vlm_tpcs", "expert_tpcs", "expert_done_p50",
                         "expert_done_p99", "vlm_done_p50", "vlm_done_p99", "joint_p50", "joint_p99", "split_role"],
    "pair_granularity_heldout.csv": ["workload_id", "block_kind", "layers", "start_layer", "vlm_tpcs", "mode", "expert_done_p50",
                                     "expert_done_p99", "vlm_done_p50", "vlm_done_p99", "joint_p50", "joint_p99",
                                     "split_role"],
    "pair_split_return_heldout.csv": ["case_id", "workload_type", "split", "vlm_tpcs", "mode", "launch",
                                      "expert_done_p50", "front_done_p50", "tail_done_p50", "dt_p50",
                                      "returned_count", "joint_p50", "split_role"],
    "replay_end2end_heldout.csv": ["window", "source_batch", "scheme", "quota_policy", "period_ms", "periods", "miss_pct",
                                   "refresh_busy_p50", "t_publish_p50", "backlog_slope_us_per_period",
                                   "foreign_samples", "calibre", "split_role"],
}
ROLE_LEVEL = {"train_core": "train", "val_unseen_quota": "V1", "val_k8_unseen_block": "V2",
              "heldout_unseen_granularity": "V3"}
LEVEL_ORDER = {"train": 0, "V1": 1, "V2": 2, "V3": 3}
PROTO = {}          # set by main(); the tests set what they need
HOST_MS = None
BUDGETS = []


# ---------------------------------------------------------------------------------------------- records

def sha256(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def load_protocol():
    """The frozen protocol checked against its hash and the dataset's; then the amendments, each against its hash."""
    frozen = json.loads((HERE / "PROTOCOL_FROZEN.json").read_text())
    h = sha256(HERE / "PROTOCOL_FROZEN.json")
    if h != (HERE / "PROTOCOL_FROZEN.sha256").read_text().split()[0]:
        raise SystemExit("PROTOCOL_FROZEN.json does not match its recorded hash")
    ds = ROOT / frozen["dataset_dir"]
    for name, want in frozen["dataset_sha256"].items():
        if sha256(ds / name) != want:
            raise SystemExit(f"{name}: sha256 differs from the protocol's record")
    amendments = []
    for path in sorted(HERE.glob("PROTOCOL_AMENDMENT_*.json")):
        if sha256(path) != path.with_suffix(".sha256").read_text().split()[0]:
            raise SystemExit(f"{path.name} does not match its recorded hash")
        rec = json.loads(path.read_text())
        if rec["amends_protocol_sha256"] != h:
            raise SystemExit(f"{path.name} amends another protocol file")
        amendments.append((path.name, sha256(path)))
    return frozen, amendments, ds, frozen["independent_host_overhead_calibration"]["median_wall_minus_event_cycle_ms"]


def num(x):
    return float(x) if x not in ("", None) else None


def read(name, ds):
    """The allowlisted columns of one CSV, as they are (strings)."""
    with open(ds / name, newline="") as f:
        raw = list(csv.DictReader(f))
    for c in ALLOW[name]:
        if raw and c not in raw[0]:
            raise SystemExit(f"{name}: no column {c}")
    return [{c: r[c] for c in ALLOW[name]} for r in raw]


def solo_rows(raw):
    out = []
    for r in raw:
        cls = "expert" if r["component"] == "expert" else ("sig" if r["block_kind"] == "SigLIP" else "pg")
        out.append({"id": f"{r['workload_id']}@q{int(r['tpcs'])}", "cls": cls, "block": r["workload_id"],
                    "layers": int(r["layers"]) if cls == "pg" else 1, "q": int(r["tpcs"]), "t": float(r["solo_ms_p50"]),
                    "gbps": num(r["dram_gpu_gbps"]), "mb": num(r["dram_mb_per_replay"]), "role": r["split_role"]})
    return out


def pair_rows(raw):
    out = []
    for r in raw:
        kind = "sig" if r["block_kind"] == "SigLIP" else "pg"
        q = None if r["mode"] in ("serial", "dual") else int(r["vlm_tpcs"])
        tail = "v8/e8" if q is None else f"v{q}/e{int(r['expert_tpcs'])}"
        out.append({"id": f"{r['block_id']}:{r['mode']}:{tail}", "block": r["block_id"], "kind": kind,
                    "layers": 1 if kind == "sig" else int(r["layers"]), "mode": r["mode"], "q": q,
                    "te": float(r["expert_done_p50"]), "te99": num(r["expert_done_p99"]),
                    "tv": float(r["vlm_done_p50"]), "tv99": num(r["vlm_done_p99"]),
                    "tj": float(r["joint_p50"]), "tj99": num(r["joint_p99"]), "role": r["split_role"]})
    return out


def gran_rows(raw):
    out = []
    for r in raw:
        out.append({"id": r["workload_id"], "block": r["workload_id"], "kind": "pg", "layers": int(r["layers"]),
                    "mode": r["mode"], "q": int(r["vlm_tpcs"]), "te": float(r["expert_done_p50"]),
                    "te99": num(r["expert_done_p99"]), "tv": float(r["vlm_done_p50"]), "tv99": num(r["vlm_done_p99"]),
                    "tj": float(r["joint_p50"]), "tj99": num(r["joint_p99"]), "role": r["split_role"]})
    return out


def split_rows(raw):
    out = []
    for r in raw:
        out.append({"id": r["case_id"], "type": "chain" if r["workload_type"].startswith("whole") else "two_segment",
                    "split": r["split"], "q": int(r["vlm_tpcs"]), "mode": r["mode"], "launch": r["launch"],
                    "te": num(r["expert_done_p50"]), "front": num(r["front_done_p50"]), "tv": num(r["tail_done_p50"]),
                    "dt": num(r["dt_p50"]), "returned": int(r["returned_count"]) if r["returned_count"] else 0,
                    "tj": float(r["joint_p50"]), "role": r["split_role"]})
    return out


def replay_rows(raw):
    out = []
    for r in raw:
        out.append({"window": f"{r['source_batch']}/{r['window']}", "name": r["window"], "batch": r["source_batch"],
                    "scheme": r["scheme"], "policy": r["quota_policy"], "P": float(r["period_ms"]),
                    "periods": int(r["periods"]), "busy": float(r["refresh_busy_p50"]), "tpub": float(r["t_publish_p50"]),
                    "miss": float(r["miss_pct"]), "slope": float(r["backlog_slope_us_per_period"]),
                    "foreign": int(float(r["foreign_samples"])) if r["foreign_samples"] else 0, "calibre": r["calibre"],
                    "role": "control" if r["source_batch"] == "20261213-m3-conditions" else "validation"})
    return out


def read_plans(folder):
    """The measured plans the replay windows ran with: {scheme: {block: "serial" | VLM TPCs}}."""
    plans, md5s = {}, {}
    for sch in SCHEMES:
        path = pathlib.Path(folder) / f"plan_{sch}.csv"
        entries = {}
        for line in path.read_text().splitlines():
            if line.startswith("#") or line.startswith("block,"):
                continue
            b, ex, vlm, _ = line.split(",")
            entries[b] = "serial" if ex == "serial" else int(vlm)
        plans[sch] = entries
        md5s[sch] = hashlib.md5(path.read_bytes()).hexdigest()
    return plans, md5s


LOADER = {"solo_observations.csv": "solo_rows", "pair_k8_grid.csv": "pair_rows", "pair_granularity_heldout.csv": "gran_rows",
          "pair_split_return_heldout.csv": "split_rows", "replay_end2end_heldout.csv": "replay_rows"}


def check_columns(ds):
    """Before any row is evaluated: every column a loader reads by r["..."] is on its allowlist and in the file's header
    (the header line only is read)."""
    source = pathlib.Path(__file__).read_text()
    for name, fn in LOADER.items():
        body = source[source.index(f"def {fn}("):]
        body = body[:body.index("\n\n\ndef ")]
        used = set(re.findall(r'r\["([a-z_0-9]+)"\]', body))
        if not used <= set(ALLOW[name]):
            raise SystemExit(f"{name}: {fn} reads {sorted(used - set(ALLOW[name]))}, which are not on the allowlist")
        with open(ds / name) as f:
            head = next(csv.reader(f))
        if not set(ALLOW[name]) <= set(head):
            raise SystemExit(f"{name}: the allowlist names {sorted(set(ALLOW[name]) - set(head))}; the file has no such column")
    return {name: len(ALLOW[name]) for name in LOADER}


def load_all(ds):
    """The three held-out-only files, with their ID manifests compared with the protocol's. No figure is looked at."""
    sp = PROTO["split"]
    gran = gran_rows(read("pair_granularity_heldout.csv", ds))
    check_manifest([r["id"] for r in gran], sp["V3_unseen_granularity_pair"], "V3 pair")
    split = split_rows(read("pair_split_return_heldout.csv", ds))
    check_manifest([r["id"] for r in split if r["type"] == "two_segment"], sp["V4_split_return_two_segment"], "V4")
    check_manifest([r["id"] for r in split if r["type"] == "chain"], sp["V4_whole_vlm_chain_aux"], "V4 chains")
    replay = replay_rows(read("replay_end2end_heldout.csv", ds))
    check_manifest([r["window"] for r in replay], sp["V5_replay_end2end_windows"], "V5")
    by, pb = by_role(solo_rows(read("solo_observations.csv", ds))), by_role(pair_rows(read("pair_k8_grid.csv", ds)))
    check_manifest([r["id"] for r in by["val_unseen_quota"]], sp["V1_unseen_quota_solo"], "V1 solo")
    check_manifest([r["id"] for r in by["val_k8_unseen_block"]], sp["V2_unseen_block_solo"], "V2 solo")
    check_manifest([r["id"] for r in by["heldout_unseen_granularity"]], sp["V3_unseen_granularity_solo"], "V3 solo")
    check_manifest([r["id"] for r in pb["val_unseen_quota"]], sp["V1_unseen_quota_pair"], "V1 pair")
    check_manifest([r["id"] for r in pb["val_k8_unseen_block"]], sp["V2_unseen_block_pair"], "V2 pair")
    return {"gran": gran, "split": split, "replay": replay}


def check_manifest(ids, want, what):
    if sorted(ids) != sorted(want):
        raise SystemExit(f"{what}: the rows are not the protocol's manifest\n  only here: {sorted(set(ids) - set(want))}"
                         f"\n  missing:   {sorted(set(want) - set(ids))}")


def by_role(rows):
    out = {}
    for r in rows:
        out.setdefault(r["role"], []).append(r)
    return out


def block_order(b):
    return (b != "siglip", int(b[2:]) if b.startswith("pg") else 0)


# ---------------------------------------------------------------------------------------------- statistics and text

def mean(xs):
    return sum(xs) / len(xs)


def mape_pct(preds, actuals):
    return 100.0 * mean([abs(p - a) / a for p, a in zip(preds, actuals)])


def timing_stats(preds, actuals):
    """MAE, MAPE, P95 |error|, the largest underestimation (actual - predicted) and the signed bias; ms."""
    errs = [p - a for p, a in zip(preds, actuals)]
    if not errs:
        return {"n": 0, "mae": None, "mape": None, "p95": None, "max_under": None, "bias": None}
    return {"n": len(errs), "mae": mean([abs(e) for e in errs]), "mape": mape_pct(preds, actuals),
            "p95": pm.quantile([abs(e) for e in errs], 0.95), "max_under": max(-e for e in errs), "bias": mean(errs)}


def fmt(x, nd=2, sign=False):
    if x is None:
        return "—"
    return f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"


def table(headers, rows, right_from=0):
    cells = [[str(c) for c in r] + [""] * (len(headers) - len(r)) for r in rows]
    w = [max([len(h)] + [len(r[i]) for r in cells]) for i, h in enumerate(headers)]
    line = lambda r: "  ".join((r[i].rjust(w[i]) if i >= right_from else r[i].ljust(w[i])) for i in range(len(w)))  # noqa: E731
    return "\n".join([line(headers), line(["-" * x for x in w])] + [line(r) for r in cells])


def write_csv(path, rows, fields=None):
    if not rows:
        path.write_text("")
        return
    fields = fields or list(rows[0])
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in fields})


def triple(g, t):
    """'MAE / MAPE % / largest underestimation' of one target over a group of pair rows."""
    s = timing_stats([r[f"{t}_pred"] for r in g], [r[t] for r in g])
    return f"{fmt(s['mae'])} / {fmt(s['mape'])} / {fmt(s['max_under'], sign=True)}"


# ---------------------------------------------------------------------------------------------- the fit

def build_dram(solo, quotas):
    """M1b's inputs: the PREDICTED solo bandwidth law per class and the solo traffic per unit — train solo rows only."""
    bw = {cls: sorted((r["q"], r["gbps"]) for r in solo if r["cls"] == cls and r["q"] in quotas and r["gbps"]) for cls in CLASSES}
    mb = {"sig": statistics.median([r["mb"] for r in solo if r["cls"] == "sig" and r["q"] in quotas and r["mb"]]),
          "pg": statistics.median([r["mb"] / r["layers"] for r in solo if r["cls"] == "pg" and r["q"] in quotas and r["mb"]])}
    return {"bw": bw, "mb": mb}


def make_cells(pairs, solo_model):
    """The fixed pair cells with W = the stage-A PREDICTED solo times."""
    return [{"id": f"{r['block']}:q{r['q']}", "block": r["block"], "kind": r["kind"], "layers": r["layers"], "q": r["q"],
             "wv": solo_model.w_vlm(r["kind"], r["layers"], r["q"]), "we": solo_model.w_expert(8 - r["q"]),
             "te": r["te"], "tv": r["tv"], "tj": r["tj"]} for r in pairs if r["mode"] == "fixed"]


def finish_cv(held, cells):
    pred = {k: [held[c["id"]][i] for c in cells] for i, k in enumerate(("te", "tv", "tj"))}
    mapes = {k: mape_pct(pred[k], [c[k] for c in cells]) for k in ("te", "tv", "tj")}
    return {"mapes": mapes, "score": mean(list(mapes.values())), "held": held}


def stage_b_cv(cells, solo_model, solo_train):
    """Leave-one-train-quota-out over {1,2,4,6,7}. The DRAM rows of the left-out quota leave their fold too; M2's
    lambda is chosen again inside every fold."""
    fitters = {"M1a-tab": lambda fold, qs, dram: pm.fit_tab(fold, qs),
               "M1a-lin": lambda fold, qs, dram: pm.fit_lin(fold, qs, solo_model),
               "M1a-abs": lambda fold, qs, dram: pm.fit_abs(fold, qs, solo_model),
               "M1b": lambda fold, qs, dram: pm.fit_m1b(fold, qs, solo_model, dram)}
    out = {}
    for name, fitter in fitters.items():
        held = {}
        for q0 in TRAIN_Q:
            qs = [q for q in TRAIN_Q if q != q0]
            model = fitter([c for c in cells if c["q"] != q0], qs, build_dram(solo_train, qs))
            for c in cells:
                if c["q"] == q0:
                    held[c["id"]] = pm.predict_pair(model, c["kind"], c["layers"], q0, solo_model)
        out[name] = finish_cv(held, cells)
    held = {}
    for q0 in TRAIN_Q:
        model = pm.fit_m2([c for c in cells if c["q"] != q0], [q for q in TRAIN_Q if q != q0])
        for c in cells:
            if c["q"] == q0:
                x = pm.m2_features(c["kind"], c["layers"], q0)
                te, tv = model["model"].predict(x, 0), model["model"].predict(x, 1)
                held[c["id"]] = (te, tv, max(te, tv))
    out["M2"] = finish_cv(held, cells)
    return out


def fit_all(solo_train, pair_train, log):
    """solo_train / pair_train: train_core rows only."""
    by = {}
    for r in solo_train:
        by.setdefault(r["cls"], {}).setdefault(r["q"], []).append(r["t"] / (r["layers"] if r["cls"] == "pg" else 1))
    for cls in CLASSES:
        check_manifest([f"q{q}" for q in by[cls]], [f"q{q}" for q in PROTO["split"]["train_solo_quotas"]], f"train solo quotas of {cls}")
    form, solo_mapes, solo_mapes_cls = pm.select_solo_form_all(by)     # one form for the three classes
    curves = {f: pm.SoloModel({cls: pm.fit_solo(cls, f, [(q, t) for q, ts in by[cls].items() for t in ts]) for cls in CLASSES})
              for f in pm.SOLO_FORMS}
    roof = pm.SoloModel({cls: pm.SoloCurve(cls, "roof", ()) for cls in CLASSES})
    solo_model = curves[form]
    cells = make_cells(pair_train, solo_model)
    check_manifest([f"{c['block']}:fixed:v{c['q']}/e{8 - c['q']}" for c in cells], PROTO["split"]["train_core_pair_fixed"], "train pair cells")
    check_manifest([r["id"] for r in pair_train if r["mode"] == "serial"], PROTO["split"]["train_core_pair_serial"], "train serial cells")

    cv = stage_b_cv(cells, solo_model, solo_train)
    scores = {n: cv[n]["score"] for n in M1A_ORDER}
    low = min(scores.values())
    m1a = [n for n in M1A_ORDER if scores[n] <= low + M1A_PARSIMONY_PP][0]
    m2 = pm.fit_m2(cells, TRAIN_Q)
    m2solo = pm.fit_m2_solo([(r["cls"], r["layers"], r["q"], r["t"]) for r in solo_train])
    dram = build_dram(solo_train, TRAIN_Q)
    models = {
        "M0a": (pm.fit_m0("M0a", roof), roof),
        "M0b": (pm.fit_m0("M0b", solo_model), solo_model),
        "M1a-tab": (pm.fit_tab(cells, TRAIN_Q), solo_model),
        "M1a-lin": (pm.fit_lin(cells, TRAIN_Q, solo_model), solo_model),
        "M1a-abs": (pm.fit_abs(cells, TRAIN_Q, solo_model), solo_model),
        "M1b": (pm.fit_m1b(cells, TRAIN_Q, solo_model, dram), solo_model),
        "M2": (m2, solo_model),
    }
    log(f"stage A: LOQO MAPE % " + "; ".join(f"{f} {solo_mapes[f]:.3f}" for f in pm.SOLO_FORMS) + f" -> selected {form}")
    for n in M1A_ORDER + ["M1b", "M2"]:
        m = cv[n]["mapes"]
        log(f"stage B LOQO {n:8s} Expert {m['te']:.3f}  VLM {m['tv']:.3f}  joint {m['tj']:.3f}  -> score {cv[n]['score']:.3f}")
    log(f"M1a selected: {m1a}; M2 lambda {m2['lam']}; M2-solo lambda {m2solo['lam']}")
    return {"models": models, "m2solo": m2solo, "curves": curves, "roof": roof, "solo": solo_model, "cells": cells,
            "by": by, "cv": cv, "dram": dram, "form": form,
            "selection": {"stage_a": {"form": form, "loqo_mape": solo_mapes, "loqo_mape_per_class": solo_mapes_cls},
                          "stage_b_loqo": {n: {"mapes": cv[n]["mapes"], "score": cv[n]["score"]} for n in cv},
                          "m1a_selected": m1a, "m2_lam": m2["lam"], "m2_loqo": m2["loqo"],
                          "m2solo_lam": m2solo["lam"], "m2solo_loqo": m2solo["loqo"]}}


def ridge_rec(ridge, lam):
    return {"mu": ridge.mu, "sd": ridge.sd, "beta": ridge.beta, "ymu": ridge.ymu, "lam": lam}


def model_params(ctx):
    """Every fitted number, as plain JSON; the same fit must give the same file."""
    out = {"stage_a": {cls: {"form": ctx["solo"].curves[cls].form, "params": list(ctx["solo"].curves[cls].params)}
                       for cls in CLASSES},
           "all_solo_forms": {f: {cls: list(m.curves[cls].params) for cls in CLASSES} for f, m in ctx["curves"].items()}}
    for name, (model, _) in ctx["models"].items():
        rec = {"name": model["name"]}
        if "table" in model:
            rec["table"] = {f"{k[0]}:{k[1]}": list(v) for k, v in sorted(model["table"].items())}
        for key in ("p", "d", "delay", "c"):
            if key in model:
                rec[key] = model[key]
        if "bw" in model:
            rec["bw"] = {k: list(v) for k, v in model["bw"].items()}
        if "model" in model:
            rec.update(ridge_rec(model["model"], model["lam"]))
        out[name] = rec
    out["M2-solo"] = ridge_rec(ctx["m2solo"]["model"], ctx["m2solo"]["lam"])
    return out


# ---------------------------------------------------------------------------------------------- predictors

def predict_cell(ctx, name, kind, layers, q, mode="fixed"):
    """One sub-block beside one Expert job at VLM q / Expert 8 - q: (T_E, T_V, joint)."""
    model, solo_model = ctx["models"][name]
    if name == "M2":
        x = pm.m2_features(kind, layers, q)
        te, tv = model["model"].predict(x, 0), model["model"].predict(x, 1)
        return te, tv, max(te, tv)
    r = pm.simulate(model, [(kind, layers)], q, solo_model, mode=mode)
    return r["te"], r["tv"], r["joint"]


def predict_serial(ctx, name, kind, layers):
    """The serial execution: the Expert job on 8 TPCs, then the sub-block on 8 TPCs: (T_E, T_V = joint, joint)."""
    if name == "M2":
        f = ctx["m2solo"]["model"]
        we = 10.0 * f.predict(pm.m2_solo_features("expert", 1, 8))
        wv = f.predict(pm.m2_solo_features(kind, layers, 8))
    else:
        solo_model = ctx["models"][name][1]
        we, wv = solo_model.w_expert(8), solo_model.w_vlm(kind, layers, 8)
    return we, we + wv, we + wv


def predict_solo(ctx, name, cls, layers, q):
    """A solo time: the roofline, a stage-A form, or M2's own ridge. Per step for the Expert, per block for the rest."""
    if name == "M2-solo":
        return ctx["m2solo"]["model"].predict(pm.m2_solo_features(cls, layers, q))
    return layers * (ctx["roof"] if name == "roof" else ctx["curves"][name]).curves[cls].t(q)


def select_entry(serial_joint, co_joints, candidates, margin=MARGIN_MS):
    """plan_selector.select on one sub-block: co-runs by (largest gain, smaller quota); serial is the incumbent and is
    replaced only when the best co-run's gain exceeds the margin; without serial the best co-run is taken whatever."""
    co = sorted((q for q in candidates if q != "serial"), key=lambda q: (-(serial_joint - co_joints[q]), q))
    if "serial" in candidates:
        return co[0] if co and (serial_joint - co_joints[co[0]]) > margin else "serial"
    return co[0]


def split_segments(case):
    """A case's segments from its split: "a+b" for two PG segments, "siglip+3,2,3,..." for the whole-VLM chain."""
    if case["type"] == "chain":
        rest = case["split"].split("+", 1)[1]
        return [("sig", 1)] + [("pg", int(x)) for x in rest.split(",")]
    front, tail = (int(x) for x in case["split"].split("+"))
    return [("pg", front), ("pg", tail)]


# ---------------------------------------------------------------------------------------------- evaluation pieces

def eval_pairs(ctx, cells):
    """Per model and cell the predictions; level "train" for the train rows."""
    out = []
    for name in MODELS:
        for c in cells:
            if c["mode"] == "serial":
                te, tv, tj = predict_serial(ctx, name, c["kind"], c["layers"])
            elif c["mode"] == "fixed":
                te, tv, tj = predict_cell(ctx, name, c["kind"], c["layers"], c["q"])
            else:
                continue
            out.append({"model": name, "level": ROLE_LEVEL[c["role"]], "mode": c["mode"], "id": c["id"],
                        "block": c.get("block", ""), "kind": c["kind"], "layers": c["layers"], "q": c["q"],
                        "te_pred": te, "tv_pred": tv, "tj_pred": tj, "te": c["te"], "tv": c["tv"], "tj": c["tj"],
                        "last_pred": "E" if te >= tv else "V", "last_meas": "E" if c["te"] >= c["tv"] else "V",
                        "near_tie": abs(c["te"] - c["tv"]) < 1.0})
    return out


def eval_solo(ctx, rows, names=SOLO_MODELS):
    out = []
    for name in names:
        for r in rows:
            out.append({"model": name, "level": ROLE_LEVEL[r["role"]], "cls": r["cls"], "id": r["id"], "q": r["q"],
                        "layers": r["layers"], "pred": predict_solo(ctx, name, r["cls"], r["layers"], r["q"]),
                        "actual": r["t"]})
    return out


def eval_decisions(ctx, grid, train_blocks):
    """The plan_selector rule on predicted and on measured joints. grid: pair_k8_grid rows (serial, fixed, dual).
    Regret is always in measured milliseconds: the measured joint of the chosen execution less the best measured joint
    among the scheme's candidates."""
    meas = {(r["block"], "serial" if r["mode"] == "serial" else r["q"]): r for r in grid if r["mode"] in ("serial", "fixed")}
    dual = {r["block"]: r["tj"] for r in grid if r["mode"] == "dual"}
    spec = {r["block"]: (r["kind"], r["layers"]) for r in grid if r["mode"] == "serial"}

    def joint(name, b, entry):
        kind, layers = spec[b]
        if name == "measured":
            return meas[b, entry]["tj"]
        return predict_serial(ctx, name, kind, layers)[2] if entry == "serial" else predict_cell(ctx, name, kind, layers, entry)[2]

    out = []
    for b in sorted(spec, key=block_order):
        qs = [q for q in ALL_Q if (b, q) in meas]           # the quotas the grid holds for this block
        for name in ["measured"] + MODELS:
            co = {q: joint(name, b, q) for q in qs}
            rec = {"model": name, "block": b, "kind": spec[b][0], "layers": spec[b][1],
                   "set": "train6" if b in train_blocks else "V2", "serial": joint(name, b, "serial"), "dual": dual.get(b),
                   "best_q": min(qs, key=lambda q: (co[q], q)), "quotas": ",".join(str(q) for q in qs)}
            for sch, cands in SCHEMES.items():
                if sch == "SEL-2":
                    cands = ["serial"] + qs
                rec[sch] = select_entry(rec["serial"], co, cands)
                rec[f"{sch}_meas"] = joint("measured", b, rec[sch])
                rec[f"regret_{sch}"] = rec[f"{sch}_meas"] - min(joint("measured", b, e) for e in cands)
            for q in qs:
                rec[f"q{q}"] = co[q]
            out.append(rec)
    return out


def eval_feasibility(ctx, cells, budgets):
    """Predicted feasible = T_joint_hat <= D against the measured p50 (and p99) of the cell."""
    out = []
    for name in MODELS:
        for c in cells:
            tj = predict_cell(ctx, name, c["kind"], c["layers"], c["q"])[2]
            for D in budgets:
                pf, af = tj <= D, c["tj"] <= D
                out.append({"model": name, "level": ROLE_LEVEL[c["role"]], "id": c["id"], "kind": c["kind"], "q": c["q"],
                            "D": D, "pred": tj, "p50": c["tj"], "p99": c["tj99"], "pred_feasible": pf, "actual_p50": af,
                            "actual_p99": c["tj99"] <= D,
                            "cell": "TP" if pf and af else "FP" if pf else "FN" if af else "TN"})
    return out


def eval_v4(ctx, cases):
    out = []
    for c in cases:
        segs = split_segments(c)
        for name in MODELS:
            if name == "M2":
                continue                                   # a per-cell regression: it has no chain simulator
            r = pm.simulate(ctx["models"][name][0], segs, c["q"], ctx["models"][name][1], mode=c["mode"])
            rec = {"set": c["type"], "model": name, "id": c["id"], "split": c["split"], "q": c["q"], "mode": c["mode"],
                   "launch": c["launch"], "te_pred": r["te"], "front_pred": r["front_end"], "tv_pred": r["tv"],
                   "joint_pred": r["joint"], "returned_pred": r["returned"], "te": c["te"], "front": c["front"],
                   "tv": c["tv"], "joint": c["tj"], "returned": c["returned"] > 0}
            if c["type"] == "two_segment":
                rec["trigger_pred"] = r["front_end"] > r["te"]
                rec["trigger"] = c["dt"] > 0
                rec["dt_pred"] = r["front_end"] - r["te"]
                rec["dt"] = c["dt"]
            out.append(rec)
    return out


def plan_of(row, plans):
    """A replay window's per-block entries ("serial" or the VLM's TPCs) and the mode; (None, None) where no model
    applies (Dual)."""
    sch, pol = row["scheme"], row["policy"]
    if pol == "8/8_shared":
        return None, None
    if pol == "serial":
        return plans["S"], "fixed"
    m = re.fullmatch(r"([1-7])/([1-7])", pol)             # one split for every sub-block: 2/6 of F, 1/7 .. 7/1 of the quota sweep
    if m:
        return {b: int(m.group(1)) for b in plans["F"]}, "fixed"
    if re.fullmatch(r"(\d)/(\d)_return", pol):
        return plans["F"], "return"                       # the window's scheme is "Return": F with the TPCs returned
    if sch in plans and pol in ("2/6+serial", "2/6+1/7"):    # SEL-1 and SEL-2 as run
        return plans[sch], "fixed"
    raise SystemExit(f"{row['window']}: quota policy {pol} (scheme {sch}) has no plan")


def eval_v5(ctx, rows, plans, spec, host_ms, budgets):
    """Per window and model: the mean service demand of the plan as run (the sub-blocks' predicted joints over their
    number) against the measured busy time; the sustainable calls; t_publish = 7P + the last sub-block's predicted
    VLM completion + the calibrated host overhead."""
    out = []
    for w in rows:
        entries, mode = plan_of(w, plans)
        if entries is None:
            continue
        entries = {b: e for b, e in entries.items() if b in spec}
        tv_last = None
        for name in MODELS:
            joints, tv_last = [], None
            for b, e in entries.items():
                kind, layers = spec[b]
                if e == "serial":
                    _, tv, tj = predict_serial(ctx, name, kind, layers)
                else:
                    _, tv, tj = predict_cell(ctx, name, kind, layers, e, mode=mode)
                joints.append(tj)
                tv_last = tv
            demand = sum(joints) / len(joints)
            rec = {"window": w["window"], "name": w["name"], "batch": w["batch"], "role": w["role"], "scheme": w["scheme"],
                   "policy": w["policy"], "model": name,
                   "P": w["P"], "n_blocks": len(joints), "demand_pred": demand, "demand_meas": w["busy"] / len(joints),
                   "tpub_pred": 7.0 * w["P"] + tv_last + host_ms, "tpub_meas": w["tpub"], "slope": w["slope"],
                   "miss": w["miss"], "mode": mode, "foreign": w["foreign"], "calibre": w["calibre"],
                   "meas_bounded": w["slope"] <= 0.0}
            for D in budgets:
                rec[f"sus_{D:g}"] = demand <= D
                rec[f"sush_{D:g}"] = demand + host_ms <= D
            out.append(rec)
    return out


# ---------------------------------------------------------------------------------------------- summaries (records)

def level_key(level):
    return (LEVEL_ORDER.get(level, 9), level)


def pair_summary(rows):
    """Per model, level and subset: the timing statistics of T_E, T_V and the joint, and the critical-path calls."""
    out = []
    for subset in ("co-run", "serial"):
        groups = {}
        for r in rows:
            if (r["mode"] == "fixed") == (subset == "co-run"):
                groups.setdefault((r["model"], r["level"]), []).append(r)
        for (name, level), g in sorted(groups.items(), key=lambda kv: (level_key(kv[0][1]), MODELS.index(kv[0][0]))):
            rec = {"model": name, "level": level, "subset": subset, "n": len(g)}
            for t in ("te", "tv", "tj"):
                s = timing_stats([r[f"{t}_pred"] for r in g], [r[t] for r in g])
                rec.update({f"{t}_mae": s["mae"], f"{t}_mape": s["mape"], f"{t}_p95": s["p95"],
                            f"{t}_max_under": s["max_under"], f"{t}_bias": s["bias"]})
            if subset == "co-run":
                rec["last_agree"] = sum(r["last_pred"] == r["last_meas"] for r in g)
                rec["near_tie"] = sum(r["near_tie"] for r in g)
            out.append(rec)
    return out


def solo_summary(rows):
    out = []
    groups = {}
    for r in rows:
        groups.setdefault((r["model"], r["level"], "all"), []).append(r)
        groups.setdefault((r["model"], r["level"], r["cls"]), []).append(r)
    for (name, level, cls), g in sorted(groups.items(), key=lambda kv: (level_key(kv[0][1]), SOLO_MODELS.index(kv[0][0]), kv[0][2])):
        s = timing_stats([r["pred"] for r in g], [r["actual"] for r in g])
        out.append({"model": name, "level": level, "cls": cls, "n": s["n"], "mae": s["mae"], "mape": s["mape"],
                    "p95": s["p95"], "max_under": s["max_under"], "bias": s["bias"]})
    return out


def decision_summary(recs):
    out = []
    for subset in ("train6", "V2", "all"):
        blocks = sorted({r["block"] for r in recs if subset == "all" or r["set"] == subset}, key=block_order)
        if not blocks:
            continue
        meas = {r["block"]: r for r in recs if r["model"] == "measured" and r["block"] in blocks}
        for name in MODELS:
            g = {r["block"]: r for r in recs if r["model"] == name and r["block"] in blocks}
            if len(g) != len(blocks):
                continue
            rec = {"model": name, "set": subset, "n_blocks": len(blocks)}
            for sch in ("SEL-1", "SEL-2"):
                rec[f"{sch}_agree"] = sum(g[b][sch] == meas[b][sch] for b in blocks)
                rec[f"{sch}_sum_pred"] = sum(g[b]["serial"] if g[b][sch] == "serial" else g[b][f"q{g[b][sch]}"] for b in blocks)
                rec[f"{sch}_sum_meas"] = sum(g[b][f"{sch}_meas"] for b in blocks)
                rec[f"{sch}_regret_sum"] = sum(g[b][f"regret_{sch}"] for b in blocks)
                rec[f"{sch}_regret_max"] = max(g[b][f"regret_{sch}"] for b in blocks)
            rec["best_q_agree"] = sum(g[b]["best_q"] == meas[b]["best_q"] for b in blocks)
            rec["F_sum_pred"] = sum(g[b]["q2"] for b in blocks)
            rec["F_sum_meas"] = sum(meas[b]["q2"] for b in blocks)
            rec["S_sum_pred"] = sum(g[b]["serial"] for b in blocks)
            rec["S_sum_meas"] = sum(meas[b]["serial"] for b in blocks)
            rec["meas_SEL2_sum"] = sum(meas[b]["SEL-2_meas"] for b in blocks)
            rec["meas_best_sum"] = sum(min([meas[b]["serial"]] + [meas[b][f"q{q}"] for q in meas[b]["quotas"].split(",")]) for b in blocks)
            duals = [meas[b]["dual"] for b in blocks if meas[b]["dual"] is not None]
            rec["meas_Dual_sum"] = sum(duals) if len(duals) == len(blocks) else None
            out.append(rec)
    return out


def feasibility_summary(rows):
    out = []
    groups = {}
    for r in rows:
        groups.setdefault((r["model"], r["level"]), []).append(r)
    for (name, level), g in sorted(groups.items(), key=lambda kv: (level_key(kv[0][1]), MODELS.index(kv[0][0]))):
        pf = [r for r in g if r["pred_feasible"]]
        tp = [r for r in pf if r["actual_p50"]]
        fp = [r for r in pf if not r["actual_p50"]]
        fn = [r for r in g if not r["pred_feasible"] and r["actual_p50"]]
        out.append({"model": name, "level": level, "n": len(g), "TP": len(tp), "FP": len(fp), "FN": len(fn),
                    "TN": len(g) - len(tp) - len(fp) - len(fn),
                    "dangerous_rate": len(fp) / len(pf) if pf else None,
                    "dangerous_rate_p99": sum(not r["actual_p99"] for r in pf) / len(pf) if pf else None,
                    "conservative_rate": len(fn) / (len(tp) + len(fn)) if (tp or fn) else None,
                    "margin_min": min((r["D"] - r["p50"] for r in tp), default=None),
                    "margin_median": statistics.median([r["D"] - r["p50"] for r in tp]) if tp else None,
                    "max_under": max((r["p50"] - r["pred"] for r in g), default=None)})
    return out


def v5_summary(recs, host_ms, budgets):
    """Per (scheme, policy): the demand, the sustainable boundary and the D = 160 call — measured, then predicted by
    each model. Measured sustainable at a budget = every window of that (scheme, policy) at that budget has a backlog
    slope <= SLOPE_TOL_US us per period (the median over the windows at that budget); a boundary is the smallest listed budget
    from which every tested budget at or above it is sustainable.
    A model's boundary is the smallest listed budget its demand fits under (once alone, once with the host overhead)."""
    out = []
    keys = []
    for r in recs:
        if (r["scheme"], r["policy"]) not in keys:
            keys.append((r["scheme"], r["policy"]))
    for sch, pol in keys:
        rs = [r for r in recs if r["scheme"] == sch and r["policy"] == pol]
        win = {}
        for r in rs:
            win.setdefault(r["window"], r)                  # one record per window: the measured side
        windows = [win[k] for k in sorted(win)]
        at = {}
        for r in windows:
            at.setdefault(r["P"], []).append(r)
        tested = sorted(at)
        ok = {D: statistics.median([r["slope"] for r in at[D]]) <= SLOPE_TOL_US for D in tested}
        meas_min = [D for D in tested if all(ok[x] for x in tested if x >= D)]
        out.append({"scheme": sch, "policy": pol, "model": "measured", "n_windows": len(windows),
                    "demand": statistics.median([r["demand_meas"] for r in windows]),
                    "sus_min_D": min(meas_min) if meas_min else None, "sus_min_D_host": None,
                    "budgets_tested": ",".join(f"{D:g}" for D in tested),
                    "call160": ("bounded" if ok[160] else "diverging") if 160 in ok else "",
                    "slope160": statistics.median([r["slope"] for r in at[160]]) if 160 in ok else None})
        for name in MODELS:
            mine = [r for r in rs if r["model"] == name]
            demand = statistics.median([r["demand_pred"] for r in mine])
            out.append({"scheme": sch, "policy": pol, "model": name, "n_windows": len(mine), "demand": demand,
                        "demand_meas": statistics.median([r["demand_meas"] for r in mine]),
                        "sus_min_D": min((D for D in budgets if demand <= D), default=None),
                        "sus_min_D_host": min((D for D in budgets if demand + host_ms <= D), default=None),
                        "budgets_tested": ",".join(f"{D:g}" for D in budgets),
                        "call160": "bounded" if demand <= 160 else "diverging",
                    "call160_host": "bounded" if demand + host_ms <= 160 else "diverging",
                        "slope160": statistics.median([r["slope"] for r in at[160]]) if 160 in ok else None})
    return out


# ---------------------------------------------------------------------------------------------- the evaluation (one call)

def evaluate(ctx, data, folder, log):
    """Everything that reads evaluation rows. data holds the rows already selected by the caller; folder receives the
    CSVs. Returns the record lists the reports are built from."""
    folder.mkdir(parents=True, exist_ok=True)
    rec = {}
    rec["solo"] = eval_solo(ctx, data["solo"])
    rec["pair"] = eval_pairs(ctx, data["pairs"])
    rec["dec"] = eval_decisions(ctx, data["grid"], data["train_blocks"])
    rec["feas"] = eval_feasibility(ctx, [c for c in data["pairs"] if c["mode"] == "fixed" and c["tj99"] is not None], BUDGETS)
    rec["v4"] = eval_v4(ctx, data["split"])
    rec["v4_sum"], rec["v4_pairs"] = v4_summary(rec["v4"], data["split"])
    rec["v5"] = eval_v5(ctx, data["replay"], data["plans"], data["spec"], HOST_MS, BUDGETS)
    rec["solo_sum"] = solo_summary(rec["solo"])
    rec["pair_sum"] = pair_summary(rec["pair"])
    rec["dec_sum"] = decision_summary(rec["dec"])
    rec["feas_sum"] = feasibility_summary(rec["feas"])
    rec["v5_sum"] = v5_summary(rec["v5"], HOST_MS, BUDGETS)
    for key, name in (("solo", "cat1_solo.csv"), ("pair", "cat1_pairs.csv"), ("solo_sum", "cat1_solo_summary.csv"),
                      ("pair_sum", "cat1_pair_summary.csv"), ("dec", "cat2_decisions.csv"),
                      ("dec_sum", "cat2_summary.csv"), ("feas", "cat3_feasibility.csv"),
                      ("feas_sum", "cat3_summary.csv"), ("v4", "v4_split_return.csv"), ("v4_sum", "v4_summary.csv"),
                      ("v4_pairs", "v4_pairs.csv"), ("v5", "v5_replay.csv"), ("v5_sum", "v5_summary.csv")):
        write_csv(folder / name, rec[key])
    meas = {r["block"]: r for r in rec["dec"] if r["model"] == "measured"}
    same = {sch: all(meas[b][sch] == data["plans"][sch][b] for b in meas) for sch in ("SEL-1", "SEL-2")}
    rec["measured_plan_reproduced"] = same
    log("the measured selection by the mirrored rule reproduces the plan files: " + ", ".join(f"{s} {'yes' if v else 'NO'}" for s, v in same.items()))
    return rec


def synthetic_cases(ctx, train_pairs):
    """The rehearsal's V4/V5 rows, built from train cells: they exercise code paths and mean nothing."""
    fixed = [c for c in train_pairs if c["mode"] == "fixed"]
    c0 = next(c for c in fixed if c["q"] == 2)
    cases = [{"id": "fake_F", "type": "two_segment", "split": "2+1", "q": 2, "mode": "fixed", "launch": "fake",
              "te": c0["te"], "front": c0["tv"], "tv": c0["tv"] + 10.0, "dt": c0["tv"] - c0["te"], "returned": 0, "tj": c0["tv"] + 10.0},
             {"id": "fake_R", "type": "two_segment", "split": "2+1", "q": 2, "mode": "return", "launch": "fake",
              "te": c0["te"], "front": c0["tv"], "tv": c0["tv"] + 5.0, "dt": c0["tv"] - c0["te"], "returned": 30, "tj": c0["tv"] + 5.0},
             {"id": "fake_chain", "type": "chain", "split": "siglip+3,2", "q": 2, "mode": "fixed", "launch": "fake",
              "te": c0["te"], "front": None, "tv": c0["tv"] + 20.0, "dt": None, "returned": 0, "tj": c0["te"] + 5.0}]
    return cases


def synthetic_replay(train_pairs, plans, spec):
    """One fake window per plan and budget: busy = the measured joints of the plan's train blocks; bounded iff P covers it."""
    meas = {(r["block"], "serial" if r["mode"] == "serial" else r["q"]): r["tj"] for r in train_pairs if r["mode"] in ("serial", "fixed")}
    out = []
    cases = [(sch, "serial" if sch == "S" else {"F": "2/6", "SEL-1": "2/6+serial", "SEL-2": "2/6+1/7"}[sch], sch) for sch in plans]
    cases += [("F", f"{q}/{8 - q}", "F") for q in (1, 4, 7)] + [("Return", "2/6_return", "F"), ("Dual", "8/8_shared", "F")]   # the train quotas
    for sch, pol, use in cases:
        entries = {"serial": plans["S"], "2/6_return": plans["F"]}.get(pol, plans.get(use, plans["F"]))
        if re.fullmatch(r"[1-7]/[1-7]", pol):
            entries = {b: int(pol[0]) for b in plans["F"]}
        total = sum(meas[b, e] for b, e in entries.items() if b in spec)
        n = sum(1 for b in entries if b in spec)
        for D in BUDGETS:
            bounded = D >= total / n
            out.append({"window": f"fake/{sch}-{pol}-{D:g}", "name": f"{sch}-{pol}-{D:g}", "batch": "fake", "scheme": sch,
                        "policy": pol, "P": float(D),
                        "periods": 200, "busy": total, "tpub": 7.0 * D + total / n + 0.85, "miss": 0.0 if bounded else 50.0,
                        "slope": -1.0 if bounded else 500.0, "foreign": 0, "calibre": "fake", "role": "validation"})
    return out


# ---------------------------------------------------------------------------------------------- reports (text)

def header_lines(title, stamp, amendments, opened):
    return [f"CoOverlap performance models — {title}", f"written {stamp} by fit_and_validate.py",
            f"protocol: PROTOCOL_FROZEN.json sha256 {sha256(HERE / 'PROTOCOL_FROZEN.json')}",
            "amendments: " + ("; ".join(f"{n} sha256 {h}" for n, h in amendments) or "none"),
            "dataset (sha256, first 16): " + "; ".join(f"{k} {v[:16]}" for k, v in PROTO["dataset_sha256"].items()),
            f"held-out rows opened by this run: {opened}",
            f"host overhead for t_publish: {HOST_MS} ms (results/20261212-lifecycle/lv-fixed-P185, outside V5)", ""]


def stage_a_text(ctx):
    sel_a = ctx["selection"]["stage_a"]["loqo_mape_per_class"]
    L = ["2. Stage A (solo curves) — fitted on the train_core solo rows only",
         "LOQO MAPE % over the train quotas {1,2,4,6,7,8}: "
         + "; ".join(f"{f} {ctx['selection']['stage_a']['loqo_mape'][f]:.3f}" for f in pm.SOLO_FORMS)
         + f"   -> selected form {ctx['form']} (ONE form for the three classes: the errors pooled over every train point;"
           f" the simplest within {pm.SOLO_PARSIMONY_PP} pp of the best — PROTOCOL_AMENDMENT_2)", ""]
    for cls in CLASSES:
        L.append(f"   {cls:6s} MAPE %: " + "  ".join(f"{f} {sel_a[f][cls]:.3f}" for f in pm.SOLO_FORMS))
    for cls in CLASSES:
        L.append(f"   {cls:6s} {ctx['form']}: params {tuple(round(p, 4) for p in ctx['solo'].curves[cls].params)}")
    L.append("")
    rows = []
    for cls in CLASSES:
        for q in sorted(ctx["by"][cls]):
            rows.append([cls, q, fmt(statistics.median(ctx["by"][cls][q]), 3)]
                        + [fmt(ctx["curves"][f].curves[cls].t(q), 3) for f in pm.SOLO_FORMS]
                        + [fmt(ctx["roof"].curves[cls].t(q), 3)])
    L.append(table(["class", "q", "measured*", "A0", "A1", "A2", "roof"], rows, right_from=1))
    L.append("   (ms per unit: a step of the Expert, SigLIP, one PG layer; * the median of the train blocks at that quota;"
             " the roofline is a constant times 8/q)")
    return L


def train_report(ctx, stamp, amendments, res_rows, dec):
    sel = ctx["selection"]
    L = header_lines("train_core fit and selection (no held-out row opened)", stamp, amendments, "none")
    L += ["1. What was fitted",
          f"   train_core solo points: {sum(len(v) for cls in ctx['by'] for v in ctx['by'][cls].values())};"
          f" train_core fixed pair cells: {len(ctx['cells'])}; serial cells: 6", ""]
    L += stage_a_text(ctx)
    L += ["", "3. The train cells: the stage-A predicted solo times W, the measured cell, and what the cell inverts to",
          "   under the coupling (s_V, s_E; delay/L = (T_E^co - W_E) / L)"]
    rows = []
    for c in ctx["cells"]:
        s_v, s_e = pm.invert_cell(c["wv"], c["we"], c["te"], c["tv"])
        rows.append([c["id"], c["kind"], c["layers"], c["q"], fmt(c["wv"]), fmt(c["we"]), fmt(c["te"]), fmt(c["tv"]),
                     fmt(c["tj"]), fmt(s_v, 4), fmt(s_e, 4), fmt((c["te"] - c["we"]) / c["layers"], 3)])
    L.append(table(["cell", "kind", "L", "q", "W_V", "W_E", "T_E", "T_V", "joint", "s_V", "s_E", "delay/L"], rows, right_from=2))
    L += ["", "4. Stage B — leave-one-train-quota-out over {1,2,4,6,7} (MAPE % of the held-out quota's six cells)"]
    rows = []
    for n in M1A_ORDER + ["M1b", "M2"]:
        m = ctx["cv"][n]["mapes"]
        rows.append([n, fmt(m["te"], 3), fmt(m["tv"], 3), fmt(m["tj"], 3), fmt(ctx["cv"][n]["score"], 3), N_FREE[n],
                     "<- M1a (selected)" if n == sel["m1a_selected"] else ""])
    L.append(table(["form", "Expert", "VLM", "joint", "score", "free"], rows, right_from=1))
    L.append(f"   score = the mean of the three; the M1a name goes to the lowest score, or to the form with fewer free"
             f" parameters within {M1A_PARSIMONY_PP} pp of it (abs < lin < tab)")
    L += ["", "5. The fitted coupling"]
    tab = ctx["models"]["M1a-tab"][0]["table"]
    L.append("   M1a-tab (s_V, s_E) per kind and VLM quota:")
    L.append(table(["kind", "q", "s_V", "s_E"], [[k[0], k[1], fmt(tab[k][0], 4), fmt(tab[k][1], 4)] for k in sorted(tab)], right_from=1))
    for n in ("M1a-lin", "M1a-abs", "M1b"):
        m = ctx["models"][n][0]
        line = f"   {n} per kind (aV, gV[, aE, gE]): " + "; ".join(f"{k} ({', '.join(f'{x:.4f}' for x in v)})" for k, v in m["p"].items())
        if "d" in m:
            line += "; Expert delay per layer d = " + ", ".join(f"{k} {v:.4f}" for k, v in m["d"].items())
        if "c" in m:
            line += (f"; c = {m['c']:.6f} ms/MB; B_hat(q) = B_inf q / (q + k_B): "
                     + ", ".join(f"{k} ({v[0]:.2f} GB/s, {v[1]:.3f})" for k, v in m["bw"].items())
                     + "; solo traffic per unit MB = " + ", ".join(f"{k} {v:.1f}" for k, v in ctx["dram"]["mb"].items()))
        L.append(line)
    L.append(f"   M2 lambda {sel['m2_lam']} (LOQO joint MAPE %: " + ", ".join(f"{k:g}: {v:.3f}" for k, v in sel["m2_loqo"].items()) + ")"
             f"; M2-solo lambda {sel['m2solo_lam']} (LOQO MAPE %: " + ", ".join(f"{k:g}: {v:.3f}" for k, v in sel["m2solo_loqo"].items()) + ")")
    L += ["", "6. The train cells as the fitted models see them (resubstitution; each entry MAE / MAPE % / largest underestimation, ms)"]
    for subset, label in (("fixed", "the 30 fixed cells"), ("serial", "the 6 serial cells")):
        rows = []
        for n in MODELS:
            g = [r for r in res_rows if r["model"] == n and r["mode"] == subset]
            rows.append([n] + [triple(g, t) for t in ("te", "tv", "tj")] + ["<- M1a (selected)" if n == sel["m1a_selected"] else ""])
        L.append(f"   {label}:")
        L.append(table(["model", "T_E", "T_V", "joint", ""], rows, right_from=1))
    L += ["", "7. The train cells held out by quota (the stage-B LOQO predictions of section 4, as statistics; ms)"]
    rows = []
    for n in M1A_ORDER + ["M1b", "M2"]:
        for t, i in (("te", 0), ("tv", 1), ("tj", 2)):
            held = ctx["cv"][n]["held"]
            s = timing_stats([held[c["id"]][i] for c in ctx["cells"]], [c[t] for c in ctx["cells"]])
            rows.append([n, {"te": "T_E", "tv": "T_V", "tj": "joint"}[t], fmt(s["mae"]), fmt(s["mape"], 3), fmt(s["p95"]),
                         fmt(s["max_under"], sign=True), fmt(s["bias"], sign=True)])
    L.append(table(["form", "target", "MAE", "MAPE %", "P95 |err|", "max under", "bias"], rows, right_from=2))
    L += ["", "8. The decisions on the six train blocks (plan_selector's rule, margin 1.0 ms; resubstitution)"]
    rows = [[r["model"], r["block"], fmt(r["serial"])] + [fmt(r.get(f"q{q}"), 1) for q in TRAIN_Q]
            + [r["best_q"], r["SEL-1"], r["SEL-2"], fmt(r["regret_SEL-2"], sign=True)] for r in dec]
    L.append(table(["model", "block", "serial"] + [f"q{q}" for q in TRAIN_Q] + ["best q", "SEL-1", "SEL-2", "regret SEL-2"], rows, right_from=2))
    L.append("   (only the five train quotas are candidates here — 3 and 5 are held out; best q = the co-run quota with the smallest")
    L.append("   joint; regret in measured ms against the best measured option of SEL-2's candidates; the measured row is the rule on the measured cells)")
    return "\n".join(L) + "\n"


def v4_summary(rows, cases):
    """Per model over the two-segment cases and over the chains, and the F/R pairs' G_return = joint_F - joint_R."""
    out, pairs = [], []
    for name, subset in (("two_segment", "two"), ("chain", "chain")):
        for model in [m for m in MODELS if m != "M2"]:
            g = [r for r in rows if r["set"] == name and r["model"] == model]
            if not g:
                continue
            st = lambda t: timing_stats([r[f"{t}_pred"] for r in g], [r[t] for r in g])  # noqa: E731
            rec = {"set": name, "model": model, "n": len(g), "joint_mae": st("joint")["mae"], "joint_mape": st("joint")["mape"],
                   "joint_max_under": st("joint")["max_under"], "te_mape": st("te")["mape"],
                   "tv_mape": st("tv")["mape"], "returned_agree": sum(r["returned_pred"] == r["returned"] for r in g)}
            if name == "two_segment":
                rec.update({"front_mape": st("front")["mape"], "trigger_agree": sum(r["trigger_pred"] == r["trigger"] for r in g),
                            "returned_granted": sum(r["returned"] for r in g)})
            out.append(rec)
    by = {}
    for c in cases:
        if c["type"] == "two_segment":
            by.setdefault((c["split"], c["q"]), {"fixed": [], "return": []})[c["mode"]].append(c)
    for (split, q), d in sorted(by.items()):
        if not d["fixed"] or not d["return"]:
            continue
        for r in d["return"]:
            f = next((x for x in d["fixed"] if x["launch"] == r["launch"]), d["fixed"][0])
            rec = {"fixed": f["id"], "return": r["id"], "split": split, "q": q, "F_meas": f["tj"], "R_meas": r["tj"],
                   "G_meas": f["tj"] - r["tj"]}
            for model in [m for m in MODELS if m != "M2"]:
                pf = next(x for x in rows if x["id"] == f["id"] and x["model"] == model)
                pr = next(x for x in rows if x["id"] == r["id"] and x["model"] == model)
                rec[f"F_{model}"] = pf["joint_pred"]
                rec[f"R_{model}"] = pr["joint_pred"]
                rec[f"G_{model}"] = pf["joint_pred"] - pr["joint_pred"]
            pairs.append(rec)
    return out, pairs


def validation_report(ctx, rec, stamp, amendments, again, plan_md5, logs=(), opened="V1-V5 (once)"):
    sel = ctx["selection"]["m1a_selected"]
    two_phase = [m for m in MODELS if m != "M2"]
    L = header_lines("validation of the held-out levels", stamp, amendments, opened)
    if again:
        L[1] += f" — read again: {again}"
    L += ["0. How to read this",
          "   levels: V1 = quotas 3 and 5 never fitted (3/5 and 5/3 co-runs; solo at 3 and 5); V2 = block positions pg5, pg6 never fitted;",
          "           V3 = granularities never fitted (six-layer blocks solo; 4/5-layer blocks at 1/7, 2/6, 3/5; 6/7-layer blocks at 2/6);",
          "           V4 = two-segment splits with and without return, and the whole-VLM chain; V5 = the replay windows.",
          "   models: M0a roofline solo + no interference; M0b fitted solo + no interference; M1a-tab / -lin / -abs (the two-phase coupling;",
          f"           '{sel}' was selected on train_core only); M1b the DRAM twin of abs; M2 ridge on features.",
          "   every model consumes the stage-A PREDICTED solo times. An error is predicted - measured; 'under' is the largest",
          "   measured - predicted (the model promising too little); MAPE in %; 'sel' = M1a (selected).",
          f"   the measured side of 'sustainable' (section 6): the median backlog slope of the windows at that budget <= +{SLOPE_TOL_US:g} us",
          "   per period. The frozen text names the boundary without defining this; the definition was fixed at report time, from the",
          "   saved records (out/validation/RUNS.log), and every window's raw slope is in v5_replay.csv.", ""]

    L.append("1. Category 1 — timing: solo curves (ms; per step of the Expert, per block otherwise)")
    rows = [[r["model"] + (" (sel)" if r["model"] == ctx["form"] else ""), r["level"], r["cls"], r["n"], fmt(r["mae"]), fmt(r["mape"]),
             fmt(r["p95"]), fmt(r["max_under"], sign=True), fmt(r["bias"], sign=True)]
            for r in sorted(rec["solo_sum"], key=lambda r: (level_key(r["level"]), SOLO_MODELS.index(r["model"]), r["cls"] != "all"))]
    L.append(table(["model", "level", "class", "n", "MAE", "MAPE %", "P95 |err|", "max under", "bias"], rows, right_from=3))
    L.append("   (the stage-A form in use is marked (sel); the other forms are shown, not selected, on the held-out rows)")

    L += ["", "2. Category 1 — timing: pair cells (ms; each entry MAE / MAPE % / largest underestimation)",
          "   'last' = the cells whose last finisher (Expert or VLM) the model called right; 'ties' = the measured cells with both within 1 ms"]
    rows = []
    for r in rec["pair_sum"]:
        rows.append([r["model"] + (" (sel)" if r["model"] == sel else ""), r["level"], r["subset"], r["n"],
                     f"{fmt(r['te_mae'])} / {fmt(r['te_mape'])} / {fmt(r['te_max_under'], sign=True)}",
                     f"{fmt(r['tv_mae'])} / {fmt(r['tv_mape'])} / {fmt(r['tv_max_under'], sign=True)}",
                     f"{fmt(r['tj_mae'])} / {fmt(r['tj_mape'])} / {fmt(r['tj_max_under'], sign=True)}",
                     fmt(r["tj_p95"]), fmt(r["tj_bias"], sign=True),
                     f"{r['last_agree']}/{r['n']}" if r["subset"] == "co-run" else "", r.get("near_tie", "")])
    L.append(table(["model", "level", "subset", "n", "T_E", "T_V", "joint", "joint P95", "joint bias", "last", "ties"], rows, right_from=3))

    L += ["", "3. Category 2 — decisions (plan_selector's rule, margin 1.0 ms). Sums and regret in measured ms.",
          "   sets: train6 = the six fitted blocks (resubstitution); V2 = pg5, pg6; all = the eight blocks of the k = 8 plan"]
    rows = []
    for r in rec["dec_sum"]:
        rows.append([r["model"] + (" (sel)" if r["model"] == sel else ""), r["set"], r["n_blocks"],
                     f"{r['SEL-1_agree']}/{r['n_blocks']}", f"{r['SEL-2_agree']}/{r['n_blocks']}", f"{r['best_q_agree']}/{r['n_blocks']}",
                     fmt(r["S_sum_meas"]), fmt(r["F_sum_meas"]), fmt(r["meas_SEL2_sum"]), fmt(r["meas_Dual_sum"]),
                     fmt(r["S_sum_pred"]), fmt(r["F_sum_pred"]), fmt(r["SEL-2_sum_pred"]), fmt(r["SEL-2_sum_meas"]),
                     fmt(r["SEL-2_regret_sum"], sign=True), fmt(r["SEL-2_regret_max"], sign=True), fmt(r["meas_best_sum"])])
    L.append(table(["model", "set", "n", "SEL-1 ok", "SEL-2 ok", "best q ok", "S meas", "F meas", "SEL-2 meas plan", "Dual meas",
                    "S pred", "F pred", "SEL-2 pred", "SEL-2 real", "regret Σ", "regret max", "oracle"], rows, right_from=2))
    L.append("   'SEL-2 pred' = the model's own sum for the plan it chose; 'SEL-2 real' = what that plan measures; 'oracle' = the best")
    L.append("   measured option per block; regret = 'SEL-2 real' - the best measured joint among the scheme's candidates.")
    L.append("   the measured selection by the mirrored rule reproduces the plan files: "
             + ", ".join(f"{s} {'yes' if v else 'NO'}" for s, v in rec["measured_plan_reproduced"].items())
             + "  (plan md5 " + ", ".join(f"{s} {m}" for s, m in plan_md5.items()) + ")")
    rows = [[r["model"], r["block"], f"{r['kind']}{'L' + str(r['layers']) if r['kind'] == 'pg' else ''}", fmt(r["serial"])]
            + [fmt(r.get(f"q{q}"), 1) for q in ALL_Q]
            + [r["best_q"], str(r["SEL-1"]).replace("serial", "ser"), str(r["SEL-2"]).replace("serial", "ser"), fmt(r["regret_SEL-2"], sign=True)]
            for r in sorted(rec["dec"], key=lambda r: (block_order(r["block"]), MODELS.index(r["model"]) if r["model"] != "measured" else -1))]
    L.append("   per block (the joint of each candidate: serial, then the co-run at VLM TPCs 1..7 — a dash: the grid has no such cell;"
             " the measured row first):")
    L.append(table(["model", "block", "kind", "serial", "q1", "q2", "q3", "q4", "q5", "q6", "q7", "bq", "SEL-1", "SEL-2", "regret"], rows, right_from=3))

    L += ["", "4. Category 3 — feasibility of the held-out co-run cells against the listed budgets",
          "   predicted feasible = T_joint_hat <= D; TP/FP/FN/TN against the measured p50 (FP = the dangerous call: promised in time, late);",
          "   p99 = the same against the measured p99; conservative = called infeasible though the p50 fits; margin = D - measured p50 of the TP cells"]
    rows = []
    for r in rec["feas_sum"]:
        rows.append([r["model"] + (" (sel)" if r["model"] == sel else ""), r["level"], r["n"], r["TP"], r["FP"], r["FN"], r["TN"],
                     fmt(100 * r["dangerous_rate"], 1) if r["dangerous_rate"] is not None else "",
                     fmt(100 * r["dangerous_rate_p99"], 1) if r["dangerous_rate_p99"] is not None else "",
                     fmt(100 * r["conservative_rate"], 1) if r["conservative_rate"] is not None else "",
                     fmt(r["margin_min"]), fmt(r["margin_median"]), fmt(r["max_under"], sign=True)])
    L.append(table(["model", "level", "n", "TP", "FP", "FN", "TN", "danger %", "danger % (p99)", "conserv %", "margin min", "margin med", "max under"], rows, right_from=2))
    rows = []
    groups = {}
    for r in rec["feas"]:
        groups.setdefault((r["model"], r["level"], r["D"]), []).append(r)
    for (m, lv, D), g in sorted(groups.items(), key=lambda kv: (level_key(kv[0][1]), int(kv[0][2]), MODELS.index(kv[0][0]))):
        if m == sel:
            rows.append([lv, D, sum(x["cell"] == "TP" for x in g), sum(x["cell"] == "FP" for x in g),
                         sum(x["cell"] == "FN" for x in g), sum(x["cell"] == "TN" for x in g)])
    L.append(f"   {sel} (sel) by budget: ")
    L.append(table(["level", "D", "TP", "FP", "FN", "TN"], rows, right_from=1))

    L += ["", "5. V4 — two-segment splits, return, and the whole-VLM chain (M2 has no chain simulator: not applicable)"]
    rows = [[r["model"] + (" (sel)" if r["model"] == sel else ""), r["set"], r["n"], fmt(r["joint_mae"]), fmt(r["joint_mape"]), fmt(r["joint_max_under"], sign=True),
             fmt(r["te_mape"]), fmt(r.get("front_mape")), fmt(r["tv_mape"]),
             f"{r['trigger_agree']}/{r['n']}" if r["set"] == "two_segment" else "", f"{r['returned_agree']}/{r['n']}",
             r.get("returned_granted", "")]
            for r in sorted(rec["v4_sum"], key=lambda r: (r["set"] != "two_segment", MODELS.index(r["model"])))]
    L.append(table(["model", "set", "n", "joint MAE", "joint MAPE %", "max under", "T_E MAPE %", "front MAPE %", "T_V MAPE %", "trigger ok", "return ok", "granted"], rows, right_from=2))
    L.append("   trigger = the Expert has ended when the front segment does (front end > T_E); return ok = the return granted / not, called right")
    if rec["v4_pairs"]:
        rows = [[r["fixed"] + " | " + r["return"], r["split"], r["q"], fmt(r["G_meas"], sign=True)]
                + [fmt(r[f"G_{m}"], sign=True) for m in two_phase] for r in rec["v4_pairs"]]
        L.append("   G_return = joint_fixed - joint_return (ms; positive = the return helps): measured, then predicted")
        L.append(table(["pair", "split", "q", "measured"] + two_phase, rows, right_from=2))
    rows = [[r["id"], r["split"], r["q"], r["mode"], r["returned"], fmt(r["joint"]), fmt(r["joint_pred"])]
            for r in rec["v4"] if r["model"] == sel]
    rows.sort(key=lambda r: (r[0].startswith("whole"), r[0]))
    L.append("   per case (the measured joint; " + sel + "'s prediction):")
    L.append(table(["case", "split", "q", "mode", "returned", "joint meas", sel], rows, right_from=2))

    L += ["", "6. Category 4 — V5, the replay windows (mean service demand = the plan's joints over its sub-blocks, ms per period)"]
    keys = [(s, p) for s in ("S", "F", "SEL-1", "SEL-2") for p in ("serial", "2/6", "2/6+serial", "2/6+1/7")
            if any(r["scheme"] == s and r["policy"] == p for r in rec["v5_sum"])]
    by = {(r["scheme"], r["policy"], r["model"]): r for r in rec["v5_sum"]}
    if keys:
        rows = []
        for s, p in keys:
            m = by[s, p, "measured"]
            rows.append(["measured", s, p, m["n_windows"], fmt(m["demand"]), "", fmt(m["sus_min_D"]), "", m["call160"], "",
                         fmt(m["slope160"], 1, sign=True)])
            for name in MODELS:
                r = by[s, p, name]
                rows.append([name + (" (sel)" if name == sel else ""), s, p, "", fmt(r["demand"]), fmt(r["demand"] - m["demand"], sign=True),
                             fmt(r["sus_min_D"]), fmt(r["sus_min_D_host"]), r["call160"], r.get("call160_host", ""),
                             fmt(r["slope160"], 1, sign=True)])
        L.append("   the four schemes (windows as run; the measured row gives the windows' median, its smallest sustainable tested budget,")
        L.append("   and the backlog slope at D = 160 in us per period; a model's boundary is by demand alone, then with the host overhead;")
        L.append("   the two call160 columns are the bounded / diverging call at D = 160 by demand alone and with the host overhead):")
        L.append(table(["model", "scheme", "policy", "win", "demand", "err", "sus >= D", "sus >= D + host", "call160", "call160 + host", "slope160"],
                       rows, right_from=3))
        rows = []
        for name in ["measured"] + MODELS:
            order = sorted(keys, key=lambda k: by[k[0], k[1], name]["demand"])
            rows.append([name] + [" < ".join(k[0] for k in order)])
        L.append("   ranking by demand (smaller first):")
        L.append(table(["model", "S < F < SEL-1 < SEL-2 ?"], rows, right_from=1))
    rows = []
    for s, p in sorted({(r["scheme"], r["policy"]) for r in rec["v5_sum"]}):
        m = by.get((s, p, "measured"))
        if m is None:
            continue
        for name in MODELS:
            r = by[s, p, name]
            rows.append([s, p, name, m["n_windows"], fmt(m["demand"]), fmt(r["demand"]), fmt(r["demand"] - m["demand"], sign=True),
                         fmt(100 * (r["demand"] - m["demand"]) / m["demand"], 2, sign=True), fmt(m["sus_min_D"]), fmt(r["sus_min_D"]), fmt(r["sus_min_D_host"])])
    L.append("   every scheme and quota policy with windows:")
    L.append(table(["scheme", "policy", "model", "win", "demand meas", "demand pred", "err", "err %", "sus meas", "sus pred", "sus +host"], rows, right_from=3))
    rows = []
    for name in MODELS:
        g = [r for r in rec["v5"] if r["model"] == name and r["slope"] <= SLOPE_TOL_US]
        if g:
            s = timing_stats([r["tpub_pred"] for r in g], [r["tpub_meas"] for r in g])
            rows.append([name, len(g), fmt(s["mae"]), fmt(s["mape"]), fmt(s["max_under"], sign=True), fmt(s["bias"], sign=True)])
    L.append("   t_publish = 7P + the last sub-block's predicted VLM completion + the calibrated host overhead, against the measured median")
    L.append(f"   (only the bounded windows — backlog slope <= +{SLOPE_TOL_US:g} us per period; with a growing backlog the measured publication")
    L.append("    time drifts and is not predicted):")
    L.append(table(["model", "windows", "MAE", "MAPE %", "max under", "bias"], rows, right_from=1))
    rows = []
    ctrl = [r for r in rec["v5"] if r["role"] == "control" and r["model"] == MODELS[0]]
    for c in ctrl:
        rows.append([c["name"], c["scheme"], c["policy"], fmt(c["demand_meas"])]
                    + [fmt(next(x for x in rec["v5"] if x["window"] == c["window"] and x["model"] == n)["demand_pred"] - c["demand_meas"], sign=True) for n in MODELS]
                    + [fmt(c["tpub_meas"]), fmt(c["slope"], 2, sign=True)])
    L.append("   the control windows (measured demand; each model's error; measured t_publish and slope):")
    L.append(table(["control window", "scheme", "policy", "demand meas"] + MODELS + ["t_publish", "slope"], rows, right_from=3))
    L.append("   NOT predicted by a deterministic model: the miss rates and the p99 of a window.")

    L += ["", "7. The reference targets (the user's; not binding)"]
    ps = {(r["model"], r["level"], r["subset"]): r for r in rec["pair_sum"]}
    rows = []
    for name in MODELS:
        row = [name + (" (sel)" if name == sel else "")]
        for lv, lim in (("V1", 5.0), ("V2", 3.0), ("V3", 5.0)):
            r = ps.get((name, lv, "co-run"))
            row.append("—" if r is None else f"{fmt(r['tj_mape'])} {'<=' if r['tj_mape'] <= lim else '>'} {lim:g}")
        row.append("/".join(str(ps[k]["last_agree"]) + "/" + str(ps[k]["n"]) for k in ((name, "V1", "co-run"), (name, "V2", "co-run"), (name, "V3", "co-run")) if k in ps))
        d = next((r for r in rec["dec_sum"] if r["model"] == name and r["set"] == "all"), None)
        row.append("—" if d is None else f"{d['SEL-2_agree']}/{d['n_blocks']}, regret {fmt(d['SEL-2_regret_sum'], sign=True)}")
        two = [r for r in rec["v4"] if r["model"] == name and r["set"] == "two_segment"]
        row.append("n/a" if name == "M2" or not two else f"{sum(r['trigger_pred'] == r['trigger'] for r in two)}/{len(two)}")
        calls = [by.get(("F", "2/6", name)), by.get(("SEL-2", "2/6+1/7", name))]
        row.append("—" if any(c is None for c in calls) else f"F {calls[0]['call160']}, SEL-2 {calls[1]['call160']}")
        rows.append(row)
    L.append(table(["model", "V1 joint MAPE", "V2 joint MAPE", "V3 joint MAPE", "last V1/V2/V3", "SEL-2 of 8, regret", "V4 triggers", "call at D=160"], rows, right_from=1))
    if logs:
        L += ["", "8. The run's own log"] + ["   " + x for x in logs]
    return "\n".join(L) + "\n"

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--train-only", action="store_true")
    g.add_argument("--rehearse", action="store_true")
    g.add_argument("--validate", action="store_true")
    g.add_argument("--v6", action="store_true")
    g.add_argument("--report", action="store_true", help="rebuild out/validation/summary.txt from out/validation/records.json (no read)")
    g.add_argument("--check", action="store_true", help="load the five files and compare their ID manifests with the protocol's; nothing else")
    ap.add_argument("--again", default="", help="with --validate: read the held-out levels again and log this reason")
    args = ap.parse_args()
    global PROTO, HOST_MS, BUDGETS
    PROTO, amendments, ds, HOST_MS = load_protocol()
    BUDGETS = PROTO["split"]["budgets_for_feasibility_ms"]
    stamp = time.strftime("%Y-%m-%d %H:%M:%S %Z")
    logs = []
    if args.report:
        out = HERE / "out"
        folder = out / "validation"
        rec = json.loads((folder / "records.json").read_text())
        selrec = json.loads((out / "model_selection.json").read_text())
        rec["v5_sum"] = v5_summary(rec["v5"], HOST_MS, BUDGETS)          # from the saved rows; no file is re-read
        write_csv(folder / "v5_summary.csv", rec["v5_sum"])
        text = validation_report({"selection": selrec, "form": selrec["stage_a"]["form"]}, rec,
                                 stamp + " (text rebuilt from records.json; no held-out file opened)", amendments, "", read_plans(PLANS_DIR)[1], [])
        (folder / "summary.txt").write_text(text)
        manifest(folder / "MANIFEST.txt", amendments, [p.name for p in sorted(folder.iterdir()) if p.name != "MANIFEST.txt"])
        print(text)
        print("rewrote out/validation/summary.txt from records.json")
        return

    def log(s):
        logs.append(s)
        print(s)

    out = HERE / "out"
    out.mkdir(exist_ok=True)
    full = bool(args.validate)
    solo_all = solo_rows(read("solo_observations.csv", ds))
    pair_all = pair_rows(read("pair_k8_grid.csv", ds))
    if not full:
        solo_all = [r for r in solo_all if r["role"] == "train_core"]
        pair_all = [r for r in pair_all if r["role"] == "train_core"]
    check_columns(ds)                                     # headers only; no held-out row is touched here
    if args.check:
        loaded = load_all(ds)
        print("columns and manifests: OK; rows " + ", ".join(f"{k} {len(v)}" for k, v in loaded.items()))
        with open(out / "validation" / "RUNS.log", "a") as f:
            f.write(f"{stamp}  --check: files loaded, ID manifests compared with the protocol; no evaluation, no figure\n")
        return
    ctx = fit_all([r for r in solo_all if r["role"] == "train_core"], [r for r in pair_all if r["role"] == "train_core"], log)
    params = model_params(ctx)
    train_pairs = [r for r in pair_all if r["role"] == "train_core"]
    train_blocks = sorted({r["block"] for r in train_pairs if r["mode"] == "serial"}, key=block_order)
    res_rows = eval_pairs(ctx, train_pairs)
    dec_train = eval_decisions(ctx, train_pairs, train_blocks)
    if args.train_only:
        (out / "model_params.json").write_text(json.dumps(params, sort_keys=True, indent=1) + "\n")
        (out / "model_selection.json").write_text(json.dumps(ctx["selection"], sort_keys=True, indent=1) + "\n")
        write_csv(out / "train_residuals.csv", res_rows)
        cv_rows = []
        for n in M1A_ORDER + ["M1b", "M2"]:
            for c in ctx["cells"]:
                p = ctx["cv"][n]["held"][c["id"]]
                cv_rows.append({"model": n, "id": c["id"], "block": c["block"], "kind": c["kind"], "layers": c["layers"], "q": c["q"],
                                "te_pred": p[0], "tv_pred": p[1], "tj_pred": p[2], "te": c["te"], "tv": c["tv"], "tj": c["tj"]})
        write_csv(out / "train_cv.csv", cv_rows)
        text = train_report(ctx, stamp, amendments, res_rows, dec_train)
        (out / "train_only.txt").write_text(text)
        manifest(out / "MANIFEST.txt", amendments, ["model_params.json", "model_selection.json", "train_residuals.csv",
                                                    "train_cv.csv", "train_only.txt"])
        print(f"wrote out/: model_params.json, model_selection.json, train_residuals.csv, train_cv.csv, train_only.txt, MANIFEST.txt")
        return

    if not (out / "model_params.json").exists():
        raise SystemExit("run --train-only first: out/model_params.json is what --validate / --v6 are checked against")
    saved = json.loads((out / "model_params.json").read_text())
    if json.dumps(saved, sort_keys=True) != json.dumps(params, sort_keys=True):
        raise SystemExit("the refit differs from out/model_params.json — the models here are not the train-only ones")
    if args.v6:
        v6(ctx, out, amendments, stamp)
    elif args.rehearse:
        plans, plan_md5 = read_plans(PLANS_DIR)
        spec = {r["block"]: (r["kind"], r["layers"]) for r in train_pairs if r["mode"] == "serial"}
        data = {"solo": [r for r in solo_all], "pairs": train_pairs, "grid": pair_all, "train_blocks": train_blocks,
                "split": synthetic_cases(ctx, train_pairs), "plans": plans, "spec": spec,
                "replay": synthetic_replay(train_pairs, plans, spec)}
        rec = evaluate(ctx, data, out / "rehearse", log)
        (out / "rehearse" / "summary.txt").write_text(
            validation_report(ctx, rec, stamp, amendments, "", plan_md5, logs,
                              "none — a REHEARSAL on train_core rows; its V4/V5 rows are synthetic and mean nothing"))
        print("wrote out/rehearse/")
    else:
        folder = out / "validation"
        if folder.exists():
            if not args.again:
                raise SystemExit("out/validation exists: the held-out levels were already read. To read them again pass"
                                 " --again \"reason\" (the reason goes into out/validation/RUNS.log)")
        folder.mkdir(exist_ok=True)
        with open(folder / "RUNS.log", "a") as f:
            f.write(f"{stamp}  fit_and_validate.py --validate{' --again ' + repr(args.again) if args.again else ''}  "
                    f"model_params sha256 {sha256(out / 'model_params.json')}  fit_and_validate.py sha256 {sha256(HERE / 'fit_and_validate.py')}\n")
        sp = PROTO["split"]
        by, pb = by_role(solo_all), by_role(pair_all)
        check_manifest([r["id"] for r in by["val_unseen_quota"]], sp["V1_unseen_quota_solo"], "V1 solo")
        check_manifest([r["id"] for r in by["val_k8_unseen_block"]], sp["V2_unseen_block_solo"], "V2 solo")
        check_manifest([r["id"] for r in by["heldout_unseen_granularity"]], sp["V3_unseen_granularity_solo"], "V3 solo")
        check_manifest([r["id"] for r in pb["val_unseen_quota"]], sp["V1_unseen_quota_pair"], "V1 pair")
        check_manifest([r["id"] for r in pb["val_k8_unseen_block"]], sp["V2_unseen_block_pair"], "V2 pair")
        held = load_all(ds)
        gran, split, replay = held["gran"], held["split"], held["replay"]
        plans, plan_md5 = read_plans(PLANS_DIR)
        spec = {r["block"]: (r["kind"], r["layers"]) for r in pair_all if r["mode"] == "serial"}
        data = {"solo": by["val_unseen_quota"] + by["val_k8_unseen_block"] + by["heldout_unseen_granularity"],
                "pairs": pb["val_unseen_quota"] + pb["val_k8_unseen_block"] + gran, "grid": pair_all,
                "train_blocks": train_blocks, "split": split, "plans": plans, "spec": spec, "replay": replay}
        rec = evaluate(ctx, data, folder, log)
        (folder / "records.json").write_text(json.dumps(rec) + "\n")      # before any text is built
        text = validation_report(ctx, rec, stamp, amendments, args.again, plan_md5, logs)
        (folder / "summary.txt").write_text(text)
        manifest(folder / "MANIFEST.txt", amendments, [p.name for p in sorted(folder.iterdir()) if p.name != "MANIFEST.txt"])
        print(text)
        print("wrote out/validation/")



def manifest(path, amendments, names):
    L = ["sha256 of what this run used and wrote", f"PROTOCOL_FROZEN.json {sha256(HERE / 'PROTOCOL_FROZEN.json')}"]
    L += [f"{n} {h}" for n, h in amendments]
    L += [f"{k} {v}" for k, v in PROTO["dataset_sha256"].items()]
    L += [f"perf_models.py {sha256(HERE / 'perf_models.py')}", f"fit_and_validate.py {sha256(HERE / 'fit_and_validate.py')}"]
    L += [f"{n} {sha256(path.parent / n)}" for n in names]
    path.write_text("\n".join(L) + "\n")


def v6(ctx, out, amendments, stamp):
    """The blind predictions of the V6 configurations: written and hashed before any of them is measured."""
    folder = out / "v6"
    folder.mkdir(exist_ok=True)
    target = folder / "v6_predictions_frozen.csv"
    if target.exists():
        raise SystemExit(f"{target} exists (sha256 {sha256(target)}): the predictions are frozen; a new prediction file"
                         " needs a new name and a note in out/v6/RUNS.log")
    rows = []
    for c in PROTO["V6_prospective_blind_configs"]:
        kind = "sig" if c["block_kind"] == "SigLIP" else "pg"
        for name in MODELS:
            te, tv, tj = predict_cell(ctx, name, kind, c["layers"], c["vlm_tpcs"], mode=c["mode"])
            solo_name = "M2-solo" if name == "M2" else "roof" if name == "M0a" else ctx["form"]
            if name == "M2":
                wv = predict_solo(ctx, "M2-solo", kind, c["layers"], c["vlm_tpcs"])
                we = 10.0 * predict_solo(ctx, "M2-solo", "expert", 1, c["expert_tpcs"])
            else:
                wv = predict_solo(ctx, solo_name, kind, c["layers"], c["vlm_tpcs"])
                we = 10.0 * predict_solo(ctx, solo_name, "expert", 1, c["expert_tpcs"])
            rows.append({"config_id": c["config_id"], "block_layers_arg": c["block_layers_arg"], "block_kind": c["block_kind"],
                         "layers": c["layers"], "start_layer": c["start_layer"], "vlm_tpcs": c["vlm_tpcs"],
                         "expert_tpcs": c["expert_tpcs"], "mode": c["mode"], "model": name, "solo_curve": solo_name,
                         "vlm_solo_pred_ms": wv, "expert_solo_pred_ms": we, "te_pred_ms": te, "tv_pred_ms": tv,
                         "joint_pred_ms": tj, "ends_last": "E" if te >= tv else "V"})
    write_csv(folder / target.name, rows)
    (folder / "v6_predictions_frozen.sha256").write_text(f"{sha256(target)}  {target.name}\n")
    (folder / "v6_predictions_frozen.meta.json").write_text(json.dumps({
        "written": stamp, "protocol_sha256": sha256(HERE / "PROTOCOL_FROZEN.json"),
        "amendments": [list(a) for a in amendments], "model_params_sha256": sha256(out / "model_params.json"),
        "m1a_selected": ctx["selection"]["m1a_selected"], "stage_a_form": ctx["form"],
        "statement": "Predictions of five configurations none of which has been measured on the board. Written and hashed"
                     " before the V6 board run; the comparison goes to a separate file and never edits this one."}, indent=1) + "\n")
    with open(folder / "RUNS.log", "a") as f:
        f.write(f"{stamp}  predictions written: {target.name} sha256 {sha256(target)}\n")
    print(f"wrote {target}  sha256 {sha256(target)}")


if __name__ == "__main__":
    main()
