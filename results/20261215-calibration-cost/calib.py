#!/usr/bin/env python3
"""Step 3 — the minimum calibration cost and the generalization of the performance model. Offline; no board run.

The user's Step 3 (2026-12-15): "最小校准成本与模型泛化能力研究", ten points. Nothing of Step 1 or Step 2 is modified: the dataset,
perf_models.py and fit_and_validate.py are imported read-only from results/20261214-perf-model; the three models compared are the
frozen M1a-tab, M1a-lin and M1a-abs; no final model is designated.

Phases
  protocol  writes PROTOCOL_FROZEN.json (+ .sha256, PROTOCOL_RUNS.log): every definition below, with the hashes of what is read.
  fit       train_core only. Enumerates the configurations, fits each from its own calibration rows, scores each on the training
            rows it leaves out (the internal validation), chooses the candidates by that score. No held-out row is opened.
  check     the rehearsal of the loaders: the held-out cells' measured values against the frozen records; no prediction.
  rehearse  the whole held-out code path on the full configuration only, whose held-out numbers are the frozen report's.
  heldout   once (--again "reason" for another read; every read is logged): every configuration on the unchanged held-out levels.
  report    the tables, from the records.

A configuration is (S, P, B): the solo quotas S of {1,2,4,6,7,8}, the pair quotas P of {1,2,4,6,7}, the PG blocks B of pg0..pg4.
SigLIP is always calibrated. Stage A: the A2 curve of each class fitted on the configuration's own solo rows. Stage B: M1a-tab,
M1a-lin, M1a-abs fitted on its own pair cells with ITS stage-A predicted solo times.
"""
import argparse
import csv
import datetime
import gzip
import hashlib
import itertools
import json
import math
import pathlib
import shutil
import sys
import tempfile

sys.dont_write_bytecode = True
HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent
PM_DIR = ROOT / "results/20261214-perf-model"
DS = ROOT / "results/20261214-perf-model-dataset"
GRID = ROOT / "results/20261213-pair-grid"                 # the windows whose logs give the real time of a calibration
OUT = HERE / "out"
sys.path.insert(0, str(PM_DIR))
import perf_models as pm  # noqa: E402
import fit_and_validate as fv  # noqa: E402  (read-only: the decision rule of the frozen stage)

Q_SOLO = [1, 2, 4, 6, 7, 8]
Q_PAIR = [1, 2, 4, 6, 7]
PG = ["pg0", "pg1", "pg2", "pg3", "pg4"]
L2, L3 = ["pg1", "pg3"], ["pg0", "pg2", "pg4"]
CLASSES = ("expert", "sig", "pg")
KIND = {"siglip": "sig", "pg0": "pg", "pg1": "pg", "pg2": "pg", "pg3": "pg", "pg4": "pg", "pg5": "pg", "pg6": "pg"}
LAYERS = {"siglip": 1, "pg0": 3, "pg1": 2, "pg2": 3, "pg3": 2, "pg4": 3, "pg5": 2, "pg6": 3}   # pg5 = PG_2L, pg6 = PG_3L in the grid
FAMS = ("tab", "lin", "abs")
FROZEN_NAME = {"tab": "M1a-tab", "lin": "M1a-lin", "abs": "M1a-abs"}
MIN_P = {"tab": 1, "lin": 2, "abs": 2}                     # pair quotas a model needs to be identifiable
COND_LIMIT = 1e6                                           # above: the normal equations are called ill-conditioned
WARMUP = {"solo": 5, "pair": 5}                            # the warm-up iterations of the 2026-12-13 windows
DEC_BLOCKS = ["siglip"] + PG + ["pg5", "pg6"]              # the blocks whose serial and seven co-run cells are all measured
LEVELS = [("V1", "V1 unseen quotas"), ("V2", "V2 unseen positions"), ("V3", "V3 unseen granularities"), ("V6", "V6 blind"),
          ("2seg_fixed", "two-segment fixed"), ("chain_fixed", "chain fixed"), ("2seg_return", "two-segment return"),
          ("chain_return", "chain return")]
LEV = [k for k, _ in LEVELS]
AUX = {"two_segment": ("2seg_fixed", "2seg_return"), "chain": ("chain_fixed", "chain_return")}
SINGLE = ["V1", "V2", "V3", "V6"]
SOLO_LEVELS = [("V1s", "V1 solo: the train blocks at 3 and 5 TPCs"), ("V2s", "V2 solo: pg5, pg6 at 1-8 TPCs"),
               ("V3s", "V3 solo: the six-layer blocks at 1-8 TPCs")]
BINS = [(1, 12), (13, 24), (25, 36), (37, 48), (49, 60), (61, 72)]     # measurement units
MIN_INTERNAL_CELLS = 5
FULL = (tuple(Q_SOLO), tuple(Q_PAIR), tuple(PG))
SCHEMES = {"F": [2], "SEL-1": ["serial", 2], "SEL-2": ["serial"] + list(range(1, 8))}
# the frozen report's joint MAPE % for the three models (out/validation/summary.txt sections 3 and 7; out/v6/v6_summary.txt)
FROZEN = {"abs": {"V1": 0.97, "V2": 0.93, "V3": 0.85, "two_segment": 0.55, "chain": 1.84, "V6": 1.92},
          "lin": {"V1": 1.03, "V2": 0.87, "V3": 0.67, "two_segment": 0.53, "chain": 1.34, "V6": 1.33},
          "tab": {"V1": 0.22, "V2": 0.18, "V3": 0.53, "two_segment": 0.39, "chain": 1.87, "V6": 1.61}}
FROZEN_TRAIN_JOINT = {"tab": 0.14, "lin": 0.79, "abs": 0.83}   # out/train_only.txt section 6, resubstitution
FROZEN_SEL1_REGRET = 0.41                                      # out/validation/cat2_summary.csv, set "all"

SOLO, PAIR, HELD, DEC_SPEC, DEC_MEAS, FIXED = [], [], {}, {}, {}, {}
PROTO, PROTO_SHA = None, None


# ---------------------------------------------------------------------------------------------- helpers

def sha256(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def now():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def mean(xs):
    return sum(xs) / len(xs)


def quantile(xs, p):
    s = sorted(xs)
    if not s:
        return None
    pos = p * (len(s) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def stats(preds, actuals):
    """MAE, MAPE %, the largest underestimation (measured - predicted), the signed bias; ms."""
    if not preds:
        return None
    errs = [p - a for p, a in zip(preds, actuals)]
    return {"n": len(errs), "mae": mean([abs(e) for e in errs]), "mape": 100.0 * mean([abs(e) / a for e, a in zip(errs, actuals)]),
            "max_under": max(-e for e in errs), "bias": mean(errs)}


def rnd(x, nd=4):
    return None if x is None else round(x, nd)


def fmt(x, nd=2):
    return "—" if x is None else f"{x:.{nd}f}"


def table(headers, rows, right_from=0):
    cells = [[str(c) for c in r] for r in rows]
    w = [max([len(h)] + [len(r[i]) for r in cells if len(r) > i]) for i, h in enumerate(headers)]
    line = lambda r: "  ".join((r[i].rjust(w[i]) if i >= right_from else r[i].ljust(w[i])) for i in range(len(w)))  # noqa: E731
    return "\n".join([line(headers), line(["-" * x for x in w])] + [line(r + [""] * (len(w) - len(r))) for r in cells])


def write_csv(path, rows, fields):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in fields})


def read(name):
    with open(DS / name, newline="") as f:
        return list(csv.DictReader(f))


def check_manifest(ids, want, what):
    if sorted(ids) != sorted(want):
        raise SystemExit(f"{what}: not the protocol's manifest\n  only here: {sorted(set(ids) - set(want))}\n  missing: {sorted(set(want) - set(ids))}")


def load_protocol():
    """Step 1's frozen protocol against its hash; the dataset against its record."""
    global PROTO, PROTO_SHA
    PROTO_SHA = sha256(PM_DIR / "PROTOCOL_FROZEN.json")
    if PROTO_SHA != (PM_DIR / "PROTOCOL_FROZEN.sha256").read_text().split()[0]:
        raise SystemExit("PROTOCOL_FROZEN.json does not match its recorded hash")
    PROTO = json.loads((PM_DIR / "PROTOCOL_FROZEN.json").read_text())
    for name in ("solo_observations.csv", "pair_k8_grid.csv", "pair_granularity_heldout.csv", "pair_split_return_heldout.csv"):
        if sha256(DS / name) != PROTO["dataset_sha256"][name]:
            raise SystemExit(f"{name}: sha256 differs from the protocol's record")


def pack(model):
    """A fitted model as JSON: the tuple keys of a table become 'kind:q'."""
    out = {}
    for k, v in model.items():
        if k == "table":
            out[k] = {f"{kind}:{q}": list(val) for (kind, q), val in v.items()}
        elif isinstance(v, tuple):
            out[k] = list(v)
        elif isinstance(v, dict):
            out[k] = {kk: (list(vv) if isinstance(vv, tuple) else vv) for kk, vv in v.items()}
        else:
            out[k] = v
    return out


def same_json(a, b):
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


# ---------------------------------------------------------------------------------------------- the data

def load_train():
    """The 42 train_core solo rows and the 30 train_core fixed pair cells."""
    global SOLO, PAIR
    role = {"train_core": "train", "val_unseen_quota": "V1s", "val_k8_unseen_block": "V2s", "heldout_unseen_granularity": "V3s"}
    for r in read("solo_observations.csv"):
        cls = "expert" if r["component"] == "expert" else ("sig" if r["block_kind"] == "SigLIP" else "pg")
        layers = int(r["layers"]) if cls == "pg" else 1
        SOLO.append({"id": f"{r['workload_id']}@q{int(r['tpcs'])}", "w": r["workload_id"], "cls": cls, "layers": layers,
                     "q": int(r["tpcs"]), "n": int(r["n"]), "t": float(r["solo_ms_p50"]), "unit": float(r["solo_ms_p50"]) / layers,
                     "role": role[r["split_role"]], "batch": r["source_batch"]})
    sp = PROTO["split"]
    check_manifest([r["id"] for r in SOLO if r["role"] == "train"], sp["train_core_solo"], "train solo rows")
    check_manifest([r["id"] for r in SOLO if r["role"] == "V1s"], sp["V1_unseen_quota_solo"], "V1 solo rows")
    check_manifest([r["id"] for r in SOLO if r["role"] == "V2s"], sp["V2_unseen_block_solo"], "V2 solo rows")
    check_manifest([r["id"] for r in SOLO if r["role"] == "V3s"], sp["V3_unseen_granularity_solo"], "V3 solo rows")
    for r in read("pair_k8_grid.csv"):
        if r["split_role"] != "train_core" or r["mode"] != "fixed":
            continue
        kind, q = KIND[r["block_id"]], int(r["vlm_tpcs"])
        PAIR.append({"id": f"{r['block_id']}:fixed:v{q}/e{int(r['expert_tpcs'])}", "block": r["block_id"], "kind": kind,
                     "layers": LAYERS[r["block_id"]], "q": q, "n": int(r["n"]), "te": float(r["expert_done_p50"]),
                     "tv": float(r["vlm_done_p50"]), "tj": float(r["joint_p50"])})
    check_manifest([c["id"] for c in PAIR], sp["train_core_pair_fixed"], "train pair cells")


def load_heldout():
    """The unchanged held-out cells and the decision grid: measured values only."""
    for r in read("pair_k8_grid.csv"):
        if r["mode"] != "fixed" or r["split_role"] not in ("val_unseen_quota", "val_k8_unseen_block"):
            continue
        kind, q = KIND[r["block_id"]], int(r["vlm_tpcs"])
        HELD.setdefault("V1" if r["split_role"] == "val_unseen_quota" else "V2", []).append(
            {"id": f"{r['block_id']}:fixed:v{q}/e{int(r['expert_tpcs'])}", "kind": kind, "layers": LAYERS[r["block_id"]], "q": q,
             "mode": "fixed", "te": float(r["expert_done_p50"]), "tv": float(r["vlm_done_p50"]), "tj": float(r["joint_p50"])})
    HELD["V3"] = [{"id": r["workload_id"], "kind": "pg", "layers": int(r["layers"]), "q": int(r["vlm_tpcs"]), "mode": "fixed",
                   "te": float(r["expert_done_p50"]), "tv": float(r["vlm_done_p50"]), "tj": float(r["joint_p50"])}
                  for r in read("pair_granularity_heldout.csv")]
    for r in read("pair_split_return_heldout.csv"):
        lev = ("chain" if r["workload_type"].startswith("whole") else "2seg") + ("_return" if r["mode"] == "return" else "_fixed")
        HELD.setdefault(lev, []).append(
            {"id": r["case_id"], "split": r["split"], "q": int(r["vlm_tpcs"]), "mode": r["mode"], "returned": int(r["returned_count"]) > 0,
             "dt": float(r["dt_p50"]) if r["dt_p50"] else None, "te": float(r["expert_done_p50"]),
             "tv": float(r["tail_done_p50"]), "tj": float(r["joint_p50"])})
    seen = set()
    for r in csv.DictReader((PM_DIR / "out/v6/v6_results.csv").open()):
        if r["model"] == "M0a" and r["config_id"] not in seen:
            seen.add(r["config_id"])
            HELD.setdefault("V6", []).append(
                {"id": r["config_id"], "kind": "pg", "layers": int(r["layers"]), "q": int(r["vlm_tpcs"]), "mode": "fixed",
                 "te": float(r["te_meas"]), "tv": float(r["tv_meas"]), "tj": float(r["joint_meas"])})
    for aux, parts in AUX.items():
        HELD[aux] = HELD[parts[0]] + HELD[parts[1]]
    sp = PROTO["split"]
    check_manifest([c["id"] for c in HELD["V1"]], sp["V1_unseen_quota_pair"], "V1 pair")
    check_manifest([c["id"] for c in HELD["V2"]], [i for i in sp["V2_unseen_block_pair"] if ":fixed:" in i], "V2 pair")
    check_manifest([c["id"] for c in HELD["V3"]], sp["V3_unseen_granularity_pair"], "V3 pair")
    check_manifest([c["id"] for c in HELD["two_segment"]], sp["V4_split_return_two_segment"], "V4 two-segment")
    check_manifest([c["id"] for c in HELD["chain"]], sp["V4_whole_vlm_chain_aux"], "V4 chain")
    check_manifest([c["id"] for c in HELD["V6"]], [c["config_id"] for c in PROTO["V6_prospective_blind_configs"]], "V6")
    spec, meas = {}, {}
    for r in read("pair_k8_grid.csv"):
        if r["mode"] not in ("serial", "fixed") or r["block_id"] not in DEC_BLOCKS:
            continue
        b = r["block_id"]
        spec[b] = (KIND[b], LAYERS[b])
        meas[(b, "serial" if r["mode"] == "serial" else int(r["vlm_tpcs"]))] = float(r["joint_p50"])
    for b in DEC_BLOCKS:                                  # only a block whose eight candidates are all measured
        if (b, "serial") in meas and all((b, q) in meas for q in range(1, 8)):
            DEC_SPEC[b] = spec[b]
            DEC_MEAS.update({(b, e): meas[(b, e)] for e in ["serial"] + list(range(1, 8))})


def load_real_time():
    """The real time of a calibration window from the 2026-12-13 driver log. A window's command wall time minus the GPU time of
    the cells it measured (timed + warm-up iterations x the median) is its fixed part: imports, model load (10.4 s recorded),
    graph capture, the witness checks, the clock restore."""
    lines = (GRID / "driver.log").read_text().splitlines()

    def stamp(needle):
        for x in lines:
            if needle in x:
                return datetime.datetime.strptime(x[x.index("2026-12-13 "):][:19], "%Y-%m-%d %H:%M:%S")
        raise SystemExit(f"driver.log has no line with '{needle}'")

    solo_rows = [r for r in read("solo_observations.csv") if r["source_batch"] == "20261213-pair-grid/quota-alones"]
    pair_rows = [r for r in read("pair_k8_grid.csv") if r["source_batch"] == "20261213-pair-grid"]
    gpu_solo = sum((int(r["n"]) + WARMUP["solo"]) * float(r["solo_ms_p50"]) for r in solo_rows) / 1000.0
    wall_solo = (stamp("quota-alones: exit 0 at") - stamp("before quota-alones, attempt 1:")).total_seconds()
    windows = (("pair-a", "before pair-a, attempt 1:", "pair-a: exit 0 at", ("siglip", "pg0", "pg1", "pg2")),
               ("pair-b", "before pair-b, attempt 1:", "pair-b: exit 0 at", ("pg3", "pg4", "pg5", "pg6")))
    per_window = []
    for name, a, b, blocks in windows:
        rows = [r for r in pair_rows if r["block_id"] in blocks]
        gpu = sum((int(r["n"]) + WARMUP["pair"]) * float(r["joint_p50"]) for r in rows) / 1000.0
        wall = (stamp(b) - stamp(a)).total_seconds()
        per_window.append({"window": name, "cells": len(rows), "wall_s": wall, "gpu_s": gpu, "fixed_s": wall - gpu})
    FIXED.update({"solo": wall_solo - gpu_solo, "pair": mean([w["fixed_s"] for w in per_window]),
                  "wall_solo": wall_solo, "cells_solo": len(solo_rows), "gpu_solo": gpu_solo, "pair_windows": per_window})


def unit_costs():
    """{(workload, quota): (n, timed GPU s, real s with the warm-up)} for the solo rows and for the pair cells."""
    s = {(r["w"], r["q"]): (r["n"], r["n"] * r["t"] / 1000.0, (r["n"] + WARMUP["solo"]) * r["t"] / 1000.0) for r in SOLO if r["role"] == "train"}
    p = {(c["block"], c["q"]): (c["n"], c["n"] * c["tj"] / 1000.0, (c["n"] + WARMUP["pair"]) * c["tj"] / 1000.0) for c in PAIR}
    return s, p


# ---------------------------------------------------------------------------------------------- configurations

def subsets(items, lo, hi):
    return [tuple(c) for k in range(lo, hi + 1) for c in itertools.combinations(items, k)]


def block_family():
    """The user's list: one 2-layer block, one 3-layer block, one of each, the full set."""
    return ([(b,) for b in L2] + [(b,) for b in L3] + [tuple(sorted((a, b), key=PG.index)) for a in L2 for b in L3] + [tuple(PG)])


def block_category(B):
    if len(B) == 5:
        return "full"
    return "one of each" if len(B) == 2 else ("one 2-layer" if B[0] in L2 else "one 3-layer")


def key(S, P, B):
    return "S" + "".join(map(str, S)) + "|P" + "".join(map(str, P)) + "|B" + "".join(b[2] for b in B)


def enumerate_configs():
    fam, full_p, full_b = block_family(), tuple(Q_PAIR), tuple(PG)
    joint = [(S, P, B) for S in subsets(Q_SOLO, 3, 6) for P in subsets([q for q in Q_PAIR if q in S], 2, 5) for B in fam]
    legal = {key(*c) for c in joint}
    by = {}
    for tag, cfgs in (("E3", [(S, full_p, full_b) for S in subsets(Q_SOLO, 3, 6)]),
                      ("E4", [(FULL[0], P, full_b) for P in subsets(Q_PAIR, 1, 5)]),
                      ("E5", [(FULL[0], full_p, B) for B in fam]), ("J", joint)):
        for c in cfgs:
            by.setdefault(key(*c), {"key": key(*c), "S": c[0], "P": c[1], "B": c[2], "tags": []})["tags"].append(tag)
    for c in by.values():
        c["legal"] = c["key"] in legal
    return list(by.values()), len(joint)


def cost(S, P, B, sc, pc):
    units = gpu = real = 0.0
    for w in ["expert", "siglip"] + list(B):
        for q in S:
            units, gpu, real = units + 1, gpu + sc[(w, q)][1], real + sc[(w, q)][2]
    for b in ["siglip"] + list(B):
        for q in P:
            units, gpu, real = units + 1, gpu + pc[(b, q)][1], real + pc[(b, q)][2]
    return {"units": units, "gpu_s": gpu, "real_s": real + FIXED["solo"] + FIXED["pair"]}


AXES = [("units", "measurement units"), ("gpu_s", "estimated GPU seconds"), ("real_s", "real end-to-end seconds (estimate)")]


def bin_index(axis, value, full_cost):
    """The bin of a cost on an axis: the unit bins for units; six equal-width bins over [0, the full calibration] otherwise."""
    if axis == "units":
        return bin_of(value)
    return min(int(6.0 * value / full_cost[axis]), 5)


def axis_bins(axis, full_cost):
    if axis == "units":
        return BINS
    w = full_cost[axis] / 6.0
    return [(w * i, w * (i + 1)) for i in range(6)]


def bin_of(units):
    return next(i for i, (lo, hi) in enumerate(BINS) if lo <= units <= hi)


# ---------------------------------------------------------------------------------------------- fitting

def cond2(xs):
    """The condition number of the 2 x 2 normal matrix of two features."""
    a = sum(x[0] * x[0] for x in xs)
    b = sum(x[0] * x[1] for x in xs)
    d = sum(x[1] * x[1] for x in xs)
    tr, det = a + d, a * d - b * b
    if det <= 0 or tr <= 0:
        return float("inf")
    s = math.sqrt(max(tr * tr - 4 * det, 0.0))
    return (tr + s) / (tr - s) if (tr - s) / 2 > 0 else float("inf")


def inversion_flags(cells):
    """How many of the configuration's pair cells hit the inversion's floor (progress 0.05) or its clamp (a slowdown below 1)."""
    floor = clamp = 0
    for c in cells:
        if c["tv"] <= c["te"]:                             # the VLM ended first
            s_v, x = c["tv"] / c["wv"], 1.0 - (c["te"] - c["we"]) / c["tv"]
            clamp += s_v < 1.0
        else:                                              # the Expert ended first
            s_e, x = c["te"] / c["we"], 1.0 - (c["tv"] - c["wv"]) / c["te"]
            clamp += s_e < 1.0
        floor += x <= 0.05
        clamp += x > 0.05 and 1.0 / x < 1.0
    return floor, clamp


def fit_config(cfg):
    """Everything a configuration yields from its own calibration rows."""
    S, P, B = cfg["S"], cfg["P"], cfg["B"]
    info = {"S": S, "P": P, "B": B, "solo_ok": False, "a2": {}, "a2_flag": "", "models": {}, "ident": {}}
    pts = {cls: [] for cls in CLASSES}
    for r in SOLO:
        if r["role"] == "train" and r["q"] in S and (r["cls"] != "pg" or r["w"] in B):
            pts[r["cls"]].append((r["q"], r["unit"]))
    curves, bad = {}, []
    for cls in CLASSES:
        try:
            c = pm.fit_solo(cls, "A2", pts[cls])
        except ValueError:
            bad.append(f"{cls}: singular")
            continue
        curves[cls] = c
        info["a2"][cls] = list(c.params)
        if not c.ok():                                     # positive and monotone non-increasing on [1, 8]: Step 1's criterion
            bad.append(f"{cls}: not positive or not monotone non-increasing on [1, 8]")
    info["a2_flag"] = "; ".join(bad)
    if bad:
        return info
    solo = pm.SoloModel(curves)
    info["solo"], info["solo_ok"] = solo, True
    cells = []
    for b in ["siglip"] + list(B):
        for q in P:
            c = next(x for x in PAIR if x["block"] == b and x["q"] == q)
            cells.append({"id": f"{b}:q{q}", "block": b, "kind": KIND[b], "layers": LAYERS[b], "q": q,
                          "wv": solo.w_vlm(KIND[b], LAYERS[b], q), "we": solo.w_expert(8 - q), "te": c["te"], "tv": c["tv"], "tj": c["tj"]})
    floor, clamp = inversion_flags(cells)
    for fam in FAMS:
        if len(P) < MIN_P[fam]:
            info["ident"][fam] = {"fittable": False, "why": f"non-identifiable: {len(P)} pair quota(s), the model needs {MIN_P[fam]}"}
            continue
        try:
            model = {"tab": lambda: pm.fit_tab(cells, list(P)), "lin": lambda: pm.fit_lin(cells, list(P), solo),
                    "abs": lambda: pm.fit_abs(cells, list(P), solo)}[fam]()
        except ValueError as e:
            info["ident"][fam] = {"fittable": False, "why": f"singular normal equations ({e})"}
            continue
        d = {"fittable": True, "floor_hits": floor, "clamps": clamp, "cond": None, "pred_clamp": None, "why": ""}
        if fam != "tab":
            vals = pm.pooled(cells, list(P))
            conds, pclamp = [], 0
            for kind in pm.KINDS:
                ks = sorted(q for (k, q) in vals if k == kind)
                uv = {q: solo.u_vlm(kind, q) for q in ks}
                ue = {q: solo.u_expert(8 - q) for q in ks}
                conds.append(cond2([(ue[q], uv[q] * ue[q]) for q in ks]))
                if fam == "lin":
                    conds.append(cond2([(uv[q], uv[q] * ue[q]) for q in ks]))
                for q in range(1, 8):                      # a prediction clamped at a slowdown of 1
                    u_v, u_e = solo.u_vlm(kind, q), solo.u_expert(8 - q)
                    pclamp += (1.0 + model["p"][kind][0] * u_e + model["p"][kind][1] * u_v * u_e) < 1.0
                    if fam == "lin":
                        pclamp += (1.0 + model["p"][kind][2] * u_v + model["p"][kind][3] * u_v * u_e) < 1.0
            d["cond"], d["pred_clamp"] = max(conds), pclamp
            if d["cond"] > COND_LIMIT:
                d["why"] = "ill-conditioned"
        info["models"][fam] = model
        info["ident"][fam] = d
    return info


def internal(info):
    """The training rows the configuration leaves out — the only score the candidate selection may use."""
    out = {"solo": {}, "pair": {}, "n_left": 0, "score": None}
    if not info["solo_ok"]:
        return out
    S, P, B, solo = info["S"], info["P"], info["B"], info["solo"]
    for cls in CLASSES:
        rows = [r for r in SOLO if r["role"] == "train" and r["cls"] == cls and not (r["q"] in S and (cls != "pg" or r["w"] in B))]
        if rows:
            out["solo"][cls] = stats([solo.curves[cls].t(r["q"]) for r in rows], [r["unit"] for r in rows])
    left = [c for c in PAIR if not (c["q"] in P and (c["block"] == "siglip" or c["block"] in B))]
    out["n_left"] = len(left)
    for fam, model in info["models"].items():
        preds = []
        for c in left:
            r = pm.simulate(model, [(c["kind"], c["layers"])], c["q"], solo)
            preds.append({"te": r["te"], "tv": r["tv"], "tj": r["joint"], "c": c})
        if preds:
            out["pair"][fam] = level_stats(preds)
    if all(f in out["pair"] for f in FAMS):
        out["score"] = mean([out["pair"][f]["tj"]["mape"] for f in FAMS])
    return out


def cfg_record(cfg, sc, pc):
    """Fit a configuration, cost it, score it internally: everything the fit phase knows about it."""
    cfg["info"] = fit_config(cfg)
    cfg["cost"] = cost(cfg["S"], cfg["P"], cfg["B"], sc, pc)
    cfg["int"] = internal(cfg["info"])
    return cfg


# ---------------------------------------------------------------------------------------------- evaluation

def segments(c):
    s = c.get("split", "")
    if s.startswith("siglip+"):
        return [("sig", 1)] + [("pg", int(x)) for x in s.split("+", 1)[1].split(",")]
    return [("pg", int(x)) for x in s.split("+")] if "+" in s else [(c["kind"], c["layers"])]


def level_stats(preds):
    """preds: dicts with te, tv, tj (predicted) and the cell c."""
    st = {}
    for t in ("te", "tv", "tj"):
        st[t] = stats([p[t] for p in preds], [p["c"][t] for p in preds])
    st["last_ok"] = sum(("E" if p["te"] >= p["tv"] else "V") == ("E" if p["c"]["te"] >= p["c"]["tv"] else "V") for p in preds)
    st["n"] = len(preds)
    st["trigger_ok"] = sum((p["front"] > p["te"]) == (p["c"]["dt"] > 0) for p in preds) if preds and preds[0]["c"].get("dt") is not None else None
    st["returned_ok"] = sum(p["returned"] == p["c"]["returned"] for p in preds) if preds and "returned" in preds[0]["c"] else None
    return st


def decide(model, solo):
    """plan_selector's rule (fit_and_validate.select_entry, margin 1.0 ms) on the predicted and on the measured joints of the
    blocks whose eight candidates are all measured. Regret is in measured ms: the chosen execution's measured time less the best
    measured time of the scheme's candidates."""
    rows = []
    for b, (kind, layers) in DEC_SPEC.items():
        serial = solo.w_expert(8) + solo.w_vlm(kind, layers, 8)
        co = {q: pm.predict_pair(model, kind, layers, q, solo)[2] for q in range(1, 8)}
        mser, mco = DEC_MEAS[(b, "serial")], {q: DEC_MEAS[(b, q)] for q in range(1, 8)}

        def mval(e):                                       # a measured joint: the serial cell or a co-run cell
            return mser if e == "serial" else mco[e]

        row = {"block": b, "best_q_pred": min(co, key=lambda q: (co[q], q)), "best_q_meas": min(mco, key=lambda q: (mco[q], q))}
        for sch, cands in SCHEMES.items():
            ch, chm = fv.select_entry(serial, co, cands), fv.select_entry(mser, mco, cands)
            row[sch] = {"choice": ch, "choice_meas": chm, "agree": ch == chm, "regret": mval(ch) - min(mval(e) for e in cands)}
        rows.append(row)
    agg = {"n": len(rows), "best_hits": sum(r["best_q_pred"] == r["best_q_meas"] for r in rows)}
    for sch in SCHEMES:
        agg[sch] = {"agree": sum(r[sch]["agree"] for r in rows), "regret_sum": sum(r[sch]["regret"] for r in rows),
                    "regret_max": max(r[sch]["regret"] for r in rows)}
    return agg, rows


def evaluate(info):
    """Held-out and decision metrics of one fitted configuration: solo per level and class; per model per level; the decisions."""
    solo = info["solo"]
    ev = {"solo": {}, "pair": {}, "cells": {}, "dec": {}}
    for lev, _ in SOLO_LEVELS:
        for cls in CLASSES:
            rows = [r for r in SOLO if r["role"] == lev and r["cls"] == cls]
            if rows:
                ev["solo"][lev, cls] = stats([solo.curves[cls].t(r["q"]) for r in rows], [r["unit"] for r in rows])
    for fam, model in info["models"].items():
        cells = {}
        for lev in LEV:
            cells[lev] = []
            for c in HELD[lev]:
                r = pm.simulate(model, segments(c), c["q"], solo, mode=c["mode"])
                cells[lev].append({"te": r["te"], "tv": r["tv"], "tj": r["joint"], "front": r["front_end"], "returned": r["returned"], "c": c})
            ev["pair"][fam, lev] = level_stats(cells[lev])
        for aux, parts in AUX.items():
            ev["pair"][fam, aux] = level_stats(cells[parts[0]] + cells[parts[1]])
        ev["cells"][fam] = cells
        ev["dec"][fam] = decide(model, solo)
    return ev


def reference_check(ev):
    """The full configuration's held-out numbers are the frozen report's and its decisions the frozen ones."""
    worst = 0.0
    for fam in FAMS:
        for lev, want in FROZEN[fam].items():
            got = ev["pair"][fam, lev]["tj"]["mape"]
            worst = max(worst, abs(got - want))
            if abs(got - want) > 0.006:
                raise SystemExit(f"the full configuration, {fam}, {lev}: joint MAPE {got:.4f}; the frozen report has {want}")
        d = ev["dec"][fam][0]
        if (d["best_hits"], d["SEL-2"]["agree"], d["SEL-2"]["regret_sum"]) != (8, 8, 0.0) or abs(d["SEL-1"]["regret_sum"] - FROZEN_SEL1_REGRET) > 0.02:
            raise SystemExit(f"the full configuration, {fam}: decisions {d} differ from the frozen report's")
    return worst


# ---------------------------------------------------------------------------------------------- phase: protocol

def phase_protocol(reason):
    load_protocol()
    load_train()
    load_real_time()
    configs, n_joint = enumerate_configs()
    sc, pc = unit_costs()
    OUT.mkdir(exist_ok=True)
    frozen = {
        "protocol_version": "2026-12-15-step3-v1",
        "written": now(),
        "frozen_before_any_fit": True,
        "request": "The user's Step 3 of 2026-12-15: 最小校准成本与模型泛化能力研究 — offline only, no board run; Step 1 and Step 2 untouched; M1a-tab / M1a-lin / M1a-abs compared and no final model designated; the solo quota subsets (3-6 of 6), the pair quota subsets (31), the sub-block subsets, a joint selection by internal validation; the unchanged held-out levels read retrospectively; MAPE / MAE / max underestimation / finish order / return trigger / best-quota hit / Regret; distributions per calibration size; three cost axes; figures; the protocol frozen first.",
        "inputs_unchanged": {"dataset": dict(PROTO["dataset_sha256"]), "perf_models.py": sha256(PM_DIR / "perf_models.py"),
                             "fit_and_validate.py": sha256(PM_DIR / "fit_and_validate.py"), "model_params.json": sha256(PM_DIR / "out/model_params.json"),
                             "PROTOCOL_FROZEN.json of Step 1": PROTO_SHA, "20261213-pair-grid/driver.log": sha256(GRID / "driver.log")},
        "script": {"calib.py": sha256(HERE / "calib.py")},
        "measurement_unit": {
            "solo": "one workload (the Expert job, SigLIP, or one PG block) alone at one quota: 20 timed iterations after 5 warm-ups (20261213-pair-grid/quota-alones)",
            "pair": "one sub-block beside one Expert job at one VLM quota: 30 timed iterations after 5 warm-ups (20261213-pair-grid)",
            "serial_and_dual_cells": "not used by the three models, not counted"},
        "cost_axes": {
            "units": "the solo rows + the pair cells of a configuration",
            "gpu_seconds": "the sum over its units of timed iterations x the measured median (n = 20 or 30): an estimate of GPU time",
            "real_end_to_end_seconds": {
                "formula": "fixed_solo + sum over the solo units of (20 + 5) x median  +  fixed_pair + sum over the pair units of (30 + 5) x median",
                "fixed_solo_s": round(FIXED["solo"], 2), "fixed_pair_s": round(FIXED["pair"], 2),
                "basis": ("the 2026-12-13 windows (results/20261213-pair-grid/driver.log): the solo command ran "
                          f"{FIXED['wall_solo']:.0f} s for {FIXED['cells_solo']} rows whose (20+5) x median sums to {FIXED['gpu_solo']:.1f} s; "
                          + "; ".join(f"the {w['window']} command {w['wall_s']:.0f} s for {w['cells']} cells whose (30+5) x median sums to {w['gpu_s']:.1f} s" for w in FIXED["pair_windows"])
                          + ". A command's wall time minus its cells' GPU time is the window's fixed part: imports, model load (10.4 s recorded in the summaries), "
                          "graph capture, the witness checks and the clock restore; the pair value is the mean of its two windows. An estimate: the per-cell host "
                          "overhead is lumped into the fixed part, and the waits for a quiet board of that day (55-165 s a window) are not in it."),
                "full_calibration": {"units": cost(*FULL, sc, pc)["units"], "gpu_s": round(cost(*FULL, sc, pc)["gpu_s"], 1),
                                     "real_s": round(cost(*FULL, sc, pc)["real_s"], 1)}}},
        "configuration": {
            "S": "a subset of the solo quotas {1,2,4,6,7,8}: the Expert, SigLIP and every calibrated PG block are measured alone at each",
            "P": "a subset of the pair quotas {1,2,4,6,7}: SigLIP and every calibrated PG block are paired at each",
            "B": "a subset of {pg0..pg4}; SigLIP is always calibrated",
            "block_family": "one 2-layer block (pg1, pg3), one 3-layer block (pg0, pg2, pg4), one of each (6), the full set: 12"},
        "experiments": {
            "E3_solo": "S of size 3..6 (42), P and B full",
            "E4_pair": "P non-empty (31), S and B full",
            "E5_blocks": "the 12 block sets, S and P full",
            "J_joint": {"definition": "S of size 3..6, P a subset of S x {1,2,4,6,7} with |P| >= 2, B of the block family", "count": n_joint,
                        "legal": "|S| >= 3 so that A2 is identified; P inside S so that every pair quota is also calibrated alone; |P| >= 2 so that lin and abs are identified"},
            "distinct_configurations": len(configs)},
        "fitting": {
            "stage_A": "A2 (a/q + b + c/q^2) per class by least squares on the configuration's own solo rows (PG pooled over its blocks, per layer)",
            "stage_B": "perf_models.fit_tab / fit_lin / fit_abs on the configuration's own pair cells, every model consuming its stage-A PREDICTED solo times; no parameter of the full-data fit is reused",
            "physical_plausibility": "a curve is plausible when positive and monotone non-increasing on q in [1, 8] (perf_models.SoloCurve.ok: Step 1's criterion); a configuration with an implausible curve is disqualified and counted as not fittable",
            "identifiability": {"tab": "one pair quota or more; flat beyond the measured quotas",
                                "lin and abs": "two pair quotas or more (two coefficients a kind); the condition number of the 2 x 2 normal matrix is reported and above 1e6 the fit is called ill-conditioned",
                                "inversion": "the number of the configuration's pair cells that hit the inversion's floor (progress 0.05) or its clamp (a slowdown below 1), and the number of (kind, quota) at which a prediction is clamped at a slowdown of 1"}},
        "internal_validation": {
            "definition": "the training rows the configuration leaves out: solo rows at the omitted quotas and of the omitted blocks; pair cells at the omitted quotas and of the omitted blocks. Predicted by the configuration's own fit.",
            "score": "the mean over the three models of the joint MAPE on the left-out pair cells; undefined when a model is not fittable or nothing is left out (the full configuration)"},
        "candidate_selection": {
            "bins": BINS,
            "rule": (f"in every bin of measurement units, the joint-legal configuration with the lowest internal score among those whose three models are "
                     f"fittable and that leave at least {MIN_INTERNAL_CELLS} pair cells out; ties go to fewer units. The full configuration is the reference beside them."),
            "held-out results are never used": True},
        "heldout_evaluation": {
            "levels": {k: v for k, v in LEVELS}, "solo_levels": {k: v for k, v in SOLO_LEVELS},
            "metrics": ("per level and model: MAPE, MAE, the largest underestimation and the bias of the joint, Expert and VLM times; the last finisher called right; "
                        "the return trigger (the Expert finished at the boundary) on the 13 two-segment cases; the return granted, on the return-mode cells"),
            "decisions": {"blocks": list(DEC_BLOCKS), "rule": "plan_selector's rule through fit_and_validate.select_entry, margin 1.0 ms",
                          "candidates": "serial and the seven co-run quotas — only the eight blocks whose candidates are all measured",
                          "metrics": "best-quota hit; agreement of the F / SEL-1 / SEL-2 choice with the measured rule's; Regret in measured ms"},
            "status": "retrospective: every level was opened on 2026-12-14; nothing is selected on them"},
        "statistics_per_size": ("over all legal combinations of a size: n, n without a prediction, the median, the 25th and 75th percentiles, the best and the worst; "
                                "sizes = |S| (E3), |P| (E4), the block set (E5), the unit bin (J); the joint configurations also by six equal-width bins of estimated "
                                "GPU seconds and of real end-to-end seconds over [0, the full calibration] — the three cost axes side by side"),
    }
    (HERE / "PROTOCOL_FROZEN.json").write_text(json.dumps(frozen, indent=1, ensure_ascii=False) + "\n")
    (HERE / "PROTOCOL_FROZEN.sha256").write_text(sha256(HERE / "PROTOCOL_FROZEN.json") + "  PROTOCOL_FROZEN.json\n")
    with (HERE / "PROTOCOL_RUNS.log").open("a") as f:
        f.write(f"{now()}  frozen  reason: {reason}  calib.py {frozen['script']['calib.py'][:16]}  PROTOCOL_FROZEN.json {sha256(HERE / 'PROTOCOL_FROZEN.json')[:16]}\n")
    print(f"protocol frozen: {len(configs)} distinct configurations ({n_joint} joint-legal); fixed overhead solo {FIXED['solo']:.1f} s, pair {FIXED['pair']:.1f} s; "
          f"full calibration {cost(*FULL, sc, pc)}; decision blocks named {len(DEC_BLOCKS)} (verified by the check phase)")


def check_script(frozen):
    if sha256(HERE / "calib.py") != frozen["script"]["calib.py"]:
        raise SystemExit("calib.py is not the script the protocol froze: freeze again (protocol phase) before going on")
    if sha256(HERE / "PROTOCOL_FROZEN.json") != (HERE / "PROTOCOL_FROZEN.sha256").read_text().split()[0]:
        raise SystemExit("PROTOCOL_FROZEN.json does not match its recorded hash")


# ---------------------------------------------------------------------------------------------- phase: fit

def full_checks(frozen_params):
    """The full configuration is Step 1: its curves, its models, its resubstitution on the 30 cells."""
    info = fit_config({"S": FULL[0], "P": FULL[1], "B": FULL[2]})
    for cls in CLASSES:
        if list(info["a2"][cls]) != frozen_params["stage_a"][cls]["params"]:
            raise SystemExit(f"the full configuration's A2 of {cls} is not the frozen stage A")
    for fam in FAMS:
        mine, want = pack(info["models"][fam]), frozen_params[FROZEN_NAME[fam]]
        if not all(same_json(mine.get(k), v) for k, v in want.items()):
            raise SystemExit(f"the full configuration's {fam} is not the frozen {FROZEN_NAME[fam]}")
        got = stats([pm.predict_pair(info["models"][fam], c["kind"], c["layers"], c["q"], info["solo"])[2] for c in PAIR], [c["tj"] for c in PAIR])["mape"]
        if abs(got - FROZEN_TRAIN_JOINT[fam]) > 0.006:
            raise SystemExit(f"the full configuration's {fam}: train resubstitution joint MAPE {got:.4f}; the frozen report has {FROZEN_TRAIN_JOINT[fam]}")
    return info


def internal_row(cfg):
    """One line of internal.csv."""
    info, c, it = cfg["info"], cfg["cost"], cfg["int"]
    r = {"key": cfg["key"], "tags": "+".join(cfg["tags"]), "legal": cfg["legal"], "S": "".join(map(str, cfg["S"])), "P": "".join(map(str, cfg["P"])),
         "B": ",".join(cfg["B"]), "nS": len(cfg["S"]), "nP": len(cfg["P"]), "nB": len(cfg["B"]), "block_category": block_category(cfg["B"]),
         "units": c["units"], "gpu_s": round(c["gpu_s"], 3), "real_s": round(c["real_s"], 2), "bin": bin_of(c["units"]),
         "solo_ok": info["solo_ok"], "a2_flag": info["a2_flag"], "a2_expert": " ".join(f"{x:.4f}" for x in info["a2"].get("expert", [])),
         "a2_sig": " ".join(f"{x:.4f}" for x in info["a2"].get("sig", [])), "a2_pg": " ".join(f"{x:.4f}" for x in info["a2"].get("pg", []))}
    for cls in CLASSES:
        s = it["solo"].get(cls)
        r.update({f"int_{cls}_n": s["n"] if s else 0, f"int_{cls}_mape": rnd(s["mape"]) if s else None, f"int_{cls}_max_under": rnd(s["max_under"], 3) if s else None})
    r["int_left"] = it["n_left"]
    for fam in FAMS:
        d = info["ident"].get(fam, {})
        r[f"fit_{fam}"] = "ok" if fam in info["models"] else "no"
        r[f"cond_{fam}"] = None if d.get("cond") is None else ("inf" if d["cond"] == float("inf") else round(d["cond"], 2))
        r[f"floor_{fam}"], r[f"clamp_{fam}"], r[f"pclamp_{fam}"], r[f"why_{fam}"] = d.get("floor_hits"), d.get("clamps"), d.get("pred_clamp"), d.get("why", "")
        s = it["pair"].get(fam)
        r[f"int_{fam}_mape"], r[f"int_{fam}_max_under"] = (rnd(s["tj"]["mape"]), rnd(s["tj"]["max_under"], 3)) if s else (None, None)
    r["internal_score"] = rnd(it["score"])
    return r


def phase_fit():
    load_protocol()
    frozen = json.loads((HERE / "PROTOCOL_FROZEN.json").read_text())
    check_script(frozen)
    load_train()
    load_real_time()
    full = {"key": key(*FULL), "S": FULL[0], "P": FULL[1], "B": FULL[2], "tags": [], "legal": True}
    full["info"] = full_checks(json.loads((PM_DIR / "out/model_params.json").read_text()))
    sc, pc = unit_costs()
    full["cost"], full["int"] = cost(*FULL, sc, pc), internal(full["info"])
    configs, _ = enumerate_configs()
    for cfg in configs:
        if cfg["key"] == full["key"]:
            cfg["info"], cfg["cost"], cfg["int"] = full["info"], full["cost"], full["int"]
        else:
            cfg_record(cfg, sc, pc)
    rows = [internal_row(c) for c in configs]
    # the candidates: by the internal score only
    cands = []
    for bi, (lo, hi) in enumerate(BINS):
        in_bin = [c for c in configs if c["legal"] and bin_of(c["cost"]["units"]) == bi]
        pool = [c for c in in_bin if c["int"]["score"] is not None and c["int"]["n_left"] >= MIN_INTERNAL_CELLS]
        if not pool:
            cands.append({"bin": bi, "units_from": lo, "units_to": hi, "n_in_bin": len(in_bin), "n_eligible": 0, "key": None})
            continue
        best = min(pool, key=lambda c: (c["int"]["score"], c["cost"]["units"], c["key"]))
        cands.append({"bin": bi, "units_from": lo, "units_to": hi, "n_in_bin": len(in_bin), "n_eligible": len(pool), "key": best["key"],
                      "S": list(best["S"]), "P": list(best["P"]), "B": list(best["B"]), "units": best["cost"]["units"],
                      "gpu_s": round(best["cost"]["gpu_s"], 2), "real_s": round(best["cost"]["real_s"], 1),
                      "internal_score": round(best["int"]["score"], 4), "n_left": best["int"]["n_left"]})
    OUT.mkdir(exist_ok=True)
    fields = list(rows[0])
    write_csv(OUT / "internal.csv", rows, fields)
    (OUT / "params.jsonl").write_text("".join(json.dumps({"key": c["key"], "a2": c["info"]["a2"], "models": {f: pack(m) for f, m in c["info"]["models"].items()}}) + "\n"
                                            for c in configs))
    (OUT / "candidates.json").write_text(json.dumps({"written": now(), "rule": frozen["candidate_selection"], "candidates": cands}, indent=1) + "\n")
    (OUT / "candidates.sha256").write_text(sha256(OUT / "candidates.json") + "  candidates.json\n")
    lines = [f"Step 3 — calibration cost and generalization: the fit on train_core (no held-out row opened)", f"written {now()} by calib.py fit",
             f"protocol: PROTOCOL_FROZEN.json sha256 {sha256(HERE / 'PROTOCOL_FROZEN.json')}",
             f"candidates.json sha256 {sha256(OUT / 'candidates.json')}",
             f"checks: the full configuration is Step 1 (the three A2 curves, the three M1a models, train resubstitution joint MAPE {FROZEN_TRAIN_JOINT})",
             f"real time model: fixed solo {FIXED['solo']:.1f} s (wall {FIXED['wall_solo']:.0f} s), fixed pair {FIXED['pair']:.1f} s (walls "
             + ", ".join(f"{w['window']} {w['wall_s']:.0f} s" for w in FIXED['pair_windows']) + ")",
             "decision blocks: the held-out rows are not opened in the fit phase; the check phase verifies the eight", ""]
    by = {c["key"]: c for c in configs}
    nj = sum(c["legal"] for c in configs)
    lines += [f"1. The configurations: {len(configs)} distinct, {nj} joint-legal"]
    for tag in ("E3", "E4", "E5", "J"):
        cs = [c for c in configs if tag in c["tags"]]
        lines.append(f"   {tag}: {len(cs)}; stage A plausible {sum(c['info']['solo_ok'] for c in cs)}; fittable "
                     + " / ".join(f"{f} {sum(f in c['info']['models'] for c in cs)}" for f in FAMS)
                     + f"; all three fittable {sum(len(c['info']['models']) == 3 for c in cs)}; ill-conditioned "
                     + " / ".join(str(sum(c['info']['ident'].get(f, {}).get('why') == 'ill-conditioned' for c in cs)) for f in ("lin", "abs")))
    hdr = ["size", "n", "A2 out", "no pred.", "scored", "median", "P25", "P75", "best", "worst", "units mean", "min", "max"]

    def dist(name, cs):
        xs = [c["int"]["score"] for c in cs if c["int"]["score"] is not None]
        u = [c["cost"]["units"] for c in cs]
        if not cs:
            return [name, 0, 0, 0, 0] + ["—"] * 8
        return ([name, len(cs), sum(not c["info"]["solo_ok"] for c in cs), sum(len(c["info"]["models"]) < 3 for c in cs), len(xs)]
                + [fmt(quantile(xs, p), 3) for p in (0.5, 0.25, 0.75)]
                + [fmt(min(xs), 3) if xs else "—", fmt(max(xs), 3) if xs else "—", fmt(mean(u), 1), fmt(min(u), 0), fmt(max(u), 0)])

    lines += ["", "2. The joint-legal configurations by unit bin — the internal score over all legal combinations",
              "   (n; stage A disqualified; without all three models; with an internal score; median, P25, P75, best, worst; units)",
              table(hdr, [dist(f"{lo}-{hi}", [c for c in configs if c["legal"] and bin_of(c['cost']['units']) == bi]) for bi, (lo, hi) in enumerate(BINS)], 1)]
    lines += ["", "3. E3 by |S| — nothing of the pair set is left out (P full), so there is no internal pair score; the check is the A2 curve",
              "   on the omitted training quotas (the next table); the three models are refitted on all 30 pair cells with these curves",
              table(["|S|", "n", "A2 out", "all three fittable", "units"],
                    [[f"|S| {n}", len(cs), sum(not c["info"]["solo_ok"] for c in cs), sum(len(c["info"]["models"]) == 3 for c in cs),
                      fmt(mean([c["cost"]["units"] for c in cs]), 0)]
                     for n in (3, 4, 5, 6) for cs in [[c for c in configs if "E3" in c["tags"] and len(c["S"]) == n]]], 1)]
    rows = []
    for cls in CLASSES:
        for n in (3, 4, 5, 6):
            xs = [c["int"]["solo"].get(cls) for c in configs if "E3" in c["tags"] and len(c["S"]) == n]
            xs = [x["mape"] for x in xs if x]
            mu = [c["int"]["solo"].get(cls) for c in configs if "E3" in c["tags"] and len(c["S"]) == n]
            mu = [x["max_under"] for x in mu if x]
            rows.append([cls, f"|S| {n}", len(xs), fmt(quantile(xs, 0.5), 2), fmt(quantile(xs, 0.25), 2), fmt(quantile(xs, 0.75), 2), fmt(min(xs), 2) if xs else "—",
                         fmt(max(xs), 2) if xs else "—", fmt(max(mu), 2) if mu else "—"])
    lines += ["", "   the A2 curves on the omitted training quotas, per class: n, MAPE % median, P25, P75, best, worst; the largest underestimation (ms per unit) at its worst",
              table(["class", "|S|", "n", "median", "P25", "P75", "best", "worst", "max under"], rows, 2)]
    rows = []
    for k, n in ((3, 3), (4, 4), (5, 5), (6, 6)):
        cs = [c for c in configs if "E3" in c["tags"] and len(c["S"]) == n]
        for c in cs:
            if not c["info"]["solo_ok"]:
                rows.append([f"|S| {n}", len(cs), "".join(map(str, c["S"])), c["info"]["a2_flag"]])
    lines += ["", "   the configurations whose A2 is not plausible:",
              table(["|S|", "n", "S", "why"], rows, 1)]
    lines += ["", "4. E4 by |P| — identifiability and the internal score",
              table(["|P|", "n", "tab", "lin", "abs", "cond lin max", "cond abs max", "floor hits", "clamps", "pred clamps", "scored", "median", "best", "worst"],
                    [[f"|P| {n}", len(cs), sum("tab" in c["info"]["models"] for c in cs), sum("lin" in c["info"]["models"] for c in cs),
                      sum("abs" in c["info"]["models"] for c in cs),
                      fmt(max((c["info"]["ident"].get("lin", {}).get("cond") or 0) for c in cs), 1), fmt(max((c["info"]["ident"].get("abs", {}).get("cond") or 0) for c in cs), 1),
                      sum(next((c["info"]["ident"].get(f, {}).get("floor_hits", 0) for f in FAMS if c["info"]["ident"].get(f, {}).get("floor_hits") is not None), 0) for c in cs),
                      sum(next((c["info"]["ident"].get(f, {}).get("clamps", 0) for f in FAMS if c["info"]["ident"].get(f, {}).get("clamps") is not None), 0) for c in cs),
                      sum(c["info"]["ident"].get(f, {}).get("pred_clamp") or 0 for c in cs for f in FAMS)]
                     + dist("", cs)[4:6] + [dist("", cs)[8], dist("", cs)[9]]
                    for n, cs in ((n, [c for c in configs if "E4" in c["tags"] and len(c["P"]) == n]) for n in range(1, 6))], 1)]
    rows = []
    for c in configs:
        if "E4" in c["tags"]:
            d = c["info"]["ident"]
            g = lambda fam, k: d.get(fam, {}).get(k)  # noqa: E731
            first = lambda k: next((g(f, k) for f in FAMS if g(f, k) is not None), None)  # noqa: E731
            rows.append(["".join(map(str, c["P"]))] + [("ok" if f in c["info"]["models"] else "no") for f in FAMS]
                        + [fmt(g("lin", "cond"), 0), fmt(g("abs", "cond"), 0), fmt(g("lin", "pred_clamp"), 0), fmt(g("abs", "pred_clamp"), 0),
                           fmt(first("floor_hits"), 0), fmt(first("clamps"), 0), c["cost"]["units"], round(c["cost"]["gpu_s"], 1), round(c["cost"]["real_s"], 1),
                           c["int"]["n_left"]]
                        + [fmt((c["int"]["pair"].get(f) or {}).get("tj", {}).get("mape"), 3) for f in FAMS] + [fmt(c["int"]["score"], 3)])
    lines += ["", "   E4 subset by subset: the fits; the condition number (the largest of the normal matrices); the (kind, quota) pairs at which",
              "   a prediction is clamped at a slowdown of 1; the pair cells that hit the inversion's floor or its clamp; units, GPU s, real s;",
              "   the pair cells left out; their joint MAPE per model and the internal score",
              table(["P", "tab", "lin", "abs", "cond lin", "cond abs", "clamp lin", "clamp abs", "floor", "clamps", "units", "GPU s", "real s", "left",
                     "int tab", "int lin", "int abs", "score"], rows, 1)]
    lines += ["", "5. E5 — the block sets: the internal score and what is left out"]
    rows = []
    for c in configs:
        if "E5" in c["tags"]:
            rows.append([",".join(c["B"]), block_category(c["B"]), c["cost"]["units"], c["int"]["n_left"],
                         fmt(c["int"]["solo"].get("pg") and c["int"]["solo"]["pg"]["mape"]), fmt(c["int"]["score"], 3),
                         fmt(c["int"]["solo"].get("pg") and c["int"]["solo"]["pg"]["max_under"], 2)])
    lines += [table(["B", "category", "units", "pair cells left", "PG solo left: MAPE", "internal score", "PG solo max under"], rows, 2)]
    lines += ["", "6. The candidates chosen by the internal score, and the full configuration"]
    rows = [[c["bin"], f"{c['units_from']}-{c['units_to']}", c["n_in_bin"], c["n_eligible"], c["key"] or "—", c.get("units", "—"), c.get("gpu_s", "—"), c.get("real_s", "—"),
             c.get("internal_score", "—"), c.get("n_left", "—")] for c in cands]
    rows.append(["ref", "72", 1, 1, full["key"], full["cost"]["units"], round(full["cost"]["gpu_s"], 2), round(full["cost"]["real_s"], 1), "— (nothing left out)", 0])
    lines += [table(["bin", "units", "in bin", "eligible", "configuration", "units", "GPU s", "real s", "internal score", "left-out cells"], rows, 1)]
    (OUT / "fit_report.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


# ---------------------------------------------------------------------------------------------- phase: check / rehearse

def phase_check():
    """The rehearsal of the loaders: measured values only, no prediction."""
    load_protocol()
    load_train()
    frozen = json.loads((PM_DIR / "out/validation/records.json").read_text())
    meas = {r["id"]: (r["te"], r["tv"], r.get("tj", r.get("joint"))) for k in ("pair", "v4") for r in frozen[k] if r["model"] == "M1a-abs"}
    v6 = {r["config_id"]: (float(r["te_meas"]), float(r["tv_meas"]), float(r["joint_meas"]))
          for r in csv.DictReader((PM_DIR / "out/v6/v6_results.csv").open()) if r["model"] == "M0a"}
    load_heldout()
    bad = 0
    for lev in LEV:
        for c in HELD[lev]:
            want = v6.get(c["id"]) or meas.get(c["id"])
            if want is None or max(abs(a - b) for a, b in zip(want, (c["te"], c["tv"], c["tj"]))) > 1e-9:
                bad += 1
    dec = {r["block"]: r for r in frozen["dec"] if r["model"] == "measured"}
    bad_dec = 0
    for b, r in dec.items():
        entries = ["serial"] + list(range(1, 8))
        if b not in DEC_SPEC or any(abs(DEC_MEAS[(b, e)] - r["serial" if e == "serial" else f"q{e}"]) > 1e-6 for e in entries):
            bad_dec += 1
    print("levels: " + "; ".join(f"{lev} {len(HELD[lev])}" for lev in LEV))
    print(f"measured values against the frozen records: {sum(len(HELD[l]) for l in LEV)} cells, {bad} differ")
    print(f"decision blocks with all eight candidates measured: {len(DEC_SPEC)} of {len(DEC_BLOCKS)}: {list(DEC_SPEC)}; against the frozen 'measured' decision rows: {bad_dec} differ")
    if bad or bad_dec or len(DEC_SPEC) != 8:
        raise SystemExit("check failed")


def phase_rehearse():
    """The whole held-out code path on the full configuration only, whose held-out numbers are public: the frozen report's.
    The writer runs on it into a scratch directory that is removed."""
    load_protocol()
    load_train()
    load_real_time()
    load_heldout()
    info = full_checks(json.loads((PM_DIR / "out/model_params.json").read_text()))
    ev = evaluate(info)
    worst = reference_check(ev)
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="calib_rehearse_"))
    try:
        with gzip.open(tmp / "cells.csv.gz", "wt", newline="") as gz:
            gw = csv.writer(gz)
            gw.writerow(CELL_FIELDS)
            out = rows_for(key(*FULL), info, ev, True, gw)
        write_csv(tmp / "summary.csv", out[0], SUMMARY_FIELDS + sorted({c for r in out[0] for c in r} - set(SUMMARY_FIELDS)))
        write_csv(tmp / "decisions.csv", out[1], DEC_FIELDS)
        write_csv(tmp / "solo.csv", out[2], SOLO_FIELDS)
        write_csv(tmp / "decision_blocks.csv", out[3], BLOCK_FIELDS)
        n = [len(x) for x in out]
    finally:
        shutil.rmtree(tmp)
    print(f"rehearsal on the full configuration only: the frozen report's held-out numbers and decisions reproduced (largest difference {worst:.4f} pp); "
          f"levels {[(lev, len(HELD[lev])) for lev in LEV]}; solo levels {[(l, len([r for r in SOLO if r['role'] == l])) for l, _ in SOLO_LEVELS]}; "
          f"the writer on it: {n[0]} summary, {n[1]} decision, {n[2]} solo, {n[3]} decision-block rows (scratch, removed)")


# ---------------------------------------------------------------------------------------------- phase: heldout

CELL_FIELDS = ["key", "model", "level", "id", "te_pred", "tv_pred", "tj_pred", "te", "tv", "tj"]
SOLO_FIELDS = ["key", "level", "cls", "n", "mae", "mape", "max_under", "bias"]
SUMMARY_FIELDS = ["key", "model", "level", "n"] + [f"{t}_{k}" for t in ("te", "tv", "tj") for k in ("mape", "mae", "max_under", "bias")] + [
    "last_ok", "trigger_ok", "returned_ok"]
JM, JU = "tj_mape", "tj_max_under"                          # the joint time's columns of summary.csv
DEC_FIELDS = ["key", "model", "n", "best_hits"] + [f"{sch}_{k}" for sch in SCHEMES for k in ("agree", "regret_sum", "regret_max")]
BLOCK_FIELDS = ["key", "model", "block", "best_q_pred", "best_q_meas"] + [f"{sch}_{k}" for sch in SCHEMES for k in ("choice", "agree", "regret")]


def rows_for(k, info, ev, named, gw):
    """The records of one fitted configuration on the held-out levels: its cells into gw (the held-out pair levels), and its
    summary, decision and solo rows — the decision-block rows only for a candidate or the full configuration."""
    summary, decs, solo_rows, blocks = [], [], [], []
    for (lev, cls), st in ev["solo"].items():
        solo_rows.append({"key": k, "level": lev, "cls": cls, **{c: rnd(v) for c, v in st.items()}})
    for fam in info["models"]:
        for lev in LEV + list(AUX):
            st = ev["pair"][fam, lev]
            summary.append({"key": k, "model": fam, "level": lev, "n": st["n"],
                            **{f"{t}_{c}": rnd(st[t][c]) for t in ("te", "tv", "tj") for c in ("mape", "mae", "max_under", "bias")},
                            "last_ok": st["last_ok"], "trigger_ok": st["trigger_ok"], "returned_ok": st["returned_ok"]})
            if lev in LEV:
                for p in ev["cells"][fam][lev]:
                    c = p["c"]
                    gw.writerow([k, fam, lev, c["id"], f"{p['te']:.4f}", f"{p['tv']:.4f}", f"{p['tj']:.4f}", f"{c['te']:.4f}", f"{c['tv']:.4f}", f"{c['tj']:.4f}"])
        agg, rows = ev["dec"][fam]
        decs.append({"key": k, "model": fam, "n": agg["n"], "best_hits": agg["best_hits"],
                     **{f"{sch}_{c}": rnd(v, 4) for sch in SCHEMES for c, v in agg[sch].items()}})
        if named:
            blocks += [{"key": k, "model": fam, "block": r["block"], "best_q_pred": r["best_q_pred"], "best_q_meas": r["best_q_meas"],
                        **{f"{sch}_{c}": (rnd(v, 3) if c == "regret" else v) for sch in SCHEMES for c, v in r[sch].items()}} for r in rows]
    return summary, decs, solo_rows, blocks


def phase_heldout(again):
    load_protocol()
    frozen = json.loads((HERE / "PROTOCOL_FROZEN.json").read_text())
    check_script(frozen)
    if sha256(OUT / "candidates.json") != (OUT / "candidates.sha256").read_text().split()[0]:
        raise SystemExit("candidates.json does not match its recorded hash")
    hd = OUT / "heldout"
    log = hd / "RUNS.log"
    if log.exists() and not again:
        raise SystemExit('the held-out levels were read by this study already; another read needs --again "reason" (it is logged)')
    hd.mkdir(parents=True, exist_ok=True)
    with log.open("a") as f:
        f.write(f"{now()}  read started  reason: {again or 'the first read'}  calib.py {frozen['script']['calib.py'][:16]}  "
                f"protocol {sha256(HERE / 'PROTOCOL_FROZEN.json')[:16]}  candidates {sha256(OUT / 'candidates.json')[:16]}\n")
    load_train()
    load_real_time()
    load_heldout()
    configs, _ = enumerate_configs()
    full = {"key": key(*FULL), "S": FULL[0], "P": FULL[1], "B": FULL[2], "tags": [], "legal": True}
    full["info"] = full_checks(json.loads((PM_DIR / "out/model_params.json").read_text()))
    reference_check(evaluate(full["info"]))             # before any record is written
    cands = {c["key"] for c in json.loads((OUT / "candidates.json").read_text())["candidates"] if c["key"]}
    summary, decs, solo_rows, blocks, skipped = [], [], [], [], []
    with gzip.open(hd / "cells.csv.gz", "wt", newline="") as gz:
        gw = csv.writer(gz)
        gw.writerow(CELL_FIELDS)
        for cfg in configs:
            info = full["info"] if cfg["key"] == full["key"] else fit_config(cfg)
            if not info["solo_ok"]:
                skipped.append(cfg["key"])
                continue
            a, b, c, d = rows_for(cfg["key"], info, evaluate(info), cfg["key"] in cands or cfg["key"] == full["key"], gw)
            summary, decs, solo_rows, blocks = summary + a, decs + b, solo_rows + c, blocks + d
    extra = sorted({k for r in summary for k in r} - set(SUMMARY_FIELDS))
    write_csv(hd / "summary.csv", summary, SUMMARY_FIELDS + extra)
    write_csv(hd / "decisions.csv", decs, DEC_FIELDS)
    write_csv(hd / "solo.csv", solo_rows, SOLO_FIELDS)
    write_csv(hd / "decision_blocks.csv", blocks, BLOCK_FIELDS)
    (hd / "no_prediction.txt").write_text("".join(k + "\n" for k in skipped))
    with log.open("a") as f:
        f.write(f"{now()}  read finished  configurations {len(configs)} (stage A disqualified {len(skipped)})  the full configuration reproduces the frozen report  "
                f"summary rows {len(summary)}  summary.csv {sha256(hd / 'summary.csv')[:16]}  decisions.csv {sha256(hd / 'decisions.csv')[:16]}  "
                f"solo.csv {sha256(hd / 'solo.csv')[:16]}  cells.csv.gz {sha256(hd / 'cells.csv.gz')[:16]}\n")
    (hd / "MANIFEST.txt").write_text("sha256 of what this read used and wrote\n" + "\n".join(
        f"{p.relative_to(ROOT).as_posix()} {sha256(p)}" for p in (HERE / "calib.py", HERE / "PROTOCOL_FROZEN.json", OUT / "candidates.json", OUT / "internal.csv",
                                                                  PM_DIR / "perf_models.py", PM_DIR / "fit_and_validate.py", PM_DIR / "out/model_params.json",
                                                                  hd / "summary.csv", hd / "decisions.csv", hd / "solo.csv", hd / "decision_blocks.csv",
                                                                  hd / "cells.csv.gz")) + "\n")
    print(f"held-out read done: {len(configs)} configurations, {len(skipped)} without a prediction (stage A disqualified), {len(summary)} summary rows")


# ---------------------------------------------------------------------------------------------- phase: report

def phase_report():
    hd = OUT / "heldout"
    with (OUT / "internal.csv").open() as f:
        internal = {r["key"]: r for r in csv.DictReader(f)}
    with (hd / "summary.csv").open() as f:
        summary = list(csv.DictReader(f))
    with (hd / "decisions.csv").open() as f:
        decs = list(csv.DictReader(f))
    with (hd / "solo.csv").open() as f:
        solo = list(csv.DictReader(f))
    cands = [c for c in json.loads((OUT / "candidates.json").read_text())["candidates"] if c["key"]]
    for c in cands:
        c["S"], c["P"] = "".join(map(str, c["S"])), "".join(map(str, c["P"]))
    fk = key(*FULL)
    S = {(r["key"], r["model"], r["level"]): r for r in summary}
    D = {(r["key"], r["model"]): r for r in decs}
    SO = {(r["key"], r["level"], r["cls"]): r for r in solo}
    head = {}
    for k, fam in D:
        if (k, fam, "V1") in S:
            trig = S[k, fam, "2seg_fixed"]["trigger_ok"], S[k, fam, "2seg_return"]["trigger_ok"]
            head[k, fam] = {
                "single": mean([float(S[k, fam, lev][JM]) for lev in SINGLE]),
                "all": mean([float(S[k, fam, lev][JM]) for lev in LEV]),
                "max_under": max(float(S[k, fam, lev][JU]) for lev in LEV),
                "regret": float(D[k, fam]["SEL-2_regret_sum"]) / 8, "regret_max": float(D[k, fam]["SEL-2_regret_max"]),
                "best_hits": int(D[k, fam]["best_hits"]), "sel2": int(D[k, fam]["SEL-2_agree"]), "sel1": int(D[k, fam]["SEL-1_agree"]),
                "trigger": (int(trig[0]) + int(trig[1])) / 13}
    # configs.csv: one row a configuration, for the tables and the figures
    rows = []
    for k, r in internal.items():
        row = {c: r[c] for c in ("key", "tags", "legal", "S", "P", "B", "nS", "nP", "nB", "block_category", "units", "gpu_s", "real_s", "bin",
                                 "solo_ok", "a2_flag", "internal_score", "int_left")}
        row["candidate"] = k in {c["key"] for c in cands}
        row["full"] = r["S"] == "".join(map(str, FULL[0])) and r["P"] == "".join(map(str, FULL[1])) and r["B"] == ",".join(FULL[2])
        for fam in FAMS:
            row.update({f"{c}_{fam}": r.get(f"{c}_{fam}", "") for c in ("fit", "cond", "floor", "clamp", "pclamp", "why", "int_mape")})
            h = head.get((k, fam))
            if h:
                row.update({f"{fam}_{m}": rnd(h[m]) for m in h})
                row.update({f"{fam}_{lev}": S[k, fam, lev][JM] for lev in LEV})
        rows.append(row)
    first = ["key", "tags", "legal", "full", "candidate", "S", "P", "B", "nS", "nP", "nB", "block_category", "units", "gpu_s", "real_s", "bin"]
    fields = first + sorted({c for r in rows for c in r} - set(first))
    write_csv(hd / "configs.csv", rows, fields)

    def hg(k, fam, m):
        return head[k, fam][m] if (k, fam) in head else None

    def num(r, c):
        return None if r[c] in ("", "None") else float(r[c])

    def dist(xs):
        xs = [x for x in xs if x is not None]
        return [len(xs), fmt(quantile(xs, 0.5)), fmt(quantile(xs, 0.25)), fmt(quantile(xs, 0.75)), fmt(min(xs)) if xs else "—", fmt(max(xs)) if xs else "—"]

    L = ["Step 3 — calibration cost and generalization on the held-out levels (retrospective)", f"written {now()} by calib.py report (from the records; no held-out file opened)",
         f"records: summary.csv {sha256(hd / 'summary.csv')[:16]}…, decisions.csv {sha256(hd / 'decisions.csv')[:16]}…, solo.csv {sha256(hd / 'solo.csv')[:16]}…", "",
         "Every held-out number here is retrospective: the levels were opened on 2026-12-14, and nothing was selected on them — the candidates were chosen",
         "by the internal score (the training rows a configuration leaves out) before the read. Joint MAPE in %; regret and the largest underestimation in ms.",
         "'single' = the mean joint MAPE over V1, V2, V3, V6 (for reading; the frozen evaluation never pools).", ""]
    # 1. candidates
    full_row = {"bin": "ref", "key": fk, "S": "".join(map(str, FULL[0])), "P": "".join(map(str, FULL[1]))}
    L += ["1. The candidates (the lowest internal score in each unit bin) and the full configuration",
          "   joint MAPE % per level (V1 12 cells, V2 14, V3 8, V6 5, 2seg fixed 7, 2seg return 6, chain fixed 7, chain return 7); 'single' = the mean over V1-V3 and V6;",
          "   regret = SEL-2's mean per block in measured ms; last = the last finisher called right, of 66 cells; trigger = the return trigger called right, of 13;",
          "   ret = the return granted called right, of the 13 return-mode cells"]
    for fam in FAMS:
        rows = []
        for c in cands + [full_row]:
            k = c["key"]
            lv = [S[k, fam, lev] for lev in LEV]
            rows.append([c["bin"], f"S{c['S']} P{c['P']}", internal[k]["units"], internal[k]["gpu_s"], internal[k]["real_s"], internal[k]["internal_score"]]
                        + [r[JM] for r in lv]
                        + [fmt(hg(k, fam, "single")), fmt(hg(k, fam, "regret")), fmt(hg(k, fam, "regret_max")), fmt(hg(k, fam, "max_under")),
                           f"{hg(k, fam, 'best_hits')}/8", f"{hg(k, fam, 'sel2')}/8", f"{hg(k, fam, 'sel1')}/8",
                           f"{sum(int(r['last_ok']) for r in lv)}/66", f"{hg(k, fam, 'trigger') * 13:.0f}/13", f"{sum(int(S[k, fam, lev]['returned_ok'] or 0) for lev in ('2seg_return', 'chain_return'))}/13"])
        L += ["", f"   {FROZEN_NAME[fam]}",
              table(["bin", "S P", "units", "GPU s", "real s", "int."] + LEV + ["single", "regret", "regret max", "max under", "best q", "SEL-2", "SEL-1", "last", "trigger", "ret"], rows, 2)]
    L += ["", "   per level: joint MAPE % / MAE ms / the largest underestimation ms; 'all' = the largest underestimation over the eight levels"]
    for fam in FAMS:
        rows = []
        for c in cands + [full_row]:
            k = c["key"]
            rows.append([c["bin"], f"S{c['S']} P{c['P']}"] + [f"{S[k, fam, lev][JM]} / {S[k, fam, lev]['tj_mae']} / {S[k, fam, lev][JU]}" for lev in LEV]
                        + [fmt(hg(k, fam, "max_under"), 2)])
        L += ["", f"   {FROZEN_NAME[fam]}", table(["bin", "S P"] + LEV + ["all"], rows, 2)]
    # 2. landscape
    jc = [k for k, r in internal.items() if r["legal"] == "True"]
    full_cost = {a: float(internal[fk][a]) for a, _ in AXES}
    L += ["", "2. The joint-legal configurations by cost — over all legal combinations: n in the bin, n with a prediction of that model, median, P25, P75, best, worst",
          "   units: the six bins of the candidate rule; estimated GPU seconds and real end-to-end seconds: six equal-width bins over [0, the full calibration]",
          f"   (the full calibration: {full_cost['units']:.0f} units, {full_cost['gpu_s']:.1f} GPU s, {full_cost['real_s']:.1f} real s)"]
    for title, m in (("joint MAPE % ('single')", "single"), ("mean SEL-2 regret ms", "regret"), ("largest underestimation ms", "max_under"),
                     ("best-quota hits of 8", "best_hits"), ("return trigger right of 13", "trigger")):
        for axis, aname in AXES:
            if axis != "units" and m in ("best_hits", "trigger"):
                continue
            rows = []
            for fam in FAMS:
                for bi, (lo, hi) in enumerate(axis_bins(axis, full_cost)):
                    ks = [k for k in jc if bin_index(axis, float(internal[k][axis]), full_cost) == bi]
                    rows.append([f"{lo:g}-{hi:g}", FROZEN_NAME[fam], len(ks)] + dist([hg(k, fam, m) for k in ks]))
            L += ["", f"   {title} — by {aname}", table([aname[:9], "model", "in bin", "pred.", "median", "P25", "P75", "best", "worst"], rows, 2)]
    L += ["", "   post hoc, for reading only (nothing was selected on it): per model, on each cost axis, the cheapest joint-legal configuration whose",
          "   'single' MAPE is within 1.25x of the full configuration's; the full configuration's own numbers in the last row"]
    for fam in FAMS:
        ref = hg(fk, fam, "single")
        rows = []
        for axis, _ in AXES:
            ok = [k for k in jc if (k, fam) in head and hg(k, fam, "single") <= 1.25 * ref]
            k = min(ok, key=lambda k: (float(internal[k][axis]), k)) if ok else None
            rows.append([axis, k or "—"] + ([internal[k][c] for c in ("units", "gpu_s", "real_s", "internal_score")] + [fmt(hg(k, fam, m)) for m in ("single", "regret", "regret_max", "max_under")]
                                            + [f"{hg(k, fam, 'best_hits')}/8", f"{hg(k, fam, 'sel2')}/8"] if k else ["—"] * 10))
        rows.append(["full", fk] + [internal[fk][c] for c in ("units", "gpu_s", "real_s")] + ["—"] + [fmt(hg(fk, fam, m)) for m in ("single", "regret", "regret_max", "max_under")]
                    + [f"{hg(fk, fam, 'best_hits')}/8", f"{hg(fk, fam, 'sel2')}/8"])
        L += ["", f"   {FROZEN_NAME[fam]} (the full configuration's 'single' MAPE {ref:.2f} %)",
              table(["axis", "configuration", "units", "GPU s", "real s", "int.", "single", "regret", "regret max", "max under", "best q", "SEL-2"], rows, 1)]
    # 3. E3
    L += ["", "3. E3 — the solo quota subsets (P and B full): the A2 curves, their error on the omitted training quotas (int) and on the held-out solo rows,",
          "   and the three models refitted on all 30 pair cells with these curves (joint MAPE 'single' on the held-out pair levels)"]
    rows = []
    for k, r in internal.items():
        if "E3" not in r["tags"]:
            continue
        g = lambda lev, cls, m="mape": float(SO[k, lev, cls][m]) if (k, lev, cls) in SO else None  # noqa: E731
        rows.append([r["S"], r["a2_flag"] or "plausible"] + [num(r, f"int_{c}_mape") for c in CLASSES]
                    + [max([x for x in (num(r, f"int_{c}_max_under") for c in CLASSES) if x is not None] or [None])]
                    + [g("V1s", "expert"), g("V1s", "sig"), max([x for x in (g("V1s", "pg"), g("V2s", "pg"), g("V3s", "pg")) if x is not None] or [None])]
                    + [hg(k, f, "single") for f in FAMS])
    L += [table(["S", "stage A", "int E", "int Sig", "int PG", "int max under", "V1s E", "V1s Sig", "PG held max", "tab", "lin", "abs"], [[fmt(x) if isinstance(x, float) else x for x in r] for r in rows], 2)]
    rows = []
    held_of = {"expert": "V1s", "sig": "V1s", "pg": "V2s"}
    for cls in CLASSES:
        for n in (3, 4, 5, 6):
            ks = [k for k, r in internal.items() if "E3" in r["tags"] and r["nS"] == str(n)]
            lev = held_of[cls]
            rows.append([cls, f"|S| {n}", len(ks)] + dist([num(internal[k], f"int_{cls}_mape") for k in ks])
                        + dist([float(SO[k, lev, cls]["mape"]) for k in ks if (k, lev, cls) in SO])
                        + [fmt(max([float(SO[k, l, cls]["max_under"]) for k in ks for l, _ in SOLO_LEVELS if (k, l, cls) in SO] or [None]), 2)])
    L += ["", "   by |S| and class: MAPE % on the omitted training quotas (n, median, P25, P75, best, worst), on one held-out solo level",
          "   (Expert and SigLIP: V1s, the train blocks at 3 and 5 TPCs; PG: V2s, pg5 and pg6), and the largest underestimation over all held-out solo rows (ms per unit)",
          table(["class", "|S|", "n", "med", "P25", "P75", "best", "worst", "med", "P25", "P75", "best", "worst", "held max under"], rows, 2)]
    # 4. E4
    L += ["", "4. E4 — the pair quota subsets (S and B full): identifiability, the internal score, the held-out 'single' MAPE, regret"]
    rows = []
    for k, r in internal.items():
        if "E4" not in r["tags"]:
            continue
        rows.append([r["P"]] + [f"{r[f'fit_{f}']}" + ("" if r[f"fit_{f}"] == "no" else f" cond {r[f'cond_{f}'] or '-'} floor {r[f'floor_{f}']} clamp {r[f'clamp_{f}']} pc {r[f'pclamp_{f}']}") for f in ("lin", "abs")]
                    + [fmt(num(r, "int_lin_mape")), fmt(num(r, "int_abs_mape"))] + [fmt(hg(k, f, "single")) for f in FAMS] + [fmt(hg(k, "abs", "regret"))])
    L += [table(["P", "lin", "abs", "int lin", "int abs", "tab", "lin", "abs", "abs regret"], rows, 1)]
    # 5. E5
    rows = []
    for k, r in internal.items():
        if "E5" not in r["tags"]:
            continue
        rows.append([r["B"], r["block_category"], r["units"], r["gpu_s"], r["real_s"], r["int_left"], fmt(num(r, "int_pg_mape")), fmt(num(r, "internal_score"), 3)]
                    + [fmt(hg(k, f, "single")) for f in FAMS] + [fmt(hg(k, "abs", "regret")), fmt(hg(k, "abs", "max_under"))])
    L += ["", "5. E5 — the sub-block sets (S and P full): units, GPU s, real s, pair cells left out, the PG curve on the left-out blocks, the internal score,",
          "   the held-out 'single' MAPE per model, M1a-abs's mean regret and largest underestimation",
          table(["B", "category", "units", "GPU s", "real s", "left", "int PG", "int score", "tab", "lin", "abs", "abs regret", "abs max under"], rows, 2)]
    # 6. E4 by |P|
    rows = []
    for fam in FAMS:
        for n in range(1, 6):
            ks = [k for k, r in internal.items() if "E4" in r["tags"] and r["nP"] == str(n)]
            rows.append([FROZEN_NAME[fam], f"|P| {n}", len(ks)] + dist([hg(k, fam, "single") for k in ks]))
    L += ["", "   E4 by |P|: the held-out 'single' MAPE over the subsets — n, with a prediction, median, P25, P75, best, worst",
          table(["model", "|P|", "n", "pred.", "median", "P25", "P75", "best", "worst"], rows, 2)]

    # 7. the internal score as a guide (it never saw a held-out row; this asks whether it ranks the held-out error)
    def spearman(xs, ys):
        def rank(v):
            order = sorted(range(len(v)), key=lambda i: v[i])
            r = [0.0] * len(v)
            i = 0
            while i < len(order):
                j = i
                while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                    j += 1
                for t in range(i, j + 1):
                    r[order[t]] = (i + j) / 2.0 + 1
                i = j + 1
            return r
        rx, ry = rank(xs), rank(ys)
        mx, my = mean(rx), mean(ry)
        return (sum((a - mx) * (b - my) for a, b in zip(rx, ry))
                / math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)))

    have = [k for k in jc if num(internal[k], "internal_score") is not None and all((k, f) in head for f in FAMS)]
    L += ["", "6. The internal score as a guide — over the joint-legal configurations that have an internal score (they leave pair cells out) and a prediction",
          "   Spearman's rank correlation between the internal score and the held-out 'single' MAPE; then each candidate's standing among the configurations of its bin",
          "   (its held-out MAPE against the bin's median and P25, and how many of the bin's configurations it beats)"]
    rows = []
    for fam in FAMS + ("mean",):
        rows.append([FROZEN_NAME.get(fam, "the three models' mean"), len(have),
                     fmt(spearman([num(internal[k], "internal_score") for k in have],
                                  [mean([hg(k, f, "single") for f in FAMS]) if fam == "mean" else hg(k, fam, "single") for k in have]), 3)])
    L += [table(["model", "n", "Spearman"], rows, 1)]
    rows = []
    for c in cands:
        k = c["key"]
        if not k:
            continue
        ks = [x for x in jc if internal[x]["bin"] == str(c["bin"]) and all((x, f) in head for f in FAMS)]
        for fam in FAMS:
            vs = [hg(x, fam, "single") for x in ks]
            rows.append([c["bin"], k, FROZEN_NAME[fam], internal[k]["internal_score"], fmt(hg(k, fam, "single")), fmt(quantile(vs, 0.5)), fmt(quantile(vs, 0.25)),
                         f"{sum(v > hg(k, fam, 'single') for v in vs)}/{len(vs)}", fmt(hg(k, fam, "regret")), f"{hg(k, fam, 'sel2')}/8"])
    L += ["", table(["bin", "candidate", "model", "int.", "single", "bin median", "bin P25", "beats", "regret", "SEL-2"], rows, 1)]
    (hd / "report.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["protocol", "fit", "check", "rehearse", "heldout", "report"])
    ap.add_argument("--reason", default="the first freeze", help="protocol: why it is frozen again")
    ap.add_argument("--again", default=None, help='heldout: the declared reason of another read')
    a = ap.parse_args()
    {"protocol": lambda: phase_protocol(a.reason), "fit": phase_fit, "check": phase_check, "rehearse": phase_rehearse,
     "heldout": lambda: phase_heldout(a.again), "report": phase_report}[a.phase]()


if __name__ == "__main__":
    main()
