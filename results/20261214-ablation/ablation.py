#!/usr/bin/env python3
"""Ablation B0-B5 of the frozen performance model: where its accuracy comes from.

Pure standard library. perf_models.py is imported read-only from results/20261214-perf-model (the frozen stage).

Phases
  fit      train_core only. Fits every variant, writes out/ABLATION_FROZEN.json (the variants as implemented, with the
           hashes of everything it reads) and out/params.json, and the train tables (resubstitution and
           leave-one-train-quota-out). Opens no held-out row; may be run again before any held-out read.
  check    the rehearsal of the read: the held-out loaders against the frozen records (measured values only, no
           prediction of a new variant is computed), the return simulator against perf_models.simulate on synthetic cases.
  heldout  once. Checks the hashes, predicts the already-opened levels with every variant, writes out/heldout/records.json.
           A second run needs --again "reason"; every run is logged in out/heldout/RUNS.log.
  report   the tables, rebuilt from records.json; opens no held-out file.

The variants (the user's table of 2026-12-14, made precise):
  B0        ideal linear scaling: T(q) = T_train(8) * 8 / q, no interference, joint = max          (3 anchors)
  B0-roof   the roofline constants instead of the measured anchors (= M0a)                           (0)
  B1        the selected solo curves A2, no interference (= M0b)                                     (9)
  B2u       A2 + one slowdown pair for every kind and quota, one phase: T_V = s W_V, T_E = s W_E     (2)
  B2        A2 + one slowdown pair per VLM kind, constant over the quotas, one phase                 (4)
  B2-abs    A2 + s_V per kind constant over the quotas, the Expert's delay additive in L, one phase  (4)
  B2tu      the two-phase simulation with one unified in-overlap slowdown pair                      (2)
  B2t       the two-phase simulation with one in-overlap slowdown pair per kind                      (4)
  B2t-abs   the two-phase simulation with s_V per kind and the additive Expert delay                 (4)
            (these three complete, with B2u / B2 / B2-abs and B3 / B4, the 2 x 2 of constant versus quota-dependent
             coefficients and one phase versus two phases; added after the second held-out read was seen)
  B3-tab    A2 + a slowdown table per (kind, quota), one phase                                     (20)
  B3-lin    A2 + slowdowns linear in the normalized compression u, one phase                        (8)
  B3-abs    A2 + s_V linear in u, the Expert's delay additive in L, one phase                       (6)
  B4-*      the two-phase simulation of the same three families (= M1a-tab / M1a-lin / M1a-abs)
  B5-*      B4 on fixed cells; on return cells the quota returns at the first sub-block boundary after the Expert ends
  B5i-*     control: the quota returns the moment the Expert ends, inside the running sub-block too (no boundary)
One phase = the slowdown of a task is its measured co-run time over its predicted solo time (the apparent slowdown),
fitted on train_core; two phase = the in-overlap slowdowns inverted through the two-phase equations (perf_models.py).
Every variant consumes the PREDICTED solo times of its stage-A curve, train and held-out alike.
"""
import argparse
import csv
import datetime
import hashlib
import json
import pathlib
import sys

sys.dont_write_bytecode = True
HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent
PM_DIR = ROOT / "results/20261214-perf-model"
DS = ROOT / "results/20261214-perf-model-dataset"
OUT = HERE / "out"
sys.path.insert(0, str(PM_DIR))
import perf_models as pm  # noqa: E402

TRAIN_Q = [1, 2, 4, 6, 7]
CLASSES = ("expert", "sig", "pg")
DATASET_FILES = ("solo_observations.csv", "pair_k8_grid.csv", "pair_granularity_heldout.csv", "pair_split_return_heldout.csv")

# name, stage, solo curve, mechanism, family, free stage-B parameters
SPECS = [
    ("B0", "B0", "A0", "none", "-", 0),
    ("B0-roof", "B0", "roof", "none", "-", 0),
    ("B1", "B1", "A2", "none", "-", 0),
    ("B2u", "B2", "A2", "one", "uni", 2),
    ("B2", "B2", "A2", "one", "const", 4),
    ("B2-abs", "B2", "A2", "one", "const-abs", 4),
    ("B2tu", "B2", "A2", "two", "uni-t", 2),
    ("B2t", "B2", "A2", "two", "const-t", 4),
    ("B2t-abs", "B2", "A2", "two", "const-abs-t", 4),
    ("B3-tab", "B3", "A2", "one", "tab", 20),
    ("B3-lin", "B3", "A2", "one", "lin", 8),
    ("B3-abs", "B3", "A2", "one", "abs", 6),
    ("B4-tab", "B4", "A2", "two", "tab", 20),
    ("B4-lin", "B4", "A2", "two", "lin", 8),
    ("B4-abs", "B4", "A2", "two", "abs", 6),
    ("B5-tab", "B5", "A2", "return", "tab", 20),
    ("B5-lin", "B5", "A2", "return", "lin", 8),
    ("B5-abs", "B5", "A2", "return", "abs", 6),
    ("B5i-tab", "B5", "A2", "ideal", "tab", 20),
    ("B5i-lin", "B5", "A2", "ideal", "lin", 8),
    ("B5i-abs", "B5", "A2", "ideal", "abs", 6),
]
SPEC = {s[0]: dict(zip(("name", "stage", "solo", "mech", "family", "n_free"), s)) for s in SPECS}
SOLO_PARAMS = {"A0": 3, "roof": 0, "A2": 9}
SIMULATED = ("two", "return", "ideal")

# key, title, the sets it pools
LEVELS = [("train", "train LOQO"), ("V1", "V1 quotas"), ("V2", "V2 positions"), ("V3", "V3 granularities"), ("V6", "V6 blind"),
          ("2seg_fixed", "2seg fixed"), ("chain_fixed", "chain fixed"), ("2seg_return", "2seg return"), ("chain_return", "chain return")]
AUX = {"seg_fixed": ("2seg_fixed", "chain_fixed"), "seg_return": ("2seg_return", "chain_return"),
       "two_segment": ("2seg_fixed", "2seg_return"), "chain": ("chain_fixed", "chain_return")}
SINGLE = ("V1", "V2", "V3", "V6")

# What the frozen report has for the models it validated (out/validation/summary.txt sections 3 and 7, out/v6/v6_summary.txt),
# to two decimals: the ablation's loaders and its B1 / B0-roof / B5 have to reproduce them. B0-roof and B1 are compared on the
# single-block levels only: there they are M0a / M0b exactly, while on a return-mode case the frozen evaluation simulated even
# M0a / M0b in return mode and here a variant without the return mechanism predicts the case as fixed.
FROZEN = {
    "B0-roof": {"V1": 11.75, "V2": 20.19, "V3": 33.61, "V6": 30.30},
    "B1": {"V1": 4.06, "V2": 3.90, "V3": 12.44, "V6": 12.68},
    "B5-abs": {"V1": 0.97, "V2": 0.93, "V3": 0.85, "two_segment": 0.55, "chain": 1.84, "V6": 1.92},
    "B5-lin": {"V1": 1.03, "V2": 0.87, "V3": 0.67, "two_segment": 0.53, "chain": 1.34, "V6": 1.33},
    "B5-tab": {"V1": 0.22, "V2": 0.18, "V3": 0.53, "two_segment": 0.39, "chain": 1.87, "V6": 1.61},
}
FROZEN_TRAIN_LOQO_JOINT = {"B4-abs": 1.443, "B4-lin": 1.653, "B4-tab": 1.572}

LABEL = {"B0": "ideal linear scaling (A0 anchors)", "B0-roof": "roofline constants (= M0a)", "B1": "measured solo response A2 (= M0b)",
         "B2u": "+ one unified slowdown pair", "B2": "+ one slowdown pair per kind", "B2-abs": "+ s_V per kind + additive delay",
         "B2tu": "+ one unified slowdown pair, two-phase", "B2t": "+ one slowdown pair per kind, two-phase",
         "B2t-abs": "+ s_V per kind + additive delay, two-phase",
         "B3-tab": "+ slowdown table per (kind, quota)", "B3-lin": "+ slowdowns linear in u", "B3-abs": "+ s_V linear in u + additive delay",
         "B4-tab": "+ two-phase simulation (= M1a-tab)", "B4-lin": "+ two-phase simulation (= M1a-lin)",
         "B4-abs": "+ two-phase simulation (= M1a-abs, selected)", "B5-tab": "+ boundaries and elastic return",
         "B5-lin": "+ boundaries and elastic return", "B5-abs": "+ boundaries and elastic return (complete)",
         "B5i-tab": "return without boundaries (control)", "B5i-lin": "return without boundaries (control)",
         "B5i-abs": "return without boundaries (control)"}


# ---------------------------------------------------------------------------------------------- hashes and files

def sha256(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def now():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def check_manifest(ids, want, what):
    if sorted(ids) != sorted(want):
        raise SystemExit(f"{what}: not the protocol's manifest\n  only here: {sorted(set(ids) - set(want))}"
                         f"\n  missing:   {sorted(set(want) - set(ids))}")


def load_protocol():
    """The frozen protocol against its hash; the dataset files this script reads against the protocol's record."""
    h = sha256(PM_DIR / "PROTOCOL_FROZEN.json")
    if h != (PM_DIR / "PROTOCOL_FROZEN.sha256").read_text().split()[0]:
        raise SystemExit("PROTOCOL_FROZEN.json does not match its recorded hash")
    proto = json.loads((PM_DIR / "PROTOCOL_FROZEN.json").read_text())
    for name in DATASET_FILES:
        if sha256(DS / name) != proto["dataset_sha256"][name]:
            raise SystemExit(f"{name}: sha256 differs from the protocol's record")
    return proto, h


def read(name):
    with open(DS / name, newline="") as f:
        return list(csv.DictReader(f))


def solo_model(form, params, anchors):
    if form == "roof":
        return pm.SoloModel({cls: pm.SoloCurve(cls, "roof", ()) for cls in CLASSES})
    if form == "A0":
        return pm.SoloModel({cls: pm.SoloCurve(cls, "A0", (anchors[cls], 8)) for cls in CLASSES})
    return pm.SoloModel({cls: pm.SoloCurve(cls, "A2", tuple(params[cls]["params"])) for cls in CLASSES})


def train_anchors():
    """A0's anchor per class: the median of the train_core solo per-unit times at q = 8."""
    by = {}
    for r in read("solo_observations.csv"):
        if r["split_role"] != "train_core":
            continue
        cls = "expert" if r["component"] == "expert" else ("sig" if r["block_kind"] == "SigLIP" else "pg")
        by.setdefault(cls, {}).setdefault(int(r["tpcs"]), []).append(float(r["solo_ms_p50"]) / (int(r["layers"]) if cls == "pg" else 1))
    return {cls: pm.median(by[cls][8]) for cls in CLASSES}


def train_cells(solo, proto):
    """The 30 train_core fixed pair cells, W = the stage-A PREDICTED solo times (A2 for every stage-B variant)."""
    cells = []
    for r in read("pair_k8_grid.csv"):
        if r["split_role"] != "train_core" or r["mode"] != "fixed":
            continue
        kind = "sig" if r["block_kind"] == "SigLIP" else "pg"
        q = int(r["vlm_tpcs"])
        cells.append({"id": f"{r['block_id']}:fixed:v{q}/e{int(r['expert_tpcs'])}", "block": r["block_id"], "kind": kind,
                      "layers": 1 if kind == "sig" else int(r["layers"]), "q": q,
                      "wv": solo.w_vlm(kind, 1 if kind == "sig" else int(r["layers"]), q), "we": solo.w_expert(8 - q),
                      "te": float(r["expert_done_p50"]), "tv": float(r["vlm_done_p50"]), "tj": float(r["joint_p50"])})
    check_manifest([c["id"] for c in cells], proto["split"]["train_core_pair_fixed"], "train pair cells")
    return cells


def pack(model):
    """A fitted model as JSON: the tuple keys of a table become 'kind:q'."""
    if model is None:
        return None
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


def unpack(model):
    if model is None:
        return None
    out = dict(model)
    if "table" in out:
        out["table"] = {(k.split(":")[0], int(k.split(":")[1])): tuple(v) for k, v in out["table"].items()}
    for k in ("p", "d", "sv", "se"):
        if isinstance(out.get(k), dict):
            out[k] = {kk: (tuple(vv) if isinstance(vv, list) else vv) for kk, vv in out[k].items()}
        elif isinstance(out.get(k), list):
            out[k] = tuple(out[k])
    return out


# ---------------------------------------------------------------------------------------------- the one-phase fits

def apparent(cells, quotas):
    """{(kind, q): (median T_V/W_V, median T_E/W_E, median (T_E - W_E)/L)} of the train cells at these quotas."""
    by = {}
    for c in cells:
        if c["q"] in quotas:
            by.setdefault((c["kind"], c["q"]), []).append((c["tv"] / c["wv"], c["te"] / c["we"], (c["te"] - c["we"]) / c["layers"]))
    return {k: (pm.median([a for a, _, _ in v]), pm.median([b for _, b, _ in v]), pm.median([d for _, _, d in v])) for k, v in by.items()}


def over_quotas(ap, kind, i):
    """The median over the quotas of the per-(kind, quota) medians, one kind, component i."""
    return pm.median([v[i] for (k, _), v in ap.items() if k == kind])


def fit_uni(cells, quotas):
    ap = apparent(cells, quotas)
    return {"name": "B2u", "sv": pm.median([v[0] for v in ap.values()]), "se": pm.median([v[1] for v in ap.values()])}


def fit_const(cells, quotas):
    ap = apparent(cells, quotas)
    return {"name": "B2", "sv": {k: over_quotas(ap, k, 0) for k in pm.KINDS}, "se": {k: over_quotas(ap, k, 1) for k in pm.KINDS}}


def fit_const_abs(cells, quotas):
    ap = apparent(cells, quotas)
    return {"name": "B2-abs", "sv": {k: over_quotas(ap, k, 0) for k in pm.KINDS}, "d": {k: over_quotas(ap, k, 2) for k in pm.KINDS}}


def fit_tab1(cells, quotas):
    ap = apparent(cells, quotas)
    return {"name": "B3-tab", "table": {k: (v[0], v[1]) for k, v in ap.items()}}


def fit_lin1(cells, quotas, solo):
    ap = apparent(cells, quotas)
    p = {}
    for kind in pm.KINDS:
        xs_v, ys_v, xs_e, ys_e = [], [], [], []
        for (k, q), (a_v, a_e, _) in sorted(ap.items()):
            if k == kind:
                u_v, u_e = solo.u_vlm(kind, q), solo.u_expert(8 - q)
                xs_v.append([u_e, u_v * u_e])
                ys_v.append(a_v - 1.0)
                xs_e.append([u_v, u_v * u_e])
                ys_e.append(a_e - 1.0)
        p[kind] = tuple(pm.lstsq(xs_v, ys_v)) + tuple(pm.lstsq(xs_e, ys_e))
    return {"name": "B3-lin", "p": p}


def fit_abs1(cells, quotas, solo):
    ap = apparent(cells, quotas)
    p, d = {}, {}
    for kind in pm.KINDS:
        xs, ys = [], []
        for (k, q), (a_v, _, _) in sorted(ap.items()):
            if k == kind:
                u_v, u_e = solo.u_vlm(kind, q), solo.u_expert(8 - q)
                xs.append([u_e, u_v * u_e])
                ys.append(a_v - 1.0)
        p[kind] = tuple(pm.lstsq(xs, ys))
        d[kind] = over_quotas(ap, kind, 2)
    return {"name": "B3-abs", "p": p, "d": d}


def in_overlap(cells, quotas):
    """{(kind, q): (median in-overlap s_V, median in-overlap s_E, median delay per layer)} — what the frozen table is made of."""
    return pm.pooled(cells, quotas)


def fit_uni_t(cells, quotas):
    pv = in_overlap(cells, quotas)
    sv, se = pm.median([v[0] for v in pv.values()]), pm.median([v[1] for v in pv.values()])
    return {"name": "B2tu", "expert": "rate", "table": {(k, q): (sv, se) for k in pm.KINDS for q in range(1, 8)}}


def fit_const_t(cells, quotas):
    pv = in_overlap(cells, quotas)
    return {"name": "B2t", "expert": "rate",
            "table": {(k, q): (over_quotas(pv, k, 0), over_quotas(pv, k, 1)) for k in pm.KINDS for q in range(1, 8)}}


def fit_const_abs_t(cells, quotas):
    pv = in_overlap(cells, quotas)
    return {"name": "B2t-abs", "expert": "abs", "d": {k: over_quotas(pv, k, 2) for k in pm.KINDS},
            "table": {(k, q): (over_quotas(pv, k, 0), 0.0) for k in pm.KINDS for q in range(1, 8)}}


def fit(spec, cells, quotas, solo):
    mech, fam = spec["mech"], spec["family"]
    if mech == "none":
        return None
    if mech == "one":
        return {"uni": lambda: fit_uni(cells, quotas), "const": lambda: fit_const(cells, quotas),
                "const-abs": lambda: fit_const_abs(cells, quotas), "tab": lambda: fit_tab1(cells, quotas),
                "lin": lambda: fit_lin1(cells, quotas, solo), "abs": lambda: fit_abs1(cells, quotas, solo)}[fam]()
    return {"tab": lambda: pm.fit_tab(cells, quotas), "lin": lambda: pm.fit_lin(cells, quotas, solo),
            "abs": lambda: pm.fit_abs(cells, quotas, solo), "uni-t": lambda: fit_uni_t(cells, quotas),
            "const-t": lambda: fit_const_t(cells, quotas), "const-abs-t": lambda: fit_const_abs_t(cells, quotas)}[fam]()


# ---------------------------------------------------------------------------------------------- prediction

def one_rates(model, fam, kind, q, solo):
    """(s_V, s_E) of a one-phase model; s_E is None where the Expert's law is the additive delay."""
    if fam == "uni":
        return model["sv"], model["se"]
    if fam == "const":
        return model["sv"][kind], model["se"][kind]
    if fam == "const-abs":
        return model["sv"][kind], None
    if fam == "tab":
        return pm.interp_table(model["table"], kind, q)
    u_v, u_e = solo.u_vlm(kind, q), solo.u_expert(8 - q)
    s_v = max(1.0, 1.0 + model["p"][kind][0] * u_e + model["p"][kind][1] * u_v * u_e)
    if fam == "abs":
        return s_v, None
    return s_v, max(1.0, 1.0 + model["p"][kind][2] * u_v + model["p"][kind][3] * u_v * u_e)     # lin


def simulate_return(model, segments, q, solo, boundary):
    """perf_models.simulate in return mode, with one switch. boundary = True is that function (checked equal). boundary = False
    hands every TPC back the moment the Expert ends, inside the running segment too."""
    rate = model["expert"] == "rate"
    t, e_left, i, unres, returned = 0.0, solo.w_expert(8 - q), 0, False, False
    te, tv = None, None
    kind, layers = segments[0]
    seg_left = layers * solo.curves[kind].t(q)
    while i < len(segments) or e_left > 1e-12:
        alive = e_left > 1e-12
        if i >= len(segments):
            t += e_left
            te, e_left = t, 0.0
            break
        kind, layers = segments[i]
        r_v = 1.0 if (unres or not alive) else 1.0 / pm.s_vlm(model, kind, q, solo)
        if alive:
            if rate:
                prog = 1.0 / pm.s_expert(model, kind, q, solo)
            else:
                d_rate = pm.delay_per_layer(model, kind) * r_v / solo.curves[kind].t(q)
                prog = max(1.0 - min(d_rate, 0.95), 0.05)
        else:
            prog = 1.0
        t_seg = seg_left / r_v
        dt = t_seg if not alive else min(t_seg, e_left / prog)
        t += dt
        seg_left -= dt * r_v
        if alive:
            e_left -= dt * prog
            if e_left <= 1e-9:
                te, e_left = t, 0.0
                if not boundary and not unres and seg_left > 1e-9:      # the rest of this segment on 8 TPCs now
                    seg_left = seg_left / solo.curves[kind].t(q) * solo.curves[kind].t(8)
                    unres, returned = True, True
        if seg_left <= 1e-9:
            i += 1
            if i < len(segments):
                kind_n, layers_n = segments[i]
                if e_left <= 0.0:
                    unres, returned = True, True
                    seg_left = layers_n * solo.curves[kind_n].t(8)
                else:
                    unres = False
                    seg_left = layers_n * solo.curves[kind_n].t(q)
            else:
                tv = t
    if tv is None:
        tv = t
    if te is None:
        te = float("inf")
    return {"te": te, "tv": tv, "joint": max(te, tv), "returned": returned}


def predict(spec, model, solo, segs, q, case_mode="fixed"):
    """(T_E, T_V, joint, returned) or None where the variant has no way to say."""
    mech, fam = spec["mech"], spec["family"]
    we = solo.w_expert(8 - q)
    if mech == "none":
        tv = sum(l * solo.curves[k].t(q) for k, l in segs)
        return we, tv, max(we, tv), False
    if mech == "one":
        kind0 = segs[0][0]
        if any(k != kind0 for k, _ in segs):
            return None                                   # no time axis: a chain of mixed kinds has no prediction
        layers = sum(l for _, l in segs)
        s_v, s_e = one_rates(model, fam, kind0, q, solo)
        tv = s_v * solo.w_vlm(kind0, layers, q)
        te = s_e * we if s_e is not None else we + model["d"][kind0] * layers
        return te, tv, max(te, tv), False
    if mech == "two" or case_mode != "return":
        r = pm.simulate(model, segs, q, solo, mode="fixed")
    elif mech == "return":
        r = pm.simulate(model, segs, q, solo, mode="return")
    else:
        r = simulate_return(model, segs, q, solo, False)
    return r["te"], r["tv"], r["joint"], r["returned"]


def segments(c):
    s = c.get("split", "")
    if s.startswith("siglip+"):
        return [("sig", 1)] + [("pg", int(x)) for x in s.split("+", 1)[1].split(",")]
    return [("pg", int(x)) for x in s.split("+")] if "+" in s else [(c["kind"], c["layers"])]


# ---------------------------------------------------------------------------------------------- statistics and text

def mean(xs):
    return sum(xs) / len(xs)


def stats(errs, actuals):
    if not errs:
        return None
    return {"n": len(errs), "mae": mean([abs(e) for e in errs]), "mape": 100.0 * mean([abs(e) / a for e, a in zip(errs, actuals)]),
            "max_under": max(-e for e in errs), "bias": mean(errs)}


def cell_record(level, name, c, p):
    if p is None:
        return {"level": level, "variant": name, "id": c["id"], "pred": False}
    te, tv, tj, ret = p
    return {"level": level, "variant": name, "id": c["id"], "pred": True, "kind": c.get("kind", ""), "layers": c.get("layers"),
            "q": c["q"], "mode": c.get("mode", "fixed"), "split": c.get("split", ""), "te_pred": te, "tv_pred": tv, "tj_pred": tj,
            "te": c["te"], "tv": c["tv"], "tj": c["tj"], "returned_pred": bool(ret), "returned_meas": c.get("returned"),
            "last_pred": "E" if te >= tv else "V", "last_meas": "E" if c["te"] >= c["tv"] else "V"}


def level_stats(recs):
    """Per target the stats over the cells a variant predicted, and how often it called the last finisher."""
    recs = [r for r in recs if r.get("pred", True)]
    out = {}
    for t in ("te", "tv", "tj"):
        errs = [r[f"{t}_pred"] - r[t] for r in recs]
        out[t] = stats(errs, [r[t] for r in recs])
    out["last_ok"] = sum(r["last_pred"] == r["last_meas"] for r in recs)
    out["n_pred"] = len(recs)
    return out


def table(headers, rows, right_from=0):
    cells = [[str(c) for c in r] for r in rows]
    w = [max([len(h)] + [len(r[i]) for r in cells if len(r) > i]) for i, h in enumerate(headers)]
    line = lambda r: "  ".join((r[i].rjust(w[i]) if i >= right_from else r[i].ljust(w[i])) for i in range(len(w)))  # noqa: E731
    return "\n".join([line(headers), line(["-" * x for x in w])] + [line(r + [""] * (len(w) - len(r))) for r in cells])


def fmt(x, nd=2):
    return "—" if x is None else f"{x:.{nd}f}"


# ---------------------------------------------------------------------------------------------- phase: fit

def phase_fit(proto, proto_sha):
    frozen_params = json.loads((PM_DIR / "out/model_params.json").read_text())
    anchors = train_anchors()
    solo = {form: solo_model(form, frozen_params["stage_a"], anchors) for form in ("A0", "roof", "A2")}
    cells = train_cells(solo["A2"], proto)

    models, resub, loqo = {}, {}, {}
    for name, *_ in SPECS:
        spec, s = SPEC[name], solo[SPEC[name]["solo"]]
        models[name] = fit(spec, cells, TRAIN_Q, s)
        resub[name] = [cell_record("train", name, c, predict(spec, models[name], s, [(c["kind"], c["layers"])], c["q"])) for c in cells]
        if spec["mech"] == "none":
            loqo[name] = resub[name]                                   # no stage-B parameter: the fit is the prediction
            continue
        got = []
        for q0 in TRAIN_Q:
            m = fit(spec, [c for c in cells if c["q"] != q0], [q for q in TRAIN_Q if q != q0], s)
            got += [cell_record("train", name, c, predict(spec, m, s, [(c["kind"], c["layers"])], c["q"])) for c in cells if c["q"] == q0]
        loqo[name] = got

    # The two-phase families fitted here on the 30 cells are the frozen parameters.
    for fam in ("tab", "lin", "abs"):
        mine, want = pack(models[f"B4-{fam}"]), frozen_params[f"M1a-{fam}"]
        for key in ("table", "p", "d"):
            if key in want and json.dumps(mine[key], sort_keys=True) != json.dumps(want[key], sort_keys=True):
                raise SystemExit(f"B4-{fam}: {key} differs from the frozen M1a-{fam}")
    for name, want in FROZEN_TRAIN_LOQO_JOINT.items():
        got = level_stats(loqo[name])["tj"]["mape"]
        if abs(got - want) > 0.0006:
            raise SystemExit(f"{name}: train LOQO joint MAPE {got:.4f} differs from the frozen report's {want}")
    # The return simulator against perf_models.simulate on synthetic cases (no measurement involved).
    cases = [[("pg", 3), ("pg", 2)], [("sig", 1), ("pg", 3), ("pg", 2), ("pg", 3), ("pg", 2), ("pg", 3), ("pg", 2), ("pg", 3)],
             [("pg", 6), ("pg", 1)], [("sig", 1), ("pg", 5)]]
    for fam in ("tab", "lin", "abs"):
        for segs in cases:
            for q in range(1, 8):
                a = simulate_return(models[f"B4-{fam}"], segs, q, solo["A2"], True)
                b = pm.simulate(models[f"B4-{fam}"], segs, q, solo["A2"], mode="return")
                if max(abs(a["te"] - b["te"]), abs(a["tv"] - b["tv"]), abs(a["joint"] - b["joint"]), abs(a["returned"] - b["returned"])) > 1e-9:
                    raise SystemExit(f"simulate_return(boundary = True) differs from perf_models.simulate: {fam} {segs} q{q}")

    OUT.mkdir(exist_ok=True)
    (OUT / "params.json").write_text(json.dumps({n: pack(m) for n, m in models.items()}, indent=1) + "\n")
    (OUT / "params.sha256").write_text(sha256(OUT / "params.json") + "  params.json\n")
    frozen = {
        "written": now(),
        "what": "The variants of the ablation B0-B5 as implemented, fixed before any held-out number of a new variant was seen",
        "script": "ablation.py", "script_sha256": sha256(HERE / "ablation.py"),
        "perf_models_sha256": sha256(PM_DIR / "perf_models.py"), "protocol_sha256": proto_sha,
        "model_params_sha256": sha256(PM_DIR / "out/model_params.json"),
        "dataset_sha256": {n: sha256(DS / n) for n in DATASET_FILES},
        "A0_anchors_ms_per_unit_at_8_tpcs": anchors,
        "train_quotas": TRAIN_Q,
        "variants": [dict(SPEC[s[0]], solo_free_parameters=SOLO_PARAMS[s[2]]) for s in SPECS],
        "fit_rules": {
            "stage_A": "B0: A0 anchored on the median train_core solo time at q = 8 per class. B0-roof: the roofline constants. Every other variant: the frozen A2 curves (out/model_params.json stage_a).",
            "one_phase": "s = the median over the train cells of (kind, quota) of measured co-run time / PREDICTED solo time; B2u: the median over all (kind, quota) groups; B2: per kind, the median over the quotas; B3-tab: the group medians as a table, interpolated, flat beyond; B3-lin / B3-abs: least squares through the origin of the group medians minus 1 on [u_E, u_V*u_E] for the VLM and on [u_V, u_V*u_E] for the Expert (lin only). The additive Expert delay of B2-abs / B3-abs: the median over the quotas of the group medians of (T_E - W_E)/L.",
            "two_phase": "perf_models.fit_tab / fit_lin / fit_abs on the same 30 cells: equal to the frozen M1a parameters (checked).",
            "two_phase_constant": "B2tu / B2t / B2t-abs: the per-(kind, quota) in-overlap slowdowns of perf_models.pooled (what the frozen table is made of), the median over all groups (B2tu) or over the quotas per kind (B2t, B2t-abs) put into every quota of a table; the additive delay as in M1a-abs. Added after the second held-out read was seen: the 2 x 2 of constant versus quota-dependent coefficients and one phase versus two phases.",
            "train_score": "leave one train quota out of {1,2,4,6,7}, refit stage B on the other four with stage A fixed, predict the six cells of the fifth; a variant without stage-B parameters is scored in resubstitution.",
            "segment_cells_of_one_phase_variants": "a two-segment case of one kind is lumped into one block; a chain of mixed kinds has no prediction (no time axis). A return-mode cell is predicted as fixed by every variant without the return mechanism.",
            "return_control": "B5i: the running segment's remaining work and every later segment run on 8 TPCs from the moment the Expert ends.",
        },
        "levels": {k: v for k, v in LEVELS},
        "heldout_status": "V1-V4 were opened on 2026-12-14 16:49 and V6 at 17:54 for the seven frozen models. This ablation reads them again for variants specified by the user on 2026-12-14 23:40 and fitted on train_core only: an explanatory read, blind for no variant. No frozen model is changed and nothing is selected on these levels. B2tu / B2t / B2t-abs were added after the second read (23:56): its tables showed B2 (constant, one phase) more accurate than B3-tab (quota table, one phase) on V1, and the chain cannot say whether quota dependence helps in two-phase form without that cell; the 21 variants of the first two reads are compared with this read cell for cell.",
    }
    (OUT / "ABLATION_FROZEN.json").write_text(json.dumps(frozen, indent=1, ensure_ascii=False) + "\n")
    (OUT / "ABLATION_FROZEN.sha256").write_text(sha256(OUT / "ABLATION_FROZEN.json") + "  ABLATION_FROZEN.json\n")

    rows = [{"variant": n, "set": s, "id": r["id"], "q": r["q"], "te_pred": r.get("te_pred"), "tv_pred": r.get("tv_pred"),
             "tj_pred": r.get("tj_pred"), "te": r.get("te"), "tv": r.get("tv"), "tj": r.get("tj")}
            for n in SPEC for s, rr in (("resubstitution", resub[n]), ("loqo", loqo[n])) for r in rr]
    with (OUT / "train_cells.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    lines = ["CoOverlap performance model — ablation B0-B5, train_core fit (no held-out row opened)", f"written {now()} by ablation.py fit",
             f"protocol: PROTOCOL_FROZEN.json sha256 {proto_sha}", f"ABLATION_FROZEN.json sha256 {sha256(OUT / 'ABLATION_FROZEN.json')}",
             "", "0. The variants, their parameters and the A0 anchors",
             "   A0 anchors (ms per unit at 8 TPCs, median of train_core): " + ", ".join(f"{k} {v:.4f}" for k, v in anchors.items()), ""]
    for name, *_ in SPECS:
        sp = SPEC[name]
        lines.append(f"   {name:9s} stage {sp['stage']}  solo {sp['solo']:4s} ({SOLO_PARAMS[sp['solo']]} free)  mechanism {sp['mech']:6s}"
                     f"  family {sp['family']:9s}  stage-B free {sp['n_free']}")
    for title, recs in (("1. Resubstitution on the 30 train cells", resub),
                        ("2. Leave-one-train-quota-out over {1,2,4,6,7}", loqo)):
        lines += ["", f"{title}  (joint MAPE % | T_E MAPE % | T_V MAPE % | mean of the three | last finisher right | joint MAE ms | bias ms)"]
        rows = []
        for name in SPEC:
            st = level_stats(recs[name])
            rows.append([name, SPEC[name]["n_free"] + SOLO_PARAMS[SPEC[name]["solo"]], fmt(st["tj"]["mape"]), fmt(st["te"]["mape"]), fmt(st["tv"]["mape"]),
                         fmt(mean([st[t]["mape"] for t in ("te", "tv", "tj")]), 3), f"{st['last_ok']}/{st['n_pred']}", fmt(st["tj"]["mae"]), fmt(st["tj"]["bias"])])
        lines.append(table(["variant", "free", "joint MAPE", "T_E MAPE", "T_V MAPE", "mean", "last", "joint MAE", "bias"], rows, 1))
    lines += ["", "3. The one-phase parameters (fitted on the 30 cells)", ""]
    for name in ("B2u", "B2", "B2-abs", "B3-lin", "B3-abs"):
        lines.append(f"   {name}: " + json.dumps(pack(models[name])))
    lines += ["", "4. Checks: B4-tab / B4-lin / B4-abs fitted here equal the frozen M1a parameters; their train LOQO joint MAPE equals the",
              "   frozen report (1.443 / 1.653 / 1.572); simulate_return(boundary = True) equals perf_models.simulate on 84 synthetic return cases."]
    (OUT / "train_report.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


# ---------------------------------------------------------------------------------------------- the held-out cells

def heldout_cells(proto):
    """The already-opened levels: V1, V2 (fixed), V3, the two-segment and chain cases — measured values only."""
    out = {"V1": [], "V2": [], "V3": [], "2seg_fixed": [], "2seg_return": [], "chain_fixed": [], "chain_return": []}
    for r in read("pair_k8_grid.csv"):
        if r["mode"] != "fixed" or r["split_role"] not in ("val_unseen_quota", "val_k8_unseen_block"):
            continue
        kind = "sig" if r["block_kind"] == "SigLIP" else "pg"
        q = int(r["vlm_tpcs"])
        c = {"id": f"{r['block_id']}:fixed:v{q}/e{int(r['expert_tpcs'])}", "kind": kind, "layers": 1 if kind == "sig" else int(r["layers"]),
             "q": q, "te": float(r["expert_done_p50"]), "tv": float(r["vlm_done_p50"]), "tj": float(r["joint_p50"])}
        out["V1" if r["split_role"] == "val_unseen_quota" else "V2"].append(c)
    for r in read("pair_granularity_heldout.csv"):
        out["V3"].append({"id": r["workload_id"], "kind": "pg", "layers": int(r["layers"]), "q": int(r["vlm_tpcs"]),
                          "te": float(r["expert_done_p50"]), "tv": float(r["vlm_done_p50"]), "tj": float(r["joint_p50"])})
    for r in read("pair_split_return_heldout.csv"):
        chain = r["workload_type"].startswith("whole")
        out[("chain" if chain else "2seg") + ("_return" if r["mode"] == "return" else "_fixed")].append({
            "id": r["case_id"], "split": r["split"], "q": int(r["vlm_tpcs"]), "mode": r["mode"], "launch": r["launch"],
            "returned": int(r["returned_count"]) > 0, "front": float(r["front_done_p50"]) if r["front_done_p50"] else None,
            "te": float(r["expert_done_p50"]), "tv": float(r["tail_done_p50"]), "tj": float(r["joint_p50"])})
    sp = proto["split"]
    check_manifest([c["id"] for c in out["V1"]], sp["V1_unseen_quota_pair"], "V1 pair")
    check_manifest([c["id"] for c in out["V2"]], [i for i in sp["V2_unseen_block_pair"] if ":fixed:" in i], "V2 pair")
    check_manifest([c["id"] for c in out["V3"]], sp["V3_unseen_granularity_pair"], "V3 pair")
    check_manifest([c["id"] for c in out["2seg_fixed"] + out["2seg_return"]], sp["V4_split_return_two_segment"], "V4 two-segment")
    check_manifest([c["id"] for c in out["chain_fixed"] + out["chain_return"]], sp["V4_whole_vlm_chain_aux"], "V4 chain")
    return out


def v6_cells():
    """V6's five measured cells (the blind test of the frozen models), one row each."""
    seen, out = set(), []
    for r in csv.DictReader((PM_DIR / "out/v6/v6_results.csv").open()):
        if r["model"] != "M0a":
            continue
        cid = r["config_id"]
        if cid in seen:
            raise SystemExit(f"V6: {cid} twice")
        seen.add(cid)
        out.append({"id": cid, "kind": "pg", "layers": int(r["layers"]), "q": int(r["vlm_tpcs"]),
                    "te": float(r["te_meas"]), "tv": float(r["tv_meas"]), "tj": float(r["joint_meas"])})
    proto = json.loads((PM_DIR / "PROTOCOL_FROZEN.json").read_text())
    check_manifest([c["id"] for c in out], [c["config_id"] for c in proto["V6_prospective_blind_configs"]], "V6")
    for c, cfg in zip(out, proto["V6_prospective_blind_configs"]):
        if (c["layers"], c["q"]) != (cfg["layers"], cfg["vlm_tpcs"]):
            raise SystemExit(f"V6: {c['id']} is not the protocol's configuration")
    return out


def all_sets(proto):
    sets = heldout_cells(proto)
    sets["V6"] = v6_cells()
    return sets


def with_aux(sets):
    out = dict(sets)
    for k, parts in AUX.items():
        out[k] = [c for p in parts for c in sets[p]]
    return out


# ---------------------------------------------------------------------------------------------- phase: check

def phase_check(proto):
    """The rehearsal: what the read will load equals the frozen records' measured values; no prediction is made."""
    sets = with_aux(all_sets(proto))
    frozen = json.loads((PM_DIR / "out/validation/records.json").read_text())
    meas = {r["id"]: (r["te"], r["tv"], r.get("tj", r.get("joint"))) for key in ("pair", "v4") for r in frozen[key] if r["model"] == "M1a-abs"}
    v6 = {r["config_id"]: (float(r["te_meas"]), float(r["tv_meas"]), float(r["joint_meas"]))
          for r in csv.DictReader((PM_DIR / "out/v6/v6_results.csv").open()) if r["model"] == "M0a"}
    bad = 0
    for lev in [k for k, _ in LEVELS if k != "train"]:
        for c in sets[lev]:
            want = v6.get(c["id"]) or meas.get(c["id"])
            if want is None or max(abs(a - b) for a, b in zip(want, (c["te"], c["tv"], c["tj"]))) > 1e-9:
                bad += 1
    print("levels: " + "; ".join(f"{lev} {len(sets[lev])}" for lev, _ in LEVELS if lev != "train"))
    print("aux:    " + "; ".join(f"{k} {len(sets[k])}" for k in AUX))
    print(f"measured values against the frozen records: {sum(len(sets[l]) for l, _ in LEVELS if l != 'train')} cells, {bad} differ")
    print("return-mode cells granted in the measurement: " + ", ".join(f"{c['id']}" for lev in ("2seg_return", "chain_return") for c in sets[lev] if c["returned"]))
    if bad:
        raise SystemExit("check failed")


# ---------------------------------------------------------------------------------------------- phase: heldout

def phase_heldout(proto, proto_sha, again):
    frozen = json.loads((OUT / "ABLATION_FROZEN.json").read_text())
    for path, want, what in ((HERE / "ablation.py", frozen["script_sha256"], "ablation.py"),
                             (PM_DIR / "perf_models.py", frozen["perf_models_sha256"], "perf_models.py"),
                             (OUT / "params.json", (OUT / "params.sha256").read_text().split()[0], "params.json"),
                             (OUT / "ABLATION_FROZEN.json", (OUT / "ABLATION_FROZEN.sha256").read_text().split()[0], "ABLATION_FROZEN.json"),
                             (PM_DIR / "out/model_params.json", frozen["model_params_sha256"], "model_params.json")):
        if sha256(path) != want:
            raise SystemExit(f"{what} is not what the fit froze ({want[:12]}…): fit again before a held-out read")
    if frozen["protocol_sha256"] != proto_sha:
        raise SystemExit("the protocol changed since the fit")
    hd = OUT / "heldout"
    log = hd / "RUNS.log"
    if log.exists() and not again:
        raise SystemExit('the held-out levels were read by this ablation already; another read needs --again "reason" (it is logged)')
    hd.mkdir(exist_ok=True)
    with log.open("a") as f:
        f.write(f"{now()}  read started  reason: {again or 'the first read'}  ablation.py {frozen['script_sha256'][:16]}  "
                f"ABLATION_FROZEN {sha256(OUT / 'ABLATION_FROZEN.json')[:16]}  params {sha256(OUT / 'params.json')[:16]}\n")

    models = {n: unpack(m) for n, m in json.loads((OUT / "params.json").read_text()).items()}
    params = json.loads((PM_DIR / "out/model_params.json").read_text())
    solo = {form: solo_model(form, params["stage_a"], frozen["A0_anchors_ms_per_unit_at_8_tpcs"]) for form in ("A0", "roof", "A2")}
    sets = with_aux(all_sets(proto))
    previous = None                                   # the records of the read before this one, kept unread and compared
    if (hd / "records.json").exists():
        k = 1
        while (hd / f"records_read{k}.json").exists():
            k += 1
        previous = hd / f"records_read{k}.json"
        (hd / "records.json").rename(previous)
    recs = []
    for name in SPEC:
        spec, s = SPEC[name], solo[SPEC[name]["solo"]]
        for level in [k for k, _ in LEVELS if k != "train"] + list(AUX):
            for c in sets[level]:
                recs.append(cell_record(level, name, c, predict(spec, models[name], s, segments(c), c["q"], c.get("mode", "fixed"))))
    json.dump({"written": now(), "records": recs}, (hd / "records.json").open("w"))

    by = {}
    for r in recs:
        by.setdefault((r["variant"], r["level"]), []).append(r)
    worst = 0.0
    for name, levels in FROZEN.items():
        for level, want in levels.items():
            got = level_stats(by[name, level])["tj"]["mape"]
            worst = max(worst, abs(got - want))
            if abs(got - want) > 0.006:
                raise SystemExit(f"{name} on {level}: joint MAPE {got:.4f}, the frozen report has {want}")
    same, common, added = None, 0, 0
    if previous is not None:
        def key(r):
            return (r["level"], r["variant"], r["id"])
        old = {key(r): r for r in json.loads(previous.read_text())["records"]}
        new = {key(r): r for r in recs}
        added = len(set(new) - set(old))
        common = len(set(old) & set(new))
        same = not set(old) - set(new) and all(
            old[k]["pred"] == new[k]["pred"] and (not old[k]["pred"] or max(abs(old[k][t] - new[k][t]) for t in ("te_pred", "tv_pred", "tj_pred")) < 1e-12)
            for k in set(old) & set(new))
    with log.open("a") as f:
        f.write(f"{now()}  read finished  records {len(recs)}  the frozen report's {sum(len(v) for v in FROZEN.values())} reference numbers "
                f"reproduced (largest difference {worst:.4f} pp)  records.json sha256 {sha256(hd / 'records.json')}")
        if previous is not None:
            f.write(f"  the read before: {previous.name}: {common} cells in common {'identical' if same else 'DIFFERENT'}, {added} cells only in this read")
        f.write("\n")
    if same is False:
        raise SystemExit(f"this read differs from {previous.name}")
    used = [DS / n for n in DATASET_FILES] + [HERE / "ablation.py", OUT / "ABLATION_FROZEN.json", OUT / "params.json", PM_DIR / "perf_models.py",
                                              PM_DIR / "out/model_params.json", PM_DIR / "out/v6/v6_results.csv", hd / "records.json"] + (
        [previous] if previous is not None else [])
    (hd / "MANIFEST.txt").write_text("sha256 of what this read used and wrote\n" + "\n".join(f"{p.relative_to(ROOT).as_posix()} {sha256(p)}" for p in used) + "\n")
    print(f"held-out read done: {len(recs)} cell records; the frozen report's {sum(len(v) for v in FROZEN.values())} reference numbers reproduced "
          f"(largest difference {worst:.4f} pp)" + ("" if previous is None else f"; the read before ({previous.name}): {common} cells in common {'identical' if same else 'DIFFERENT'}, {added} only in this read"))


# ---------------------------------------------------------------------------------------------- phase: report

MAIN_CHAIN = ["B0", "B1", "B2", "B3-tab", "B4-tab", "B5-tab"]
SHORT = ["train", "V1", "V2", "V3", "V6", "2seg fx", "chain fx", "2seg ret", "chain ret"]


def phase_report():
    hd = OUT / "heldout"
    recs = json.loads((hd / "records.json").read_text())["records"]
    for r in csv.DictReader((OUT / "train_cells.csv").open()):            # the train column: leave one train quota out
        if r["set"] == "loqo":
            te, tv = float(r["te_pred"]), float(r["tv_pred"])
            recs.append({"level": "train", "variant": r["variant"], "id": r["id"], "pred": True, "q": int(r["q"]), "mode": "fixed", "split": "",
                         "te_pred": te, "tv_pred": tv, "tj_pred": float(r["tj_pred"]), "te": float(r["te"]), "tv": float(r["tv"]), "tj": float(r["tj"]),
                         "last_pred": "E" if te >= tv else "V", "last_meas": "E" if float(r["te"]) >= float(r["tv"]) else "V"})
    by = {}
    for r in recs:
        by.setdefault((r["variant"], r["level"]), []).append(r)
    st = {k: level_stats(v) for k, v in by.items()}
    cnt = {lev: len(by["B5-abs", lev]) for lev in [k for k, _ in LEVELS[1:]] + list(AUX)}
    cnt["train"] = len(by["B1", "train"])
    reads = (hd / "RUNS.log").read_text().splitlines()
    lines = ["CoOverlap performance model — ablation B0-B5 on the held-out levels", f"written {now()} by ablation.py report (from records.json; no held-out file opened)",
             f"records.json sha256 {sha256(hd / 'records.json')}", "",
             f"Levels (cells): train = leave one train quota out ({cnt['train']}); " + "; ".join(f"{title} ({cnt[lev]})" for lev, title in LEVELS[1:]) + ".",
             "An error is predicted - measured; MAPE in %. 'last' = the last finisher called right. A one-phase variant has no prediction for a chain of",
             "mixed kinds (—). Every variant without the return mechanism predicts a return-mode cell as fixed. B5 on a single block is B4: one block has",
             "nothing to return to.", ""]

    def grid(title, names, key, field="mape", nd=2):
        rows = []
        for n in names:
            sp = SPEC[n]
            row = [n, LABEL[n], sp["n_free"] + SOLO_PARAMS[sp["solo"]]]
            for lev, _ in LEVELS:
                s = st.get((n, lev))
                row.append("—" if s is None or s[key] is None else fmt(s[key][field], nd))
            row.append(f"{st[n, 'train']['last_ok']}/{cnt['train']}" if (n, "train") in st else "—")
            rows.append(row)
        return [title, table(["variant", "composition", "free"] + SHORT + ["last"], rows, 2)]

    def last_grid(title, names):
        rows = []
        for n in names:
            row = [n, LABEL[n]]
            for lev, _ in LEVELS:
                s = st.get((n, lev))
                row.append("—" if s is None else f"{s['last_ok']}/{s['n_pred']}")
            rows.append(row)
        return [title, table(["variant", "composition"] + SHORT, rows, 2)]

    pool = {}
    for n in SPEC:
        for tag, levs in (("single", SINGLE), ("all", [k for k, _ in LEVELS if k != "train"])):
            rr = [r for lev in levs for r in by.get((n, lev), []) if r["pred"]]
            pool[n, tag] = level_stats(rr) if rr else None

    lines += grid("1. Joint time MAPE % per level — the main chain in table form (each step adds one mechanism)", MAIN_CHAIN, "tj")
    lines += ["", "1b. The main chain: joint time signed bias ms (predicted − measured) per level"] + grid("", MAIN_CHAIN, "tj", "bias")[1:]
    lines += ["", "1c. The main chain: joint time MAE ms per level"] + grid("", MAIN_CHAIN, "tj", "mae")[1:]
    lines += ["", "1d. Last finisher called right per level — every variant"] + last_grid("", list(SPEC))[1:]
    lines += ["", "2. Joint time MAPE % per level — every variant"] + grid("", list(SPEC), "tj")[1:]
    rows = []
    for n in SPEC:
        a, b = pool[n, "single"], pool[n, "all"]
        rows.append([n, LABEL[n]] + ["—" if s is None else f"{s['tj']['mape']:.2f} ({s['last_ok']}/{s['n_pred']})" for s in (a, b)]
                    + ["—" if b is None else fmt(b["tj"]["mae"]), "—" if b is None else fmt(b["tj"]["max_under"])])
    lines += ["", "3. For reading only — pooled over levels (the frozen evaluation never pools): the 39 single-block held-out cells (V1+V2+V3+V6) and all",
              f"   held-out cells a variant can predict ({pool['B5-abs', 'all']['n_pred']}, or {pool['B3-tab', 'all']['n_pred']} for a one-phase variant): joint MAPE % (last finisher right / cells), MAE ms, largest underestimation ms",
              table(["variant", "composition", "39 single-block", "all held-out", "MAE ms", "max under ms"], rows, 2)]
    lines += ["", "4. Expert time MAPE % per level — every variant"] + grid("", list(SPEC), "te")[1:]
    lines += ["", "5. VLM time MAPE % per level — every variant"] + grid("", list(SPEC), "tv")[1:]

    rows = []
    for n in ("B3-tab", "B4-tab", "B3-lin", "B4-lin", "B3-abs", "B4-abs"):
        row = [n, LABEL[n]]
        for last in ("E", "V"):
            rr = [r for lev in SINGLE for r in by[n, lev] if r["last_meas"] == last]
            row.append(f"{level_stats(rr)['tj']['mape']:.2f}  T_E {level_stats(rr)['te']['mape']:.2f}  T_V {level_stats(rr)['tv']['mape']:.2f}  (n {len(rr)})")
        rows.append(row)
    lines += ["", "6. The two-phase step by who ended last (measured) on the 39 single-block held-out cells: joint / T_E / T_V MAPE %",
              table(["variant", "composition", "Expert ended last", "VLM ended last"], rows, 2)]

    lines += ["", f"7. The {cnt['seg_return']} return-mode cells with the selected family: joint time predicted (ms) without a return mechanism (B4 = fixed), with a",
              "   return that ignores the boundaries (B5i) and with the boundary-constrained return (B5); whether the measurement granted a return"]
    rows = []
    for i, c in enumerate(by["B5-abs", "seg_return"]):
        r4, r5, r6 = by["B4-abs", "seg_return"][i], by["B5i-abs", "seg_return"][i], c
        yes = lambda v: "—" if v is None else ("yes" if v else "no")  # noqa: E731
        rows.append([c["id"], f"q{c['q']}", yes(c["returned_meas"]), fmt(r4["tj_pred"]), fmt(r5["tj_pred"]), fmt(r6["tj_pred"]), yes(r6["returned_pred"]),
                     fmt(c["tj"]), fmt(r4["tj_pred"] - c["tj"]), fmt(r5["tj_pred"] - c["tj"]), fmt(r6["tj_pred"] - c["tj"])])
    lines += [table(["cell", "", "granted", "B4 fixed", "B5i ideal", "B5", "B5 grants", "measured", "err B4", "err B5i", "err B5"], rows, 3)]
    rows = []
    for fam in ("tab", "lin", "abs"):
        for n in (f"B4-{fam}", f"B5i-{fam}", f"B5-{fam}"):
            s = {lev: st[n, lev] for lev in ("seg_return", "two_segment", "chain", "2seg_return", "chain_return")}
            rows.append([n, LABEL[n]] + [f"{s[lev]['tj']['mape']:.2f} / {s[lev]['tj']['mae']:.2f}" for lev in s])
    lines += ["", f"   Joint MAPE % / MAE ms on the return cells ({cnt['seg_return']}), the two-segment cases ({cnt['two_segment']}), the chain cases ({cnt['chain']}), the return two-segment cases ({cnt['2seg_return']}), the return chain cases ({cnt['chain_return']}):",
              table(["variant", "composition", f"return {cnt['seg_return']}", f"two-seg {cnt['two_segment']}", f"chain {cnt['chain']}",
                     f"2seg ret {cnt['2seg_return']}", f"chain ret {cnt['chain_return']}"], rows, 2)]
    rows = []
    for n, phase, coef in (("B2u", "one", "constant, unified"), ("B2", "one", "constant, per kind"), ("B3-tab", "one", "table per quota"),
                           ("B2tu", "two", "constant, unified"), ("B2t", "two", "constant, per kind"), ("B4-tab", "two", "table per quota"),
                           ("B2-abs", "one", "s_V constant, delay additive"), ("B3-abs", "one", "s_V linear, delay additive"),
                           ("B2t-abs", "two", "s_V constant, delay additive"), ("B4-abs", "two", "s_V linear, delay additive")):
        row = [n, phase, coef]
        for lev, _ in LEVELS:
            s = st.get((n, lev))
            row.append("—" if s is None or s["tj"] is None else fmt(s["tj"]["mape"]))
        a = pool[n, "single"]
        row += ["—" if a is None else fmt(a["tj"]["mape"]), "—" if a is None else f"{a['last_ok']}/{a['n_pred']}"]
        rows.append(row)
    lines += ["", "8. The 2 x 2 — constant versus quota-dependent coefficients, one phase versus two phases: joint time MAPE % per level",
              table(["variant", "phase", "coefficients"] + SHORT + ["39 single", "last"], rows, 3),
              "", "9. The reads (out/heldout/RUNS.log)"] + ["   " + x[:240] + "…" if len(x) > 240 else "   " + x for x in reads]
    (hd / "ablation_report.txt").write_text("\n".join(lines) + "\n")
    with (hd / "ablation_summary.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["variant", "stage", "free", "level", "n", "joint_mape", "joint_mae", "joint_bias", "joint_max_under", "te_mape", "tv_mape", "last_ok"])
        for n in SPEC:
            for lev in [k for k, _ in LEVELS] + list(AUX):      # the nine levels, then fixed / return and two-segment / chain pooled
                s = st.get((n, lev))
                if s and s["tj"] is not None:
                    w.writerow([n, SPEC[n]["stage"], SPEC[n]["n_free"] + SOLO_PARAMS[SPEC[n]["solo"]], lev, s["tj"]["n"], f"{s['tj']['mape']:.4f}",
                                f"{s['tj']['mae']:.4f}", f"{s['tj']['bias']:.4f}", f"{s['tj']['max_under']:.4f}", f"{s['te']['mape']:.4f}",
                                f"{s['tv']['mape']:.4f}", s["last_ok"]])
    with (hd / "ablation_cells.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["variant", "level", "id", "q", "mode", "split", "te_pred", "tv_pred", "tj_pred", "te", "tv", "tj", "returned_pred", "returned_meas", "last_pred", "last_meas"])
        for r in recs:
            if r["pred"]:
                w.writerow([r["variant"], r["level"], r["id"], r["q"], r["mode"], r["split"], r["te_pred"], r["tv_pred"], r["tj_pred"], r["te"], r["tv"], r["tj"],
                            r.get("returned_pred", ""), r.get("returned_meas", ""), r["last_pred"], r["last_meas"]])
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["fit", "check", "heldout", "report"])
    ap.add_argument("--again", default=None, help='heldout: the declared reason of another read')
    a = ap.parse_args()
    proto, proto_sha = load_protocol()
    if a.phase == "fit":
        phase_fit(proto, proto_sha)
    elif a.phase == "check":
        phase_check(proto)
    elif a.phase == "heldout":
        phase_heldout(proto, proto_sha, a.again)
    else:
        phase_report()


if __name__ == "__main__":
    main()
