#!/usr/bin/env python3
"""The pre-registered performance models (PROTOCOL_FROZEN.json) — pure standard library.

Nothing here reads a file. The caller hands in TRAIN rows only; every model consumes the stage-A PREDICTED solo
times (class SoloModel), never a measured solo time, so a train cell and a held-out cell go through the same
pipeline (the anti-leakage contract).

Stage A  SoloModel: one solo-time curve per class ("expert" per step, "sig", "pg" per layer).
Stage B  co-run laws, all through one two-phase simulator `simulate`:
           m0    no interference (M0a with the roofline curves, M0b with the fitted ones)
           tab   M1a-tab: per-(kind, quota) slowdown table, linear interpolation   (the user's formula)
           lin   M1a-lin: slowdowns linear in normalized resource compression
           abs   M1a-abs: the Expert's delay additive in the VLM's layers
           m1b   M1b: the DRAM twin of abs (normalized predicted solo bandwidths, predicted traffic)
           m2    M2: ridge regressions (features only)
The reading of what the models predict is the student's.
"""
import math
import statistics

PEAK_GBPS = 204.8
KINDS = ("sig", "pg")
# Static roofline time at 8 TPCs per unit (ms): results/20261210-tokens-roofs/roofs_table.txt section 2, contract
# layout — max(compute roof, memory roof): siglip 16.71, one PaliGemma layer 24.17/6, one Expert step 8.21
ROOF8 = {"expert": 8.21, "sig": 16.71, "pg": 24.17 / 6.0}


def median(xs):
    return statistics.median(xs)


def quantile(values, q):
    s = sorted(values)
    pos = q * (len(s) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def solve(A, b):
    """Gaussian elimination with partial pivoting."""
    n = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(M[r][c]))
        if abs(M[p][c]) < 1e-14:
            raise ValueError("singular system")
        M[c], M[p] = M[p], M[c]
        for r in range(n):
            if r != c:
                f = M[r][c] / M[c][c]
                for k in range(c, n + 1):
                    M[r][k] -= f * M[c][k]
    return [M[i][n] / M[i][i] for i in range(n)]


def lstsq(X, y):
    """Least squares through the origin (normal equations)."""
    n = len(X[0])
    A = [[sum(row[i] * row[j] for row in X) for j in range(n)] for i in range(n)]
    b = [sum(row[i] * t for row, t in zip(X, y)) for i in range(n)]
    return solve(A, b)


# ---------------------------------------------------------------------------------------------- stage A

class SoloCurve:
    def __init__(self, cls, form, params):
        self.cls, self.form, self.params = cls, form, params

    def t(self, q):
        if self.form == "A0":
            tref, qref = self.params
            return tref * qref / q
        if self.form == "A1":
            a, b = self.params
            return a / q + b
        if self.form == "A2":
            a, b, c = self.params
            return a / q + b + c / q ** 2
        if self.form == "roof":
            return ROOF8[self.cls] * 8.0 / q
        raise ValueError(self.form)

    def ok(self):
        """positive and monotone non-increasing over q in [1, 8]"""
        if self.form == "roof":
            return True
        ts = [self.t(1.0 + 0.05 * i) for i in range(141)]
        return min(ts) > 0.0 and all(ts[i] >= ts[i + 1] - 1e-9 for i in range(len(ts) - 1))


def fit_solo(cls, form, points):
    """points: [(q, t)]"""
    if form == "roof":
        return SoloCurve(cls, form, ())
    if form == "A0":
        qref, tref = max(points, key=lambda p: p[0])
        return SoloCurve(cls, form, (tref, qref))
    if form == "A1":
        return SoloCurve(cls, form, tuple(lstsq([[1.0 / q, 1.0] for q, _ in points], [t for _, t in points])))
    if form == "A2":
        return SoloCurve(cls, form, tuple(lstsq([[1.0 / q, 1.0, 1.0 / q ** 2] for q, _ in points], [t for _, t in points])))
    raise ValueError(form)


SOLO_FORMS = ["A0", "A1", "A2"]          # simplest first
SOLO_PARSIMONY_PP = 0.5


def loqo_solo_errors(form, by_quota):
    """The absolute relative errors of predicting each quota from the others; by_quota {q: [t, ...]}.
    None when a fold's fit is not valid."""
    errs = []
    for q0 in sorted(by_quota):
        pts = [(q, t) for q, ts in by_quota.items() if q != q0 for t in ts]
        curve = fit_solo("x", form, pts)
        if not curve.ok():
            return None
        errs.extend(abs(curve.t(q0) - t) / t for t in by_quota[q0])
    return errs


def loqo_solo(form, by_quota):
    """MAPE (%) of predicting each quota from the others; inf when a fold's fit is invalid."""
    errs = loqo_solo_errors(form, by_quota)
    return float("inf") if errs is None else 100.0 * sum(errs) / len(errs)


def select_solo_form(by_quota):
    """The pre-registered rule for one class: the simplest form within the parsimony band of the best LOQO MAPE."""
    mapes = {f: loqo_solo(f, by_quota) for f in SOLO_FORMS}
    best = min(mapes.values())
    for f in SOLO_FORMS:
        if mapes[f] <= best + SOLO_PARSIMONY_PP:
            return f, mapes
    return SOLO_FORMS[-1], mapes


def select_solo_form_all(by_class):
    """PROTOCOL_AMENDMENT_2: ONE form for the three classes. Each form's LOQO errors of the three classes are pooled
    (every train point once); the simplest form within the parsimony band of the best pooled MAPE is taken.
    by_class {cls: {q: [t, ...]}}. Returns the form and, per form, the pooled MAPE and the MAPE per class."""
    pooled, per_class = {}, {}
    for f in SOLO_FORMS:
        parts = {cls: loqo_solo_errors(f, by_class[cls]) for cls in by_class}
        per_class[f] = {cls: (float("inf") if e is None else 100.0 * sum(e) / len(e)) for cls, e in parts.items()}
        if any(e is None for e in parts.values()):
            pooled[f] = float("inf")
        else:
            pooled[f] = 100.0 * sum(sum(e) for e in parts.values()) / sum(len(e) for e in parts.values())
    best = min(pooled.values())
    for f in SOLO_FORMS:
        if pooled[f] <= best + SOLO_PARSIMONY_PP:
            return f, pooled, per_class
    return SOLO_FORMS[-1], pooled, per_class


class SoloModel:
    """The three solo curves: expert (per step), sig, pg (per layer)."""

    def __init__(self, curves):
        self.curves = curves

    def w_vlm(self, kind, layers, q):
        return layers * self.curves[kind].t(q)

    def w_expert(self, q_expert, steps=10):
        return steps * self.curves["expert"].t(q_expert)

    def u_vlm(self, kind, q):
        return self.curves[kind].t(8) / self.curves[kind].t(q)

    def u_expert(self, q_expert):
        return self.curves["expert"].t(8) / self.curves["expert"].t(q_expert)


# ---------------------------------------------------------------------------------------------- stage B

def invert_cell(wv, we, te, tv):
    """The (s_V, s_E) pair that reproduces a measured cell under the user's coupling."""
    if tv <= te:                      # the VLM ended first: its whole run was overlapped
        s_v = tv / wv
        x = 1.0 - (te - we) / tv
        s_e = 1.0 / x if x > 0.05 else 20.0
    else:                             # the Expert ended first
        s_e = te / we
        x = 1.0 - (tv - wv) / te
        s_v = 1.0 / x if x > 0.05 else 20.0
    return max(1.0, s_v), max(1.0, s_e)


def pooled(cells, quotas):
    """{(kind, q): (median s_V, median s_E, median delay per layer)} over the cells at these quotas."""
    by = {}
    for c in cells:
        if c["q"] in quotas:
            s_v, s_e = invert_cell(c["wv"], c["we"], c["te"], c["tv"])
            by.setdefault((c["kind"], c["q"]), []).append((s_v, s_e, (c["te"] - c["we"]) / c["layers"]))
    return {k: (median([v[0] for v in vs]), median([v[1] for v in vs]), median([v[2] for v in vs]))
            for k, vs in by.items()}


def interp_table(table, kind, q):
    qs = sorted(qq for k, qq in table if k == kind)
    if not qs:
        raise KeyError(kind)
    if q <= qs[0]:
        return table[kind, qs[0]]
    if q >= qs[-1]:
        return table[kind, qs[-1]]
    for q0, q1 in zip(qs, qs[1:]):
        if q0 <= q <= q1:
            f = (q - q0) / (q1 - q0)
            return tuple(a + (b - a) * f for a, b in zip(table[kind, q0], table[kind, q1]))
    raise ValueError(q)


def fit_tab(cells, quotas):
    tab = {k: (v[0], v[1]) for k, v in pooled(cells, quotas).items()}
    return {"name": "M1a-tab", "expert": "rate", "table": tab}


def fit_lin(cells, quotas, solo):
    vals = pooled(cells, quotas)
    p = {}
    for kind in KINDS:
        xs_v, ys_v, xs_e, ys_e = [], [], [], []
        for (k, q), (s_v, s_e, _) in sorted(vals.items()):
            if k != kind:
                continue
            u_v, u_e = solo.u_vlm(kind, q), solo.u_expert(8 - q)
            xs_v.append([u_e, u_v * u_e]); ys_v.append(s_v - 1.0)
            xs_e.append([u_v, u_v * u_e]); ys_e.append(s_e - 1.0)
        p[kind] = tuple(lstsq(xs_v, ys_v)) + tuple(lstsq(xs_e, ys_e))     # aV, gV, aE, gE
    return {"name": "M1a-lin", "expert": "rate", "p": p}


def fit_abs(cells, quotas, solo):
    vals = pooled(cells, quotas)
    p, d = {}, {}
    for kind in KINDS:
        xs, ys = [], []
        for (k, q), (s_v, _, _) in sorted(vals.items()):
            if k == kind:
                u_v, u_e = solo.u_vlm(kind, q), solo.u_expert(8 - q)
                xs.append([u_e, u_v * u_e]); ys.append(s_v - 1.0)
        p[kind] = tuple(lstsq(xs, ys))                                   # aV, gV
        d[kind] = median([v[2] for (k, _), v in vals.items() if k == kind])
    return {"name": "M1a-abs", "expert": "abs", "p": p, "d": d}


def fit_bandwidth(points):
    """B(q) = B_inf q / (q + k_B) through the origin-free linearization 1/B = 1/B_inf + (k_B/B_inf)(1/q)."""
    b_inf_inv, kb_over_binf = lstsq([[1.0, 1.0 / q] for q, _ in points], [1.0 / b for _, b in points])
    if b_inf_inv <= 0:
        b_inf_inv, kb_over_binf = 1e-6, 1e-6
    return 1.0 / b_inf_inv, kb_over_binf / b_inf_inv


def fit_m1b(cells, quotas, solo, dram):
    """dram: {"bw": {cls: [(q, gbps)]}, "mb": {kind: bytes per unit}} — train rows only."""
    bw = {cls: fit_bandwidth(pts) for cls, pts in dram["bw"].items()}
    vals = pooled(cells, quotas)

    def b(cls, q):
        b_inf, k_b = bw[cls]
        return b_inf * q / (q + k_b) / PEAK_GBPS

    p = {}
    for kind in KINDS:
        xs, ys = [], []
        for (k, q), (s_v, _, _) in sorted(vals.items()):
            if k == kind:
                b_v, b_e = b(kind, q), b("expert", 8 - q)
                xs.append([b_e, b_v * b_e]); ys.append(s_v - 1.0)
        p[kind] = tuple(lstsq(xs, ys))                                   # aV, gV
    c = median([(c_["te"] - c_["we"]) / (c_["layers"] * dram["mb"][c_["kind"]]) for c_ in cells if c_["q"] in quotas])
    return {"name": "M1b", "expert": "abs", "p": p, "c": c, "bw": bw,
            "delay": {kind: c * dram["mb"][kind] for kind in KINDS}}


def fit_m0(name, solo):
    return {"name": name, "expert": "rate", "table": {(k, q): (1.0, 1.0) for k in KINDS for q in range(1, 8)}}


# ---- the laws the simulator asks of a model --------------------------------------------------------------

def s_vlm(model, kind, q, solo):
    if "table" in model:
        return interp_table(model["table"], kind, q)[0]
    if model["name"] == "M1b":
        a_v, g_v = model["p"][kind]
        b_v = _b(model, kind, q)
        b_e = _b(model, "expert", 8 - q)
        return max(1.0, 1.0 + a_v * b_e + g_v * b_v * b_e)
    a_v, g_v = model["p"][kind][:2]
    u_v, u_e = solo.u_vlm(kind, q), solo.u_expert(8 - q)
    return max(1.0, 1.0 + a_v * u_e + g_v * u_v * u_e)


def s_expert(model, kind, q, solo):
    """Only for the rate models."""
    if "table" in model:
        return interp_table(model["table"], kind, q)[1]
    a_e, g_e = model["p"][kind][2:4]
    u_v, u_e = solo.u_vlm(kind, q), solo.u_expert(8 - q)
    return max(1.0, 1.0 + a_e * u_v + g_e * u_v * u_e)


def delay_per_layer(model, kind):
    """Only for the additive-delay models: ms of Expert delay per layer of the running VLM segment."""
    return max(0.0, model["delay"][kind] if "delay" in model else model["d"][kind])


def _b(model, cls, q):
    b_inf, k_b = model["bw"][cls]
    return b_inf * q / (q + k_b) / PEAK_GBPS


def simulate(model, segments, q, solo, mode="fixed"):
    """The two-phase simulation: the Expert job beside a chain of VLM segments, the VLM on q TPCs and the Expert on
    8 - q. segments: [(kind, layers)]; SigLIP is one unit ("sig", 1). While both run, the VLM advances at 1/s_V and the
    Expert at 1/s_E (rate models) or at 1 with a delay accruing per VLM layer executed (additive models); once one has
    ended the other advances at its own solo speed. mode "return": a segment that starts after the Expert has ended runs
    unrestricted, on all TPCs (its 8-TPC solo time). Returns TE, TV, the joint, the first segment's end, and whether a
    return happened. A single segment reproduces the user's closed form exactly (tests/test_perf_models.py)."""
    q_e = 8 - q
    rate = model["expert"] == "rate"
    t, e_left, i, unres, returned = 0.0, solo.w_expert(q_e), 0, False, False
    te, front_end, tv = None, None, None
    kind0, layers0 = segments[0]
    seg_left = layers0 * solo.curves[kind0].t(q)
    while i < len(segments) or e_left > 1e-12:
        alive = e_left > 1e-12
        if i >= len(segments):
            t += e_left
            te, e_left = t, 0.0
            break
        kind, layers = segments[i]
        r_v = 1.0 if (unres or not alive) else 1.0 / s_vlm(model, kind, q, solo)
        if alive:
            if rate:
                prog = 1.0 / s_expert(model, kind, q, solo)
            else:
                # layers executed per ms × the delay per layer; the Expert's effective progress is 1 minus that rate
                d_rate = delay_per_layer(model, kind) * r_v / solo.curves[kind].t(q)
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
        if seg_left <= 1e-9:
            if i == 0:
                front_end = t
            i += 1
            if i < len(segments):
                kind_n, layers_n = segments[i]
                if mode == "return" and e_left <= 0.0:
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
    return {"te": te, "tv": tv, "joint": max(te, tv), "front_end": front_end, "returned": returned}


def predict_pair(model, kind, layers, q, solo):
    """One sub-block beside one Expert job (what the pairing grid measured)."""
    r = simulate(model, [(kind, layers)], q, solo)
    return r["te"], r["tv"], r["joint"]


def user_closed_form(wv, we, s_v, s_e):
    """The user's M1a equations verbatim (the tests check the simulator against it)."""
    t_ov = min(wv * s_v, we * s_e)
    te = t_ov + max(0.0, we - t_ov / s_e)
    tv = t_ov + max(0.0, wv - t_ov / s_v)
    return te, tv, max(te, tv)


# ---- M2: ridge regressions on features only --------------------------------------------------------------

def m2_features(kind, layers, q):
    isig = 1.0 if kind == "sig" else 0.0
    lf = 0.0 if kind == "sig" else float(layers)
    qe = 8 - q
    return [isig, lf, q, qe, 1.0 / q, 1.0 / qe, lf / q, lf / qe, isig / q, isig / qe, lf * q, 1.0 / q ** 2, 1.0 / qe ** 2]


def m2_solo_features(cls, layers, q):
    """M2's serial branch. PROTOCOL_AMENDMENT_1: is_expert separates the Expert rows (L = 0) from the PG rows;
    PROTOCOL_AMENDMENT_3: the class x quota interactions, so that each class may scale with the quota its own way."""
    ie, isig = 1.0 if cls == "expert" else 0.0, 1.0 if cls == "sig" else 0.0
    lf = float(layers) if cls == "pg" else 0.0
    return [ie, isig, lf, 1.0 / q, 1.0 / q ** 2, lf / q, lf / q ** 2, isig / q, isig / q ** 2, ie / q, ie / q ** 2]


LAMBDAS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)


class Ridge:
    def __init__(self, X, ys, lam):
        """X standardized here; ys a list of targets of the same rows (one ridge per target)."""
        n, m = len(X), len(X[0])
        self.mu = [sum(row[j] for row in X) / n for j in range(m)]
        self.sd = [math.sqrt(sum((row[j] - self.mu[j]) ** 2 for row in X) / n) or 1.0 for j in range(m)]
        Z = [[(row[j] - self.mu[j]) / self.sd[j] for j in range(m)] for row in X]
        self.beta, self.ymu = [], []
        for y in ys:
            ym = sum(y) / n
            A = [[sum(z[i] * z[j] for z in Z) + (lam * n if i == j else 0.0) for j in range(m)] for i in range(m)]
            b = [sum(z[i] * (t - ym) for z, t in zip(Z, y)) for i in range(m)]
            self.beta.append(solve(A, b))
            self.ymu.append(ym)

    def predict(self, x, k=0):
        return self.ymu[k] + sum((x[j] - self.mu[j]) / self.sd[j] * self.beta[k][j] for j in range(len(x)))


def fit_m2_solo(points, lam_grid=LAMBDAS):
    """M2's own solo stage: points [(cls, layers, q, t)] of the train solo rows; lambda by leave-one-quota-out (MAPE)."""
    quotas = sorted({q for _, _, q, _ in points})
    scores = {}
    for lam in lam_grid:
        errs = []
        for q0 in quotas:
            tr = [p for p in points if p[2] != q0]
            model = Ridge([m2_solo_features(*p[:3]) for p in tr], [[p[3] for p in tr]], lam)
            errs.extend(abs(model.predict(m2_solo_features(*p[:3])) - p[3]) / p[3] for p in points if p[2] == q0)
        scores[lam] = 100.0 * sum(errs) / len(errs)
    lam = min(scores, key=scores.get)
    return {"name": "M2-solo", "model": Ridge([m2_solo_features(*p[:3]) for p in points], [[p[3] for p in points]], lam),
            "lam": lam, "loqo": scores}


def fit_m2(cells, quotas, lam_grid=LAMBDAS):
    """lambda by leave-one-quota-out over the given quotas (joint MAPE), then the final fit on all given cells."""
    rows = [c for c in cells if c["q"] in quotas]
    X = [m2_features(c["kind"], c["layers"], c["q"]) for c in rows]
    ys = [[c["te"] for c in rows], [c["tv"] for c in rows]]
    scores = {}
    for lam in lam_grid:
        errs = []
        for q0 in sorted(quotas):
            tr = [c for c in rows if c["q"] != q0]
            model = Ridge([m2_features(c["kind"], c["layers"], c["q"]) for c in tr],
                          [[c["te"] for c in tr], [c["tv"] for c in tr]], lam)
            for c in (c for c in rows if c["q"] == q0):
                x = m2_features(c["kind"], c["layers"], c["q"])
                errs.append(abs(max(model.predict(x, 0), model.predict(x, 1)) - c["tj"]) / c["tj"])
        scores[lam] = 100.0 * sum(errs) / len(errs if errs else [1.0])
    lam = min(scores, key=scores.get)
    return {"name": "M2", "model": Ridge(X, ys, lam), "lam": lam, "loqo": scores}
