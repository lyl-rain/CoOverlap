"""Predict event timing, add measured overheads at their boundaries, and check deadlines."""
from __future__ import annotations

import json
import statistics as st
import sys
from collections import defaultdict
from dataclasses import dataclass, fields

from candidate_generator import END, FIXED, RETURN, SERIAL, STEPWISE, Candidate, read_csv

TOL = 1e-9


def load_model(results, scheme="Full-72", family="abs"):
    sys.path.insert(0, str(results / "20261215-step51-serial-baseline"))
    import run_s51 as m

    frozen = results / "20261215-step4-prospective" / "PROTOCOL_FROZEN.json"
    config = json.loads(frozen.read_text())["schemes"][scheme]
    blocks = config["pg_blocks"]
    original_rows = m.calib.SOLO, m.calib.PAIR
    try:
        m.calib.SOLO, m.calib.PAIR = [], []
        m.calib.load_protocol()
        m.calib.load_train()
        fit = m.calib.fit_config(dict(S=config["solo_quotas"], P=config["pair_quotas"], B=blocks))
        cells, order = m.full_gpu_cells(m.cells_1213(blocks), blocks)
    finally:
        m.calib.SOLO, m.calib.PAIR = original_rows
    serial = m.SerialBaseline("S1", cells=cells, order=order)
    return m.pm, fit["solo"], fit["models"][family], serial


@dataclass(frozen=True)
class Overheads:
    release_first_ms: float
    release_later_ms: float
    wall_tail_ms: float
    publish_serial_ms: float
    publish_corun_ms: float
    gaps_ms: dict[str, float]


def load_overheads(results):
    # Both quiet P180/P185 runs are used for release/notification. Wake-lateness
    # includes the first-period version gate and input work where applicable.
    replay = results / "20261212-lifecycle"
    release = defaultdict(list)
    tail, publish = [], defaultdict(list)
    for p in (180, 185):
        for mode in ("serial", "fixed"):
            root = replay / f"lv-{mode}-P{p}"
            previous = None
            for r in read_csv(root / f"periods_P{p}.csv"):
                if not r["blocks"] or r["refresh"] == "":
                    continue
                release[r["refresh"] != previous].append(float(r["wake_late_ms"]))
                previous = r["refresh"]
                tail.append(float(r["period_response_wall_ms"]) - float(r["period_response_ms"]))
            publish[mode].extend(float(r["publish_obs_ms"]) for r in read_csv(root / f"refreshes_P{p}.csv"))

    # Read adjacent CUDA event differences on the VLM stream. Return latency
    # from Expert completion includes useful front computation and is excluded.
    step4 = results / "20261215-step4-prospective"
    windows = defaultdict(list)
    for r in read_csv(step4 / "cells.csv"):
        if len(r["group"].split(",")) < 2:
            continue
        windows[r["window"]].append(r)
    gaps = defaultdict(list)
    for window, cells in windows.items():
        rows = list(read_csv(step4 / "board" / window / "pairs.csv"))
        for cell in cells:
            for r in rows:
                if (r["mode"], r["launch"]) != (cell["mode"], cell["launch"]):
                    continue
                begins = list(map(float, r["vlm_block_start_ms"].split()))
                ends = list(map(float, r["vlm_block_end_ms"].split()))
                mode = {"serial": SERIAL, "return": RETURN,
                        "fixed": STEPWISE if r["launch"] == "stepwise" else FIXED}[r["mode"]]
                gaps[mode].extend(max(0.0, b - e) for e, b in zip(ends, begins[1:]))

    values = Overheads(st.median(release[True]), st.median(release[False]), st.median(tail),
                       st.median(publish["serial"]), st.median(publish["fixed"]),
                       {mode: st.median(gaps[mode]) for mode in (SERIAL, FIXED, STEPWISE, RETURN)})
    sample_sizes = dict(release_first=len(release[True]), release_later=len(release[False]), wall_tail=len(tail),
                        publish_serial=len(publish["serial"]), publish_corun=len(publish["fixed"]),
                        gaps={mode: len(x) for mode, x in gaps.items()})
    return values, sample_sizes


@dataclass(frozen=True)
class Timing:
    candidate: Candidate
    pred_expert: float
    pred_vlm: float
    pred_joint: float
    pred_publish: float
    gpu_expert: float
    gpu_vlm: float
    pred_delta: float | None
    boundary_deltas: tuple[float, ...]
    return_available: bool
    return_status: str
    return_boundary_after: int | None
    returned_blocks: int
    prediction_mode: str

    def budgets(self, margin, expert_margin):
        return self.pred_joint + margin, self.pred_expert + expert_margin

    def slacks(self, budget, margin, expert_deadline, expert_margin):
        joint, expert = self.budgets(margin, expert_margin)
        return budget - joint, (budget if expert_deadline is None else expert_deadline) - expert

    def export(self, budget, margin, expert_deadline, expert_margin):
        c = self.candidate
        joint_slack, expert_slack = self.slacks(budget, margin, expert_deadline, expert_margin)
        safe_joint, safe_expert = self.budgets(margin, expert_margin)
        return dict(candidate_id=c.id, start_prefix=c.start, end_prefix=c.end, start_layer=c.start_layer,
                    end_layer=c.end_layer, has_siglip=c.start == 0, partition=c.label, vlm_tpc=c.vlm_tpc,
                    expert_tpc=c.expert_tpc, vlm_sm=2 * c.vlm_tpc, expert_sm=2 * c.expert_tpc, mode=c.mode,
                    **{field.name: getattr(self, field.name) for field in fields(self) if field.name != "candidate"},
                    safe_joint=safe_joint, safe_expert=safe_expert, feasible=min(joint_slack, expert_slack) >= -TOL,
                    slack=joint_slack, expert_slack=expert_slack, extrapolation=not c.evidence,
                    evidence="|".join(c.evidence))


class Evaluator:
    def __init__(self, pm, solo, model, serial, overheads, epsilon=2.0):
        self.pm, self.solo, self.model, self.serial = pm, solo, model, serial
        self.overheads, self.epsilon = overheads, epsilon

    def gpu_timeline(self, segments, q, gap=0.0, unlock_at=None):
        """One VLM graph at a time, with Expert progress during each launch gap."""
        solo = self.solo
        remaining = solo.w_expert(8 - q)
        t, te, ends = 0.0, None, []
        for index, (kind, layers) in enumerate(segments):
            unrestricted = unlock_at is not None and index >= unlock_at
            if unrestricted and remaining > TOL:
                raise ValueError("return requested before Expert completion")
            work = solo.w_vlm(kind, layers, 8 if unrestricted else q)
            if remaining > TOL:
                v = 1.0 / self.pm.s_vlm(self.model, kind, q, solo)
                if self.model["expert"] == "rate":
                    e = 1.0 / self.pm.s_expert(self.model, kind, q, solo)
                else:
                    delay_rate = self.pm.delay_per_layer(self.model, kind) * v / solo.curves[kind].t(q)
                    e = max(0.05, 1.0 - min(delay_rate, 0.95))
                elapsed = min(work / v, remaining / e)
                remaining -= elapsed * e
                work -= elapsed * v
                t += elapsed
                if remaining <= TOL:
                    remaining, te = 0.0, t
            t += max(0.0, work)
            ends.append(t)
            if index + 1 < len(segments):
                if 0 < remaining <= gap:
                    te = t + remaining
                remaining = max(0.0, remaining - gap)
                t += gap
        return te if te is not None else t + remaining, t, tuple(ends)

    def evaluate(self, c):
        mode, segments = c.mode, c.segments
        gaps = self.overheads.gaps_ms
        deltas, returned_blocks = (), 0
        effective = mode
        status = "not_applicable"
        if mode == SERIAL:
            te = self.serial.expert()
            tv = self.serial.serial(segments) + (len(segments) - 1) * gaps[SERIAL]
        else:
            fallback = STEPWISE if mode == RETURN else mode
            te, tv, ends = self.gpu_timeline(segments, c.vlm_tpc, gaps[fallback])
            deltas = tuple(end - te for end in ends[:-1])
            if mode == RETURN:
                # Evaluate all legal boundaries with the return launch cadence.
                # The chosen boundary is before the first unrestricted graph, and
                # its front time excludes the subsequent query/submit gap.
                r_te, _, r_ends = self.gpu_timeline(segments, c.vlm_tpc, gaps[RETURN])
                deltas = tuple(end - r_te for end in r_ends[:-1])
                unlock = next((i for i, dt in enumerate(deltas, 1) if dt > self.epsilon + TOL), None)
                if unlock is not None:
                    te, tv, _ = self.gpu_timeline(segments, c.vlm_tpc, gaps[RETURN], unlock)
                    returned_blocks = len(segments) - unlock
                    status = "available"
                else:
                    effective = STEPWISE
                    status = "uncertain" if any(abs(dt) <= self.epsilon + TOL for dt in deltas) else "unavailable"
        release = self.overheads.release_first_ms if c.start == 0 else self.overheads.release_later_ms
        obs = self.overheads.publish_serial_ms if mode == SERIAL else self.overheads.publish_corun_ms
        pred_publish = release + tv + obs
        # On the last cycle the host observes the publication event before joining
        # the two streams, so observation and notification can overlap.
        pred_joint = release + max(te, tv) + self.overheads.wall_tail_ms
        if c.end == END:
            pred_joint = max(pred_joint, pred_publish)
        return Timing(c, te + release, tv + release, pred_joint, pred_publish, te, tv,
                      max(deltas, default=None), deltas, returned_blocks > 0, status,
                      len(segments) - returned_blocks if returned_blocks else None, returned_blocks, effective)
