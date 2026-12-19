#!/usr/bin/env python3
"""Step 5.1 (the user's request of 2026-12-15, "修正串行基线") — the serial baseline of the performance model, as an interface.

A serial execution is the Expert job on the whole GPU, then the VLM group on the whole GPU. Where 'serial' is a candidate
(SEL-1, SEL-2) the selector keeps it unless a co-run's predicted gain exceeds the margin, so a serial time that is too low
turns a right co-run into a wrong 'serial'. Two ways to read the serial time, one interface:

  S0  "curve"     the original. 10 x the Expert's solo curve at 8 TPCs + the sum over the group's segments of
                  layers x the block's solo curve at 8 TPCs. The curves (stage A, form A2) are fitted on the calibration's
                  solo cells and READ AT 8 TPCs: outside the calibrated quotas for a configuration without an 8-TPC row,
                  and 3-6 % below the measured cell even with it (Step 4, compare_report.txt section D).
  S1  "measured"  the full-GPU cells the calibration at hand measured: the Expert's step, SigLIP, and one representative
                  PG block. A PG segment of any layer count is layers x the representative's measured time per layer. No
                  curve, no fitted parameter, nothing from another calibration.

perf_models.py and fit_and_validate.py of Step 1 are imported read-only (their hashes are frozen in the protocols of
Steps 1-4). S0 is the arithmetic of their call sites (fit_and_validate.predict_serial, calib.decide, Step 4's design.py)
and reproduces them bit for bit; run_s51.py checks that before it evaluates anything.

    SerialBaseline("S0", solo=info["solo"]).serial([("pg", 6)])
    SerialBaseline("S1", cells=full_gpu_cells(rows)).serial([("sig", 1), ("pg", 3)])     rows = a calibration's solo rows

A solo row is calib.SOLO's shape: w (the block), cls ("expert" / "sig" / "pg"), layers, q, t (the block's median solo time),
unit (t / layers: an Expert step, a SigLIP, a PG layer). SigLIP is one unit; the Expert's job is ten steps.
"""
import statistics as st

METHODS = ("S0", "S1")
FULL_GPU = 8
EXPERT_STEPS = 10


def full_gpu_cells(rows, order=()):
    """The whole-GPU cells of one calibration from its solo rows: every row measured at 8 TPCs. order names the PG blocks
    in the order the representative is taken (the configuration's own list); a block not in it comes last, in row order."""
    cells = [dict(r) for r in rows if int(r["q"]) == FULL_GPU]
    if not cells:
        raise ValueError("no whole-GPU (8-TPC) cell in these rows: S1 needs the calibration's own full-GPU measurements")
    return cells, list(order)


def _pg_order(cells, order):
    names = []
    for c in cells:
        if c["cls"] == "pg" and c["w"] not in names:
            names.append(c["w"])
    return sorted(names, key=lambda w: (order.index(w) if w in order else len(order), names.index(w)))


class SerialBaseline:
    """The serial time of a VLM group as one calibration reads it. method "S0" (the original; default) or "S1"."""

    def __init__(self, method="S0", solo=None, cells=None, order=()):
        if method not in METHODS:
            raise ValueError(f"method {method!r}: one of {METHODS}")
        self.method = method
        if method == "S0":
            if solo is None:
                raise ValueError("S0 needs the calibration's solo model (its stage-A curves)")
            if cells:
                raise ValueError("S0 reads the curves only: no cells")
            self.solo, self.cells, self.rep = solo, [], None
            return
        if solo is not None or not cells:
            raise ValueError("S1 needs the whole-GPU cells of the calibration at hand, and no curve")
        self.solo = None
        self.cells = list(cells)
        e = [c for c in self.cells if c["cls"] == "expert"]
        s = [c for c in self.cells if c["cls"] == "sig"]
        pg = [c for c in self.cells if c["cls"] == "pg"]
        missing = [n for n, got in (("the Expert's step", e), ("SigLIP", s), ("a PG block", pg)) if not got]
        if missing:
            raise ValueError("S1 needs, measured on the whole GPU: " + ", ".join(missing))
        self.expert_step = st.mean(c["unit"] for c in e)          # ms a step
        self.siglip = st.mean(c["t"] for c in s)                  # SigLIP is one unit
        names = _pg_order(self.cells, order)
        self.pg_measured = {w: st.mean(c["unit"] for c in pg if c["w"] == w) for w in names}   # ms a layer, per block measured
        self.rep = names[0]
        self.per_layer = self.pg_measured[self.rep]

    def expert(self):
        """The Expert job alone on the whole GPU, ms."""
        return self.solo.w_expert(FULL_GPU) if self.method == "S0" else EXPERT_STEPS * self.expert_step

    def vlm(self, segments):
        """The VLM group alone on the whole GPU, ms. segments: [(kind, layers)]; SigLIP is one unit ("sig", 1)."""
        if self.method == "S0":
            return sum(l * self.solo.w_vlm(k, 1, FULL_GPU) for k, l in segments)
        return sum(self.siglip if k == "sig" else l * self.per_layer for k, l in segments)

    def serial(self, segments):
        """The serial execution: the Expert job, then the group. ms."""
        return self.expert() + self.vlm(segments)

    def describe(self):
        if self.method == "S0":
            return "S0: 10 x curve_expert(8) + layers x curve(8)"
        return f"S1: 10 x {self.expert_step:.3f} (Expert step @8) ; SigLIP {self.siglip:.3f} ; per PG layer {self.per_layer:.4f} ({self.rep})"


def regret_of(entry, measured, candidates):
    """The Regret of a chosen entry in measured ms: the chosen execution's measured joint less the best measured joint among
    the scheme's candidates. measured: {"serial": ms, q: ms}."""
    val = lambda e: measured["serial"] if e == "serial" else measured[e]  # noqa: E731
    return val(entry) - min(val(e) for e in candidates)
