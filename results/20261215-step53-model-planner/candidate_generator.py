"""Enumerate ordered SigLIP/PG period workloads and attach matching board evidence."""
import csv
import json
from collections import defaultdict
from dataclasses import dataclass
from itertools import accumulate

TOTAL_LAYERS = 18
END = TOTAL_LAYERS + 1
SERIAL, FIXED, STEPWISE, RETURN = "Serial", "Fixed", "Fixed-stepwise", "Return-stepwise"
MODES = (SERIAL, FIXED, STEPWISE, RETURN)


@dataclass(frozen=True)
class Candidate:
    start: int  # Chain prefix: 0 precedes SigLIP, 1 precedes PG0.
    end: int
    pg_parts: tuple[int, ...]
    vlm_tpc: int
    mode: str
    evidence: tuple[str, ...] = ()

    @property
    def segments(self):
        return ((("sig", 1),) if self.start == 0 else ()) + tuple(("pg", n) for n in self.pg_parts)

    @property
    def expert_tpc(self):
        return 8 if self.mode == SERIAL else 8 - self.vlm_tpc

    @property
    def start_layer(self):
        return max(0, self.start - 1)

    @property
    def end_layer(self):
        return self.end - 1

    @property
    def label(self):
        return "+".join((["SigLIP"] if self.start == 0 else []) + [str(n) for n in self.pg_parts])

    @property
    def key(self):
        return self.start, self.end, self.pg_parts, self.vlm_tpc, self.mode

    @property
    def id(self):
        return f"{self.start}-{self.end}/{self.label}/{self.vlm_tpc}/{self.mode}"


def read_csv(path):
    with path.open(newline="") as stream:
        yield from csv.DictReader(stream)


def generate(evidence):
    for start in range(END):
        for end in range(start + 1, END + 1):
            layers = end - max(1, start)
            partitions = [(layers,)] if layers else [()]
            partitions.extend((cut, layers - cut) for cut in range(1, layers))
            for parts in partitions:
                n_segments = (start == 0) + len(parts)
                for mode in MODES:
                    if mode in (STEPWISE, RETURN) and n_segments < 2:
                        continue
                    for q in (8,) if mode == SERIAL else range(1, 8):
                        key = start, end, parts, q, mode
                        yield Candidate(*key, tuple(sorted(evidence.get(key, ()))))


def replay_sources(results):
    for period in (180, 185):
        for mode, q, name in ((SERIAL, 8, "serial"), (FIXED, 2, "fixed")):
            yield (results / "20261212-lifecycle" / f"lv-{name}-P{period}", period, mode, q)
    for period in (185, 190):
        for name in ("C", "D"):
            yield (results / "20261214-k3-feasibility-l9" / f"k3-{name}-{period}", period, FIXED, None)
    for name, period in (("s2-max-clean-P180", 180), ("s4-max-clean-P200-r1", 200)):
        yield (results / "20261212-budget-cpu" / name, period, SERIAL, 8)
    yield (results / "20261213-serial-k4" / "s4b-max-clean-P200-r1", 200, SERIAL, 8)


def board_evidence(results):
    """An exact position, segment list, quota and launch policy must match a recorded cell."""
    evidence = defaultdict(set)

    def add(source, mode, q, pg_start, siglip, parts):
        # The planner starts SigLIP at chain prefix 0; a mixed cell that skips PG0
        # cannot establish coverage for that chain edge.
        if siglip and parts and pg_start != 0:
            return
        start = 0 if siglip else pg_start + 1
        end = pg_start + sum(parts) + 1
        evidence[start, end, tuple(parts), q, mode].add(source)

    ds = results / "20261214-perf-model-dataset"
    for name in ("pair_k8_grid.csv", "pair_granularity_heldout.csv"):
        for r in read_csv(ds / name):
            if r["mode"] not in ("serial", "fixed"):
                continue
            siglip = r["block_kind"] == "SigLIP"
            mode = SERIAL if r["mode"] == "serial" else FIXED
            add(name, mode, int(r["vlm_tpcs"]), 0 if siglip else int(r["start_layer"]),
                siglip, () if siglip else (int(r["layers"]),))

    for r in read_csv(ds / "pair_split_return_heldout.csv"):
        if r["workload_type"] != "two_segment_pg":
            continue
        mode = {"stepwise": STEPWISE, "pipeline": FIXED}[r["launch"]] if r["mode"] == "fixed" else RETURN
        add(r["source_batch"], mode, int(r["vlm_tpcs"]), int(r["start_layer"]), False,
            (int(r["front_layers"]), int(r["tail_layers"])))

    for r in read_csv(results / "20261215-step4-prospective" / "cells.csv"):
        pg_start, *parts, _ = map(int, r["block_layers"].split(","))
        mode = {"serial": SERIAL, "return": RETURN,
                "fixed": STEPWISE if r["launch"] == "stepwise" else FIXED}[r["mode"]]
        add("Step4/" + r["cell"], mode, int(r["q"]), pg_start, "siglip" in r["group"], parts)

    # Reconstruct true PG positions from the graphs named on each archived row.
    for folder, period, mode, q in replay_sources(results):
        summary = json.loads((folder / "summary_replay.json").read_text())
        lengths = summary["environment"]["block_layers"]
        starts = [0, *accumulate(lengths)]
        assert starts[-1] == TOTAL_LAYERS, folder
        for r in read_csv(folder / f"periods_P{period}.csv"):
            if not r["blocks"]:
                continue
            names = r["blocks"].split("+")
            siglip = names[0] == "siglip"
            indexes = [int(name[2:]) for name in names[int(siglip):]]
            pg_start = starts[indexes[0]] if indexes else 0
            parts = tuple(lengths[i] for i in indexes)
            assert sum(parts) == int(r["layers"]), r
            assert not indexes or indexes == list(range(indexes[0], indexes[-1] + 1)), r
            add(folder.name, mode, q if q is not None else int(r["vlm_tpcs"]), pg_start,
                siglip, parts)
    return evidence
