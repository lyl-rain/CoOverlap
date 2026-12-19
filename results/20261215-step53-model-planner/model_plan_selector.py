"""Offline fixed-release planner and Step 5.3 budget/ablation runner."""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

from candidate_evaluator import TOL, Evaluator, load_model, load_overheads
from candidate_generator import END, FIXED, MODES, RETURN, SERIAL, STEPWISE, board_evidence, generate

REFERENCE_SPLIT = (3, 2, 3, 2, 3, 2, 3)
FIGURE_BUDGETS = (180, 185, 190, 200)
CHANGE_COLUMNS = ("scope", "strategy", "previous_budget_ms", "budget_ms", "previous_k", "k",
                  "previous_plan", "plan", "previous_quota", "quota", "previous_modes", "modes")


@dataclass(frozen=True)
class Plan:
    edges: tuple = ()
    slack: float = math.inf
    publish: float | None = None

    @property
    def k(self):
        return len(self.edges)


def stable(edge):
    c = edge.candidate
    return (not c.evidence, len(c.segments), MODES.index(c.mode), c.vlm_tpc, c.pg_parts, c.start)


def rank(plan):
    return (plan.k, round(plan.publish or 0.0, 9), -round(plan.slack, 9),
            tuple(stable(x) for x in plan.edges))


class Selector:
    def __init__(self, edges, end=END):
        self.end = end
        self.by_start = defaultdict(list)
        for edge in edges:
            self.by_start[edge.candidate.start].append(edge)

    def solve(self, period, margin, expert_deadline=None, expert_margin=0.0, selection_threshold=None):
        """Best prefix is shortest, then has highest bottleneck slack. Compare publication only at END."""
        plans = [Plan()] + [None] * self.end
        for i in range(self.end):
            prefix = plans[i]
            if prefix is None:
                continue
            options = []
            serial = {}
            for edge in self.by_start[i]:
                c = edge.candidate
                slack = min(edge.slacks(period, margin, expert_deadline, expert_margin))
                if slack < -TOL:
                    continue
                options.append((edge, slack))
                if selection_threshold is not None and c.mode == SERIAL:
                    serial[c.end] = min(edge.pred_joint, serial.get(c.end, math.inf))
            for edge, slack in options:
                c = edge.candidate
                if c.mode != SERIAL and c.end in serial and serial[c.end] - edge.pred_joint <= selection_threshold + TOL:
                    continue
                k = prefix.k + 1
                final = c.end == self.end
                current = plans[c.end]
                if current is not None and k > current.k:
                    continue
                candidate = Plan(prefix.edges + (edge,), min(prefix.slack, slack),
                                 (k - 1) * period + edge.pred_publish if final else None)
                if current is None or rank(candidate) < rank(current):
                    plans[c.end] = candidate
        return plans


def make_selectors(timings, measured_only):
    pool = [x for x in timings if x.candidate.evidence or not measured_only]
    basic = [x for x in pool if len(x.candidate.pg_parts) <= 1 and x.candidate.mode in (SERIAL, FIXED)]
    fixed = [x for x in basic if x.candidate.mode == FIXED]
    serial = [x for x in basic if x.candidate.mode == SERIAL]
    by_quota = {q: Selector(x for x in fixed if x.candidate.vlm_tpc == q) for q in range(1, 8)}
    return {
        "A0": (Selector(serial),),
        "A1": (by_quota[2],),
        "A2": tuple(by_quota.values()),
        "A3_fixed_only": (Selector(fixed),),
        "A3": (Selector(basic),),
        "A4": (Selector(x for x in pool if x.candidate.mode != RETURN),),
        "A5": (Selector(pool),),
    }


def fixed_reference(timings, period, margin, expert_deadline, expert_margin):
    by_key = {x.candidate.key: x for x in timings}
    first = by_key[0, 1, (), 8, SERIAL]
    route = [first]
    pos = 1
    for n in REFERENCE_SPLIT:
        route.append(by_key[pos, pos + n, (n,), 8, SERIAL])
        pos += n
    assert pos == END
    slack = min(s for x in route for s in x.slacks(period, margin, expert_deadline, expert_margin))
    # Keep the historical path in the CSV even when it fails a deadline.
    return Plan(tuple(route), slack, (len(route) - 1) * period + route[-1].pred_publish)


def signature(plan):
    return tuple(x.candidate.id for x in plan.edges) if plan is not None else ()


def plan_row(study, scope, strategy, budget, margin, args, plan, feasible, progress):
    route = plan.edges if plan else ()
    last = route[-1] if route else None
    min_joint = min((x.slacks(budget, margin, args.expert_deadline, args.expert_margin)[0] for x in route), default=None)
    min_expert = min((x.slacks(budget, margin, args.expert_deadline, args.expert_margin)[1] for x in route), default=None)
    quotas = sorted({x.candidate.vlm_tpc for x in route if x.candidate.mode != SERIAL})
    return dict(study=study, scope=scope, strategy=strategy, budget_ms=budget, margin_ms=margin,
                expert_deadline_ms=args.expert_deadline, expert_margin_ms=args.expert_margin,
                epsilon_ms=args.epsilon, feasible=feasible, k=plan.k if feasible else None,
                planned_k=plan.k if plan else None, publish_ms=plan.publish if feasible else None,
                specified_path_publish_ms=plan.publish if plan else None,
                publish_last_ms=last.pred_publish if last else None, min_slack_ms=plan.slack if plan else None,
                min_joint_slack_ms=min_joint, min_expert_slack_ms=min_expert,
                max_expert_ms=max((x.pred_expert for x in route), default=None),
                partition=" | ".join(x.candidate.label for x in route), vlm_tpc="|".join(str(x.candidate.vlm_tpc) for x in route),
                modes="|".join(x.candidate.mode for x in route), uniform_tpc=quotas[0] if len(quotas) == 1 else None,
                return_cycles=sum(x.return_available for x in route),
                returned_blocks=sum(x.returned_blocks for x in route),
                extrapolated_cycles=sum(not x.candidate.evidence for x in route),
                uses_extrapolation=any(not x.candidate.evidence for x in route) if route else None,
                prefix_units_within_3_cycles=progress, pg_layers_within_3_cycles=max(0, progress - 1) if progress is not None else None,
                candidate_ids=json.dumps(signature(plan), ensure_ascii=False))


def solve_all(selectors, reference, budget, margin, args, study):
    rows = []
    for scope, methods in selectors.items():
        for name, solvers in methods.items():
            prefixes = [s.solve(budget, margin, args.expert_deadline, args.expert_margin, args.selection_threshold) for s in solvers]
            plan = min((ls[END] for ls in prefixes if ls[END] is not None), key=rank, default=None)
            progress = max(i for ls in prefixes for i, p in enumerate(ls) if p is not None and p.k <= 3)
            rows.append(plan_row(study, scope, name, budget, margin, args, plan, plan is not None, progress))
        ref = fixed_reference(reference, budget, margin, args.expert_deadline, args.expert_margin)
        rows.append(plan_row(study, scope, "REF", budget, margin, args, ref, ref.slack >= -TOL, None))
    return rows


def export(path, rows, columns=None):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]) if rows else columns)
        writer.writeheader()
        writer.writerows(rows)


def changes(curves):
    by_key = {}
    for r in curves:
        by_key.setdefault((r["scope"], r["strategy"]), []).append(r)
    changed = []
    for (scope, strategy), curve in by_key.items():
        for a, b in zip(curve, curve[1:]):
            if (a["candidate_ids"], a["feasible"]) == (b["candidate_ids"], b["feasible"]):
                continue
            changed.append(dict(scope=scope, strategy=strategy, previous_budget_ms=a["budget_ms"],
                                budget_ms=b["budget_ms"], previous_k=a["k"], k=b["k"],
                                previous_plan=a["partition"], plan=b["partition"],
                                previous_quota=a["vlm_tpc"], quota=b["vlm_tpc"],
                                previous_modes=a["modes"], modes=b["modes"]))
    return changed


def nonnegative(value):
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError("expected a finite nonnegative number")
    return number


def main():
    default_out = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="original CoOverlap2 results")
    parser.add_argument("--out", type=Path, default=default_out)
    parser.add_argument("--margin", type=nonnegative, default=3.0)
    parser.add_argument("--epsilon", type=nonnegative, default=2.0)
    parser.add_argument("--expert-deadline", type=nonnegative)
    parser.add_argument("--expert-margin", type=nonnegative, default=0.0)
    parser.add_argument("--selection-threshold", type=nonnegative,
                        help="optional local co-run gain gate when a same-workload serial edge is also feasible")
    parser.add_argument("--candidate-budget", type=nonnegative, default=190.0)
    parser.add_argument("--calibration", choices=("Full-72", "Light-28", "Light-23"), default="Full-72")
    parser.add_argument("--model", choices=("abs", "lin", "tab"), default="abs")
    args = parser.parse_args()
    results, out = args.results.resolve(), args.out
    out.mkdir(exist_ok=True, parents=True)
    overheads, sample_sizes = load_overheads(results)
    model = load_model(results, scheme=args.calibration, family=args.model)
    evaluator = Evaluator(*model, overheads, epsilon=args.epsilon)
    predictions = [evaluator.evaluate(c) for c in generate(board_evidence(results))]
    selectors = {scope: make_selectors(predictions, scope == "measured") for scope in ("all", "measured")}
    reference = [x for x in predictions if x.candidate.mode == SERIAL and len(x.candidate.pg_parts) <= 1]
    candidates = [x.export(args.candidate_budget, args.margin, args.expert_deadline, args.expert_margin)
                  for x in predictions]

    base = [r for p in range(150, 221) for r in solve_all(selectors, reference, p, args.margin, args, "budget")]
    coarse = changes(base)
    intervals = sorted({(int(r["previous_budget_ms"]), int(r["budget_ms"])) for r in coarse})
    tenths = sorted({tick for a, b in intervals for tick in range(10 * a, 10 * b + 1)})
    fine = [r for p in tenths for r in solve_all(selectors, reference, p / 10, args.margin, args, "fine")]
    fine_changes = [r for r in changes(fine) if round(r["budget_ms"] - r["previous_budget_ms"], 6) == 0.1]
    margin_scan = [r for p in FIGURE_BUDGETS for delta in range(7)
                   for r in solve_all(selectors, reference, p, delta, args, "margin")]

    edge_lookup = {x.candidate.id: x for x in predictions}
    periods = []
    for r in (*base, *fine, *margin_scan):
        for j, id_ in enumerate(json.loads(r["candidate_ids"])):
            edge = edge_lookup[id_]
            periods.append(dict(study=r["study"], strategy=r["strategy"], scope=r["scope"], budget_ms=r["budget_ms"],
                                margin_ms=r["margin_ms"], plan_feasible=r["feasible"], cycle=j + 1,
                                release_ms=j * r["budget_ms"], **edge.export(
                                    r["budget_ms"], r["margin_ms"], args.expert_deadline, args.expert_margin)))
    counts = Counter((r["mode"], r["extrapolation"]) for r in candidates)
    manifest = dict(model=args.model, calibration=args.calibration, serial="Step 5.1 S1",
                    margin_ms=args.margin, epsilon_ms=args.epsilon, candidate_budget_ms=args.candidate_budget,
                    expert_deadline_ms=args.expert_deadline, expert_margin_ms=args.expert_margin,
                    selection_threshold_ms=args.selection_threshold,
                    overheads=asdict(overheads), overhead_sample_sizes=sample_sizes,
                    candidate_inventory=[dict(mode=mode, extrapolation=ex, n=n)
                                         for (mode, ex), n in sorted(counts.items())])
    (out / "experiment.json").write_text(json.dumps(manifest, indent=2) + "\n")
    for name, rows, columns in (
        ("candidates.csv", candidates, None), ("budget_scan.csv", base, None),
        ("fine_scan.csv", fine, list(base[0])), ("plan_changes.csv", fine_changes, CHANGE_COLUMNS),
        ("margin_scan.csv", margin_scan, None), ("plan_periods.csv", periods, None),
    ):
        export(out / name, rows, columns)
        print(f"{name}: {len(rows):,} rows")


if __name__ == "__main__":
    main()
