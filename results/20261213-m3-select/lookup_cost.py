#!/usr/bin/env python3
"""What a plan's period costs the host over a plain mode's — the lookup of the period's entry and the switch to its
side — timed on the real code without a GPU. Run it on the board after the batch (no lock, no GPU), never while
windows are timed.

SelectReplay, read out of pi05/replay_run.py, on an object with what its __init__ leaves (the entries and the sides
of a plan) and a base Replay.period that does nothing. So what is timed is all the select mode adds to a period on
the host: the lookup of the period's entry (self.of, the check that a period's sub-blocks share one, self.side_of),
the side switch (_under: the side's mode, quota, job graphs and SMs in place of the run's; _restore), and the
record's plan_entry and restricted. The GPU side of a quota switch has nothing to time here: a period's graphs were
captured under their masks once, and to switch quotas is to launch other graphs — the batch's windows show that side
(select_table.py, sections 4a and 4c).

Printed with it: the CPU's frequency while this ran (the number is a host one), and for scale the wake-up's own
lateness in windows given (--windows): r_j -> the launch, inside which this cost lies.

Usage: lookup_cost.py [<path to replay_run.py>] [--plans DIR] [--calls 100000] [--repeats 7]
                      [--windows <folder>...] [--out FILE]
"""
import argparse
import ast
import csv
import pathlib
import sys
import time

BLOCKS = ["siglip", "pg0", "pg1", "pg2", "pg3", "pg4", "pg5", "pg6"]
NAMES = ("S", "F", "SEL-1", "SEL-2")


def class_from(source):
    """SelectReplay of the real source over a base whose period does nothing."""
    tree = ast.parse(source)
    select = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "SelectReplay")
    ns = {"TPCS": 8}

    class Replay:
        def period(self, names, force_fixed=False):
            return {"restricted": ""}

    ns["Replay"] = Replay
    exec(ast.get_source_segment(source, select), ns)
    return ns["Replay"], ns["SelectReplay"]


def plan_of(path):
    return {row.split(",")[0]: (row.split(",")[1], int(row.split(",")[2]), int(row.split(",")[3]))
            for row in pathlib.Path(path).read_text().splitlines() if row and not row.startswith(("#", "block"))}


def make(SelectReplay, plan):
    """A SelectReplay with the attributes its __init__ leaves for `plan`, as tests/test_plan_select.py builds them."""
    r = SelectReplay.__new__(SelectReplay)
    r.mode, r.quota, r.expert_key, r.job, r.jobs, r.vlm_sms, r.expert_sms = "select", None, None, {}, None, [], []
    r.of = dict(plan)
    r.side_of = {name: "serial" if e[0] == "serial" else str(e[1]) for name, e in plan.items()}
    r.sides = {"serial": ("serial", None, None, {}, None, [], [])}
    for q in sorted({e[1] for e in plan.values() if e[0] == "co-run"}):
        r.sides[str(q)] = ("fixed", q, ("expert", q), {}, [{"graph": 0}, {"graph": 1}], list(range(2 * q)), list(range(2 * q, 16)))
    return r


def cpus_khz():
    """the CPU clusters' frequency now (the board's sysfs; none on another machine)"""
    try:
        return [int(p.read_text().split()[0]) for p in sorted(pathlib.Path("/sys/devices/system/cpu/cpufreq").glob("policy*/scaling_cur_freq"))]
    except (OSError, ValueError):
        return []


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("replay", nargs="?", default=str(pathlib.Path(__file__).resolve().parents[2] / "pi05" / "replay_run.py"))
    ap.add_argument("--plans", type=pathlib.Path, default=pathlib.Path(__file__).resolve().parent / "plans")
    ap.add_argument("--calls", type=int, default=100000)
    ap.add_argument("--repeats", type=int, default=7, help="how many passes a figure is the minimum over")
    ap.add_argument("--windows", action="append", default=[], type=pathlib.Path)
    ap.add_argument("--out", type=pathlib.Path)
    args = ap.parse_args()
    Replay, SelectReplay = class_from(pathlib.Path(args.replay).read_text())
    lines = [f"on {sys.executable} (Python {sys.version.split()[0]}), {sys.platform}; no lock, no GPU; "
             f"the CPU clusters at {cpus_khz() or '—'} kHz when this began; {args.repeats} passes of {args.calls} periods a figure, the lowest taken; "
             "the sub-blocks in chain order",
             "what is timed: the lookup of the period's entry, the side switch (_under, _restore), the base period (a no-op here), "
             "the record's plan_entry and restricted"]

    def per_call(fn):
        began = time.perf_counter_ns()
        for i in range(args.calls):
            fn(i)
        return (time.perf_counter_ns() - began) / args.calls

    objects = {"S": make(SelectReplay, plan_of(args.plans / "plan_S.csv"))}
    for name in NAMES[1:]:
        if (args.plans / f"plan_{name}.csv").exists():
            objects[name] = make(SelectReplay, plan_of(args.plans / f"plan_{name}.csv"))
    labels = {name: [r.side_of[b] for b in BLOCKS] for name, r in objects.items()}
    whole = {name: [] for name in objects}
    switch = {name: [] for name in objects}
    for _ in range(args.repeats):   # the plans in turn, pass after pass, so whatever drifts drifts on all alike
        for name, r in objects.items():
            r.period([BLOCKS[0]])   # warm
            whole[name].append(per_call(lambda i, r=r: r.period([BLOCKS[i % 8]])))
            switch[name].append(per_call(lambda i, r=r, name=name: r._restore(r._under(labels[name][i % 8]))))
    added = {}
    for name in objects:
        added[name] = (min(whole[name]), min(switch[name]))
        lines.append(f"  {name:6s} a period: {added[name][0]:6.0f} ns — of which the side switch alone (put the side in place, take it "
                     f"out again): {added[name][1]:5.0f} ns; the lookup of the entry, the check and the record with it: "
                     f"{added[name][0] - added[name][1]:5.0f} ns")
    for folder in args.windows:
        path = next(folder.glob("periods_P*.csv"), None)
        if not path:
            continue
        late = sorted(float(row["wake_late_ms"]) * 1e3 for row in csv.DictReader(open(path)))   # µs
        p50, p99 = late[len(late) // 2], late[int(0.99 * (len(late) - 1))]
        name = next((n for n in added if folder.name.startswith(f"plan-{n}-")), None)
        cost = added[name][0] if name else max(v[0] for v in added.values())
        lines.append(f"  for scale, {folder.name}: the wake-up's lateness (r_j -> the launch, where this cost lies) p50 {p50:.0f} µs, "
                     f"p99 {p99:.0f} µs; this plan's {cost:.0f} ns a period is {cost / 1e3 / p50 * 100:.3f} % of the p50, "
                     f"{cost / 1e6 / 180 * 100:.6f} % of a 180 ms period")
    text = "\n".join(lines) + "\n"
    print(text, end="")
    if args.out:
        args.out.write_text(text)


if __name__ == "__main__":
    main()
