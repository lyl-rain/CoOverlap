#!/usr/bin/env python3
"""What the smoke stage of Step 6.3 said, read item by item from the batch folder (reads only; Mac side).

    python3 -B on_smoke.py            -> smoke_table.txt (and the same on stdout)
    python3 -B on_smoke.py <folder>   the same on another copy of the batch folder (a dry run's sandbox)

Per item (the three smokes, the two overhead windows; a formal window too once it is there): the check's verdict, the
path, a kind's cycle medians, the appends (asked / made / refused, the layers per refresh, by tick), the append's cost
as the tool recorded it (both_done_ms = the tick's release -> both jobs done; append_host_ms = host clock, rule +
launch; append_gap_ms = GPU clock, the both-done stamp -> the first appended graph), KV completion / first consumption /
first action, the violation rates. The supplementary statistics of the formal windows are on_stats63.py's. Against Step 6.1's four-period windows at 190 and 200 ms where their folder is beside.
"""
import csv
import json
import pathlib
import sys

HERE = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else pathlib.Path(__file__).resolve().parent)
sys.path.insert(0, str(HERE))
import on  # noqa: E402

S61 = {190: "s61-k4_ref-190-r1", 200: "s61-k4_ref-200-r1"}
OUT = []
emit = OUT.append


def q(v, p):
    return on.quantile(v, p) if v else float("nan")


def hist(values):
    out = {}
    for x in values:
        out[x] = out.get(x, 0) + 1
    return "{" + ", ".join(f"{k}×{v}" for k, v in sorted(out.items(), key=lambda kv: str(kv[0]))) + "}"


def step61(period):
    """Step 6.1's four-period window at this budget, where its folder is beside: its blocks' cycle medians."""
    folder = HERE.parent / "20261216-step61-static-plans" / S61[period]
    file = folder / f"periods_P{period:g}.csv"
    if not file.exists():
        return None
    kinds = {}
    for r in csv.DictReader(open(file)):
        if r["refresh"] != "" and r["blocks"]:
            kinds.setdefault(r["blocks"], []).append(float(r["period_response_ms"]) - float(r["wake_late_ms"]))
    return {k: q(v, .5) for k, v in kinds.items()}, folder.name


def paths(counted):
    """The refreshes' paths as text: a refresh = its ticks' edges, an appended layer count in brackets; how many of each."""
    made = {}
    for r in counted:
        made.setdefault(int(r["refresh"]), {})[int(r["tick"])] = (int(r["n_blocks"]), len(r["appended"].split("+")) if r["appended"] else 0)
    count = {}
    for refresh in sorted(made):
        text = " | ".join(f"{n}{'[+%d]' % a if a else ''}" for t, (n, a) in sorted(made[refresh].items()))
        count[text] = count.get(text, 0) + 1
    return "; ".join(f"{k} ×{v}" for k, v in sorted(count.items(), key=lambda kv: -kv[1]))


def show(kind, window):
    name = window if kind == "window" else f"{kind}-{window}"
    folder = HERE / name
    spec = on.window(window)
    if not (folder / "summary_replay.json").exists():
        emit(f"\n{name}: not measured (or not passed)")
        return
    rows, failed, f = on.check(folder, window)
    env = json.loads((folder / "summary_replay.json").read_text())["environment"]
    memory = env.get("memory") or {}
    period = float(spec["budget_ms"])
    file = next(folder.glob("periods_P*.csv"))
    pr = [r for r in csv.DictReader(open(file)) if r["period"] != ""]
    counted = [r for r in pr if r["refresh"] != ""]
    emit(f"\n== {name}  ({spec['policy']} / {spec['append']}, X = {spec['loss_ms']}, P = {period:g} ms): "
         f"{'PASS' if not failed else 'FAIL'} ({len(rows)} rows checked)" + (f"; failed: {[r[1] for r in failed]}" if failed else ""))
    emit(f"   periods {len(counted)}, refreshes {f['started']}, unfinished {f['unfinished']}, k {f['k_median']:g} {hist(f['k'])} (expected {spec['k_expected']}); "
         f"first decision {f['first_decision']}; violations first tick E {f['first_tick']['expert_rate']:.1f} % J {f['first_tick']['joint_rate']:.1f} %, "
         f"all periods E {f['periods']['expert_rate']:.1f} % J {f['periods']['joint_rate']:.1f} %")
    emit(f"   graph capture {env.get('capture_seconds')} s; peak RSS {memory.get('peak_rss_gib')} GiB, torch reserved peak {memory.get('torch_max_reserved_gib')} GiB")
    emit(f"   the refreshes' paths (an edge's layers[+ appended]): {paths(counted)}")
    emit("   the edge a tick ran (counted periods):")
    seen = []
    for r in counted:
        key = (int(r["tick"]), r["blocks"], r["execution"], r["edge"], r["origin"], r["appended"])
        if key not in seen:
            seen.append(key)
            same = [x for x in counted if (int(x["tick"]), x["blocks"], x["execution"], x["edge"]) == key[:4]]
            cycle = [float(x["period_response_ms"]) - float(x["wake_late_ms"]) for x in same]
            exp = [float(x["expert_ms"]) for x in same]
            both = [float(x["both_done_ms"]) for x in same if x["both_done_ms"] != ""]
            emit(f"     tick {key[0]}  {key[1]:42s} {key[2]:7s} tpcs {r['vlm_tpcs']}/{r['expert_tpcs']}  {key[3]:24s} {key[4]:8s} appended {key[5] or '—':12s}"
                 f" cycle p50/p99/max {q(cycle, .5):7.2f} / {q(cycle, .99):7.2f} / {max(cycle):7.2f}  Expert p50 {q(exp, .5):7.2f}  n {len(cycle)}"
                 + (f"  both-done p50/p99/max {q(both, .5):7.2f} / {q(both, .99):7.2f} / {max(both):7.2f}" if both else ""))
    kinds = ", ".join(f"{k} {'—' if v['cycle'] is None else format(v['cycle'], '.2f')}" for k, v in f["kinds"].items())
    emit("   a kind's cycle medians: " + (kinds if kinds else "—"))
    ref = step61(period)
    if ref and kind == "smoke":
        emit(f"   Step 6.1's four-period window {ref[1]} at {period:g} ms, cycle medians by block: " + ", ".join(f"{k} {v:.2f}" for k, v in ref[0].items()))
    if spec["append"] != "none":
        asked = [r for r in counted if r["both_done_ms"] != ""]
        made = [r for r in asked if r["appended"] != ""]
        emit(f"   appends: asked {len(asked)} periods, made {len(made)} ({f['appended_layers']} layers in all; per refresh p50 "
             f"{f['appended_per_refresh']['median'] if f['appended_per_refresh'] else '—'}, expected {spec['appended_per_refresh']}); refused {len(asked) - len(made)}")
        per = {}
        for r in made:
            per.setdefault(int(r["tick"]), []).append(len(r["appended"].split("+")))
        for t in sorted(per):
            emit(f"     tick {t}: appended layers per period {hist(per[t])}")
        cycle_a = [float(x["period_response_ms"]) - float(x["wake_late_ms"]) for x in made]
        if cycle_a:
            emit(f"   the tick's cycle with an append:    p50/p99/max {q(cycle_a, .5):.2f} / {q(cycle_a, .99):.2f} / {max(cycle_a):.2f}  (n {len(cycle_a)})")
        if len(asked) > len(made):
            cycle_b = [float(x["period_response_ms"]) - float(x["wake_late_ms"]) for x in asked if x["appended"] == ""]
            both_b = [float(x["both_done_ms"]) for x in asked if x["appended"] == ""]
            emit(f"   the tick's cycle where none fitted: p50/p99/max {q(cycle_b, .5):.2f} / {q(cycle_b, .99):.2f} / {max(cycle_b):.2f}  (n {len(cycle_b)}); "
                 f"their both-done {q(both_b, .5):.2f}–{max(both_b):.2f}")
    for key, title in (("both_done_ms", "both_done_ms   the tick's release -> both jobs done (host clock; what the decision saw)"),
                       ("append_gap_ms", "append_gap_ms  both done -> the first appended graph (GPU clock) = h as the GPU sees it"),
                       ("append_host_ms", "append_host_ms the rule + the launch (host clock)")):
        got = f.get(key)
        if isinstance(got, dict):
            emit(f"   {title}: min {got['min']:.4f} p50 {got['median']:.4f} p99 {got['p99']:.4f} max {got['max']:.4f} (n {got['n']})")
    for r in rows:
        if "追加开销" in r[1]:
            emit(f"   the check's row {r[1]}: {r[3] if len(r) > 3 else r}")
    for key, title in (("kv_ready_ms", "KV completion (t_publish)"), ("t_consume_ms", "first consumption"), ("t_action_ms", "first action")):
        v = f.get(key)
        if isinstance(v, dict) and v.get("n"):
            emit(f"   {title}: min {v['min']:.2f} p50 {v['median']:.2f} p99 {v['p99']:.2f} max {v['max']:.2f} (n {v['n']})")
    emit(f"   expected: path {spec['path']}; k {spec['k_expected']}; KV ready {spec['kv_ready_ms']}; first action {spec['first_action_ms']}")


def main():
    emit("Step 6.3 — the board's stage read item by item (on_smoke.py; the smoke stage: three smokes and two overhead windows; a formal window once it is there)")
    emit("=" * 112)
    for kind, window in [("smoke", w) for w in on.SMOKES] + [("overhead", w) for w, _ in on.OVERHEAD] + [("window", w["window"]) for w in on.windows()]:
        show(kind, window)
    text = "\n".join(OUT) + "\n"
    print(text, end="")
    if len(sys.argv) <= 1:
        (HERE / "smoke_table.txt").write_text(text)


if __name__ == "__main__":
    main()
