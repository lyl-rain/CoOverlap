#!/usr/bin/env python3
"""Step 6.2's tables and expectations — compiled on the Mac before anything runs on the board.

    python3 -B on_tables.py [--out online_table_draft.json] [--expect on_expectations_draft.txt] [--menu 1,2]

1. The frozen copies of Codex's scheduler (codex/: schedule.py, decisions.py, timing.csv; their sha256 in
   CODEX.sha256) are checked against the hashes; the tables are compiled from them and from nothing else.
2. Two decision tables at P = 180 ms, the guard profile (the five fits' maximum), δ = 3 ms, m_E = 0, D = P:
     quota   the original plan's layer boundaries (0-3, 3-9, 9-15, 15-19) at any quota of the capture menu or the
             serial 8 — the quotas whose graphs the executor captures; compiled over all of 1..7 it gives the same
             rows (asserted below), so the restriction hides nothing
     menu    every A3 edge whose quota is in the capture menu (--menu, 1,2) or the serial 8: `layers` and `full`
   with the original plan (SigLIP+2 | 6 | 6 | 4 at 2/6), every edge's times, and the append rules of Step 6.3.
   What the online executor reads on the board is this one JSON file (pi05/online_policy.py).
3. The policy's checks on the tables — the user's rule of 2026-12-16: lookup and dispatch need not be identical;
   what must hold is that every admitted edge an online decision launches is feasible at its delay, that a complete
   path remains after it, and that the decision loss is stated (ticks and minimum slack against the exact dispatch,
   and where the binned table differs from exact re-planning).
4. The deterministic expectation of every (policy, X) of the first round on the frozen times.

A draft until the granularity smoke on the board has confirmed the single-layer graphs' times and memory (the
user's rule of 2026-12-16); the formal table is this program's output after that.
"""
import argparse
import hashlib
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent                      # the tree: pi05/online_policy.py lives there
sys.path.insert(0, str(HERE / "codex"))        # the frozen copies, not Codex's own folder
sys.path.insert(0, str(ROOT / "pi05"))
import schedule                                # noqa: E402  (Codex's, frozen)
import decisions                               # noqa: E402
import online_policy                           # noqa: E402

PERIOD, MARGIN, EXPERT_MARGIN = 180.0, 3.0, 0.0
PROFILE = "guard"
PLAN = {0: "0-3/SigLIP+2/2/Fixed", 3: "3-9/6/2/Fixed", 9: "9-15/6/2/Fixed", 15: "15-19/4/2/Fixed"}
BOUNDARIES = {(0, 3), (3, 9), (9, 15), (15, 19)}
LOSSES = (0, 2, 5, 10, 15, 20)
JOIN_MS = 0.688            # the host's notification after both streams are done (Step 5.3's overhead table)
TYPICAL = {"first_tick_ms": 0.283283, "later_tick_ms": 0.0935835}


def sha256(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def verified_copies():
    """codex/ against CODEX.sha256; -> {name: sha256}."""
    out = {}
    for line in (HERE / "codex" / "CODEX.sha256").read_text().splitlines():
        want, name = line.split()
        got = sha256(HERE / "codex" / name)
        if got != want:
            raise SystemExit(f"codex/{name} is sha256 {got}, not the frozen {want}: the copies were changed — not "
                             "compiling from them")
        out[name] = want
    if set(out) != {"schedule.py", "decisions.py", "timing.csv"}:
        raise SystemExit(f"CODEX.sha256 names {sorted(out)}: schedule.py, decisions.py and timing.csv were expected")
    return out


def compile_tables(menu):
    edges = schedule.load(PROFILE)
    by_key = {(e.i, e.j, e.q): e for e in edges}
    for prefix, edge in PLAN.items():      # the original plan is in the timing table, from its prefix, at quota 2
        one = next((e for e in edges if e.id == edge), None)
        assert one is not None and one.i == prefix and one.q == 2, f"{edge} is not an edge of timing.csv at quota 2 from {prefix}"
    # the quota policy launches only quotas whose graphs the executor captures: the boundaries at the menu's quotas
    # or serial. Over all of 1..7 Codex's table is the same (checked row by row below): no row's first edge and no
    # path is at another quota, so the restriction takes nothing from the policy
    quota_allowed = {e.id for e in edges if (e.i, e.j) in BOUNDARIES and (e.q in menu or e.q == 8)}
    menu_allowed = {e.id for e in edges if e.q in menu or e.q == 8}
    tables = {"quota": decisions.compile_table(PERIOD, PROFILE, MARGIN, None, EXPERT_MARGIN, quota_allowed),
              "menu": decisions.compile_table(PERIOD, PROFILE, MARGIN, None, EXPERT_MARGIN, menu_allowed)}
    return edges, by_key, quota_allowed, menu_allowed, tables


def append_rules(by_key, menu_allowed):
    """Step 6.3's append on the single-layer granularity: R2 — every count of full-GPU layers that can fit in a
    period at all, by count; R3 — per prefix the counts after which the rest of the refresh needs fewer periods, in
    Codex's bonus order (fewest remaining periods, then the shortest tail, then the fewest layers): at run time the
    first of them whose tail fits is the one bonus() would choose among those that fit."""
    def remaining(i):
        return schedule.plan(PERIOD, PROFILE, i, margin=MARGIN, allowed=menu_allowed)
    r2, r3 = {}, {}
    for i in range(1, online_policy.END):
        tails = [(n, by_key[(i, i + n, 8)].tail) for n in range(1, online_policy.END - i + 1)]
        fits = [[n, tail] for n, tail in tails if tail + MARGIN <= PERIOD]
        if fits:
            r2[str(i)] = fits
        base = remaining(i)
        if base:
            after = {n: remaining(i + n) for n, _ in tails}
            shorter = [(len(after[n].edges), tail, n) for n, tail in tails if after[n] and len(after[n].edges) < len(base.edges)]
            if shorter:
                r3[str(i)] = [[n, tail] for _, tail, n in sorted(shorter)]
    return {"R2": r2, "R3": r3}


def build(menu):
    copies = verified_copies()
    edges, by_key, quota_allowed, menu_allowed, tables = compile_tables(menu)
    rows = {"quota": {}, "menu": {}}
    first_quotas = set()
    for name, table in tables.items():
        for prefix, bins in table.items():
            rows[name][str(prefix)] = []
            for limit, status, path in bins:
                first = path[0].id if path else None
                if status == "RUN":
                    first_quotas.add(path[0].q)
                rows[name][str(prefix)].append([limit, status, first, [e.id for e in path]])
    assert first_quotas <= set(menu) | {8}, f"the tables launch quota(s) {sorted(first_quotas - set(menu) - {8})}: " \
                                             "not in the capture menu"
    every_quota = {e.id for e in edges if (e.i, e.j) in BOUNDARIES}
    wide = decisions.compile_table(PERIOD, PROFILE, MARGIN, None, EXPERT_MARGIN, every_quota)
    for prefix, bins in wide.items():        # the quota table over all quotas 1..8 is the restricted one, row for row
        mine = tables["quota"].get(prefix, [])
        theirs = [[x for x in row] for row in bins]
        assert [[(r[0], r[1], [e.id for e in r[2]]) for r in mine]] == [[(r[0], r[1], [e.id for e in r[2]]) for r in theirs]], \
            f"prefix {prefix}: the quota table changes when quotas outside the capture menu are left out"
    table = {
        "step": "6.2", "period_ms": PERIOD, "margin_ms": MARGIN, "deadline_ms": PERIOD,
        "expert_margin_ms": EXPERT_MARGIN, "profile": PROFILE,
        "plan": {str(k): v for k, v in PLAN.items()}, "plan_quotas": sorted({e.q for e in edges if e.id in PLAN.values()}),
        "menu_quotas": list(menu),
        "overheads": {**TYPICAL, "join_ms": JOIN_MS},
        "source": {"codex": copies, "timing_rows": len(edges), "known_edges": sum(e.known for e in edges),
                   "compile": "decisions.compile_table(P, 'guard', 3, None, 0, allowed)"},
        "edges": [{"id": e.id, "i": e.i, "j": e.j, "q": e.q, "known": int(e.known), "expert": e.expert,
                   "joint": e.joint, "publish": e.publish, "tail": (e.tail or 0.0)} for e in edges],
        "allowed": {"quota": sorted(quota_allowed), "menu": sorted(menu_allowed)},
        "tables": rows, "append": append_rules(by_key, menu_allowed),
    }
    return table, quota_allowed, menu_allowed


# ---- 3. the policy's checks on the tables ------------------------------------------------------------------

def check(policy, quota_allowed, menu_allowed, step=0.5, top=40.0):
    """Feasibility of what is launched, reachability of what remains, and the decision loss — asserted for the
    first two, counted for the third. -> the figures."""
    allowed = {"quota": quota_allowed, "menu": menu_allowed}
    grid = [round(step * k, 6) for k in range(int(top / step) + 1)]
    out = {}
    for name in online_policy.POLICIES:
        launched = admitted = feasible = reachable = 0
        tick_loss, slack_loss, worst_relax = [], [], 0.0
        pauses = {"DEFER_ONE_TICK": 0, "NO_REFRESH_PATH": 0, "EXPERT_AT_RISK": 0}
        forced = 0
        table = "quota" if name == "quota" else "menu"
        prefixes = sorted(PLAN) if name in ("fixed", "quota") else range(online_policy.END)
        for prefix in prefixes:
            for d in grid:
                dec = policy.decide(name, prefix, d)
                if dec["status"] == "RUN":
                    launched += 1
                    edge = dec["edge"]
                    if dec["origin"] == "forced":
                        forced += 1
                        worst_relax = max(worst_relax, policy.relaxation(edge, d))
                        continue
                    if dec["origin"] == "plan-over":
                        worst_relax = max(worst_relax, policy.relaxation(edge, d))
                        continue
                    admitted += 1
                    # feasible at its delay: both gates hold
                    feasible += policy.admitted(edge, d)
                    # a complete path remains, and the exact optimum from here for the loss
                    rest = schedule.plan(PERIOD, PROFILE, edge.j, margin=MARGIN, allowed=allowed[table])
                    reachable += rest is not None
                    exact = schedule.dispatch(PERIOD, PROFILE, prefix, d, MARGIN, None, EXPERT_MARGIN, allowed[table])[1]
                    if rest is not None and exact is not None:
                        mine = min(policy.slack(edge, d), rest.slack)
                        tick_loss.append((1 + len(rest.edges)) - len(exact.edges))
                        slack_loss.append(exact.slack - mine)
                else:
                    pauses[dec["status"]] += 1
                    after = schedule.plan(PERIOD, PROFILE, prefix, margin=MARGIN, allowed=allowed[table])
                    if dec["status"] == "DEFER_ONE_TICK":
                        assert after is not None, f"{name} defers at prefix {prefix} with no path after the pause"
                    if dec["status"] == "NO_REFRESH_PATH":
                        assert after is None, f"{name} abandons at prefix {prefix} although a path exists"
        # what an online decision admits must be feasible, and must not run the refresh into a dead end
        assert feasible == admitted, f"{name}: {admitted - feasible} admitted launch(es) fail a gate"
        assert reachable == admitted, f"{name}: {admitted - reachable} admitted launch(es) leave no complete path"
        assert all(x >= 0 for x in tick_loss), f"{name}: the sticky rule takes fewer ticks than the exact optimum?"
        out[name] = {"launched": launched, "admitted": admitted, "feasible": feasible, "reachable": reachable,
                     "forced": forced, "tick_loss_max": max(tick_loss, default=0),
                     "tick_loss_n": sum(1 for x in tick_loss if x),
                     "slack_loss_max": round(max(slack_loss, default=0.0), 3),
                     "slack_loss_mean": round(sum(slack_loss) / len(slack_loss), 3) if slack_loss else 0.0,
                     "over_max": round(worst_relax, 3), "pauses": pauses}
    # the binned table against exact re-planning, on the table's own set: the status must agree (admission is
    # what safety rests on); the first edge may differ (the table keeps the path solved at its bin's left edge)
    binned = {}
    for table in ("quota", "menu"):
        same = edge_diff = status_diff = 0
        worst = 0.0
        for prefix in range(online_policy.END):
            for d in grid:
                status, edge, _ = policy.lookup(table, prefix, d)
                exact_status, exact = schedule.dispatch(PERIOD, PROFILE, prefix, d, MARGIN, None, EXPERT_MARGIN, allowed[table])
                exact_edge = exact.edges[0] if exact is not None and exact.edges else None
                if status != exact_status:
                    status_diff += 1
                elif (edge.id if edge else None) != (exact_edge.id if exact_edge else None):
                    edge_diff += 1
                    if status == "RUN":
                        worst = max(worst, abs(policy.slack(edge, d) - exact.slack))
                else:
                    same += 1
        assert status_diff == 0, f"the {table} table's status differs from exact dispatch at {status_diff} points"
        binned[table] = {"same": same, "other_edge": edge_diff, "other_status": status_diff,
                         "first_edge_slack_diff_max": round(worst, 3)}
    out["binned_vs_dispatch"] = binned
    return out


def change_points(policy, top=40.0, step=0.01):
    """Per policy, at prefix 0 (the perturbed first period): the delay intervals and what each launches."""
    out = {}
    for name in online_policy.POLICIES:
        spans, last = [], None
        d = 0.0
        while d <= top + 1e-9:
            dec = policy.decide(name, 0, d)
            key = (dec["status"], dec["edge"].id if dec["edge"] else None, dec["origin"])
            if key != last:
                spans.append([d, key])
                last = key
            d = round(d + step, 6)
        out[name] = [[round(a, 2), list(k)] for a, k in spans]
    return out


# ---- 4. the deterministic expectation ----------------------------------------------------------------------

def simulate(policy, name, loss, refreshes=3, append="none", overhead=0.0):
    """One policy under the first period's injected loss on the frozen times: `refreshes` refreshes in a row, a new
    one released in the period after the one before completes; the lateness a period leaves is the next one's delay
    (the clock is never re-based). -> the last refresh's periods and figures (the steady state)."""
    P = policy.period
    backlog, result = 0.0, None
    for _ in range(refreshes):
        prefix, tick, periods, done = 0, 0, [], False
        while tick < 12:
            tick += 1
            delay = max(0.0, loss + backlog if tick == 1 else backlog)
            dec = policy.decide(name, prefix, delay)
            extra, publish = 0, None
            if dec["status"] == "RUN":
                edge, expert = dec["edge"], dec["edge"].expert
                joint, publish = dec["edge"].joint, dec["edge"].publish
                if append != "none" and edge.j < online_policy.END:
                    # both sides done at max(E, U) + the notification; the append runs on the full GPU after that
                    both = max(expert, publish - 0.496) + JOIN_MS + delay
                    extra = policy.append(append, edge.j, both, overhead)
                    if extra:
                        tail = next(t for n, t in policy.table["append"][append][str(edge.j)] if int(n) == extra)
                        joint = max(joint, both + overhead + float(tail))
                        publish = max(publish, both + overhead + float(tail) - delay + 0.496)
                prefix = min(online_policy.END, edge.j + extra)
            else:
                expert = policy.solo(prefix) or 0.0
                joint, publish = expert + JOIN_MS, None
            periods.append({"tick": tick, "delay": round(delay, 2), "status": dec["status"],
                            "edge": dec["edge"].id if dec["edge"] else None, "origin": dec["origin"],
                            "expert_ms": round(expert + delay, 2), "joint_ms": round(joint + delay, 2),
                            "expert_late": expert + delay > P, "joint_late": joint + delay > P,
                            "appended": extra, "prefix_after": prefix})
            backlog = max(0.0, joint + delay - P)
            if dec["status"] == "NO_REFRESH_PATH" or prefix >= online_policy.END:
                done = prefix >= online_policy.END
                break
        k = len(periods)
        result = {"k": k, "periods": periods, "completed": done,
                  "abandoned": periods[-1]["status"] == "NO_REFRESH_PATH",
                  "pauses": sum(p["status"] in online_policy.PAUSES for p in periods),
                  "expert_late": sum(p["expert_late"] for p in periods),
                  "joint_late": sum(p["joint_late"] for p in periods),
                  "first_expert_late": periods[0]["expert_late"],
                  "backlog": round(backlog, 2),
                  "within_plan": done and k <= len(PLAN),
                  "kv_ready_ms": None, "first_action_ms": None}
        if done:
            # the KV event: the last period's publish (the last VLM event and its observation) on top of its offset
            last = periods[-1]
            result["kv_ready_ms"] = round((k - 1) * P + last["delay"] + publish, 2)
            # the first action on the new KV: the next refresh's first period, its loss on top of what this one left
            d1 = max(0.0, loss + backlog)
            nxt = policy.decide(name, 0, d1)
            e1 = nxt["edge"].expert if nxt["status"] == "RUN" else (policy.solo(0) or 0.0)
            result["first_action_ms"] = round(k * P + d1 + e1, 2)
            result["first_action_tick1_late"] = e1 + d1 > P
    return result


def expect_text(table, checks, points):
    P = int(PERIOD)
    L = []
    say = L.append
    say("Step 6.2 — 跑前预期（草稿）：四种策略在首拍损失 X ms 下的确定性轨迹，按冻结时间算")
    say("=" * 100)
    say("来源：codex/ 里 Codex 调度器的冻结副本（sha256 见 CODEX.sha256），timing.csv 的 1,520 条 A3 边取五组模型的最大值；")
    say("      两道门 E + d ≤ D、J + d + δ ≤ P，δ = 3 ms，D = P = 180 ms。原计划 SigLIP+2 | 6 | 6 | 4，全程 2/6。")
    say("      这是待检验的预期，不是结果。X 加在每个刷新第 1 拍的快照准备之后；一个刷新完成后下一拍才开始下一个。")
    say("")
    say("1. 每种策略在首拍（前缀 0）随 d 的决策区间（ms）")
    for name, spans in points.items():
        say(f"  {name:7s}")
        for i, (start, key) in enumerate(spans):
            end = spans[i + 1][0] if i + 1 < len(spans) else None
            status, edge, origin = key
            what = edge.split("/")[1] + f" @ {edge.split('/')[2]}/8" if edge else status
            say(f"      d ≥ {start:5.2f}" + (f" 且 < {end:5.2f}" if end is not None else "          ") + f": {what}"
                + (f"  ({origin})" if edge else ""))
    say("")
    say("2. 策略检查（前缀 0–18，d 取 0–40 步长 0.5 ms）")
    for name in online_policy.POLICIES:
        c = checks[name]
        say(f"  {name:7s} 发射 {c['launched']} 次（过准入 {c['admitted']}：全部可行 {c['feasible']}、其后路径可达 {c['reachable']}）；"
            f"拍数损失最大 {c['tick_loss_max']}（{c['tick_loss_n']} 处），"
            f"最小余量损失最大 {c['slack_loss_max']} / 平均 {c['slack_loss_mean']} ms；"
            f"强制回退 {c['forced']} 次，未过准入而发射的最大松弛 {c['over_max']} ms；暂停 {c['pauses']}")
    for table_name, c in checks["binned_vs_dispatch"].items():
        say(f"  查表对精确 dispatch（{table_name} 表）：相同 {c['same']}，换了首边 {c['other_edge']}，状态不同 {c['other_status']}，"
            f"首边余量差最大 {c['first_edge_slack_diff_max']} ms")
    say("")
    say("3. 每个 (策略, X) 的预期：稳态那一次刷新（第 3 次）")
    say("  策略     X    首拍决策                         E+d     J+d   首拍Expert  首拍联合  留给下一拍  k  ≤4拍  暂停  Expert违约  联合违约  KV就绪  首个动作")
    for loss in LOSSES:
        for name in online_policy.POLICIES:
            policy = online_policy.Policy(table)
            r = simulate(policy, name, float(loss))
            p0 = r["periods"][0]
            what = (p0["edge"].split("/")[1] + " " + p0["origin"][:2]) if p0["edge"] else p0["status"][:9]
            say(f"  {name:7s} {loss:3d}  {what:22s} {p0['expert_ms']:8.2f} {p0['joint_ms']:8.2f}   "
                f"{'超' if p0['expert_late'] else '内':^6s}   {'超' if p0['joint_late'] else '内':^6s}   "
                f"{max(0.0, p0['joint_ms'] - P):8.2f}  {r['k']}   {'是' if r['within_plan'] else '否':^4s}  {r['pauses']:3d}   "
                f"{r['expert_late']:6d}      {r['joint_late']:6d}   "
                f"{'—' if r['kv_ready_ms'] is None else format(r['kv_ready_ms'], '7.2f'):>7s}  "
                f"{'—' if r['first_action_ms'] is None else format(r['first_action_ms'], '7.2f'):>8s}")
        say("")
    say("4. 读法")
    say("  - quota 与 fixed 在本设计下逐格相同：SigLIP 所在的拍没有更快的配额（3/5 让 Expert 慢 10 ms，1/7 让 SigLIP 慢到 200 ms），")
    say("    所以 d > 1.82 后 quota 只能强制回退到原边（origin = forced），板上应看到两列一致。")
    say("  - layers 在 d ≤ 8.46 时减层（SigLIP+2 → SigLIP+1 → SigLIP），之后无路可走、不能暂停，只能强制回退：Expert 必然超时；")
    say("    full 在 d > 8.46 时暂停（DEFER），Expert 不超时，但刷新要 5 拍。")
    say("  - 冻结时间有已知偏差（Expert 6 TPC 一侧比实测高约 1–2 ms，VLM 2 TPC 一侧低 2–4 ms）：临界点附近（X = 2、5）以实测为准。")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="online_table_draft.json")
    ap.add_argument("--expect", default="on_expectations_draft.txt")
    ap.add_argument("--menu", default="1,2", help="VLM TPC quotas with captured graphs, besides the unmasked side")
    ap.add_argument("--no-expect", action="store_true")
    opts = ap.parse_args()
    menu = tuple(int(x) for x in opts.menu.split(","))
    table, quota_allowed, menu_allowed = build(menu)
    out = HERE / opts.out
    out.write_text(json.dumps(table, indent=1) + "\n")
    digest = sha256(out)
    policy = online_policy.Policy(table)
    print(f"wrote {out.name}: sha256 {digest}; {len(table['edges'])} edges; quota table "
          f"{sum(len(v) for v in table['tables']['quota'].values())} rows, menu table "
          f"{sum(len(v) for v in table['tables']['menu'].values())} rows; menu quotas {menu}; "
          f"append rules R2 {len(table['append']['R2'])} prefixes, R3 {len(table['append']['R3'])} prefixes", flush=True)
    checks = check(policy, quota_allowed, menu_allowed)
    for name in online_policy.POLICIES:
        print(f"  {name:7s} {checks[name]}", flush=True)
    print(f"  binned vs dispatch: {checks['binned_vs_dispatch']}", flush=True)
    points = change_points(policy)
    if not opts.no_expect:
        (HERE / opts.expect).write_text(expect_text(table, checks, points))
        print(f"wrote {opts.expect}", flush=True)


if __name__ == "__main__":
    main()
