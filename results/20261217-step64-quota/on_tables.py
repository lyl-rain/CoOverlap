#!/usr/bin/env python3
"""Step 6.4's decision table, checks and expectations — compiled on the Mac before anything runs on the board
(results/20261217-step64-quota; the user's "Step 6.4：验证动态 TPC 配额调整的独立价值" of 2026-12-17).

    python3 -B on_tables.py [--out table_P180.json] [--expect on_expectations_draft.txt]

1. The frozen copies of Codex's scheduler (codex/: schedule.py, decisions.py, timing.csv; their sha256 in
   CODEX.sha256 — Step 6.2's copies, byte for byte) are checked against the hashes; the tables are compiled from them
   and from nothing else. The performance model (timing.csv's guard profile: the five fits' maximum), the objective
   (Codex's), the margin δ = 3 ms, m_E = 0 and D = P are as Step 6.2 froze them: nothing of them is changed here.
2. One decision table file at P = 180 ms with two tables over the same 1,520 A3 edges and the same original plan
   (SigLIP+2 | 6 | 6 | 4 at 2/6) — the two policies differ only in the edges the table may launch:
     fixedq  (the user's B)     every edge at quota 2 (the plan's co-run quota) or the serial 8
     dynq    (the user's Full)  those and the quota-1 edges (the VLM on 1 TPC, the Expert job on 7)
   compiled by decisions.compile_table as Step 6.2's were. What the online executor reads on the board is this one
   JSON file (pi05/online_policy.py).
3. The policies' checks on the tables (the user's rule of 2026-12-16: lookup and dispatch need not be identical; what
   must hold is that every admitted edge an online decision launches is feasible at its delay, that a complete path
   remains after it, and that the decision loss is stated).
4. The user's pre-screening reproduced — the most PaliGemma layers a period advances at a pure-PG prefix by extra
   loss, under the one set and under the other — and the deterministic expectation of every (experiment, policy) of
   the first batch on the frozen times (on.simulate, which the board's check carries too).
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
sys.path.insert(0, str(HERE))
import schedule                                # noqa: E402  (Codex's, frozen)
import decisions                               # noqa: E402
import online_policy                           # noqa: E402
import on                                       # noqa: E402

PERIOD, MARGIN, EXPERT_MARGIN = 180.0, 3.0, 0.0
PROFILE = "guard"
PLAN = {0: "0-3/SigLIP+2/2/Fixed", 3: "3-9/6/2/Fixed", 9: "9-15/6/2/Fixed", 15: "15-19/4/2/Fixed"}
MENU = (1, 2)                # the quotas whose graphs both policies capture (--online-quotas 1,2)
SET_OF = {"fixedq": (2, 8), "dynq": (1, 2, 8)}     # the VLM quotas (8 = serial) each table's edges are at
# the first batch: the experiments and their losses in the later periods of a refresh ({period: ms}); the first period's is 0
EXPERIMENTS = {"E1": {2: 20.0}, "E2": {2: 20.0, 3: 20.0}, "E3": {2: 8.0, 3: 8.0}}
TYPICAL = {"first_tick_ms": 0.283283, "later_tick_ms": 0.0935835}
JOIN_MS = 0.688            # the host's notification after both streams are done (Step 5.3's overhead table)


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


def compile_tables():
    """The two tables over their edge sets, as Codex's compiler gives them: -> (edges, allowed by table, tables)."""
    edges = schedule.load(PROFILE)
    for prefix, edge in PLAN.items():      # the original plan is in the timing table, from its prefix, at quota 2
        one = next((e for e in edges if e.id == edge), None)
        assert one is not None and one.i == prefix and one.q == 2, f"{edge} is not an edge of timing.csv at quota 2 from {prefix}"
    allowed = {name: {e.id for e in edges if e.q in quotas} for name, quotas in SET_OF.items()}
    assert allowed["fixedq"] < allowed["dynq"], "B's edges are not a subset of Full's"
    tables = {name: decisions.compile_table(PERIOD, PROFILE, MARGIN, None, EXPERT_MARGIN, allowed[name]) for name in allowed}
    return edges, allowed, tables


def build():
    """The table file as the batch freezes it."""
    copies = verified_copies()
    edges, allowed, tables = compile_tables()
    rows = {name: {} for name in tables}
    for name, table in tables.items():
        for prefix, bins in table.items():
            rows[name][str(prefix)] = []
            for limit, status, path in bins:
                first = path[0].id if path else None
                if status == "RUN":
                    assert path[0].q in set(MENU) | {8}, f"the {name} table launches quota {path[0].q}: not in the capture menu"
                rows[name][str(prefix)].append([limit, status, first, [e.id for e in path]])
    return {
        "step": "6.4", "period_ms": PERIOD, "margin_ms": MARGIN, "deadline_ms": PERIOD,
        "expert_margin_ms": EXPERT_MARGIN, "profile": PROFILE,
        "plan": {str(k): v for k, v in PLAN.items()}, "plan_quotas": sorted({e.q for e in edges if e.id in PLAN.values()}),
        "menu_quotas": list(MENU),
        "overheads": {**TYPICAL, "join_ms": JOIN_MS},
        "source": {"codex": copies, "timing_rows": len(edges), "known_edges": sum(e.known for e in edges),
                   "compile": "decisions.compile_table(P, 'guard', 3, None, 0, allowed)"},
        "edges": [{"id": e.id, "i": e.i, "j": e.j, "q": e.q, "known": int(e.known), "expert": e.expert,
                   "joint": e.joint, "publish": e.publish, "tail": (e.tail or 0.0)} for e in edges],
        "allowed": {name: sorted(ids) for name, ids in allowed.items()},
        "tables": rows, "append": {},
        "note": ("Step 6.4: P = D = 180 ms, δ = 3 ms, the guard profile, m_E = 0, Codex's objective and compiler as Step 6.2's; "
                 "two tables over one edge list — fixedq (the user's B): the plan's co-run quota 2 and the serial 8; "
                 "dynq (the user's Full): those and the quota-1 edges; the capture menu 1, 2 for both; no append"),
    }


# ---- 3. the policies' checks on the tables ------------------------------------------------------------------

def check(policy, allowed, step=0.25, top=40.0):
    """Feasibility of what is launched, reachability of what remains, the decision loss against exact dispatch, the
    quotas launched, and the binned table against exact re-planning — asserted for the first two, counted for the rest."""
    grid = [round(step * k, 6) for k in range(int(top / step) + 1)]
    out = {}
    for name in SET_OF:
        launched = admitted = feasible = reachable = 0
        tick_loss, slack_loss = [], []
        pauses = {"DEFER_ONE_TICK": 0, "NO_REFRESH_PATH": 0, "EXPERT_AT_RISK": 0}
        quotas = set()
        for prefix in range(online_policy.END):
            for d in grid:
                dec = policy.decide(name, prefix, d)
                if dec["status"] == "RUN":
                    launched += 1
                    edge = dec["edge"]
                    assert dec["origin"] in ("plan", "replan"), f"{name} {prefix} {d}: a pausing policy launches only admitted edges ({dec['origin']})"
                    admitted += 1
                    quotas.add(edge.q)
                    feasible += policy.admitted(edge, d)
                    rest = schedule.plan(PERIOD, PROFILE, edge.j, margin=MARGIN, allowed=allowed[name])
                    reachable += rest is not None
                    exact = schedule.dispatch(PERIOD, PROFILE, prefix, d, MARGIN, None, EXPERT_MARGIN, allowed[name])[1]
                    if rest is not None and exact is not None:
                        mine = min(policy.slack(edge, d), rest.slack)
                        tick_loss.append((1 + len(rest.edges)) - len(exact.edges))
                        slack_loss.append(exact.slack - mine)
                else:
                    assert dec["status"] in pauses, f"{name} {prefix} {d}: {dec['status']}"
                    pauses[dec["status"]] += 1
                    after = schedule.plan(PERIOD, PROFILE, prefix, margin=MARGIN, allowed=allowed[name])
                    if dec["status"] == "DEFER_ONE_TICK":
                        assert d > 0 and after is not None, f"{name} defers at prefix {prefix} with no path after the pause"
                    if dec["status"] == "NO_REFRESH_PATH":
                        assert after is None, f"{name} abandons at prefix {prefix} although a path exists"
        assert feasible == admitted, f"{name}: {admitted - feasible} admitted launch(es) fail a gate"
        assert reachable == admitted, f"{name}: {admitted - reachable} admitted launch(es) leave no complete path"
        assert all(x >= 0 for x in tick_loss), f"{name}: the sticky rule takes fewer ticks than the exact optimum?"
        assert quotas <= set(SET_OF[name]), f"{name} launches quota(s) {sorted(quotas - set(SET_OF[name]))}: outside its set"
        out[name] = {"launched": launched, "admitted": admitted, "feasible": feasible, "reachable": reachable,
                     "tick_loss_max": max(tick_loss, default=0), "tick_loss_n": sum(1 for x in tick_loss if x),
                     "slack_loss_max": round(max(slack_loss, default=0.0), 3),
                     "slack_loss_mean": round(sum(slack_loss) / len(slack_loss), 3) if slack_loss else 0.0,
                     "pauses": pauses, "quotas": sorted(quotas)}
    # the sticky rule: the original edge, admitted, is both policies' first choice
    for prefix in sorted(PLAN):
        for d in grid:
            if policy.admitted(policy.edges[policy.plan[prefix]], d):
                for name in SET_OF:
                    dec = policy.decide(name, prefix, d)
                    assert dec["status"] == "RUN" and dec["edge"].id == policy.plan[prefix] and dec["origin"] == "plan", \
                        f"{name} {prefix} {d}: the admitted original edge is kept"
    # the binned table against exact re-planning: the status must agree (admission is what safety rests on)
    binned = {}
    for name in SET_OF:
        same = edge_diff = status_diff = 0
        worst = 0.0
        for prefix in range(online_policy.END):
            for d in grid:
                status, edge, _ = policy.lookup(name, prefix, d)
                exact_status, exact = schedule.dispatch(PERIOD, PROFILE, prefix, d, MARGIN, None, EXPERT_MARGIN, allowed[name])
                exact_edge = exact.edges[0] if exact is not None and exact.edges else None
                if status != exact_status:
                    status_diff += 1
                elif (edge.id if edge else None) != (exact_edge.id if exact_edge else None):
                    edge_diff += 1
                    if status == "RUN":
                        worst = max(worst, abs(policy.slack(edge, d) - exact.slack))
                else:
                    same += 1
        assert status_diff == 0, f"the {name} table's status differs from exact dispatch at {status_diff} points"
        binned[name] = {"same": same, "other_edge": edge_diff, "other_status": status_diff, "first_edge_slack_diff_max": round(worst, 3)}
    out["binned_vs_dispatch"] = binned
    return out


# ---- 4. the pre-screening and the expectations ----------------------------------------------------------------

def workload(policy, name, prefix, loss):
    """The most PaliGemma layers one period advances from `prefix` at `loss` ms of extra time under policy `name`'s
    edge set, a complete on-time path remaining after it — and the edge; (0, None) where none is admitted."""
    best = (0, None, None)
    for edge in policy.from_prefix[name].get(prefix, []):
        if not policy.admitted(edge, float(loss)):
            continue
        rest = schedule.plan(PERIOD, PROFILE, edge.j, margin=MARGIN, allowed=set(policy.table["allowed"][name]))
        if rest is None:
            continue
        key = (edge.j - edge.i, -len(rest.edges))
        if best[1] is None or key > (best[0], -best[2]):
            best = (edge.j - edge.i, edge, len(rest.edges))
    return best


def prescreening(policy):
    """The user's table: per extra loss, the most layers at a pure-PG prefix (the smallest over the prefixes 3, 5 and 7)."""
    out = []
    for loss in (0, 8, 18, 19, 20, 21, 25, 26, 27):
        row = {"loss_ms": loss}
        for name in SET_OF:
            row[name] = min(workload(policy, name, prefix, loss)[0] for prefix in (3, 5, 7))
        out.append(row)
    return out


def expectations(policy):
    """Every (experiment, policy) on the frozen times: the steady-state refresh (on.simulate)."""
    out = {}
    for exp, losses in EXPERIMENTS.items():
        for name in SET_OF:
            out[(exp, name)] = on.simulate(policy, name, 0.0, tick_loss=losses)
    return out


def expect_text(table, checks, work, results):
    L = []
    say = L.append
    say("Step 6.4 — 跑前预期（草稿）：动态 TPC 配额调整的独立价值，P = 180 ms，各拍延迟，按冻结时间算")
    say("=" * 100)
    say("来源：codex/ 里 Codex 调度器的冻结副本（sha256 见 CODEX.sha256，与 Step 6.2 的相同），timing.csv 的 1,520 条 A3 边取五组模型的最大值；")
    say("      两道门 E + d ≤ D、J + d + δ ≤ P，δ = 3 ms，D = P = 180 ms。原计划 SigLIP+2 | 6 | 6 | 4，全程 2/6；能过就照原计划走。")
    say("      两种策略只差表里可发射的边：B 固定配额（fixedq）= 配额 2 的边 + 串行的边；Full 动态配额（dynq）= 再加配额 1 的边（1/7）。")
    say("      两种策略捕获同一组图（配额 1、2）。这是待检验的预期，不是结果。")
    say("")
    say("1. 策略检查（前缀 0–18，d 取 0–40 步长 0.25 ms）")
    for name in SET_OF:
        c = checks[name]
        say(f"  {name:7s} 发射 {c['launched']} 次（全部可行 {c['feasible']}、其后路径可达 {c['reachable']}）；发射的配额 {c['quotas']}；"
            f"拍数损失最大 {c['tick_loss_max']}（{c['tick_loss_n']} 处），最小余量损失最大 {c['slack_loss_max']} / 平均 {c['slack_loss_mean']} ms；"
            f"暂停 {c['pauses']}")
    for name, c in checks["binned_vs_dispatch"].items():
        say(f"  查表对精确 dispatch（{name} 表）：相同 {c['same']}，换了首边 {c['other_edge']}，状态不同 {c['other_status']}，首边余量差最大 {c['first_edge_slack_diff_max']} ms")
    say("")
    say("2. 预筛的复算：纯 PG 周期能推进的最大层数（前缀 3、5、7 上取最小；推进之后仍有按时完成的路径）")
    say("   额外时间损失 ms    固定 2/6 及串行（B）    加 1/7（Full）")
    for row in work:
        say(f"   {row['loss_ms']:>8d}             {row['fixedq']:>6d}                {row['dynq']:>6d}")
    say("")
    say("3. 每个 (实验, 策略) 的预期：稳态那一次刷新（第 3 次）；路径写成 边@VLM TPC 数")
    say("   实验 策略     各拍延迟            路径                                           k  按时五拍  Expert违约  联合违约  KV就绪   首个动作  留给下一拍")
    for (exp, name), r in results.items():
        losses_text = json.dumps(EXPERIMENTS[exp])
        say(f"   {exp:4s} {name:7s} {losses_text:16s} {on.path_text(r):46s} {r['k']}  "
            f"{'是' if r['within_five'] else '否':^6s}   {r['expert_late']:6d}      {r['joint_late']:6d}   "
            f"{r['kv_ready_ms']:7.2f}  {r['first_action_ms']:8.2f}  {r['backlog']:6.2f}")
    say("")
    say("   每拍的余量（冻结时间上；E+d 对 D 的余量 / J+d+δ 对 P 的余量）")
    for (exp, name), r in results.items():
        say(f"   {exp} {name}: " + "；".join(f"第 {p['tick']} 拍 {p['edge'].split('/')[1] if p['edge'] else p['status']}@{p['quota']}: d {p['delay']:.2f}, "
                                          f"E {p['expert_margin_ms']:.2f}, J {p['joint_margin_ms']:.2f}" for p in r["periods"]))
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="table_P180.json")
    ap.add_argument("--expect", default="on_expectations_draft.txt")
    ap.add_argument("--no-expect", action="store_true")
    opts = ap.parse_args()
    table = build()
    out = HERE / opts.out
    out.write_text(json.dumps(table, indent=1) + "\n")
    print(f"wrote {out.name}: sha256 {sha256(out)}; {len(table['edges'])} edges; "
          + ", ".join(f"{name} table {sum(len(v) for v in rows.values())} rows" for name, rows in table["tables"].items())
          + f"; allowed { {name: len(ids) for name, ids in table['allowed'].items()} }; menu quotas {MENU}", flush=True)
    policy = online_policy.Policy(table)
    checks = check(policy, {name: set(ids) for name, ids in table["allowed"].items()})
    for name in SET_OF:
        print(f"  {name:7s} {checks[name]}", flush=True)
    print(f"  binned vs dispatch: {checks['binned_vs_dispatch']}", flush=True)
    work = prescreening(policy)
    print("  the pre-screening, by loss:", work, flush=True)
    if not opts.no_expect:
        (HERE / opts.expect).write_text(expect_text(table, checks, work, expectations(policy)))
        print(f"wrote {opts.expect}", flush=True)


if __name__ == "__main__":
    main()
