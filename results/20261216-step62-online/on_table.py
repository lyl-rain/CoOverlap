#!/usr/bin/env python3
"""Step 6.2's tables, read on the Mac after the batch (results/20261216-step62-online): every window of a group that
is in the batch folder, re-read through on.py's check; the four policies side by side at every loss — the user's six
metrics (the perturbed first period's Expert violation rate, all periods' Expert violation rate, the periods a
complete refresh takes, the pauses, the KV's ready time, the time of the first action on a new KV) and the four
statistics of 2026-12-16 (the four-period rate, the completion rate, the joint violation rate, the scheduler's own
time) — each cell its measurement beside the deterministic expectation frozen before the run; then the granularity of
the single-layer graphs (the plan at X = 0 against Step 6.1's block-graph windows at 180 ms), and a row a window.
Works on whatever windows are there (a partial batch reads as such).

    on_table.py [--group r1] [a folder with the windows]      (the batch folder by default; the outputs go there)

Writes, in the batch folder:
    on_table.txt        everything below, as text
    on_results.csv      a row a window: the metrics, the backlog, the observation age, the decision's time, the memory
Definitions (the tool's marks, as on.py reads them):
- the main mark = period_response_wall_ms: r_j -> the host's completion notice. A joint violation: it is over the
  period. An Expert violation: expert_on_time false (the Expert job done after the period, by events).
- the perturbed first period: a refresh's tick 1 (the loss taken there). All periods: every counted period.
- KV ready = t_publish_ms (the refresh's release -> the host's seeing of its last VLM event, §7.2). The first action on
  a new KV = t_action_ms (the release -> the first reader's launch + that period's Expert job).
- the four-period rate: completed refreshes with k <= 4 (the original plan's periods). The completion rate: completed
  of started (an abandoned or superseded refresh counts as started, not completed).
"""
import argparse
import csv
import hashlib
import json
import pathlib
import sys
from collections import Counter

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import on  # noqa: E402

S61 = HERE.parent / "20261216-step61-static-plans"          # Step 6.1's windows: the block graphs at 180 ms
POLICY_CN = {"fixed": "固定计划", "quota": "仅改配额", "layers": "减层", "full": "完整调度器"}
POLICIES = on.online_policy.POLICIES


def hist(value):
    return "{" + ", ".join(f"{k}×{v}" for k, v in value.items()) + "}" if value else "0"


def med(dist):
    return "—" if dist is None else f"{dist['median']:.1f}"


def med_p99(dist):
    return "—" if dist is None else f"{dist['median']:.1f} / {dist['p99']:.1f}"


# a metric: its title, a cell as text (measured / expected) from the window's figures and the expectation
METRICS = (
    ("受扰首拍 Expert 违约率（%，实测 / 预期）",
     lambda f, e: f"{f['first_tick']['expert_rate']:.1f} / {100 * e['first_expert_late']:g}"),
    ("全部周期 Expert 违约率（%，实测 / 预期）",
     lambda f, e: f"{f['periods']['expert_rate']:.1f} / {100 * e['expert_late'] / e['k']:.1f}"),
    ("联合违约率（%，主指标超周期；实测 / 预期）",
     lambda f, e: f"{f['periods']['joint_rate']:.1f} / {100 * e['joint_late'] / e['k']:.1f}"),
    ("完整刷新周期数 k（中位数 {分布} / 预期）",
     lambda f, e: f"{f['k_median']:g} {hist(f['k'])} / {e['k']:g}"),
    ("四周期保持率（%，k ≤ 4；实测 / 预期）",
     lambda f, e: f"{f['within_plan_rate']:.1f} / {100 if e['k'] <= 4 else 0:g}"),
    ("有效刷新完成率（%，完成 / 开始；实测 / 预期）",
     lambda f, e: f"{f['completion_rate']:.1f} / {100 if e['completed'] else 0:g}"),
    ("暂停（每次刷新，按状态 / 预期每次刷新）",
     lambda f, e: f"{sum(f['pauses'].values()) / max(1, f['started']):.2f} {hist(f['pauses'])} / {e['pauses']:g}"),
    ("KV 就绪时间（中位数 / p99；预期中位数，ms）",
     lambda f, e: f"{med_p99(f['kv_ready_ms'])} / {'—' if e['kv_ready_ms'] is None else format(e['kv_ready_ms'], '.1f')}"),
    ("新 KV 上首个动作的时间（中位数 / p99；预期中位数，ms）",
     lambda f, e: f"{med_p99(f['t_action_ms'])} / {'—' if e['first_action_ms'] is None else format(e['first_action_ms'], '.1f')}"),
    ("决策开销（p50 / p99 / max，ms；无预期）",
     lambda f, e: "—" if f["decision_ms"] is None else f"{f['decision_ms']['median']:.4f} / {f['decision_ms']['p99']:.4f} / {f['decision_ms']['max']:.4f}"),
)
WIDTH = (20, 20, 20, 30, 22, 26, 34, 26, 26, 30)


def read_window(name, base):
    """A measured window -> {the window list's row, the check's rows, failed, figures, env} or None where it is not."""
    folder = pathlib.Path(base) / name
    if not (folder / "summary_replay.json").exists():
        return None
    rows, failed, figures = on.check(folder, name)
    return {"w": on.window(name), "rows": rows, "failed": failed, "figures": figures,
            "env": json.loads((folder / "summary_replay.json").read_text())["environment"]}


def grid(windows, losses, cell, width):
    """One metric: the four policies side by side at every loss."""
    out = ["  " + f"{'X ms':>5s}" + "".join(f"{POLICY_CN[p]:>{width}s}" for p in POLICIES)]
    for loss in losses:
        line = f"  {loss:>5s}"
        for policy in POLICIES:
            one = windows.get((policy, loss))
            line += f"{'—' if one is None else cell(one['figures'], one['expect']):>{width}s}"
        out.append(line)
    return out


def table(group, base=HERE):
    policy = on.policy()
    wanted = [w for w in on.windows() if group is None or w["group"] == group]
    windows = {}
    for w in wanted:
        one = read_window(w["window"], base)
        if one is not None:
            one["expect"] = on.simulate(policy, w["policy"], float(w["loss_ms"]), append=w["append"])
            windows[(w["policy"], w["loss_ms"])] = one
    losses = sorted({w["loss_ms"] for w in wanted}, key=float)
    digest = hashlib.sha256(on.table("online_table.json").read_bytes()).hexdigest()
    L = ["Step 6.2 — 四种策略在首拍时间损失 X 下的对照（板上实测；每格：实测 / 跑前预期）", "=" * 112,
         f"决策表 online_table.json sha256 {digest[:16]}；P = D = {policy.period:g} ms，δ = {policy.margin:g} ms；原计划 SigLIP+2 | 6 | 6 | 4，VLM 2/6；",
         f"组 {group}：{len(wanted)} 窗，已测得 {len(windows)} 窗（其中通过检查 {sum(not one['failed'] for one in windows.values())} 窗）。",
         "X 在每个刷新第 1 拍的快照准备之后注入一次；Expert 周期 180 ms 的释放时钟不变、截止不挪；一个刷新完成后下一拍才开始下一个。",
         "预期 = 决策表在冻结时间上的确定性轨迹（on_windows_frozen.csv，跑前冻结）；冻结时间有 1–4 ms 的已知偏差，临界格以实测为准。"]
    out = []
    for one in sorted(windows.values(), key=lambda x: (float(x["w"]["loss_ms"]), POLICIES.index(x["w"]["policy"]))):
        f, memory = one["figures"], one["env"].get("memory") or {}
        out.append({"window": one["w"]["window"], "policy": one["w"]["policy"], "loss_ms": one["w"]["loss_ms"],
                    "check": "PASS" if not one["failed"] else "FAIL", "periods": f["periods"]["n"], "started": f["started"],
                    "completed": f["started"] - f["unfinished"], "unfinished": f["unfinished"], "k": hist(f["k"]),
                    "first_tick_expert_rate": f["first_tick"]["expert_rate"], "first_tick_joint_rate": f["first_tick"]["joint_rate"],
                    "periods_expert_rate": f["periods"]["expert_rate"], "periods_joint_rate": f["periods"]["joint_rate"],
                    "within_plan_rate": f["within_plan_rate"], "completion_rate": f["completion_rate"], "pauses": hist(f["pauses"]),
                    "kv_ready_median": med(f["kv_ready_ms"]), "kv_ready_p99": "—" if f["kv_ready_ms"] is None else f"{f['kv_ready_ms']['p99']:.2f}",
                    "first_action_median": med(f["t_action_ms"]), "first_action_p99": "—" if f["t_action_ms"] is None else f"{f['t_action_ms']['p99']:.2f}",
                    "decision_p50": "—" if f["decision_ms"] is None else f"{f['decision_ms']['median']:.4f}",
                    "decision_p99": "—" if f["decision_ms"] is None else f"{f['decision_ms']['p99']:.4f}",
                    "decision_max": "—" if f["decision_ms"] is None else f"{f['decision_ms']['max']:.4f}",
                    "backlog_p99": f"{f['backlog_ms']['p99']:.2f}", "backlog_max": f"{f['backlog_ms']['max']:.2f}",
                    "obs_age_median": med(f["observation_age_ms"]), "obs_age_p99": "—" if f["observation_age_ms"] is None else f"{f['observation_age_ms']['p99']:.1f}",
                    "loss_taken_min": "—" if f["loss_taken_ms"] is None else f"{f['loss_taken_ms']['min']:.3f}",
                    "loss_taken_max": "—" if f["loss_taken_ms"] is None else f"{f['loss_taken_ms']['max']:.3f}",
                    "capture_seconds": one["env"].get("capture_seconds"), "peak_rss_gib": memory.get("peak_rss_gib"),
                    "torch_max_reserved_gib": memory.get("torch_max_reserved_gib")})
    # 1. the grids
    for (title, cell), width in zip(METRICS, WIDTH):
        L.append("")
        L.append(title)
        L += grid(windows, losses, cell, width)
    # 2. the first period's decision
    L.append("")
    L.append("首拍决策（每个刷新第 1 拍的边（来源）众数 / 预期）")
    L += grid(windows, losses, lambda f, e: f"{f['first_decision']} / {e['periods'][0]['edge'].split('/')[1] if e['periods'][0]['edge'] else e['periods'][0]['status']}", 40)
    L.append("")
    L.append("每窗的其余读数：未完成的刷新、首拍实际注入（最小–最大，ms）、积压（唤醒迟到的 p99 / max，ms）、观测年龄（中位数 / p99，ms）、图捕获与内存")
    for one in sorted(windows.values(), key=lambda x: (float(x["w"]["loss_ms"]), POLICIES.index(x["w"]["policy"]))):
        f, r = one["figures"], next(x for x in out if x["window"] == one["w"]["window"])
        L.append(f"  {one['w']['window']:22s} 未完成 {f['unfinished']}；注入 {r['loss_taken_min']}–{r['loss_taken_max']}；积压 {r['backlog_p99']} / {r['backlog_max']}；"
                 f"观测年龄 {r['obs_age_median']} / {r['obs_age_p99']}；图捕获 {one['env'].get('capture_seconds', '—')} s；峰值 RSS "
                 f"{r['peak_rss_gib']} GiB，torch 预留峰值 {r['torch_max_reserved_gib']} GiB")
    # 3. the granularity: the plan at X = 0 as the single-layer graphs compose it, against Step 6.1's block graphs
    L.append("")
    L.append("粒度等价：X = 0 的窗口里原计划的四种周期（单层图组合）对 Step 6.1 的块图窗口 k4_ref @ 180 ms（周期 = period_response_ms − wake_late_ms，Expert = expert_ms；中位数，ms）")
    base = next((windows[(p, "0")] for p in POLICIES if (p, "0") in windows), None)
    block = {}
    for folder in sorted(S61.glob("s61-k4_ref-180-r[0-9]")):
        if (folder / "periods_P180.csv").exists():
            for r in csv.DictReader(open(folder / "periods_P180.csv")):
                block.setdefault(r["blocks"], []).append((float(r["period_response_ms"]) - float(r["wake_late_ms"]), float(r["expert_ms"])))

    def med_of(values):
        s = sorted(values)
        return (s[len(s) // 2] if len(s) % 2 else (s[len(s) // 2 - 1] + s[len(s) // 2]) / 2) if s else float("nan")

    if base is None:
        L.append("  （还没有 X = 0 的窗口）")
    else:
        L.append(f"  {'周期（单层图组合）':34s} {'单层图周期':>10s} {'块图周期':>9s} {'差':>7s} {'单层图Expert':>12s} {'块图Expert':>10s} {'差':>7s}   n（单层图 / 块图）")
        for tick, (blocks, old) in enumerate(zip(on.plan_kinds(), on.BLOCK_KINDS), 1):   # the plan's four periods, in order
            kind, ref = base["figures"]["kinds"].get(blocks), block.get(old) or []
            if kind is None:
                continue
            cyc, exp = med_of([x for x, _ in ref]), med_of([y for _, y in ref])
            L.append(f"  第 {tick} 拍 {blocks:28s} {kind['cycle']:10.3f} {cyc:9.3f} {kind['cycle'] - cyc:+7.3f} {kind['expert']:12.3f} {exp:10.3f} "
                     f"{kind['expert'] - exp:+7.3f}   {kind['n']} / {len(ref)}")
        f = base["figures"]
        L.append(f"  {base['w']['window']}：k {hist(f['k'])}，首拍 Expert 违约 {f['first_tick']['expert_rate']:.1f} %，全部周期 Expert {f['periods']['expert_rate']:.1f} %，"
                 f"KV 就绪 {med_p99(f['kv_ready_ms'])}，首个动作 {med_p99(f['t_action_ms'])} ms；图捕获 {base['env'].get('capture_seconds', '—')} s，"
                 f"峰值 RSS {(base['env'].get('memory') or {}).get('peak_rss_gib', '—')} GiB")
        L.append("  读法：差在 ±1 ms 内 = 单层图组合与块图等价（冻结时间的模型误差约 1 %，本表不替它定门槛；门槛由冒烟后写进 on.py 的粒度行）")
    # 4. a row a window
    L.append("")
    L.append("每窗一行")
    L.append(f"  {'窗口':22s} 检查  周期  {'k':24s} 首拍E% 全周期E% 联合%  4拍%  完成%  KV就绪中位/p99   首个动作中位/p99   决策 p50/p99/max")
    for r in out:
        L.append(f"  {r['window']:22s} {r['check']:4s} {r['periods']:5d}  {r['k']:24s} {r['first_tick_expert_rate']:6.1f} {r['periods_expert_rate']:8.1f} "
                 f"{r['periods_joint_rate']:6.1f} {r['within_plan_rate']:6.1f} {r['completion_rate']:6.1f}  {r['kv_ready_median']:>7s} / {r['kv_ready_p99']:>7s}   "
                 f"{r['first_action_median']:>7s} / {r['first_action_p99']:>8s}   {r['decision_p50']} / {r['decision_p99']} / {r['decision_max']}")
    return "\n".join(L) + "\n", out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--group", default="r1")
    parser.add_argument("folder", nargs="?", default=str(HERE), type=pathlib.Path)
    args = parser.parse_args()
    text, rows = table(args.group, args.folder)
    (args.folder / "on_table.txt").write_text(text)
    if rows:
        with open(args.folder / "on_results.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(text)


if __name__ == "__main__":
    main()
