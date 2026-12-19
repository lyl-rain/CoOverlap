#!/usr/bin/env python3
"""Step 6.2's second round, read on the Mac after the batch (results/20261217-step62-r2): every window of round 2 that is
in the batch folder, re-read through on.py's check (round 1's file), and beside each repeated cell round 1's window read
from round 1's own folder (it is replicate 1) — the same ten metrics as round 1's table (the user's six: the perturbed
first period's Expert violation rate, all periods' Expert violation rate, the periods a complete refresh takes, the
pauses, the KV's ready time, the time of the first action on a new KV; and the four statistics of 2026-12-16: the
four-period rate, the completion rate, the joint violation rate, the scheduler's own time) — one table a metric: a row a
(X, policy) cell, a column a replicate (1 = round 1's window where the cell was measured in round 1, marked *; 2 and 3
= this round), each cell its measurement; the deterministic expectation frozen before the run in the cell after the
slash. Then the first period's decision, a row a window (both rounds), and the batch's own figures. The supplementary
statistics of the review (发射迟到, the inherited backlog, the on-time rates, the forced share, the margins, the
per-tick propagation) are on_stats.py's.

    on_table.py [a folder with round 2's windows]      (the batch folder by default; the outputs go there)

Writes, in the batch folder:
    on_table.txt        everything below, as text
    on_results.csv      a row a window — round 2's and the repeated cells' round 1 windows (the column round says which,
                        repeat the replicate): the metrics, the backlog, the observation age, the decision's time, the memory
Definitions as round 1's (the tool's marks, as on.py reads them): the main mark = period_response_wall_ms (r_j -> the
host's completion notice; a joint violation: over the period); an Expert violation: expert_on_time false; the perturbed
first period = a refresh's tick 1; KV ready = t_publish_ms; the first action on a new KV = t_action_ms; the four-period
rate = completed refreshes with k <= 4; the completion rate = completed of started.
"""
import argparse
import csv
import hashlib
import importlib.util
import json
import pathlib
import sys
import unicodedata

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import on  # noqa: E402

# round 1: its windows are replicate 1 of the repeated cells (read only) — beside this file in the tree's results/, or beside the
# frozen copy this script runs from on the board (results/<batch>/code -> results/)
R1 = next((p for p in (HERE.parent / "20261216-step62-online", HERE.parent.parent / "20261216-step62-online") if (p / "on.py").exists()),
           HERE.parent / "20261216-step62-online")
POLICY_CN = {"fixed": "固定计划", "quota": "仅改配额", "layers": "减层", "full": "完整调度器"}
POLICIES = on.online_policy.POLICIES


def hist(value):
    return "{" + ", ".join(f"{k}×{v}" for k, v in value.items()) + "}" if value else "0"


def med(dist):
    return "—" if dist is None else f"{dist['median']:.1f}"


def med_p99(dist):
    return "—" if dist is None else f"{dist['median']:.1f} / {dist['p99']:.1f}"


def wide(text):
    """A text's width in terminal cells (a CJK character is two)."""
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in text)


def fit(text, width, right=False):
    gap = " " * max(0, width - wide(text))
    return gap + text if right else text + gap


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
WIDTH = (16, 20, 20, 26, 18, 20, 42, 27, 27, 28)     # a column's width: as wide as the longest text a cell of that metric has (CJK counted double)


def round1():
    """Round 1's on.py as a module of its own (it reads round 1's window list and table); None where round 1 is not beside
    (a dry run's sandbox)."""
    if not (R1 / "on.py").exists() or not (R1 / "on_windows_frozen.csv").exists() or not (R1 / "online_table.json").exists():
        return None
    spec = importlib.util.spec_from_file_location("on_round1", R1 / "on.py")
    module = importlib.util.module_from_spec(spec)
    before = set(sys.path)
    spec.loader.exec_module(module)
    while sys.path and sys.path[0] not in before:      # on.py puts its pi05 path in front; take it out again (the tree's files are there)
        sys.path.pop(0)
    return module


def read_window(name, base, module):
    """A measured window -> {the window list's row, the check's rows, failed, figures, env} or None where it is not."""
    folder = pathlib.Path(base) / name
    if not (folder / "summary_replay.json").exists():
        return None
    rows, failed, figures = module.check(folder, name)
    return {"w": module.window(name), "rows": rows, "failed": failed, "figures": figures,
            "env": json.loads((folder / "summary_replay.json").read_text())["environment"]}


def collect(base=HERE, with_round1=True):
    """Round 2's windows in `base`, and round 1's of the repeated cells: {(policy, X, replicate) -> the window read}."""
    policy = on.policy()
    wanted = on.windows()
    old = round1() if with_round1 else None
    got = {}
    for w in wanted:
        one = read_window(w["window"], base, on)
        if one is not None:
            one["round"], one["repeat"] = 2, int(w["repeat"])
            got[(w["policy"], w["loss_ms"], one["repeat"])] = one
    if old is not None:
        for w in wanted:
            if w["round1"] and int(w["repeat"]) == 2:      # once a repeated cell
                one = read_window(w["round1"], R1, old)
                if one is not None:
                    one["round"], one["repeat"] = 1, 1
                    got[(w["policy"], w["loss_ms"], 1)] = one
    for one in got.values():
        one["expect"] = on.simulate(policy, one["w"]["policy"], float(one["w"]["loss_ms"]), append=one["w"]["append"])
    cells = sorted({(w["policy"], w["loss_ms"]) for w in wanted}, key=lambda c: (float(c[1]), POLICIES.index(c[0])))
    repeats = {c: sorted({int(w["repeat"]) for w in wanted if (w["policy"], w["loss_ms"]) == c}) for c in cells}
    first_round = {c for c in cells if any(w["round1"] and (w["policy"], w["loss_ms"]) == c for w in wanted)}
    return got, cells, repeats, first_round


def grid(got, cells, cell, width):
    """One metric: a row a (X, policy) cell, a column a replicate; * a window of round 1."""
    out = ["  " + f"{'X ms':>5s}  " + fit("策略", 12) + "".join(fit(f"重复 {n}", width, right=True) for n in (1, 2, 3))]
    for name, loss in cells:
        line = f"  {float(loss):5g}  " + fit(POLICY_CN[name], 12)
        for n in (1, 2, 3):
            one = got.get((name, loss, n))
            text = cell(one["figures"], one["expect"]) if one is not None else "—"
            line += fit(("*" if one is not None and one["round"] == 1 else "") + text, width, right=True)
        out.append(line)
    return out


def table(base=HERE, with_round1=True):
    base = pathlib.Path(base)
    got, cells, repeats, first_round = collect(base, with_round1)
    policy = on.policy()
    digest = hashlib.sha256(on.table("online_table.json").read_bytes()).hexdigest()
    measured = sorted(got.values(), key=lambda x: (float(x["w"]["loss_ms"]), POLICIES.index(x["w"]["policy"]), x["repeat"]))
    L = ["Step 6.2 第二轮 — 重复格与临界格（板上实测；每格按重复并列：重复 1 = 第一轮的窗口（标 *，新格除外），重复 2、3 = 本轮）", "=" * 112,
         f"决策表 online_table.json sha256 {digest[:16]}（与第一轮逐字节相同）；P = D = {policy.period:g} ms，δ = {policy.margin:g} ms；原计划 SigLIP+2 | 6 | 6 | 4，VLM 2/6；",
         f"本轮 {len(on.windows())} 窗，已测得 {sum(one['round'] == 2 for one in got.values())} 窗（其中通过检查 "
         f"{sum(one['round'] == 2 and not one['failed'] for one in got.values())} 窗）；第一轮同格在案 "
         f"{sum(one['round'] == 1 for one in got.values())} 窗（通过检查 {sum(one['round'] == 1 and not one['failed'] for one in got.values())} 窗）。",
         "X 在每个刷新第 1 拍的快照准备之后注入一次；Expert 周期 180 ms 的释放时钟不变、截止不挪；一个刷新完成后下一拍才开始下一个。",
         "预期 = 决策表在冻结时间上的确定性轨迹（on_windows_frozen.csv，跑前冻结）；冻结时间有 1–4 ms 的已知偏差，临界格以实测为准。",
         "同一格各重复之间的差 = 板上漂移的尺度；先看它，再看实测与预期之差。"]
    out = []
    for one in measured:
        f, r, memory = one["figures"], one["w"], one["env"].get("memory") or {}
        out.append({"window": r["window"], "round": one["round"], "repeat": one["repeat"], "order": r.get("order", ""), "policy": r["policy"],
                    "loss_ms": r["loss_ms"], "check": "PASS" if not one["failed"] else "FAIL", "periods": f["periods"]["n"], "started": f["started"],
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
    # 1. the grids, a replicate a column
    for (title, cell), width in zip(METRICS, WIDTH):
        L.append("")
        L.append(title)
        L += grid(got, cells, cell, width)
    L.append("  （* 第一轮的窗口 = 该格的重复 1；X = 6 / 7 / 8 / 9 / 11 的格第一轮没测，重复 1 是本轮的首测。）")
    # 2. the first period's decision: every window's mode beside the expectation
    L.append("")
    decision = lambda f, e: f"{f['first_decision']} / {e['periods'][0]['edge'].split('/')[1] if e['periods'][0]['edge'] else e['periods'][0]['status']}"   # noqa: E731
    L.append("首拍决策（每个刷新第 1 拍的边（来源）众数 / 预期；实际分布与偏离次数在 on_stats_r2.txt，第一轮的在 on_stats_r1.txt）")
    L += grid(got, cells, decision, max(26, 1 + max(wide(decision(one["figures"], one["expect"])) for one in got.values())))
    L.append("")
    L.append("每窗的其余读数：未完成的刷新、首拍实际注入（最小–最大，ms）、积压（唤醒迟到的 p99 / max，ms）、观测年龄（中位数 / p99，ms）、图捕获与内存")
    for one in measured:
        f, r = one["figures"], next(x for x in out if x["window"] == one["w"]["window"])
        L.append(f"  {one['w']['window']:23s} 第{'一' if one['round'] == 1 else '二'}轮 未完成 {f['unfinished']}；注入 {r['loss_taken_min']}–{r['loss_taken_max']}；"
                 f"积压 {r['backlog_p99']} / {r['backlog_max']}；观测年龄 {r['obs_age_median']} / {r['obs_age_p99']}；图捕获 {one['env'].get('capture_seconds', '—')} s；"
                 f"峰值 RSS {r['peak_rss_gib']} GiB，torch 预留峰值 {r['torch_max_reserved_gib']} GiB")
    # 3. a row a window
    L.append("")
    L.append("每窗一行（两轮的窗口按 X、策略、重复排）")
    L.append(f"  {'窗口':23s} 轮 检查  周期  {'k':20s} 首拍E% 全周期E% 联合%  4拍%  完成%  KV就绪中位/p99   首个动作中位/p99   决策 p50/p99/max")
    for r in out:
        L.append(f"  {r['window']:23s} {r['round']}  {r['check']:4s} {r['periods']:5d}  {r['k']:20s} {r['first_tick_expert_rate']:6.1f} {r['periods_expert_rate']:8.1f} "
                 f"{r['periods_joint_rate']:6.1f} {r['within_plan_rate']:6.1f} {r['completion_rate']:6.1f}  {r['kv_ready_median']:>7s} / {r['kv_ready_p99']:>7s}   "
                 f"{r['first_action_median']:>7s} / {r['first_action_p99']:>8s}   {r['decision_p50']} / {r['decision_p99']} / {r['decision_max']}")
    return "\n".join(L) + "\n", out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", nargs="?", default=str(HERE), type=pathlib.Path)
    parser.add_argument("--no-round1", action="store_true", help="round 2's windows only")
    args = parser.parse_args()
    text, rows = table(args.folder, with_round1=not args.no_round1)
    (args.folder / "on_table.txt").write_text(text)
    if rows:
        with open(args.folder / "on_results.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(text)


if __name__ == "__main__":
    main()
