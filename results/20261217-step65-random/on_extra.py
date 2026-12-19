#!/usr/bin/env python3
"""Step 6.5's supplementary statistics (results/20261217-step65-random) — what on_table.txt's tables do not show, read from the
per-period records of the windows on_table_a1.py settled on (on_results_a1.csv: a window's row names its attempt).

    python3 -B on_extra.py [the batch folder]      (default: this script's folder)  ->  on_extra.txt

  A. 每一拍实测做的对冻结时间上会做的        the edge the board launched in counted period n against the edge the frozen-time
                                            simulation (on.simulate: the same loop on the table's times) launches in period n —
                                            per window: the periods that agree, the refreshes whose whole path agrees, where they part
  B. 各条边的 Expert 任务与周期：板上对冻结时间   every edge seen in >= 30 periods: the board's median / p99 against the table's
  C. 积压怎么长（Fixed / Quota）              the inherited backlog over the window, in five stretches of 50 periods
  D. 暂停型策略的每一个超期周期                every period of Full-Q2 / Full / Full+Return that missed the deadline
  E. 被放弃的刷新                            the unfinished refreshes of every window, with the frozen-time simulation's
  F. 暂停                                    pauses per window and the lengths of their runs
  G. 追加（Full+Return）                      appended layers per window, and k refresh by refresh against Full's
  H. 等待的精度                              the sleep's overshoot over the sequence's value, per window
  I. 决策时间                                per window
Stdlib only. No number is typed here.
"""
import collections
import csv
import json
import pathlib
import statistics
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import on                   # noqa: E402

ENVS = ("L0", "L1", "L2", "L3")
MIN_N = 30


def q(values, p):
    """The p-quantile (0..1) of a list, linear between neighbours; None when empty."""
    if not values:
        return None
    s = sorted(values)
    at = (len(s) - 1) * p
    lo = int(at)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (at - lo)


def med(values):
    return statistics.median(values) if values else None


def f(value, digits=2):
    return "—" if value is None else f"{value:.{digits}f}"


def sgn(value, digits=2):
    """A signed difference; an em dash when there is none."""
    return "—" if value is None else f"{value:+.{digits}f}"


def find(base, name):
    """A file of the batch folder, or — when this script runs from a scratch folder beside symlinks — the one beside it."""
    return base / name if (base / name).exists() else HERE / name


def windows(base):
    """[(env, label, name, folder, source)] in the frozen order, from on_results_a1.csv."""
    out = []
    for r in csv.DictReader(open(find(base, "on_results_a1.csv"))):
        name, source = r["window"], r["source"]
        attempt = int(source.split("attempt ")[1]) if source.startswith("A1") else None
        out.append((r["env"], r["label"], name, base / (f"{name}.attempt{attempt}" if attempt else name), source))
    return sorted(out, key=lambda w: int(on.window(w[2])["order"]))


def rows_of(folder, kind):
    path = folder / f"{kind}_P180.csv"
    return list(csv.DictReader(open(path))) if path.exists() else []


def num(row, key):
    try:
        return float(row[key])
    except (TypeError, ValueError, KeyError):
        return None


def run_rows(rows):
    return [r for r in rows if str(r["status"]) == "RUN"]


def section_a(base, wins, L):
    L.append("A. 每一拍实测做的对冻结时间上会做的（同一序列；按计费周期的序号逐拍比：状态与边都相同 = 一致）")
    for env, label, name, folder, _source in wins:
        board = rows_of(folder, "periods")
        sim = on.simulate(name)[0]
        n = min(len(board), len(sim))
        same = [str(board[i]["status"]) == str(sim[i]["status"]) and str(board[i]["edge"]) == str(sim[i]["edge"]) for i in range(n)]
        status_same = sum(str(board[i]["status"]) == str(sim[i]["status"]) for i in range(n))
        by_refresh = collections.defaultdict(list)
        for i in range(n):
            by_refresh[int(board[i]["refresh"])].append(same[i])
        whole = sum(1 for v in by_refresh.values() if all(v))
        first = next((k for k in sorted(by_refresh) if not all(by_refresh[k])), None)
        kinds = collections.Counter()
        for i in range(n):
            if not same[i]:
                kinds[f"{sim[i]['edge'] or sim[i]['status']} → {board[i]['edge'] or board[i]['status']}"] += 1
        L.append(f"  {name:18s} {env} {label:11s}: 周期 {n}（板上 {len(board)}，冻结时间上 {len(sim)}）；逐拍一致 {sum(same)}（{100 * sum(same) / max(n, 1):.1f} %），"
                 f"其中状态（发射 / 暂停）一致 {status_same}；整条路径一致的刷新 {whole} / {len(by_refresh)}；"
                 + ("没有分开" if first is None else f"第一次分开在第 {first} 个刷新（从它起两边的前缀不同，路径不再逐拍可比）"))
        top = sorted(kinds.items(), key=lambda kv: -kv[1])[:3]
        if top:
            L.append("      最多的三种不同（冻结时间上 → 板上）：" + "；".join(f"{k} ×{v}" for k, v in top))
    L.append("")


def group_of(edge_id):
    """'工作量 @VLM TPC/Expert TPC' or '工作量 串行' — an edge as the tables write it."""
    _prefix, work, given, how = edge_id.split("/")
    return f"{work} 串行" if how == "Serial" else f"{work} @{given}/{8 - int(given)}"


def kind_key(kind):
    """A group of edges by the amount of work (most first), then by quota, then serial."""
    work, quota = kind.split(" @") if " @" in kind else (kind.split(" ")[0], "串行")
    if work in ("SigLIP", "SigLIP+1", "SigLIP+2"):
        amount = {"SigLIP": 18.0, "SigLIP+1": 18.25, "SigLIP+2": 18.5}[work]
    else:
        amount = -float(work.split("-")[1] if "-" in work else work)
    given = quota.split("/")[0]
    return (-amount, 0.5 if given == "串行" else -int(given))


def section_b(base, wins, L, table):
    stats = collections.defaultdict(lambda: {"expert": [], "joint": [], "n": 0, "windows": set()})
    for env, label, name, folder, _source in wins:
        for r in run_rows(rows_of(folder, "periods")):
            e = table.get(str(r["edge"]))
            if e is None:
                continue
            s = stats[str(r["edge"])]
            s["n"] += 1
            s["windows"].add(f"{env}/{label}")
            if r["expert_ms"]:
                s["expert"].append(float(r["expert_ms"]))
            if r["period_response_ms"] and r["wake_late_ms"]:
                s["joint"].append(float(r["period_response_ms"]) - float(r["wake_late_ms"]))
    L.append(f"B. 各条边的 Expert 任务与周期：板上对冻结时间（边 = 前缀/工作量/VLM TPC/Expert TPC；周期 = 两侧都完成的时刻 − 决策时刻，不含该拍的 d；"
             f"差 = 板上中位 − 冻结，正 = 板上慢；只在 >= {MIN_N} 个周期上跑过的边）")
    L.append("  边                          周期数   Expert 任务 板上中位 / p99（冻结）    差     周期 板上中位 / p99（冻结）      差     跑过它的窗")
    groups = collections.defaultdict(lambda: {"expert": [], "joint": [], "n": 0})
    for edge_id, s in sorted(stats.items(), key=lambda kv: (kind_key(group_of(kv[0])), -kv[1]["n"])):
        if s["n"] < MIN_N:
            continue
        e = table[edge_id]
        ex, jo = med(s["expert"]), med(s["joint"])
        kind = group_of(edge_id)
        g = groups[kind]
        g["n"] += s["n"]
        if ex is not None:
            g["expert"].append(ex - e["expert"])
        if jo is not None:
            g["joint"].append(jo - e["joint"])
        L.append(f"  {edge_id:26s} {s['n']:6d}   {f(ex)} / {f(q(s['expert'], 0.99))}（{f(e['expert'])}）   {sgn(ex - e['expert'] if ex is not None else None)}    "
                 f"{f(jo)} / {f(q(s['joint'], 0.99))}（{f(e['joint'])}）   {sgn(jo - e['joint'] if jo is not None else None)}    {len(s['windows'])} 个窗")
    L.append("  按工作量和执行方式归并（各边中位之差的范围，ms；正 = 板上比冻结时间慢；括号里 = 这些边一共跑过的周期数）:")
    for kind, g in sorted(groups.items(), key=lambda kv: kind_key(kv[0])):
        L.append(f"    {kind:22s} Expert 任务 {f(min(g['expert'])) if g['expert'] else '—'} … {f(max(g['expert'])) if g['expert'] else '—'}；"
                 f"周期 {f(min(g['joint'])) if g['joint'] else '—'} … {f(max(g['joint'])) if g['joint'] else '—'}（{len(g['expert'])} 条边，{g['n']} 个周期）")
    L.append("")


def section_c(base, wins, L):
    L.append("C. 积压怎么长（Fixed / Quota：原计划的边照跑；继承积压 = 决策时的 d − 该拍的序列值，中位，ms；五段各 50 个计费周期）")
    for env, label, name, folder, _source in wins:
        if label not in ("Fixed", "Quota"):
            continue
        rows = rows_of(folder, "periods")
        parts = []
        for start in (0, 200, 450, 700, max(len(rows) - 50, 0)):
            part = [num(r, "d_ms") - num(r, "seq_ms") for r in rows[start:start + 50]
                    if num(r, "d_ms") is not None and num(r, "seq_ms") is not None]
            if part:
                parts.append(f"第 {start}–{start + len(part) - 1} 拍 {f(med(part), 1)}")
        late = sum(1 for r in rows if str(r["on_time"]) == "False")
        worst = max((num(r, "period_response_ms") - 180.0 for r in rows if num(r, "period_response_ms") is not None), default=None)
        L.append(f"  {name:18s} {env} {label:6s}: " + "；".join(parts)
                 + f"；超期周期 {late} / {len(rows)}；周期响应离 180 ms 最远的一次 {sgn(worst, 1)} ms（正 = 超期）")
    L.append("")


def section_d(base, wins, L):
    """The periods a pausing policy missed. The batch's mark is the wall-clock response (replay_run.py: on_time = the
    wall-clock response <= P); the GPU-clock event mark is shown beside it."""
    L.append("D. 暂停型策略（Full-Q2 / Full / Full+Return）的每一个超期周期（计费周期；本批的记法：墙上时钟的周期响应 > 180 ms 为超期；GPU 时钟的事件标记并列）")
    total = 0
    worst = 0.0
    for env, label, name, folder, _source in wins:
        if label not in ("Full-Q2", "Full", "Full+Return"):
            continue
        for r in rows_of(folder, "periods"):
            if str(r["on_time"]) != "False":
                continue
            total += 1
            wall, gpu = num(r, "period_response_wall_ms"), num(r, "period_response_ms")
            worst = max(worst, wall - 180.0 if wall is not None else 0.0)
            L.append(f"  {name:18s} 第 {r['period']:>5s} 个计费周期（刷新 {r['refresh']} 第 {r['tick']} 拍）：{r['status']} {r['edge']}，"
                     f"d {f(num(r, 'd_ms'))}（序列 {f(num(r, 'seq_ms'), 3)}），Expert 任务 {f(num(r, 'expert_ms'))} → Expert 响应 {f(num(r, 'expert_response_ms'))}"
                     f"（{'超期' if str(r['expert_on_time']) == 'False' else '按时'}）；周期响应 墙上 {f(wall, 3)}（超 {f(wall - 180.0, 3)} ms），"
                     f"GPU 时钟 {f(gpu, 3)}（事件标记{'按时' if str(r['on_time_events']) == 'True' else '超期'}）")
    L.append(f"  共 {total} 个" + (f"；最大的超出 {worst:.3f} ms（墙上时钟）。" if total else "。"))
    late = collections.Counter()
    for env, label, name, folder, _source in wins:
        if label in ("Fixed", "Quota", "Layers"):
            rows = rows_of(folder, "periods")
            late[(env, label)] = (sum(str(r["on_time"]) == "False" for r in rows), len(rows),
                                  sum(str(r["expert_on_time"]) == "False" for r in rows))
    L.append("  其余三种策略的超期周期数（联合超期 / 周期数；其中 Expert 任务也超期的）："
             + "；".join(f"{env} {label} {a} / {b}（{c}）" for (env, label), (a, b, c) in sorted(late.items())))
    L.append("")


def section_e(base, wins, L):
    L.append("E. 被放弃的刷新（超过 14 拍仍没做完，判为 stuck；放弃前推进的层计入 layers_completed；对照同一序列在冻结时间上的模拟）")
    any_unfinished = False
    for env, label, name, folder, _source in wins:
        rows = rows_of(folder, "incomplete")
        if not rows:
            continue
        any_unfinished = True
        sim_unfinished = on.simulate(name)[3]
        for r in rows:
            twin = next((u for u in sim_unfinished if int(u["release_period"]) == int(r["release_period"])), None)
            L.append(f"  {name:18s} {env} {label:11s}: 第 {r['refresh']} 个刷新，第 {r['release_period']} 拍释放、第 {r['end_period']} 拍放弃（{r['k']} 拍），"
                     f"推进 {r['layers']} 层，暂停 {r['pauses']} 次，该刷新各拍的序列值之和 {f(float(r['seq_loss_ms']), 1)} ms；冻结时间上："
                     + (f"同一个释放拍也放弃（{twin['k']} 拍，推进 {twin['layers']} 层，暂停 {twin['pauses']} 次）" if twin is not None else "没有放弃的刷新"))
    if not any_unfinished:
        L.append("  一个也没有。")
    L.append("")


def section_f(base, wins, L):
    L.append("F. 暂停（无可发射的边时暂停一拍：DEFER_ONE_TICK；连续暂停的段长 {段长: 段数}）")
    for env, label, name, folder, _source in wins:
        rows = rows_of(folder, "periods")
        paused = [str(r["pause"]) == "1" for r in rows]
        if not any(paused):
            continue
        runs, length = collections.Counter(), 0
        for p in paused + [False]:
            if p:
                length += 1
            elif length:
                runs[length] += 1
                length = 0
        at_risk = sum(int(r["at_risk"]) for r in rows_of(folder, "refreshes") if r.get("at_risk"))
        L.append(f"  {name:18s} {env} {label:11s}: 暂停 {sum(paused)} / {len(rows)} 个周期（{100 * sum(paused) / len(rows):.1f} %）；"
                 + "，".join(f"{k}: {v}" for k, v in sorted(runs.items())) + f"；Expert 任务有风险的拍 {at_risk}")
    L.append("")


def section_g(base, wins, L):
    L.append("G. 追加（Full+Return：Full 加机会式追加 R2；同一环境的 Full 与 Full+Return 读同一串扰动）")
    any_pair = False
    for env in ENVS:
        a = next((w for w in wins if w[0] == env and w[1] == "Full"), None)
        b = next((w for w in wins if w[0] == env and w[1] == "Full+Return"), None)
        if a is None or b is None:
            continue
        any_pair = True
        ra, rb = rows_of(a[3], "refreshes"), rows_of(b[3], "refreshes")
        ka = [int(r["k"]) for r in ra]
        kb = [int(r["k"]) for r in rb]
        appended = [int(r["appended_layers"] or 0) for r in rb]
        appended_periods = [r for r in rows_of(b[3], "periods") if r.get("appended")]
        ticks = collections.Counter(int(r["tick"]) for r in appended_periods)
        L.append(f"  {env}: 追加 {sum(appended)} 层，在 {len(appended_periods)} 个周期里（追加所在的拍号 {{拍号: 周期数}}：{dict(sorted(ticks.items()))}），追加过的刷新 {sum(1 for x in appended if x)} / {len(rb)}；"
                 f"k 的分布 Full " + " ".join(f"{k}×{v}" for k, v in sorted(collections.Counter(ka).items()))
                 + "；Full+Return " + " ".join(f"{k}×{v}" for k, v in sorted(collections.Counter(kb).items()))
                 + f"；四拍完成的刷新 {sum(1 for k in ka if k <= 4)} 对 {sum(1 for k in kb if k <= 4)}，五拍内 {sum(1 for k in ka if k <= 5)} 对 {sum(1 for k in kb if k <= 5)}")
    if not any_pair:
        L.append("  （没有成对的窗）")
    L.append("")


def section_h(base, wins, L):
    L.append("H. 等待的精度（实际等待 − 序列值，ms；只数序列值 > 0 的计费周期；中位 / p99 / 最大）")
    for env, label, name, folder, source in wins:
        over = [num(r, "loss_ms") - num(r, "seq_ms") for r in rows_of(folder, "periods")
                if num(r, "seq_ms") and num(r, "loss_ms") is not None]
        if not over:
            L.append(f"  {name:18s} {env} {label:11s}: 没有等待（序列全 0）")
            continue
        L.append(f"  {name:18s} {env} {label:11s}（{source}）: n = {len(over)}；{f(med(over), 3)} / {f(q(over, 0.99), 3)} / {f(max(over), 3)}")
    L.append("")


def section_i(base, wins, L):
    L.append("I. 决策时间（ms；计费周期；中位 / p99 / 最大）")
    for env, label, name, folder, _source in wins:
        d = [num(r, "decision_ms") for r in rows_of(folder, "periods") if num(r, "decision_ms") is not None]
        L.append(f"  {name:18s} {env} {label:11s}: {f(med(d), 4)} / {f(q(d, 0.99), 4)} / {f(max(d), 4)}（n = {len(d)}）")
    L.append("")


def main():
    base = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else HERE
    wins = windows(base)
    table = {e["id"]: e for e in json.load(open(find(base, "table_P180.json")))["edges"]}
    L = ["Step 6.5 — 补充统计（on_extra.py；读 on_table_a1.py 定下的每个窗的那一次尝试的逐拍记录；“—” = 没有这样的事）", "=" * 100, ""]
    for part in (section_a, section_b, section_c, section_d, section_e, section_f, section_g, section_h, section_i):
        if part is section_b:
            part(base, wins, L, table)
        else:
            part(base, wins, L)
    L.append("（本文件由 on_extra.py 生成。）")
    (HERE / "on_extra.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
