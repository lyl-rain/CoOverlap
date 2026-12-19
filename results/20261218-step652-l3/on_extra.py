#!/usr/bin/env python3
"""Step 6.5.2's supplementary statistics (results/20261218-step652-l3) — what on_table.txt's tables do not show, read from the
per-period records of the eight windows.

    python3 -B on_extra.py [the batch folder]      (default: this script's folder)  ->  on_extra.txt

  A. 每一拍实测做的对冻结时间上会做的        the edge the board launched in counted period n against the edge the frozen-time
                                            simulation (on.simulate: the same loop on the table's times) launches in period n —
                                            per window: the periods that agree, the refreshes whose whole path agrees, where they part
  B. 各条边的 Expert 任务与周期：板上对冻结时间   every edge seen in >= 30 periods: the board's median / p99 against the table's
  E. 被放弃的刷新                            the unfinished refreshes of every window, with the frozen-time simulation's
  F. 暂停                                    pauses per window and the lengths of their runs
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


def windows(base):
    """[(round, label, name, folder)] in the frozen order — the windows measured in the folder."""
    out = []
    for w in on.formal():
        if (base / w["window"]).is_dir() and (base / w["window"] / "refreshes_P180.csv").exists():
            out.append((w["round"], on.label(w["window"]), w["window"], base / w["window"]))
    return out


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
    for rnd, label, name, folder in wins:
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
        L.append(f"  {name:16s} {rnd} {label:8s}: 周期 {n}（板上 {len(board)}，冻结时间上 {len(sim)}）；逐拍一致 {sum(same)}（{100 * sum(same) / max(n, 1):.1f} %），"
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
    for rnd, label, name, folder in wins:
        for r in run_rows(rows_of(folder, "periods")):
            e = table.get(str(r["edge"]))
            if e is None:
                continue
            s = stats[str(r["edge"])]
            s["n"] += 1
            s["windows"].add(f"{rnd}/{label}")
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


def section_e(base, wins, L):
    L.append("E. 被放弃的刷新（超过 14 拍仍没做完，判为 stuck；放弃前推进的层计入 layers_completed；对照同一序列在冻结时间上的模拟）")
    any_unfinished = False
    for rnd, label, name, folder in wins:
        unfin = rows_of(folder, "incomplete")
        exp = on.simulate(name)[3]
        for u in unfin:
            any_unfinished = True
            L.append(f"  {name:16s} {rnd} {label:8s}: 刷新 {u['refresh']}（第 {u['release_period']} 拍释放）{u['status']}，k {u['k']}，暂停 {u['pauses']}，推进 {u['layers']} 层；"
                     f"冻结时间上：{len(exp)} 个未完成")
    if not any_unfinished:
        L.append("  8 窗都没有被放弃的刷新（冻结时间上也没有）— 两种口径相同。")
    L.append("")


def section_f(base, wins, L):
    L.append("F. 暂停（无可发射的边时暂停一拍：DEFER_ONE_TICK；连续暂停的段长 {段长: 段数}；对照冻结时间上的模拟）")
    for rnd, label, name, folder in wins:
        rows = rows_of(folder, "periods")
        runs, run = [], 0
        for r in rows + [{"pause": "0"}]:
            if str(r["pause"]) == "1":
                run += 1
            elif run:
                runs.append(run)
                run = 0
        pauses = sum(runs)
        sim = on.simulate(name)[0]
        sim_pauses = sum(str(r["pause"]) == "1" for r in sim)
        sim_runs, run = [], 0
        for r in sim + [{"pause": 0}]:
            if str(r["pause"]) == "1":
                run += 1
            elif run:
                sim_runs.append(run)
                run = 0
        L.append(f"  {name:16s} {rnd} {label:8s}: 暂停 {pauses} 拍（冻结时间上 {sim_pauses}），{len(runs)} 段 {dict(sorted(collections.Counter(runs).items()))}"
                 f"（冻结时间上 {len(sim_runs)} 段 {dict(sorted(collections.Counter(sim_runs).items()))}）")
    L.append("")


def section_h(base, wins, L):
    L.append("H. 等待的精度（实际等待 − 序列值，ms；只数序列值 > 0 的计费周期；中位 / p99 / 最大）")
    for rnd, label, name, folder in wins:
        over = [float(r["loss_ms"]) - float(r["seq_ms"]) for r in rows_of(folder, "periods") if r["seq_ms"] and float(r["seq_ms"]) > 0]
        L.append(f"  {name:16s} {rnd} {label:8s}: {f(med(over), 3)} / {f(q(over, 0.99), 3)} / {f(max(over), 3)}（{len(over)} 拍）")
    L.append("")


def section_i(base, wins, L):
    L.append("I. 决策时间（ms；计费周期 + 预热；中位 / p99 / 最大）与显存")
    for rnd, label, name, folder in wins:
        allrows = rows_of(folder, "periods") + rows_of(folder, "leadin")
        t = [float(r["decision_ms"]) for r in allrows if r.get("decision_ms")]
        env = json.load(open(folder / "summary_replay.json"))["environment"]
        memory = env.get("memory") or {}
        L.append(f"  {name:16s} {rnd} {label:8s}: {f(med(t), 4)} / {f(q(t, 0.99), 4)} / {f(max(t), 4)}；图捕获 {env.get('capture_seconds')} s；"
                 f"峰值 RSS {memory.get('peak_rss_gib', '—')} GiB；torch 最大预留 {memory.get('torch_max_reserved_gib', '—')} GiB")
    L.append("")


def main():
    base = pathlib.Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE
    wins = windows(base)
    L = [f"Step 6.5.2 — 补充统计（{len(wins)} 窗；板上实测对冻结时间上的模拟）", "=" * 100, ""]
    table = {e["id"]: e for e in json.loads(on.table(on.DEFAULT_TABLE).read_text())["edges"]}
    for part in (section_a, lambda b, w, l: section_b(b, w, l, table), section_e, section_f, section_h, section_i):
        part(base, wins, L)
    L.append("（本文件由 on_extra.py 生成。）")
    text = "\n".join(L) + "\n"
    (HERE / "on_extra.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
