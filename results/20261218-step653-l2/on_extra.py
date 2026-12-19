#!/usr/bin/env python3
"""Step 6.5.3's supplementary statistics (results/20261218-step653-l2) — what on_table.txt's tables do not show, read from the
per-period records of the six windows.

    python3 -B on_extra.py [the batch folder]      (default: this script's folder)  ->  on_extra.txt

  A. 每一拍实测做的对冻结时间上会做的        the edge the board launched in counted period n against the edge the frozen-time
                                            simulation (on.simulate: the same loop on the table's times) launches in period n —
                                            per window: the periods that agree, the refreshes whose whole path agrees, where they part
  B. 各条边的 Expert 任务与周期：板上对冻结时间   every edge seen in >= 30 periods: the board's median / p99 against the table's
  E. 被放弃的刷新                            the unfinished refreshes of every window — abandoned by the policy (NO_REFRESH_PATH)
                                            or stuck past the loop's limit — with what each cost, beside the frozen-time
                                            simulation's
  F. 暂停                                    pauses per window and the lengths of their runs
  G. KV 更新间隔                             the intervals between two publishes by whole periods; the ones over 14 periods and their
                                            two sources (a refresh given up inside; the next refresh taking 14–15 periods itself)
  J. 首个动作                                the first action on the new KV by the refresh's period count — where the median's
                                            jump comes from
  K. 前 180 s                               the refreshes published by 30, 60, … 180 s, and those on time within five among them
  L. 各配额的使用                            the sides each period of a refresh ran, by its place in the refresh
  M. 收益落在哪些拍数上                     Full − Full-Q2 on time within N periods at every N from 4 to 8, both calibres; the k
                                            histograms' difference
  N. 留下的尝试                            the attempts the driver voided (three foreign samples), read beside their windows
  H. 等待的精度                              the sleep's overshoot over the sequence's value, per window
  I. 决策时间                                per window
Stdlib only. No number is typed here."""
import collections
import csv
import json
import pathlib
import statistics
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import on                   # noqa: E402
import on_table             # noqa: E402

MIN_N = 30
P = on.PERIODS[0]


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
    path = folder / f"{kind}_P{P:g}.csv"
    return list(csv.DictReader(open(path))) if path.exists() else []


def num(row, key):
    try:
        return float(row[key])
    except (TypeError, ValueError, KeyError):
        return None


def run_rows(rows):
    return [r for r in rows if str(r["status"]) == "RUN"]


def present(row, key):
    """A row's value of `key` when it carries one (the CSV's empty text, the loop's None): a float; else None."""
    value = row.get(key, "")
    if value in ("", None):
        return None
    return float(value)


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


def gaps_of(refresh, unfinished):
    """The intervals between two consecutive publishes, the shorter list first: [{ms, periods, from, to, k_to, inside}] —
    `from` / `to` the two refreshes' numbers, `k_to` the later one's period count, `inside` the refreshes given up between
    (a refresh is released only after the one before it ended, so every refresh between two publishes was given up).
    The rows are the tool's (CSV text) or the loop's own (numbers)."""
    pubs = sorted((int(r["release_period"]) * P + float(r["t_publish_ms"]), int(r["refresh"]), int(r["k"]))
                  for r in refresh if present(r, "t_publish_ms") is not None)
    given = [int(r["refresh"]) for r in unfinished]
    return [{"ms": b[0] - a[0], "periods": (b[0] - a[0]) / P, "from": a[1], "to": b[1], "k_to": b[2],
             "inside": sorted(i for i in given if a[1] < i < b[1])} for a, b in zip(pubs, pubs[1:])]


def said_gaps(gaps):
    """The intervals by whole periods, the long ones by their two sources, the longest and what it spans."""
    if not gaps:
        return "没有两次发布", None
    whole = dict(sorted(collections.Counter(int(g["periods"]) for g in gaps).items()))
    long = [g for g in gaps if g["ms"] > on.PATIENCE * P]
    top = max(gaps, key=lambda g: g["ms"])
    return (f"按整拍数 {whole}；超过 {on.PATIENCE} 拍 {len(long)} 个 = 其间有被放弃的刷新 {sum(1 for g in long if g['inside'])} 个 + "
            f"后一个刷新自己用了 14–15 拍 {sum(1 for g in long if not g['inside'])} 个", top)


def section_e(base, wins, L):
    L.append(f"E. 被放弃的刷新（策略答 NO_REFRESH_PATH = abandoned；超过 {on.PATIENCE} 拍仍在暂停 = stuck（回路上限）；"
             "放弃前推进的层计入 layers_completed，是无效计算；每一段：位置、拍数、暂停、已算层数、它造成的那一段 KV 间隔；对照同一序列在冻结时间上的模拟）")
    any_unfinished = False
    for rnd, label, name, folder in wins:
        unfin, ref = rows_of(folder, "incomplete"), rows_of(folder, "refreshes")
        _p, _l, sim_ref, sim_unfin = on.simulate(name)
        for u in unfin + sim_unfin:
            any_unfinished = True
            where = "板上" if u in unfin else "冻结时间上"
            rows_, unfin_ = (ref, unfin) if where == "板上" else (sim_ref, sim_unfin)
            gaps = [g for g in gaps_of(rows_, unfin_) if int(u["refresh"]) in g["inside"]]
            cost = "；".join(f"第 {g['from']} → {g['to']} 个刷新之间 {g['ms']:.0f} ms（{g['periods']:.1f} 拍）" for g in gaps) or "（不在任何一段间隔里：其后没有发布了的刷新）"
            L.append(f"  {name:16s} {rnd} {label:8s} {where}：刷新 {u['refresh']}（第 {u['release_period']} 拍释放）{u['status']}，k {u['k']}，暂停 {u['pauses']}，"
                     f"已算 {u['layers']} 层；它所在的一段 KV 间隔 {cost}")
    if not any_unfinished:
        L.append(f"  {len(wins)} 窗都没有被放弃的刷新（冻结时间上也没有）— 两种口径相同。")
    L.append("")


def section_f(base, wins, L):
    L.append("F. 暂停（无可发射的边时暂停一拍：DEFER_ONE_TICK；连续暂停的段长 {段长: 段数}；对照冻结时间上的模拟）")

    def runs_of(rows):
        runs, run = [], 0
        text = bool(rows) and isinstance(rows[0].get("pause"), str)      # the tool's rows (CSV text) or the loop's own (numbers)
        for r in rows + [{"pause": "0" if text else 0}]:
            if str(r["pause"]) == "1":
                run += 1
            elif run:
                runs.append(run)
                run = 0
        return runs

    for rnd, label, name, folder in wins:
        rows = rows_of(folder, "periods")
        runs = runs_of(rows)
        pauses = sum(runs)
        sim = on.simulate(name)[0]
        sim_pauses = sum(str(r["pause"]) == "1" for r in sim)
        sim_runs = runs_of(sim)
        L.append(f"  {name:16s} {rnd} {label:8s}: 暂停 {pauses} 拍（冻结时间上 {sim_pauses}），{len(runs)} 段 {dict(sorted(collections.Counter(runs).items()))}，"
                 f"最长 {max(runs) if runs else 0} 拍（冻结时间上 {len(sim_runs)} 段 {dict(sorted(collections.Counter(sim_runs).items()))}，最长 {max(sim_runs) if sim_runs else 0} 拍）")
    L.append("")


def section_g(base, wins, L):
    L.append(f"G. KV 更新间隔（相邻两次发布之间的空档 = 后一个刷新从释放到发布的拍数 + 其间被放弃的刷新占的拍数；按整拍数计；"
             f"超过 {on.PATIENCE} 拍的间隔只有两种来处：其间有被放弃的刷新，或后一个刷新自己用了 14–15 拍；对照冻结时间上的模拟）")
    for rnd, label, name, folder in wins:
        gaps = gaps_of(rows_of(folder, "refreshes"), rows_of(folder, "incomplete"))
        _p, _l, sim_ref, sim_unfin = on.simulate(name)
        sim_gaps = gaps_of(sim_ref, sim_unfin)
        text, top = said_gaps(gaps)
        sim_text, sim_top = said_gaps(sim_gaps)
        L.append(f"  {name:16s} {rnd} {label:8s}: 板上 {len(gaps)} 段，{text}")
        if top is not None:
            L.append(f"      最长的一段 {top['ms']:.0f} ms（{top['periods']:.1f} 拍）：第 {top['from']} → {top['to']} 个刷新之间，其间放弃 {top['inside'] or '无'}")
        L.append(f"      冻结时间上 {len(sim_gaps)} 段，{sim_text}")
        if sim_top is not None:
            L.append(f"      最长的一段 {sim_top['ms']:.0f} ms（{sim_top['periods']:.1f} 拍）：第 {sim_top['from']} → {sim_top['to']} 个刷新之间，其间放弃 {sim_top['inside'] or '无'}")
    L.append("")


def section_j(base, wins, L):
    L.append("J. 首个动作（新 KV 上的首个动作生成时刻，相对该刷新的释放：按刷新的拍数 k 给个数与中位 — 中位数落在哪个 k 上，它就跳多少）")

    def by_k(refresh):
        out = collections.defaultdict(list)
        for r in refresh:
            t = present(r, "t_action_ms")
            if t is not None:
                out[int(r["k"])].append(t)
        return {k: (len(v), med(v)) for k, v in sorted(out.items())}

    for rnd, label, name, folder in wins:
        got, exp = on_table.read(name, base)[2], on_table.read(name, base)[2]["expected"]
        board, sim = by_k(rows_of(folder, "refreshes")), by_k(on.simulate(name)[2])
        line = f"  {name:16s} {rnd} {label:8s}: 中位 {f(on_table.act(got))}（冻结 {f(on_table.act(exp))}），均值 {f(on_table.act(got, 'mean'))}（{f(on_table.act(exp, 'mean'))}），"
        L.append(line + f"p95 {f(on_table.act(got, 'p95'))}（{f(on_table.act(exp, 'p95'))}），p99 {f(on_table.act(got, 'p99'))}（{f(on_table.act(exp, 'p99'))}）ms；k 中位 {got['k_median']:g}（冻结 {exp['k_median']:g}）")
        L.append("      板上    k: " + "  ".join(f"{k}×{n}:{f(m, 1)}" for k, (n, m) in board.items()))
        L.append("      冻结时间 k: " + "  ".join(f"{k}×{n}:{f(m, 1)}" for k, (n, m) in sim.items()))
    L.append("")


def section_k(base, wins, L):
    L.append(f"K. 前 {on.WINDOW_S:g} s（从第 1 个计费周期的释放起算；一个刷新按它的发布时刻计入：到该时刻已发布的刷新数，其中按时五拍且零违约的个数；对照冻结时间上的模拟）")
    marks = [t for t in range(30, int(on.WINDOW_S) + 1, 30)]

    def published_by(refresh, periods):
        """[(the publish instant in s, on time within five)] of the completed refreshes, earliest first."""
        clean = collections.defaultdict(list)
        for r in periods:
            if r["refresh"] not in ("", None):
                clean[r["refresh"]].append(str(r["on_time"]) == "True" and str(r["expert_on_time"]) == "True")
        out = []
        for r in refresh:
            t = present(r, "t_publish_ms")
            if t is None:
                continue
            on_time = all(clean[r["refresh"]]) and int(r["k"]) <= 5
            out.append(((int(r["release_period"]) * P + t) / 1000.0, on_time))
        return sorted(out)

    for rnd, label, name, folder in wins:
        got = published_by(rows_of(folder, "refreshes"), rows_of(folder, "periods"))
        sim_p, _l, sim_ref, _u = on.simulate(name)
        exp = published_by(sim_ref, sim_p)
        row = lambda pub: " / ".join(f"{sum(1 for t, _ in pub if t <= m)}（{sum(1 for t, o in pub if t <= m and o)}）" for m in marks)   # noqa: E731
        L.append(f"  {name:16s} {rnd} {label:8s}: 板上 {' / '.join(f'{m} s' for m in marks)} = {row(got)}；冻结时间上 = {row(exp)}")
    L.append("")


def section_l(base, wins, L):
    L.append("L. 各配额的使用（每个刷新的第几拍跑了哪一侧：执行方式 VLM TPC/Expert TPC；板上对冻结时间上的模拟）")
    for rnd, label, name, folder in wins:
        def sides(rows):
            out = collections.defaultdict(collections.Counter)
            for r in rows:
                if r["refresh"] not in ("", None) and r["tick"] not in ("", None):
                    out[int(r["tick"])][f"{r['execution']} {r['vlm_tpcs']}/{r['expert_tpcs']}"] += 1
            return out
        got, exp = sides(rows_of(folder, "periods")), sides(on.simulate(name)[0])
        L.append(f"  {name:16s} {rnd} {label:8s}: 板上 " + "；".join(f"第 {t} 拍 " + "，".join(f"{k} ×{v}" for k, v in c.most_common()) for t, c in sorted(got.items()) if t <= 9))
        L.append(f"      冻结时间 " + "；".join(f"第 {t} 拍 " + "，".join(f"{k} ×{v}" for k, v in c.most_common()) for t, c in sorted(exp.items()) if t <= 9))
    L.append("")


def section_m(base, wins, L):
    """Where the gain sits in the k distribution: Full − Full-Q2 on time within N periods, N = 4…8, both calibres — and the
    k histograms' difference."""
    L.append("M. 收益落在哪些拍数上（Full − Full-Q2 的「按时 N 拍且零违约」差，N = 4…8，两种口径；再给 k 分布之差 — 正 = Full 在这个拍数上多出的刷新数）")
    by = {(rnd, label): name for rnd, label, name, _folder in wins}
    for rnd in on.ROUNDS:
        if (rnd, "Full") not in by or (rnd, "Full-Q2") not in by:
            continue
        a, b = on_table.read(by[(rnd, "Full")], base)[2], on_table.read(by[(rnd, "Full-Q2")], base)[2]
        ea, eb = a["expected"], b["expected"]
        limits = ("4", "5", "6", "7", "8")
        row = lambda x, y, key: " / ".join(f"{x[key][k] - y[key][k]:+.1f}" for k in limits)   # noqa: E731
        L.append(f"  {rnd} 完成口径 实测 {row(a, b, 'within_by_limit')}（冻结 {row(ea, eb, 'within_by_limit')}）个百分点；"
                 f"启动口径 实测 {row(a, b, 'within_started_by_limit')}（冻结 {row(ea, eb, 'within_started_by_limit')}）   ← N = {' / '.join(limits)}")
        ks = sorted({int(k) for f in (a, b, ea, eb) for k in f["k"]})
        diff = lambda x, y: "  ".join(f"{k}:{x['k'].get(str(k), 0) - y['k'].get(str(k), 0):+d}" for k in ks)   # noqa: E731
        L.append(f"      k 分布之差 实测 {diff(a, b)}；冻结 {diff(ea, eb)}   （完成刷新 Full {a['refreshes_completed']}、Full-Q2 {b['refreshes_completed']}）")
    L.append("")


def attempts_section(L):
    """The attempts kept beside: a window's first attempt the driver voided (three foreign samples), read beside the window's result."""
    kept = sorted(p.name.split(".attempt")[0] for p in HERE.glob("*.attempt[0-9]") if p.is_dir())      # the folders (beside them: .log / .clock / .foreign .attempt1)
    if not kept:
        return
    L.append("N. 留下的尝试（被驱动作废的：窗内采到 3 个他人进程的采样点 — 驱动的规则，不是检查没过；按同一组数字定义重读，作同一窗的重复读数）")
    for name in kept:
        first = on_table.figures_of_folder(HERE / f"{name}.attempt1")
        _rows, _failed, second = on_table.read(name, HERE)[0:3]
        if first is None:
            continue
        for tag, f in (("第 1 次尝试（作废）", first), ("第 2 次尝试（该窗的结果）", second), ("冻结时间上", second["expected"])):
            L.append(f"  {name:16s} {tag:22s} 启动/完成/放弃 {f['refreshes_started']}/{f['refreshes_completed']}/{on_table.given(f)}；按时五拍且零违约 {f['within_five_rate']:.2f} %（启动口径 "
                     f"{f['within_five_of_started']:.2f}）；k 中位 {f['k_median']:g}；KV 就绪 {on_table.kv(f):.1f}；首个动作 中位 {on_table.act(f):.1f} / 均值 {on_table.act(f, 'mean'):.1f} / "
                     f"p95 {on_table.act(f, 'p95'):.1f} / p99 {on_table.act(f, 'p99'):.1f}；前 180 s {f['in_180s_completed']} / {f['in_180s_ontime_five']}；最长连续暂停 {f['longest_pause_run']}；"
                     f"被放弃 {on_table.given(f)} 个（{f['unfinished_layers_total']} 层，位置 {[u['release_period'] for u in f['unfinished_where']]}）；"
                     f"最长 KV 间隔 {on_table.gap(f, 'max'):.0f}；超过 14 拍 {f['kv_gap_over_patience']}（{f['kv_gap_over_patience_given_up']}）")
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
    L = [f"Step 6.5.3 — 补充统计（{len(wins)} 窗；板上实测对冻结时间上的模拟）", "=" * 100, ""]
    table = {e["id"]: e for e in json.loads(on.table(on.DEFAULT_TABLE).read_text())["edges"]}
    for part in (section_a, lambda b, w, l: section_b(b, w, l, table), section_e, section_f, section_g, section_j, section_k, section_l, section_m,
                 lambda b, w, l: attempts_section(l), section_h, section_i):
        part(base, wins, L)
    L.append("（本文件由 on_extra.py 生成。）")
    text = "\n".join(L) + "\n"
    (HERE / "on_extra.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
