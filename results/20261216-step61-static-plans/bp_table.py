#!/usr/bin/env python3
"""Step 6.1's tables, read on the Mac after the batch (results/20261216-step61-static-plans): every window that passed
its check, the pairs the batch was built for, the chain of Step 6.4 (T_VLM, T_switch, T_consume, T_action) and the
frozen predictions against what the board did. Works on whatever windows are there (a partial batch reads as such).

    bp_table.py [the batch folder] [--no-figures]       (the tree's Python with matplotlib for the figures)

Writes, in the batch folder:
    bp_table.txt        everything below, as text
    bp_windows.csv      a row a window: the marks, the violations, the backlog, the chain, the clocks
    bp_kinds.csv        a row a (window, kind of period): the period's marks beside the frozen predictions
    bp_refresh.csv      a row a (window, refresh, tick): the predicted and measured ends of a refresh's periods
    bp_fig_periods.png  every counted period's main mark against the budget, window by window (pairwise coloured)
    bp_fig_slack.png    per kind of period, the slack left to the deadline (p50 and p99), measured against the fit
    bp_fig_chain.png    the chain per plan at each budget: T_VLM, T_switch, T_consume, T_action against k*P
Definitions (the tool's marks; four are this batch's):
- the main mark = period_response_wall_ms: r_j -> the host's completion notice. A violation: it is over the budget.
  An Expert violation: expert_on_time false (the Expert job done after the deadline, by events).
- inherited / own: a violating period launched more than 0.5 ms after its release was held back by the periods before
  it — "inherited"; one launched on time that is still over the budget is the period's "own".
- T_VLM = t_vlm_done_ms (the refresh's release -> its last VLM event, by events); the observation = t_publish_ms
  (the host's seeing of that event). T_switch = ready_wall_ms (the release -> the host's notice of the last period,
  both sides joined: the version switch call follows it — the tool stamps no time of its own there).
  T_consume = t_publish_ms + t_consume_ms (the first reader launch on the new version). T_action = T_consume + that
  period's Expert response (the first action chunk computed on the new KV). The observation age of that chunk,
  A = T_action (the refresh's release being its input's snapshot).
"""
import argparse
import csv
import json
import pathlib
import sys
from collections import Counter

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bp  # noqa: E402

PRED = {}      # (plan, tick) -> {model: (E, J, U)}
for r in csv.DictReader(open(HERE / "bp_predictions_frozen.csv")):
    PRED.setdefault((r["plan"], int(r["tick"])), {})[r["model"]] = (float(r["E"]), float(r["J"]), float(r["U"]))
MODELS = ("Full-72/abs", "Light-28/lin", "Light-28-r1/lin", "Light-28-r2/lin", "Light-28-r3/lin", "five-max")
RELEASE, OBS = 0.094, 0.496      # Step 5.3's overheads: a period's release -> its start event; the host's seeing of the last VLM event
CLOCKS = bp.m3.CLOCKS


def q(values, p):
    s = sorted(values)
    if not s:
        return float("nan")
    pos = p * (len(s) - 1)
    low = int(pos)
    return s[low] + (s[min(low + 1, len(s) - 1)] - s[low]) * (pos - low)


def rows_of(folder, stem):
    out = []
    for path in sorted(folder.glob(f"{stem}_P*.csv")):
        out += list(csv.DictReader(open(path)))
    return out


def read_window(folder, plan, budget, name):
    one = bp.plans()[plan]
    k, cycle = one["k"], bp.cycle_of(plan)
    P = budget
    periods, refreshes = rows_of(folder, "periods"), rows_of(folder, "refreshes")
    summary = json.load(open(folder / "summary_replay.json"))
    run = list(summary["runs"].values())[0]
    wall = [float(r["period_response_wall_ms"]) for r in periods]
    wake = [float(r["wake_late_ms"]) for r in periods]
    late_launch = [w > 0.5 for w in wake]
    viol = [r["on_time"] == "False" for r in periods]
    longest, cur = 0, 0
    for v in viol:
        cur = cur + 1 if v else 0
        longest = max(longest, cur)
    w = dict(window=name, plan=plan, budget_ms=P, k=k, periods=len(periods), refreshes=len(refreshes),
             violations=sum(viol), violation_pct=100.0 * sum(viol) / max(1, len(periods)),
             viol_inherited=sum(v and l for v, l in zip(viol, late_launch)), viol_own=sum(v and not l for v, l in zip(viol, late_launch)),
             expert_violations=sum(r["expert_on_time"] == "False" for r in periods), event_violations=sum(r["on_time_events"] == "False" for r in periods),
             longest_run=longest, late_launches=sum(late_launch), wake_max=max(wake) if wake else float("nan"), wake_p50=q(wake, 0.5),
             wall_p50=q(wall, 0.5), wall_p95=q(wall, 0.95), wall_p99=q(wall, 0.99), wall_max=max(wall) if wall else float("nan"),
             version_mismatches=run.get("lifecycle", {}).get("version_mismatches"))
    # the clocks through the window, the foreign samples, the warm-up gate
    clock = folder.with_name(folder.name + ".clock")
    gpu, cpu, emc, temps = [], [], [], []
    if clock.exists():
        for line in clock.read_text().splitlines():
            t = line.split()
            if len(t) < 2 or t[0].count(":") != 2:
                continue
            gpu.append(int(t[1]) if t[1].isdigit() else None)
            for tok in t[2:]:
                if tok.startswith("cpukhz="):
                    cpu.append([int(x) if x.isdigit() else None for x in tok[7:].split("/")])
                if tok.startswith("emc="):
                    emc.append(int(tok[4:]) if tok[4:].isdigit() else None)
            temps += [int(x) for x in t[3:6] if x.isdigit()]
    w.update(clock_samples=len(gpu), clock_ok=bool(gpu) and all(g == CLOCKS["gpu_hz"] for g in gpu) and bool(cpu)
             and all(c == [CLOCKS["cpu_khz"]] * 3 for c in cpu) and all(e == CLOCKS["emc_hz"] for e in emc),
             temp_min=min(temps) if temps else None, temp_max=max(temps) if temps else None)
    foreign = folder.with_name(folder.name + ".foreign")
    w["foreign_samples"] = len([x for x in foreign.read_text().splitlines() if x.strip()]) if foreign.exists() else 0
    warm = run.get("warm_up") or {}
    w["warm_expert_median"] = (warm.get("expert_ms") or {}).get("median")
    # the chain, per refresh: T_VLM, the observation, T_switch, T_consume, T_action
    by_index = {int(r["period"]): r for r in periods}
    tvlm, tpub, tsw, tcon, tact, mism = [], [], [], [], [], 0
    for r in refreshes:
        i = int(r["refresh"])
        if r["t_consume_ms"] == "":
            continue                       # the last refresh has no reader
        first = by_index.get((i + 1) * k)
        if first is None or int(first["reader_version"]) != int(r["build_version"]):
            mism += 1                     # the first period after this refresh does not read what it built: the chain is broken here
            continue
        tvlm.append(float(r["t_vlm_done_ms"]))
        tpub.append(float(r["t_publish_ms"]))
        tsw.append(float(r["ready_wall_ms"]))
        consume = float(r["t_publish_ms"]) + float(r["t_consume_ms"])
        tcon.append(consume)
        tact.append(consume + float(first["expert_response_ms"]))
    w.update(chain_broken=mism, chain_n=len(tact),
             t_vlm_p50=q(tvlm, 0.5), t_vlm_p99=q(tvlm, 0.99),
             t_publish_p50=q(tpub, 0.5), t_publish_p99=q(tpub, 0.99), publish_obs_p50=q([float(r["publish_obs_ms"]) for r in refreshes], 0.5),
             t_switch_p50=q(tsw, 0.5), t_switch_p99=q(tsw, 0.99),
             t_consume_p50=q(tcon, 0.5), t_consume_max=max(tcon) if tcon else float("nan"),
             t_action_p50=q(tact, 0.5), t_action_p99=q(tact, 0.99), t_action_max=max(tact) if tact else float("nan"))
    w["first_read_pred_ms"] = k * P
    w["age_pred_ms"] = k * P + float(PRED[(plan, 1)]["Full-72/abs"][0])
    # per kind of period
    kinds = []
    for t, names in enumerate(cycle, 1):
        kind = "+".join(names)
        mine = [r for r in periods if r["blocks"] == kind]
        if not mine:
            continue
        mk = [float(r["period_response_wall_ms"]) - float(r["wake_late_ms"]) for r in mine]     # r_j -> the host's notice, the backlog apart
        mk_raw = [float(r["period_response_wall_ms"]) for r in mine]
        cyc = [float(r["period_response_ms"]) - float(r["wake_late_ms"]) for r in mine]
        ex = [float(r["expert_response_ms"]) - float(r["wake_late_ms"]) for r in mine]
        ex_raw = [float(r["expert_response_ms"]) for r in mine]
        job = [float(r["expert_ms"]) for r in mine]
        vlm = [float(r["wake_late_ms"]) + float(r["vlm_span_ms"]) for r in mine]
        vlm_raw = [float(r["vlm_span_ms"]) for r in mine]
        row = dict(window=name, plan=plan, budget_ms=P, tick=t, kind=kind, n=len(mine), quota=int(mine[0].get("vlm_tpcs") or 0),
                   wall_p50=q(mk_raw, 0.5), wall_p95=q(mk_raw, 0.95), wall_p99=q(mk_raw, 0.99), wall_max=max(mk_raw),
                   cycle_p50=q(cyc, 0.5), expert_p50=q(ex_raw, 0.5), expert_p99=q(ex_raw, 0.99), expert_max=max(ex_raw),
                   expert_gpu_p50=q(job, 0.5), vlm_p50=q(vlm_raw, 0.5), vlm_p99=q(vlm_raw, 0.99), vlm_max=max(vlm_raw),
                   slack_p50=P - q(mk_raw, 0.5), slack_min=P - max(mk_raw), violations=sum(r["on_time"] == "False" for r in mine),
                   expert_violations=sum(r["expert_on_time"] == "False" for r in mine),
                   last_finisher="Expert" if q(ex, 0.5) >= q(vlm, 0.5) else "VLM")
        pred = PRED[(plan, t)]
        for model in MODELS:
            e, j, u = pred[model]
            row[f"{model}:E"], row[f"{model}:J"], row[f"{model}:U"] = e, j, u
            row[f"{model}:dJ"] = q(mk, 0.5) - (j - RELEASE)
            row[f"{model}:dE"] = q(ex, 0.5) - (e - RELEASE)
            row[f"{model}:dU"] = q(vlm_raw, 0.5) - (u - RELEASE - OBS)
        e, j, u = pred["Full-72/abs"]
        row["pred_last_finisher"] = "Expert" if e >= u - OBS else "VLM"
        kinds.append(row)
    w["binding_tick"] = min(kinds, key=lambda r: r["slack_p50"])["tick"] if kinds else None
    w["min_slack_p50"] = min((r["slack_p50"] for r in kinds), default=float("nan"))
    return w, kinds, periods, refreshes


def fmt(x, nd=2, width=7):
    if x is None or (isinstance(x, float) and x != x):
        return "—".rjust(width)
    if isinstance(x, int):
        return str(x).rjust(width)
    return f"{x:.{nd}f}".rjust(width)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", nargs="?", default=str(HERE))
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args()
    folder = pathlib.Path(args.folder).resolve()
    windows, kinds_all, log = [], [], []
    say = log.append
    table = bp.windows()
    say("Step 6.1 — 验证静态模型规划: 板端窗口对冻结预测 (results/20261216-step61-static-plans)")
    passed = sorted(p.name[:-7] for p in folder.glob("*.passed") if p.name.startswith("s61-"))
    missing = [w["window"] for w in table if w["window"] not in passed]
    driver_log = (folder / "driver.log").read_text(errors="replace") if (folder / "driver.log").exists() else ""
    locked = {}      # a window's lock: when its last attempt started and ended (driver.log)
    for name in passed:
        starts = [l for l in driver_log.splitlines() if l.startswith(f"before {name}, attempt")]
        ends = [l for l in driver_log.splitlines() if l.startswith(f"{name}: exit ")]
        if starts and ends:
            locked[name] = (starts[-1].rsplit(": ", 1)[-1], ends[-1].split(" at ", 1)[1].split(";")[0].strip())
    say("=" * 120)
    say(f"{len(passed)} of {len(table)} windows passed their check" + (f"; not measured: {' '.join(missing)}" if missing else ""))
    if locked:
        first = min(v[0] for v in locked.values())
        last = max(v[1] for v in locked.values())
        say(f"locked from {first} to {last} (the board's clock), one window at a time; every window's own lock is in bp_windows.csv")
    say("")
    for spec in table:
        name = spec["window"]
        if name not in passed:
            continue
        w, kinds, _, _ = read_window(folder / name, spec["plan"], int(float(spec["budget_ms"])), name)
        w["lock_start"], w["lock_end"] = locked.get(name, ("", ""))
        windows.append(w)
        kinds_all += kinds
    groups = [("1. 185 ms 与 180 ms: 末拍 2/6 对 3/5 (k4_ref 对 k4_tail3)", ["k4_ref", "k4_tail3"], (185, 180)),
              ("2. 190–192 ms: 三拍对四拍 (k3_D 对 k4_ref)", ["k3_D", "k4_ref"], (190, 191, 192)),
              ("3. 200 ms: 统一配额对逐周期配额 (s200_A2 对 s200_A3), 四拍 k4_ref 作参照", ["s200_A2", "s200_A3", "k4_ref"], (200,)),
              ("4. 214–216 ms: 两拍 SigLIP+7 | 11 @ 3/5 (k2_33) 的可行边界", ["k2_33"], (214, 215, 216))]
    for title, plans, budgets in groups:
        say("-" * 120)
        say(title)
        say(f"{'window':22s} {'k':>1s} {'违约':>9s} {'Expert违约':>10s} {'积压max':>8s} | {'主指标 p50 / p99 / max (ms)':30s} | {'T_VLM':>8s} {'观测':>8s} {'T_switch':>8s} {'T_consume':>9s} {'T_action':>8s} | {'时钟':>4s} {'外来':>4s}")
        for w in windows:
            if w["plan"] in plans and w["budget_ms"] in budgets:
                say(f"{w['window']:22s} {w['k']:1d} {w['violations']:4d} ({w['violation_pct']:4.1f}%) {w['expert_violations']:10d} "
                    f"{fmt(w['wake_max']):>8s} | {fmt(w['wall_p50'])} / {fmt(w['wall_p99'])} / {fmt(w['wall_max']):>7s}      | "
                    f"{fmt(w['t_vlm_p50']):>8s} {fmt(w['t_publish_p50']):>8s} {fmt(w['t_switch_p50']):>8s} {fmt(w['t_consume_p50']):>9s} {fmt(w['t_action_p50']):>8s} | "
                    f"{'ok' if w['clock_ok'] else 'NOT':>4s} {w['foreign_samples']:4d}")
        say("  per kind of period (window: kind @q: main mark p50 / p99 / max; Expert response p50 / max; VLM end p50; Full-72/abs fit J / E / U; measured − fit of the main mark):")
        for r in kinds_all:
            if r["plan"] in plans and r["budget_ms"] in budgets:
                e, j, u = PRED[(r["plan"], r["tick"])]["Full-72/abs"]
                say(f"    {r['window']:22s} {r['kind']:10s} @{r['quota']}  {fmt(r['wall_p50'])} / {fmt(r['wall_p99'])} / {fmt(r['wall_max'])}   "
                    f"Expert {fmt(r['expert_p50'])} / {fmt(r['expert_max'])}   VLM {fmt(r['vlm_p50'])}   | fit {fmt(j - RELEASE)} / {fmt(e - RELEASE)} / {fmt(u - RELEASE - OBS)}   "
                    f"Δ {r['Full-72/abs:dJ']:+6.2f}  (five-max Δ {r['five-max:dJ']:+6.2f})  last: {r['last_finisher']} (fit {r['pred_last_finisher']})")
        say("")
    # ---- the pairs the batch was built for ----------------------------------------------------------------------------
    say("-" * 120)
    say("5. 配对: 各重复的中位数; 同 k 的一对给差值 (前一个计划 − 后一个), 冻结预测 (Full-72/abs / five-max) 并列")
    by = {}
    for w in windows:
        by.setdefault((w["plan"], w["budget_ms"]), []).append(w)
    kind_by = {}
    for r in kinds_all:
        kind_by.setdefault((r["plan"], r["budget_ms"]), []).append(r)
    med = lambda xs: q(xs, 0.5) if xs else float("nan")   # noqa: E731
    for a, b, budgets, title in (("k4_tail3", "k4_ref", (185, 180), "末拍换配额: k4_tail3 − k4_ref"),
                                 ("s200_A3", "s200_A2", (200,), "逐周期对统一配额: s200_A3 − s200_A2")):
        for P in budgets:
            wa, wb = by.get((a, P), []), by.get((b, P), [])
            if not wa or not wb:
                continue
            ka = sorted((r for r in kind_by.get((a, P), []) if r["window"] == wa[0]["window"]), key=lambda r: r["tick"])
            kb = sorted((r for r in kind_by.get((b, P), []) if r["window"] == wb[0]["window"]), key=lambda r: r["tick"])
            assert len(ka) == len(kb)
            k = len(ka)
            dU = {m: PRED[(a, k)][m][2] - PRED[(b, k)][m][2] for m in ("Full-72/abs", "five-max")}
            dE = {m: PRED[(a, k)][m][0] - PRED[(b, k)][m][0] for m in ("Full-72/abs", "five-max")}
            obs_a = med([w["t_publish_p50"] for w in wa]) - med([w["t_publish_p50"] for w in wb])
            last_a = med([r["expert_p50"] for r in kind_by.get((a, P), []) if r["tick"] == k])
            last_b = med([r["expert_p50"] for r in kind_by.get((b, P), []) if r["tick"] == k])
            say(f"  {title}, P = {P} ({len(wa)} 对 {len(wb)} 窗): 观测时刻 Δ {obs_a:+.2f} ms (预测 {dU['Full-72/abs']:+.2f} / {dU['five-max']:+.2f});  "
                f"末拍 Expert 响应 Δ {last_a - last_b:+.2f} ms (预测 {dE['Full-72/abs']:+.2f} / {dE['five-max']:+.2f});  "
                f"T_switch Δ {med([w['t_switch_p50'] for w in wa]) - med([w['t_switch_p50'] for w in wb]):+.2f};  "
                f"首次读取 {med([w['t_consume_p50'] for w in wa]):.2f} 对 {med([w['t_consume_p50'] for w in wb]):.2f} (都是 {k}P = {k * P});  "
                f"首个动作 Δ {med([w['t_action_p50'] for w in wa]) - med([w['t_action_p50'] for w in wb]):+.2f}")
            say(f"      观测逐窗 {[round(w['t_publish_p50'], 2) for w in wa]} 对 {[round(w['t_publish_p50'], 2) for w in wb]};  末拍主指标 p99 "
                f"{[round(r['wall_p99'], 2) for r in kind_by.get((a, P), []) if r['tick'] == k]} 对 {[round(r['wall_p99'], 2) for r in kind_by.get((b, P), []) if r['tick'] == k]};  "
                f"违约 {[w['violations'] for w in wa]} 对 {[w['violations'] for w in wb]}")
    for P in (190, 191, 192, 200):
        wa, wb = by.get(("k3_D", P), []) or by.get(("s200_A2", P), []), by.get(("k4_ref", P), [])
        if not wa or not wb:
            continue
        name = "k3_D" if ("k3_D", P) in by else "s200_A2"
        say(f"  拍数 {name if name == 'k3_D' else 's200_A2/A3'} 对 k4_ref, P = {P}: 首次读取 {med([w['t_consume_p50'] for w in wa]):.2f} 对 {med([w['t_consume_p50'] for w in wb]):.2f} "
            f"= {med([w['t_consume_p50'] for w in wa]) - med([w['t_consume_p50'] for w in wb]):+.2f} ms ({wa[0]['k']}P 对 {wb[0]['k']}P);  "
            f"首个动作 {med([w['t_action_p50'] for w in wa]):.2f} 对 {med([w['t_action_p50'] for w in wb]):.2f} = "
            f"{med([w['t_action_p50'] for w in wa]) - med([w['t_action_p50'] for w in wb]):+.2f} ms;  "
            f"观测 {med([w['t_publish_p50'] for w in wa]):.2f} 对 {med([w['t_publish_p50'] for w in wb]):.2f};  违约 {[w['violations'] for w in wa]} 对 {[w['violations'] for w in wb]}")
    # ---- the model by regime -------------------------------------------------------------------------------------------
    say("-" * 120)
    say("6. 模型对照: 每种周期的实测 (积压除外) − 冻结预测, 按谁最后结束 × VLM TPC × 周期种类")
    regimes = {}
    for r in kinds_all:
        regimes.setdefault((r["last_finisher"], r["quota"], r["kind"]), []).append(r)
    for (side, quota, kind), rs in sorted(regimes.items(), key=lambda x: (x[0][0], x[0][1], x[0][2])):
        say(f"  {side:6s} 最后结束 @{quota}/{8 - quota}  {kind:10s}  {len(rs):2d} 窗  主指标 Δ {min(x['Full-72/abs:dJ'] for x in rs):+6.2f} … {max(x['Full-72/abs:dJ'] for x in rs):+6.2f}"
            f"  (five-max {min(x['five-max:dJ'] for x in rs):+6.2f} … {max(x['five-max:dJ'] for x in rs):+6.2f})   "
            f"Expert Δ {min(x['Full-72/abs:dE'] for x in rs):+6.2f} … {max(x['Full-72/abs:dE'] for x in rs):+6.2f}   "
            f"VLM Δ {min(x['Full-72/abs:dU'] for x in rs):+6.2f} … {max(x['Full-72/abs:dU'] for x in rs):+6.2f}")
    say("")
    say("7. 定义: 主指标 = period_response_wall_ms (r_j → 主机完成通知); 违约 = 超过预算; Expert 违约 = expert_on_time 为假; inherited = 启动晚于释放 0.5 ms 以上的违约周期, own = 按时启动仍超时;")
    say("   T_VLM = t_vlm_done_ms; 观测 = t_publish_ms (主机看到最后一个 VLM 事件); T_switch = ready_wall_ms (两路汇合、主机通知; 版本切换调用紧随其后, 工具不为它单独打时间戳);")
    say("   T_consume = t_publish_ms + t_consume_ms (新版本的首次读者启动); T_action = T_consume + 该周期的 Expert 响应 (新 KV 上算出的第一个动作块); 时钟 = 窗内采样是否全为锁定频率.")
    with (folder / "bp_windows.csv").open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(windows[0]))
        wr.writeheader()
        wr.writerows(windows)
    with (folder / "bp_kinds.csv").open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(kinds_all[0]))
        wr.writeheader()
        wr.writerows(kinds_all)
    text = "\n".join(log) + "\n"
    (folder / "bp_table.txt").write_text(text)
    print(text)
    if not args.no_figures and windows:
        plot(folder, windows, kinds_all)


def plot(folder, windows, kinds):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colours = {"k4_ref": "#4C72B0", "k4_tail3": "#DD8452", "k3_D": "#55A868", "s200_A2": "#C44E52", "s200_A3": "#8172B3", "k2_33": "#937860"}
    fig, ax = plt.subplots(figsize=(14, 5.5))
    x = 0
    for w in windows:
        periods = rows_of(folder / w["window"], "periods")
        marks = [float(r["period_response_wall_ms"]) for r in periods]
        idx = list(range(x, x + len(marks)))
        ax.scatter(idx[::3], marks[::3], s=2, color=colours[w["plan"]], label=w["window"])
        ax.hlines(w["budget_ms"], x, x + len(marks) - 1, color="k", lw=1)
        ax.text(x + len(marks) / 2, w["budget_ms"] + 1.5, w["window"].replace("s61-", ""), ha="center", va="bottom", fontsize=6, rotation=0)
        x += len(marks) + 120
    ax.set_xlabel("counted period (every third plotted)")
    ax.set_ylabel("main mark, ms")
    ax.set_title("Step 6.1: every counted period's main mark against its budget (black line), window by window")
    fig.tight_layout()
    fig.savefig(folder / "bp_fig_periods.png", dpi=130)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    for ax, key, title in ((axes[0], "slack_p50", "p50"), (axes[1], "slack_min", "minimum")):
        labels = []
        for i, r in enumerate(kinds):
            ax.bar(i, r[key], color=colours[r["plan"]])
            labels.append(r["window"].replace("s61-", "") + "\n" + r["kind"])
        ax.axhline(0, color="k", lw=1)
        ax.set_xticks(range(len(kinds)))
        ax.set_xticklabels(labels, fontsize=5, rotation=90)
        ax.set_ylabel(f"slack to the deadline, ms ({title})")
        ax.set_title(f"slack per kind of period ({title})")
    fig.tight_layout()
    fig.savefig(folder / "bp_fig_slack.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
