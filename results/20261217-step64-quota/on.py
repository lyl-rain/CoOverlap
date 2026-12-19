#!/usr/bin/env python3
"""Step 6.4's fixed conditions, options and check (results/20261217-step64-quota) — Step 6.3's on.py with what Step 6.4
changes (the user's "Step 6.4：验证动态 TPC 配额调整的独立价值" of 2026-12-17): one budget (P = D = 180 ms), one
decision table with two policies over it, the constructed time losses in the LATER periods of a refresh (--tick-loss),
no append, 50 refreshes a window. The base is Step 6.2's: the board, the checkpoint and its precision, the 561 layout,
ten Expert steps a period as one graph, two KV versions with the publish time recorded, the clocks, the SM mask —
m3.py's set, read through its own check — and the online mode's own: the single-layer split (19 sub-blocks), the frozen
decision table, and what a window is read for.

Two policies (pi05/online_policy.py), both starting from the original plan SigLIP+2 | 6 | 6 | 4 at 2/6 and keeping its
edge while it passes the two gates; both capture the graphs of quotas 1 and 2 (--online-quotas 1,2); they differ only
in the edges the table may launch once the original edge is no longer admitted:
    fixedq  (the user's B)     the edges at the plan's co-run quota (2/6) and the serial ones: fewer layers beside the
                               job, a serial period (the job alone on all TPCs, then the layers), or a pause
    dynq    (the user's Full)  those and the quota-1 edges (the VLM on 1 TPC, the job on 7)
The time losses (--tick-loss t:X,...): in the period t of every refresh (t ≥ 2), the loop waits X ms after the release
and before it asks the policy — once per refresh in each of those periods whatever came before (a pause brings no
second one); the clock and the deadline unchanged; the policy sees the loss in that period's d and is told nothing of
the periods to come. A new refresh starts in the period after the one before it ended (--refresh-release after).

    on.py arguments --window NAME [--unlocked]      the replay_run.py options of a window
    on.py check DIR --window NAME [--untimed]       a window read back
    on.py windows | window-list                     the windows as text | as the driver reads them
    on.py gate | lead-in | table | describe --window NAME | expect --window NAME

What `check` adds to m3's rows (the judged ones must hold):
  执行方式                  the mode, the policy, the losses (the first period's and the later periods'), the budget, the
                            release rule and the append as the window's; the table's sha256 the frozen file's
  原计划                    the table's original plan and its periods; the graphs captured for both quotas
  每次刷新的工作量          every completed refresh 18 layers, its Expert jobs and denoise steps its own period count
  查: 每拍按策略执行        every counted and lead-in period's status, edge and origin = what the frozen table gives at
                            that period's (prefix, d); a launched edge's sub-blocks, quota (the VLM's and the Expert's
                            TPCs) and restricted marks; a pause = the Expert job alone on all TPCs
  查: 各拍的延迟            Step 6.4: in every refresh each period --tick-loss names carries its loss once, and no
                            other period does; the loss taken within X..X+2 ms; that period's d holds it; a refresh
                            that ran the period carries it, one that did not (ended, abandoned) carries none
  首拍延迟                  once per refresh, in its first period, after the snapshot (X = 0 here: nothing waited)
  查: 决策开销              the decision's own time: p99 at most 0.5 ms
  查: 分区的见证            each captured quota (1 and 2): the Expert job's graphs on SMs 2q..15, all 19 sub-blocks'
                            on 0..2q-1, both versions; the unmasked graphs on all 16 SMs; the coverage counted
  查: 读者与新 KV 的首次使用  every period's reader checked, no mismatch (version correctness); the first reader of each
                            new version at k*P; the first action's Expert response
  预热段（lead-in）          as many periods as the lead-in, uncounted
  未完成的刷新              none where the table's deterministic path completes every refresh (shown elsewhere)
  查: Expert 任务的尾      per kind of period (its sub-blocks and its quota), the Expert job's p99 over its median at
                            most 15 ms
and, shown to be read afterwards and not judged: each kind of period's GPU work, the TPC quota and the PaliGemma
layers each period of a refresh ran, the process's memory, the figures beside the deterministic expectation.
"""
import argparse
import csv
import hashlib
import json
import pathlib
import sys
from collections import Counter

HERE = pathlib.Path(__file__).resolve().parent
for CANDIDATE in (HERE / "code" / "pi05", HERE / "pi05", HERE.parent.parent / "pi05"):
    # this file in the batch folder beside a frozen copy; this file itself in a frozen copy; the batch folder in the
    # live tree with no frozen copy (the tests)
    if (CANDIDATE / "online_policy.py").exists():
        sys.path.insert(0, str(CANDIDATE))
        break
import m3  # noqa: E402
import online_policy  # noqa: E402

TABLES = (HERE, HERE / "code")            # the batch folder, or the frozen copy beside this script
PERIODS = (180.0,)                        # this batch's Expert period (the table's P and D): the user's Step 6.4 conditions
DEFAULT_TABLE = "table_P180.json"         # the table where no window is named
REFRESHES, LEAD_IN = 50, 8                # a window: 50 counted refreshes after 8 lead-in periods (the user's first batch)
# the smoke stage, before the windows: each policy's E2 path is new on the board — the serial period with a layer
# (fixedq), the quota-1 side (dynq) — so each gets a smoke of three refreshes, read back in full
SMOKES = ("s64-E2-B-r1", "s64-E2-F-r1")
# the warm-up's Expert job, as replay_run.py --expect-expert-ms takes it (a PaliGemma layer beside the whole Expert job
# under 2/6: the table says 154.64 ms; the board measured 154.9 on 2026-12-16) — Step 6.2's gate, -3 % / +3.5 %
EXPERT_GATE = (150, 160)
GATE_TAIL = 15.0                          # ms: a kind of period's Expert job, p99 over its median
GATE_DECISION = 0.5                       # ms: the decision's own time, p99
LOSS_OVER = 2.0                           # ms: a loss taken at most this much over its X (a sleep's overshoot)
LAYERS = 18
BLOCKS = ["siglip"] + [f"pg{i}" for i in range(LAYERS)]
NAMES = {"fixedq": "B 固定配额", "dynq": "Full 动态配额"}     # the user's names of the two policies
# what the board measured for a kind of period with BLOCK graphs — the cycle by events (period_response_ms -
# wake_late_ms) — beside which the single-layer composition is shown (the same references as Step 6.1's bp.py)
REFERENCE = {(2, True, 2): 173.368, (6, False, 2): 170.404, (4, False, 2): 163.802}
KEPT = ("板子", "GPU", "模型与 checkpoint", "模型代码", "模型精度", "输入布局", "batch", "Expert", "VLM 切分", "外部干扰",
        "GPU 频率", "CPU 频率", "EMC 频率", "KV", "CUDA Graph", "初始测量周期", "查: VLM 实际 prefix shape",
        "查: Expert 读取的 KV 长度", "查: Expert 注意力掩码", "他人进程的采样点（每 5 秒一个）")
OWN = ("执行方式", "原计划", "每次刷新的工作量", "查: 每拍按策略执行", "查: 各拍的延迟", "首拍延迟", "查: 决策开销", "查: 分区的见证",
       "查: 读者与新 KV 的首次使用", "预热段（lead-in）", "未完成的刷新", "查: Expert 任务的尾")
SHOWN = ("查: 各周期的 GPU 工作量", "查: 每拍的配额与推进", "显存与内存", "跑前预期（对照）")
NOTE = "m3's set read through its own check, then Step 6.4's own: the single-layer split, the frozen decision table, " \
       "the losses of the later periods, every period's decision and its quota"


def table(name):
    for base in TABLES:
        if (base / name).exists():
            return base / name
    raise SystemExit(f"{name} is beside neither this script nor its frozen copy")


def table_of(name=None):
    """The decision table a window runs on — its row's; the batch's default where no window is named."""
    return window(name)["table"] if name else DEFAULT_TABLE


def policy(name=None):
    return online_policy.Policy(table(table_of(name)))


def quotas(name=None):
    """The VLM quotas the window's table can launch: its plan's and every allowed edge's (8 is the serial side) — the
    graphs both policies capture."""
    one = policy(name)
    return sorted({e.q for edges in one.allowed.values() for e in edges if e.q != 8} | set(one.plan_quotas))


def windows(group=None):
    out = list(csv.DictReader(open(table("on_windows_frozen.csv"))))
    return [w for w in out if group is None or w["group"] == group]


def window(name):
    for w in windows():
        if w["window"] == name:
            return w
    raise SystemExit(f"{name} is not a window of on_windows_frozen.csv")


def tick_losses(name):
    """The window's --tick-loss as {period of the refresh: ms}."""
    out = {}
    for item in window(name)["tick_loss"].split(","):
        if item.strip():
            tick, _, ms = item.strip().partition(":")
            out[int(tick)] = float(ms)
    return out


def arguments(name, locked=True):
    """The replay_run.py options of window `name`: m3's fixed ones under the single-layer split, and the online mode's."""
    w = window(name)
    one = policy(name)
    if float(w["budget_ms"]) not in PERIODS or one.period != one.deadline != float(w["budget_ms"]) \
            or w["release"] != "after" and not w["release"].startswith("every:"):
        raise SystemExit(f"{name}: this batch's windows run at P = D = {w['budget_ms']} ms with the table of that budget, "
                         "--refresh-release after or every:N")
    if w["append"] != "none" or w["policy"] not in NAMES:
        raise SystemExit(f"{name}: this batch's windows append nothing and run the fixedq or the dynq policy")
    options = ["--layout", m3.LAYOUT, "--num-steps", str(m3.STEPS), "--steps", str(m3.STEPS),
               "--block-layers", ",".join("1" for _ in range(LAYERS)), "--period-ms", w["budget_ms"],
               "--lifecycle", "--versions", str(m3.VERSIONS),
               "--co-run", "online", "--online-table", str(table(w["table"])), "--policy", w["policy"],
               "--first-tick-loss", w["loss_ms"], "--online-quotas", ",".join(str(q) for q in quotas(name)),
               "--refresh-release", w["release"], "--append", w["append"], "--append-overhead", w["overhead"]]
    if w["tick_loss"]:
        options += ["--tick-loss", w["tick_loss"]]
    return options + (["--expect-clocks", m3.CLOCKS_OPTION] if locked else [])


def quantile(values, q):
    s = sorted(values)
    pos = q * (len(s) - 1)
    low = int(pos)
    return s[low] + (s[min(low + 1, len(s) - 1)] - s[low]) * (pos - low)


def dist(values):
    """n, min, median, p99, max — of the values that are not empty."""
    values = [float(v) for v in values if v not in ("", None)]
    if not values:
        return None
    return {"n": len(values), "min": min(values), "median": quantile(values, 0.5), "p99": quantile(values, 0.99),
            "max": max(values)}


def say(d, digits=2):
    if d is None:
        return "—"
    return f"{d['median']:.{digits}f}（p99 {d['p99']:.{digits}f}，max {d['max']:.{digits}f}，n = {d['n']}）"


def histogram(values):
    return dict(sorted(Counter(str(v) for v in values).items()))


def edge_text(edge):
    """An edge as the expectations and the tables write it: its work, then its quota as VLM/Expert TPCs (serial = 8/8)."""
    if edge is None:
        return "—"
    return f"{edge.label} @{edge.q}/{m3.BOARD['tpcs'] - edge.q}"


# ---- the deterministic expectation -------------------------------------------------------------------------

def simulate(one, name, loss, tick_loss=None, refreshes=3, append="none", overhead=1.0):
    """One policy under the first period's loss `loss` and the later periods' `tick_loss` ({period: ms}) on the frozen
    times: `refreshes` refreshes in a row, a new one released in the period after the one before completes, the lateness
    a period leaves being the next one's delay. -> the last refresh's periods and figures (the steady state)."""
    P = one.period
    tick_loss = tick_loss or {}
    backlog, result = 0.0, None
    for _ in range(refreshes):
        prefix, tick, periods, done = 0, 0, [], False
        while tick < 12:
            tick += 1
            delay = max(0.0, (loss if tick == 1 else tick_loss.get(tick, 0.0)) + backlog)
            dec = one.decide(name, prefix, delay)
            extra, publish = 0, None
            if dec["status"] == "RUN":
                edge, expert = dec["edge"], dec["edge"].expert
                joint, publish = dec["edge"].joint, dec["edge"].publish
                if append != "none" and edge.j < online_policy.END:
                    both = max(expert, publish - 0.496) + one.table["overheads"]["join_ms"] + delay
                    extra = one.append(append, edge.j, both, overhead)
                    if extra:
                        tail = next(t for n, t in one.table["append"][append][str(edge.j)] if int(n) == extra)
                        joint = max(joint, both + overhead + float(tail))
                        publish = max(publish, both + overhead + float(tail) - delay + 0.496)
                prefix = min(online_policy.END, edge.j + extra)
            else:
                expert = one.solo(prefix) or 0.0
                joint, publish = expert + one.table["overheads"]["join_ms"], None
            e = dec["edge"]
            periods.append({"tick": tick, "delay": round(delay, 2), "status": dec["status"],
                            "edge": e.id if e else None, "origin": dec["origin"], "quota": e.q if e else None,
                            "expert_ms": round(expert + delay, 2), "joint_ms": round(joint + delay, 2),
                            "expert_margin_ms": round(P - expert - delay, 2), "joint_margin_ms": round(P - one.margin - joint - delay, 2),
                            "expert_late": expert + delay > P, "joint_late": joint + delay + one.margin > P,
                            "appended": extra, "prefix_after": prefix})
            backlog = max(0.0, joint + delay - P)
            if dec["status"] == "NO_REFRESH_PATH" or prefix >= online_policy.END:
                done = prefix >= online_policy.END
                break
        k = len(periods)
        result = {"k": k, "periods": periods, "completed": done, "abandoned": not done,
                  "pauses": sum(p["status"] in online_policy.PAUSES for p in periods),
                  "expert_late": sum(p["expert_late"] for p in periods), "joint_late": sum(p["joint_late"] for p in periods),
                  "first_expert_late": periods[0]["expert_late"], "backlog": round(backlog, 2),
                  "within_plan": done and k <= len(one.plan), "within_five": done and k <= 5 and not any(p["expert_late"] or p["joint_late"] for p in periods),
                  "kv_ready_ms": None, "first_action_ms": None}
        if done:
            last = periods[-1]
            result["kv_ready_ms"] = round((k - 1) * P + last["delay"] + publish, 2)   # the last period's publish on its offset
            d1 = max(0.0, loss + backlog)                                      # the next refresh's first period
            nxt = one.decide(name, 0, d1)
            e1 = nxt["edge"].expert if nxt["status"] == "RUN" else (one.solo(0) or 0.0)
            result["first_action_ms"] = round(k * P + d1 + e1, 2)
            result["first_action_tick1_late"] = e1 + d1 > P
    return result


def path_text(result):
    """A simulated refresh's path: its periods' work and quotas, an appended count in brackets."""
    one = policy()
    return " | ".join((p["edge"].split("/")[1] if p["edge"] else p["status"]) + ("" if not p["edge"] else f"@{p['quota']}")
                      + (f"[+{p['appended']}]" if p["appended"] else "") for p in result["periods"])


# ---- the check ---------------------------------------------------------------------------------------------

def rows_of(folder, name, period_ms):
    path = folder / f"{name}_P{period_ms:g}.csv"
    return list(csv.DictReader(open(path))) if path.exists() else []


def kind_of(names):
    """A period's kind as REFERENCE's key: (its PaliGemma layers, whether it carries SigLIP) — read with the quota."""
    return sum(n != "siglip" for n in names), names[0] == "siglip" if names else False


def check(folder, name, untimed=False):
    """Read a window back -> (rows, failed, figures): m3's rows that hold for this step, then this step's own. `failed`
    holds the rows that must and do not; `figures` what the window measured, for the table afterwards."""
    folder, w = pathlib.Path(folder), window(name)
    one = policy(name)
    period_ms = float(w["budget_ms"])
    loss, append, overhead = float(w["loss_ms"]), w["append"], float(w["overhead"])
    losses = tick_losses(name)
    m3.SPLIT = [1] * LAYERS                 # the single-layer split: m3's "VLM 切分" row is read against it
    rows, failed = m3.check(folder, "fixed", period_ms, untimed=untimed)
    rows = [(i + 1,) + r[1:] for i, r in enumerate(r for r in rows if r[1] in KEPT)]   # m3's rows, numbered on
    failed = [r for r in rows if not r[4] and r[5]]         # among them the ones that must and do not hold
    summary = json.load(open(folder / "summary_replay.json"))
    env = summary["environment"]
    runs = list(summary["runs"].values())
    run = runs[0] if runs else {}
    on, co, life = env.get("online") or {}, env.get("co_run") or {}, run.get("lifecycle") or {}
    periods, lead = rows_of(folder, "periods", period_ms), rows_of(folder, "leadin", period_ms)
    refresh, unfinished = rows_of(folder, "refreshes", period_ms), rows_of(folder, "incomplete", period_ms)
    every = w["release"] != "after"
    menu = quotas(name)

    def row(what, fixed, read, ok, must=True):
        rows.append((len(rows) + 1, what, fixed, read, bool(ok), must))

    def bad_list(off):
        return f"偏离 {len(off)} 个" + (f": {off[:2]}" if off else "")

    # the mode and what the policy ran on
    digest = hashlib.sha256(table(w["table"]).read_bytes()).hexdigest()
    loss_text = "，".join(f"第 {t} 拍 {x:g} ms" for t, x in sorted(losses.items())) or "无"
    row("执行方式", f"online，策略 {w['policy']}（{NAMES[w['policy']]}），首拍延迟 {loss:g} ms，各拍延迟 {loss_text}，P = {period_ms:g} ms，释放 {w['release']}，"
        f"追加 {append}（h {overhead:g} ms）；决策表 {w['table']} 的 sha256",
        f"{co.get('mode')}；策略 {on.get('policy')}，首拍延迟 {on.get('first_tick_loss_ms')} ms，各拍延迟 "
        f"{ {int(t): x for t, x in (on.get('tick_losses_ms') or {}).items()} } ms，释放 {on.get('refresh_release')}，追加 "
        f"{on.get('append')}（h {on.get('append_overhead_ms')} ms）；表 {pathlib.PurePosixPath(str(on.get('table'))).name} sha256 {str(on.get('table_sha256'))[:16]}",
        co.get("mode") == "online" and on.get("policy") == w["policy"] and on.get("first_tick_loss_ms") == loss
        and {int(t): x for t, x in (on.get("tick_losses_ms") or {}).items()} == losses
        and on.get("refresh_release") == w["release"] and on.get("append") == append and on.get("table_sha256") == digest
        and on.get("append_overhead_ms") == overhead and on.get("period_ms") == on.get("deadline_ms") == period_ms
        and pathlib.PurePosixPath(str(on.get("table"))).name == w["table"])
    plan = [one.plan[p] for p in sorted(one.plan)]
    plan_text = " | ".join(edge_text(one.edges[e]) for e in plan)
    row("原计划", f"{plan_text}，{len(plan)} 拍；两种策略都捕获配额 {menu} 的图（决策表 menu_quotas）；{NAMES['fixedq']} 只发射 2/6 与串行的边，{NAMES['dynq']} 加上 1/7 的边",
        f"回放记录 {' | '.join(e.split('/')[1] for e in (on.get('plan') or []))}，{on.get('plan_periods')} 拍；捕获的配额 "
        f"{on.get('quotas_captured')}，表里的 {on.get('menu_quotas')}",
        on.get("plan") == plan and on.get("plan_periods") == len(plan) and on.get("quotas_captured") == menu
        and one.policies == ("fixed", "fixedq", "dynq"))

    # every completed refresh's work
    ks = [int(r["k"]) for r in refresh]
    off = [f"刷新 {r['refresh']}: {r['layers']} 层，Expert 任务 {r['expert_jobs']}，去噪步 {r['denoise_steps']}，k = {r['k']}"
           for r in refresh if int(r["layers"]) != LAYERS or int(r["expert_jobs"]) != int(r["k"])
           or int(r["denoise_steps"]) != m3.STEPS * int(r["k"]) or int(r["discarded_layers"]) != 0]
    row("每次刷新的工作量", f"每个完成的刷新 {LAYERS} 层；Expert 任务 = 去噪步/{m3.STEPS} = 它的周期数 k；丢弃 0",
        f"{len(refresh)} 个完成的刷新，k {histogram(ks)}；{bad_list(off)}", not off and bool(refresh)
        and run.get("layers_completed") == LAYERS * len(refresh))

    # every period's work is the table's decision at that period's (prefix, d)
    off, executed, origins = [], Counter(), Counter()
    for r in periods + lead:
        prefix, d = int(r["prefix"]), float(r["d_ms"])
        try:
            dec = one.decide(w["policy"], prefix, d)
        except ValueError as why:      # a prefix the recorded policy has no edge from: the row is off, the check goes on
            off.append(f"#{r['period']}: 前缀 {prefix} 在策略 {w['policy']} 下无路（{why}），记录 {r['status']} {r['edge']}（{r['origin']}）")
            continue
        got = (r["status"], r["edge"], r["origin"])
        wanted = (dec["status"], dec["edge"].id if dec["edge"] else "", dec["origin"])
        if got != wanted:
            off.append(f"#{r['period']}: 记录 {got[0]} {got[1]}（{got[2]}），表在 d = {d:.3f} 给 {wanted[0]} {wanted[1]}（{wanted[2]}）")
            continue
        origins[dec["origin"]] += 1
        names = r["blocks"].split("+") if r["blocks"] else []
        appended = r["appended"].split("+") if r["appended"] else []
        if dec["status"] == "RUN":
            e = dec["edge"]
            side = ("serial", m3.BOARD["tpcs"], m3.BOARD["tpcs"]) if e.q == m3.BOARD["tpcs"] else ("co-run", e.q, m3.BOARD["tpcs"] - e.q)
            marks = ("0" if e.q == m3.BOARD["tpcs"] else "1") * (e.j - e.i) + "0" * len(appended)
            # the tool's row: `blocks` = the edge's own sub-blocks, `appended` = the layers the append added
            if names != BLOCKS[prefix:e.j] or appended != BLOCKS[e.j:e.j + len(appended)] \
                    or (r["execution"], int(r["vlm_tpcs"]), int(r["expert_tpcs"])) != side \
                    or r["restricted"] != marks or int(r["layers"]) != e.layers + len(appended) or int(r["n_blocks"]) != e.j - e.i:
                off.append(f"#{r['period']}: {r['blocks']} 追加 {r['appended']} 跑了 {r['execution']} {r['vlm_tpcs']}/{r['expert_tpcs']}，"
                           f"restricted {r['restricted']}；该边是 {'+'.join(BLOCKS[prefix:e.j])} @ {side[1]}/{side[2]}")
            executed[f"{e.id}"] = executed.get(e.id, 0) + 1
        elif names or appended or (r["execution"], int(r["vlm_tpcs"]), int(r["expert_tpcs"])) != ("serial", m3.BOARD["tpcs"], m3.BOARD["tpcs"]) \
                or r["restricted"] or int(r["layers"]) or r["pause"] != "1":     # the tool writes the pause flag as 0/1
            off.append(f"#{r['period']}: 暂停 {r['status']} 应是 Expert 任务独占，记录 {r['blocks']} {r['execution']} {r['vlm_tpcs']}/{r['expert_tpcs']}")
    top = sorted(executed.items(), key=lambda kv: -kv[1])[:5]
    row("查: 每拍按策略执行",
        "每个周期（计费与预热）的状态、边、来源 = 决策表在该拍 (prefix, d) 的决定；发射的边 = 它的子块按它的配额执行"
        "（串行边 restricted 全 0，共跑边全 1，追加的层 0）；暂停 = Expert 任务独占 8/8",
        f"{len(periods)} 个计费周期 + {len(lead)} 个预热周期；{bad_list(off)}；来源 {dict(origins)}；发射的边 "
        + ("；".join(f"{e.split('/')[1]} @{e.split('/')[2]}/8 ×{n}" for e, n in top) or "无"),
        not off and bool(periods))

    # Step 6.4: the losses of the later periods — once per refresh in each period --tick-loss names, nowhere else
    off, injected = [], {}
    by_refresh = {}
    for r in periods:
        by_refresh.setdefault(r["refresh"], []).append(r)
    for key, group in by_refresh.items():
        if key == "":
            continue
        ran = {int(r["tick"]) for r in group}
        for t, x in sorted(losses.items()):
            n = sum(1 for r in group if r["tick"] == str(t) and r["loss_ms"] != "")
            if n != (1 if t in ran else 0):
                off.append(f"刷新 {key}: 第 {t} 拍{'跑了' if t in ran else '没跑到'}，注入 {n} 次")
        off += [f"刷新 {key}: 第 {r['tick']} 拍带了 {r['loss_ms']} ms 的延迟" for r in group
                if r["loss_ms"] != "" and r["tick"] != "1" and int(r["tick"]) not in losses]
    later = [r for r in periods + lead if r["tick"] not in ("", "1") and r["loss_ms"] != ""]
    off += [f"第 {r['period']} 周期（第 {r['tick']} 拍）注入 {float(r['loss_ms']):.3f} ms" for r in later
            if int(r["tick"]) in losses and not (losses[int(r["tick"])] - 1e-6 <= float(r["loss_ms"]) <= losses[int(r["tick"])] + LOSS_OVER)]
    off += [f"第 {r['period']} 周期（第 {r['tick']} 拍）注入后 d = {float(r['d_ms']):.3f}，早于它的延迟" for r in later
            if int(r["tick"]) in losses and float(r["d_ms"]) < losses[int(r["tick"])] - 0.5]
    counted_later = [r for r in periods if r["tick"] not in ("", "1") and r["loss_ms"] != ""]
    for r in refresh + unfinished:
        mine = [x for x in counted_later if x["refresh"] == r["refresh"]]
        if int(r.get("tick_losses", 0)) != len(mine) or abs(float(r.get("tick_loss_ms", 0.0)) - sum(float(x["loss_ms"]) for x in mine)) > 1e-5:
            off.append(f"刷新 {r['refresh']}: 记录 {r.get('tick_losses')} 次、{r.get('tick_loss_ms')} ms，周期里是 {len(mine)} 次、{sum(float(x['loss_ms']) for x in mine):.3f} ms")
    expected = sum(len({int(x["tick"]) for x in group} & set(losses)) for key, group in by_refresh.items() if key != "")
    per_tick = {t: dist(r["loss_ms"] for r in counted_later if r["tick"] == str(t)) for t in sorted(losses)}
    read = f"{len(counted_later)} 次注入 / 应有 {expected} 次（按各刷新跑到的拍）" if losses else f"{len(counted_later)} 次首拍以外的注入"
    read += "".join(f"；第 {t} 拍实际 {d['min']:.3f}–{d['max']:.3f} ms，那一拍的 d "
                    f"{say(dist(r['d_ms'] for r in counted_later if r['tick'] == str(t)), 3)} ms" for t, d in per_tick.items() if d)
    row("查: 各拍的延迟",
        (f"每个刷新在它的第 {sorted(losses)} 拍各一次，释放之后、问策略之前；实际 {min(losses.values()):g}…{max(losses.values()) + LOSS_OVER:g} ms；"
         f"暂停不重复注入；释放时钟不变；该拍的 d 含这次损失" if losses else "没有各拍延迟：没有任何周期带首拍以外的延迟"),
        read + f"；{bad_list(off)}",
        not off and bool(periods) and len(counted_later) == expected)

    # the first period's loss: once per refresh, in its first period, after the snapshot
    late_rows = [r for r in periods if r["loss_ms"] != "" and r["tick"] == "1"]
    off = [f"刷新 {key}: 首拍延迟记在第 {[r['tick'] for r in group if r['loss_ms'] != '' and r['tick'] == '1']} 拍" for key, group in by_refresh.items()
           if key != "" and [r["tick"] for r in group if r["loss_ms"] != "" and r["tick"] == "1"] != ["1"]]   # every started refresh, once
    off += [f"第 {r['period']} 周期注入 {float(r['loss_ms']):.3f} ms" for r in late_rows
            if not (loss - 1e-6 <= float(r["loss_ms"]) <= loss + LOSS_OVER) or r["snapshot_ms"] == ""]
    taken = dist(float(r["loss_ms"]) for r in late_rows)
    firsts = [r for r in periods if r["tick"] == "1"]
    row("首拍延迟", f"每个刷新一次，在它的第 1 拍、快照准备之后；实际注入 {loss:g}…{loss + LOSS_OVER:g} ms；释放时钟不变",
        f"{len(late_rows)} 次 / {len(refresh) + len(unfinished)} 个开始的刷新的第 1 拍带延迟列；实际 "
        + ("—" if taken is None else f"{taken['min']:.3f}–{taken['max']:.3f} ms")
        + f"，快照准备 {say(dist(r['snapshot_ms'] for r in firsts), 3)} ms，第 1 拍的 d {say(dist(r['d_ms'] for r in firsts), 3)} ms",
        not off and len(late_rows) == len(refresh) + len(unfinished) and len(late_rows) > 0)

    # the decision's own time
    decisions = dist(r["decision_ms"] for r in periods + lead)
    row("查: 决策开销", f"每拍查表与提交的时间：p99 至多 {GATE_DECISION:g} ms", f"{say(decisions, 4)} ms",
        decisions is not None and decisions["p99"] <= GATE_DECISION and decisions["n"] == len(periods) + len(lead))

    # the witness of every quota over every sub-block and both versions
    proof = co.get("proof") or {}
    sides, coverage, off = proof.get("sides") or {}, proof.get("coverage"), []
    for q in menu:
        part = sides.get(str(q))
        if not part:
            off.append(f"q{q}: 无见证")
            continue
        vlm_sms, expert_sms = list(range(2 * q)), list(range(2 * q, 2 * m3.BOARD["tpcs"]))
        for label, one_side in [("v0", part)] + [(f"v{k}", x) for k, x in (part.get("versions") or {}).items()]:
            if one_side["wrong"]:
                off.append(f"q{q} {label}: {one_side['wrong']}")
            if one_side["sms"].get("expert") != expert_sms:
                off.append(f"q{q} {label}: Expert 在 SM {one_side['sms'].get('expert')}")
            outside = [b for b in BLOCKS if one_side["sms"].get(b) != vlm_sms]
            if outside:
                off.append(f"q{q} {label}: {outside[:3]} 不在 SM {vlm_sms}")
    unmasked = sides.get("serial") or {}
    serial_ok = sorted(unmasked.get("names") or []) == sorted(BLOCKS) and all(
        (unmasked.get("versions") or {"1": unmasked})[k]["sms"].get(b) == list(range(2 * m3.BOARD["tpcs"]))
        for k in (unmasked.get("versions") or {"1": unmasked}) for b in ["expert"] + BLOCKS)
    if not serial_ok:
        off.append("串行: 不分区各图没有都在全部 16 个 SM 上")
    wanted = {"quotas": menu, "sub_blocks": len(BLOCKS), "versions": m3.VERSIONS, "witness_periods": (len(menu) + 1) * m3.VERSIONS,
              "masked_vlm_graphs": len(menu) * len(BLOCKS) * m3.VERSIONS, "masked_job_graphs": len(menu) * m3.VERSIONS,
              "unmasked_graphs": (len(BLOCKS) + 1) * m3.VERSIONS}
    text = "；".join(f"q{q}: Expert SM {sides[str(q)]['sms']['expert'][0]}–{sides[str(q)]['sms']['expert'][-1]}，"
                     f"{len(sides[str(q)]['names'])} 个子块在 SM {sides[str(q)]['sms'][BLOCKS[0]][0]}–{sides[str(q)]['sms'][BLOCKS[0]][-1]}"
                     for q in menu if sides.get(str(q)))
    row("查: 分区的见证", f"每个捕获的配额 q ∈ {menu}: Expert 的图在 SM 2q–15，全部 {len(BLOCKS)} 个子块的图在 SM 0–2q−1，两个版本都是；不分区各图在全部 16 个 SM",
        (text + f"；不分区 {len(unmasked.get('names') or [])} 个子块；覆盖 {coverage}" if text else "未记录") + f"；{bad_list(off)}",
        not off and coverage == wanted and bool(sides))

    # the readers and the first use of a new KV
    readers = refresh[:-1]        # the last refresh's first reader is never launched
    off = [f"刷新 {r['refresh']}" for r in readers if r["t_consume_ms"] in ("", None) or float(r["t_consume_ms"]) < 0
           or r["t_action_ms"] in ("", None) or int(r["first_action_period"]) != int(r["release_period"]) + int(r["k"])]
    off += [f"#{r['period']}" for r in periods if r["xt_ok"] != "True"]
    actions = dist(r["first_action_expert_response_ms"] for r in refresh)
    row("查: 读者与新 KV 的首次使用",
        f"每个周期校验读者的版本（错配 0）；除最后一个刷新外，新 KV 的首个读者在 k·P 后的那一拍发射，记下消费时刻与动作生成时间",
        f"校验 {life.get('readers_checked')} / {run.get('periods')} 个周期，错配 {life.get('version_mismatches')}；x_t 逐拍相等 "
        f"{sum(r['xt_ok'] == 'True' for r in periods)} / {len(periods)}；首个读者 {len(refresh) - int(bool(refresh))} 个刷新在案，{bad_list(off)}；"
        f"新 KV 上首个动作的 Expert 响应 {say(actions, 2)} ms",
        not off and life.get("version_mismatches") == 0 and life.get("readers_checked") == len(periods) and bool(periods))

    # the lead-in
    row("预热段（lead-in）", f"{w['lead_in']} 个周期，不计数；其中的刷新照常决策、照常注入各拍延迟，完成即发布，到点丢弃",
        f"{len(lead)} 个周期（摘要 {env.get('lead_in_periods')}），来源 {dict(Counter(r['origin'] for r in lead))}，"
        f"带各拍延迟的 {sum(1 for r in lead if r['tick'] not in ('', '1') and r['loss_ms'] != '')} 个",
        len(lead) == int(w["lead_in"]) == env.get("lead_in_periods"))

    # unfinished refreshes against the table's path
    expected_path = simulate(one, w["policy"], loss, tick_loss=losses, append=append) if not every else None
    must = expected_path is not None and expected_path["completed"]
    row("未完成的刷新", "按决策表的确定性轨迹，这一格的刷新都完成：放弃 0、被取代 0" if must else "对照：这一格的确定性轨迹不完成，或到达时刻固定",
        f"{len(unfinished)} 个: {dict(Counter(r['status'] for r in unfinished))}（记录的 k {histogram(r['k'] for r in unfinished)}）",
        not unfinished, must=must)

    # a kind of period's GPU work and its Expert job's tail — a kind is its sub-blocks AND its quota
    kinds, text, tail_bad = {}, [], []
    for blocks, execution, q in sorted({(r["blocks"], r["execution"], int(r["vlm_tpcs"])) for r in periods if r["blocks"]},
                                       key=lambda k: (len(k[0].split("+")), k[0], k[2])):
        label = f"{blocks} @{q}/{m3.BOARD['tpcs'] - q}" if execution == "co-run" else f"{blocks} 串行"
        mine = [r for r in periods if (r["blocks"], r["execution"], int(r["vlm_tpcs"])) == (blocks, execution, q)]   # the Expert job is the same, appended or not
        clean = [r for r in mine if r["appended"] == ""]                  # the cycle only where nothing was appended
        cyc = [float(r["period_response_ms"]) - float(r["wake_late_ms"]) for r in clean]
        expert = [float(r["expert_ms"]) for r in mine]
        layers, sig = kind_of(blocks.split("+"))
        kinds[label] = {"n": len(mine), "n_clean": len(clean), "q": q, "execution": execution, "cycle": quantile(cyc, 0.5) if cyc else None,
                        "cycle_p99": quantile(cyc, 0.99) if cyc else None,
                        "expert": quantile(expert, 0.5), "expert_p99": quantile(expert, 0.99), "tail": quantile(expert, 0.99) - quantile(expert, 0.5),
                        "layers": layers, "siglip": sig, "appended": sum(r["appended"] != "" for r in mine)}
        line = f"{label}: Expert {kinds[label]['expert']:.2f}，n = {len(mine)}"
        if cyc:
            line = f"{label}: 周期 {kinds[label]['cycle']:.2f}（p99 {kinds[label]['cycle_p99']:.2f}；无追加的 {len(clean)} 拍），Expert {kinds[label]['expert']:.2f}，n = {len(mine)}"
        if (layers, sig, q) in REFERENCE and cyc:
            line += f"；块图实测 {REFERENCE[(layers, sig, q)]:.2f}（仅对照）: {kinds[label]['cycle'] - REFERENCE[(layers, sig, q)]:+.2f} ms"
        text.append(line)
        if kinds[label]["tail"] > GATE_TAIL:
            tail_bad.append(f"{label}: Expert p99 比中位数高 {kinds[label]['tail']:.1f} ms")
    row("查: Expert 任务的尾", f"每种周期的 Expert 任务: p99 比中位数至多高 {GATE_TAIL:g} ms",
        "；".join(f"{b}: +{v['tail']:.2f}" for b, v in kinds.items()) or "未记录", not tail_bad and bool(periods))
    row("查: 各周期的 GPU 工作量", "单层图组合成的每种周期（子块、配额）: 周期与 Expert 的中位数；原计划那几种对块图实测参照（仅对照）",
        "；".join(text) or "未记录", True, must=False)

    # what each period of a refresh ran: the TPC quota and the PaliGemma layers it advanced
    got = figures_of(periods, refresh, unfinished)
    tick_text = []
    for tick, one_tick in got["by_tick"].items():
        tick_text.append(f"第 {tick} 拍: " + "，".join(f"{side} ×{n}" for side, n in one_tick["sides"].items())
                         + f"；PG 层中位 {one_tick['layers_median']:g}（{one_tick['layers_min']}–{one_tick['layers_max']}）")
    row("查: 每拍的配额与推进", "每拍实际跑的配额（执行方式 VLM TPC/Expert TPC）与它推进的 PaliGemma 层数；固定配额只应有 2/6 与串行 8/8，动态配额多 1/7",
        "；".join(tick_text) or "未记录", True, must=False)

    memory = env.get("memory") or {}
    row("显存与内存", f"单层图的配额 1、2、不分区与串行的图都在两种策略的进程里: 记录峰值常驻内存与 torch 的峰值显存",
        f"图捕获 {env.get('capture_seconds', '—')} s；峰值 RSS {memory.get('peak_rss_gib', '—')} GiB；torch 最大已分配 "
        f"{memory.get('torch_max_allocated_gib', '—')} / 预留 {memory.get('torch_max_reserved_gib', '—')} GiB；加载 {env.get('load_seconds')}", True, must=False)

    # the figures beside the deterministic expectation
    exp_text = "—"
    if expected_path is not None and expected_path["completed"]:
        exp_text = (f"路径 {' | '.join((p['edge'].split('/')[1] if p['edge'] else p['status']) + f'@{p['quota']}' for p in expected_path['periods'])}，"
                    f"k = {expected_path['k']}，KV 就绪 {expected_path['kv_ready_ms']:.2f}，首个动作 {expected_path['first_action_ms']:.2f} ms；每次刷新 Expert 超期 "
                    f"{expected_path['expert_late']} 拍、联合 {expected_path['joint_late']} 拍")
    row("跑前预期（对照）", exp_text,
        f"首拍决策 {got['first_decision']}；k {got['k']}；按时五拍 {got['within_five_rate']:.1f} %；首拍 Expert 违约 {got['first_tick']['expert_rate']:.1f} %，全部周期 "
        f"{got['periods']['expert_rate']:.1f} % / 联合 {got['periods']['joint_rate']:.1f} %；四周期保持 {got['within_plan_rate']:.1f} %；"
        f"KV 就绪 {say(got['kv_ready_ms'])}，首个动作 {say(got['t_action_ms'])} ms；暂停 {got['pauses']}", True, must=False)
    figures = {"window": name, "policy": w["policy"], "loss_ms": loss, "tick_losses": losses, **got, "kinds": kinds, "memory": memory,
               "decision_ms": decisions, "snapshot_ms": dist(r["snapshot_ms"] for r in firsts),
               "loss_taken_ms": taken, "tick_loss_taken_ms": per_tick, "d_first_ms": dist(r["d_ms"] for r in firsts),
               "d_by_tick": {t: dist(r["d_ms"] for r in periods if r["tick"] == str(t)) for t in sorted({int(r["tick"]) for r in periods if r["tick"]})},
               "observation_age_ms": dist(r["obs_age_ms"] for r in periods), "unfinished": len(unfinished),
               "capture_seconds": env.get("capture_seconds"), "injections": len(counted_later), "injections_expected": expected,
               "edges_run": dict(sorted(executed.items(), key=lambda kv: -kv[1]))}
    return rows, failed + [r for r in rows[len(rows) - len(OWN) - len(SHOWN):] if not r[4] and r[5]], figures


def figures_of(periods, refresh, unfinished):
    """The step's figures from a window's rows: the first period's and all periods' Expert and joint violation rates, the
    periods a refresh took, the four- and five-period rates, the completion rate, the pauses, the KV's ready time, the
    first consumption and reader, the first action on the new KV, the inherited backlog, what each period of a refresh ran."""
    first = [r for r in periods if r["tick"] == "1"]
    ks = [int(r["k"]) for r in refresh]
    started = len(refresh) + len(unfinished)

    def rate(group, key):
        return 100.0 * sum(r[key] != "True" for r in group) / len(group) if group else float("nan")

    by_tick = {}
    for r in periods:
        if r["tick"] == "":
            continue
        one = by_tick.setdefault(r["tick"], {"n": 0, "sides": Counter(), "layers": [], "blocks": Counter()})
        one["n"] += 1
        one["sides"][f"{r['execution']} {r['vlm_tpcs']}/{r['expert_tpcs']}"] += 1
        one["layers"].append(int(r["layers"]) - (len(r["appended"].split("+")) if r["appended"] else 0))
        one["blocks"][r["blocks"] if r["blocks"] else r["status"]] += 1
    for one in by_tick.values():
        one["sides"] = dict(sorted(one["sides"].items()))
        one["layers_median"] = quantile(one["layers"], 0.5) if one["layers"] else None
        one["layers_min"], one["layers_max"] = (min(one["layers"]), max(one["layers"])) if one["layers"] else (None, None)
        one["edges"] = dict(sorted(one["blocks"].items(), key=lambda kv: -kv[1]))
        del one["blocks"]
        del one["layers"]
    # the inherited backlog: what a refresh's period inherits from the one before it (that period's main mark over P)
    backlog, groups = [], {}
    for r in periods:
        if r["refresh"] != "":
            groups.setdefault(r["refresh"], []).append(r)
    for group in groups.values():
        for a, b in zip(group, group[1:]):
            backlog.append(max(0.0, float(a["period_response_wall_ms"]) - float(b["release_ms"]) + float(a["release_ms"])))
    quotas_run = dict(sorted(Counter(f"{r['execution']} {r['vlm_tpcs']}/{r['expert_tpcs']}" for r in periods).items()))
    clean5 = sum(1 for r, k in zip(refresh, ks)
                 if k <= 5 and not any(x["on_time"] != "True" or x["expert_on_time"] != "True" for x in groups.get(r["refresh"], [])))
    return {"first_tick": {"n": len(first), "expert_rate": rate(first, "expert_on_time"), "joint_rate": rate(first, "on_time")},
            "periods": {"n": len(periods), "expert_rate": rate(periods, "expert_on_time"), "joint_rate": rate(periods, "on_time")},
            "k": histogram(ks), "k_median": quantile(ks, 0.5) if ks else None,
            "within_plan_rate": 100.0 * sum(k <= 4 for k in ks) / len(ks) if ks else float("nan"),
            "within_five_rate": 100.0 * clean5 / len(ks) if ks else float("nan"),
            "completion_rate": 100.0 * len(refresh) / started if started else float("nan"), "started": started,
            "pauses": dict(Counter(r["status"] for r in periods if r["pause"] == "1")),
            "first_decision": Counter(f"{r['edge'].split('/')[1]}（{r['origin']}）" if r["edge"] else r["status"] for r in first).most_common(1)[0][0] if first else "—",
            "kv_ready_ms": dist(r["t_publish_ms"] for r in refresh), "t_consume_ms": dist(r["t_consume_ms"] for r in refresh),
            "t_action_ms": dist(r["t_action_ms"] for r in refresh),
            "first_reader_ms": dist(float(r["t_publish_ms"]) + float(r["t_consume_ms"]) for r in refresh if r["t_consume_ms"] != ""),
            "backlog_ms": dist(r["wake_late_ms"] for r in periods), "inherited_ms": dist(backlog),
            "quotas_run": quotas_run, "by_tick": {t: by_tick[t] for t in sorted(by_tick, key=int)}}


def render(rows, failed, folder, name):
    lines = [f"Step 6.4 fixed conditions ({NOTE}) — {folder.name} ({name}): " + ("PASS" if not failed else f"FAIL, {len(failed)} condition(s) not met")]
    for number, what, fixed, read, ok, must in rows:
        lines.append(f"  {'ok  ' if ok else ('FAIL' if must else 'note')} {number:02d} {what} 固定: {fixed}  |  实测: {read}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    one = sub.add_parser("arguments")
    one.add_argument("--window", required=True)
    one.add_argument("--unlocked", action="store_true", help="a smoke without the lock: no --expect-clocks")
    two = sub.add_parser("check")
    two.add_argument("folder", type=pathlib.Path)
    two.add_argument("--window", required=True)
    two.add_argument("--untimed", action="store_true", help="a smoke run without the lock: frequencies shown, not judged")
    for name_ in ("windows", "window-list"):
        sub.add_parser(name_).add_argument("--group", default=None)
    sub.add_parser("gate")
    sub.add_parser("lead-in")
    sub.add_parser("table")
    sub.add_parser("smokes", help="the smoke stage's windows: one a line, as on.SMOKES names them")
    three = sub.add_parser("expect")
    three.add_argument("--window", required=True)
    four = sub.add_parser("describe", help="a window as the driver's log names it: one line")
    four.add_argument("--window", required=True)
    args = parser.parse_args()
    if args.command == "arguments":
        print(" ".join(arguments(args.window, locked=not args.unlocked)))
    elif args.command == "windows":
        for w in windows(args.group):
            print(f"{w['window']:16s} {w['exp']}  {NAMES[w['policy']]:13s} 各拍延迟 {w['tick_loss']:10s} P = {w['budget_ms']} ms, {w['refreshes']} refreshes, lead-in "
                  f"{w['lead_in']}; 预期 k {w['k_expected']}，按时五拍 {w['within_five']}；{w['path']}")
    elif args.command == "window-list":     # what the driver reads: name policy loss budget refreshes lead_in
        for w in windows(args.group):
            print(w["window"], w["policy"], w["loss_ms"], w["budget_ms"], w["refreshes"], w["lead_in"])
    elif args.command == "gate":
        print("%d,%d" % EXPERT_GATE)
    elif args.command == "lead-in":
        print(LEAD_IN)
    elif args.command == "smokes":
        for name_ in SMOKES:
            print(name_)
    elif args.command == "describe":
        w = window(args.window)
        print(f"window {w['window']}: {w['exp']}, policy {w['policy']} ({NAMES[w['policy']]}), the first period's loss {w['loss_ms']} ms, the losses of periods "
              f"{w['tick_loss'] or 'none'} ms, P = {w['budget_ms']} ms on {w['table']}, release {w['release']}, append {w['append']}; the table's deterministic path: "
              f"k {w['k_expected']} ({w['path']})")
    elif args.command == "table":
        for name in sorted(w["table"] for w in windows()):
            path = table(name)
            one = online_policy.Policy(path)
            print(f"{path.name} sha256 {hashlib.sha256(path.read_bytes()).hexdigest()}; P = {one.period:g}, D = {one.deadline:g}, δ = {one.margin:g} ms; "
                  f"{len(one.edges)} edges; 原计划 " + " | ".join(edge_text(one.edges[one.plan[p]]) for p in sorted(one.plan))
                  + f"；策略 {one.policies}；各策略可发射的配额 "
                  + "，".join(f"{policy_name} {sorted({e.q for e in edges if e.q != 8} | {8 if any(e.q == 8 for e in edges) else 0})}"
                              for policy_name, edges in one.allowed.items()))
    else:
        if args.command == "expect":
            w = window(args.window)
            r = simulate(policy(args.window), w["policy"], float(w["loss_ms"]), tick_loss=tick_losses(args.window))
            print(json.dumps(r, indent=1, default=str))
            return
        rows, failed, _ = check(args.folder, args.window, untimed=args.untimed)
        print(render(rows, failed, args.folder, args.window))
        sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
