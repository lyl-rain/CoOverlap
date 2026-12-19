#!/usr/bin/env python3
"""Step 7.3's two smoke windows (results/20261218-step73-acceptance) — the full-quota executor's functional acceptance:
the windows' arguments and their check.

The user's Step 7.3 of 2026-12-18 ("全配额执行器板端验收 … 真实板端同时捕获七档 CUDA Graph 还没有做过验证 … 只做两个功能冒烟窗口 …
这一步只验证功能，不能作为正式性能结果"). Two lock windows of 8 refreshes each, both on the executor's online path with the graphs of
quotas 1–7 captured (--online-quotas 1,2,3,4,5,6,7; two KV versions), so each window holds 19 × 7 × 2 = 266 VLM partition graphs and
14 Expert job graphs and the executor's own witness proof reads every one of them:

    Smoke-1  s73-Smoke1  最优单一配额   policy full on table_P188_publish_q3.json — the edges of quota 3 and the serial ones
                                           (Step 7.2's best-fixed at 188 ms: SigLIP+1@3 | 6@3 | 6@3 | 5@3); the graphs of all
                                           seven quotas are captured and witnessed all the same
    Smoke-2  s73-Smoke2  全配额调度     policy full on table_P188_publish_adaptive.json — Codex's compiler's table over quotas 1–7
                                           (Step 7.2's adaptive: SigLIP+2@2 | 6@2 | 6@2 | 4@3)

The budget 188 ms is the one of the user's plan.md contrast (both plans four periods); nothing is lost in a window, nothing appended.
The window runs through acc_run.py — replay_run.py's own main() unmodified, with this acceptance's instruments around it: what
each captured graph cost, every quota's graphs against the unmasked ones after the timed replays, one lookup's time in each table.

What `check` reads (the judged rows must hold), after m3's fixed conditions (板子 … 他人进程):
  执行方式, 原计划与刷新, 每拍按表执行, 预热段      the mode, the table and its sha256, the seven captured quotas; 8 completed
                                                  refreshes of 18 layers; every period's status, edge and origin = the frozen
                                                  table's decision at that period's (prefix, d), its sub-blocks and TPCs as the edge says
  验收 1  1–7 TPC 全部捕获                        quotas_captured 1–7; the proof's coverage (266 VLM, 14 job, 40 unmasked graphs,
                                                  16 witness periods); the capture log's counts; the job graph of every side = its step graphs
  验收 2  实际 SM 覆盖                            per quota and version, all 19 sub-blocks' graphs on SMs 0..2q−1, none wrong; the unmasked on all 16
  验收 3  Expert 运行范围                         per quota and version the job graph on exactly SMs 2q..15 — disjoint from the VLM's, together
                                                  all 16 SMs; each counted period's Expert TPCs = 8 − the edge's quota
  验收 4  每层输出正确性                          the executor's own (the init proof, the job check, every period's xt_ok) and acc_run.py's:
                                                  per sub-block, quota and version the quota's graph beside the base graph from the same
                                                  state (266), the whole refresh built under each quota beside the unmasked build (14),
                                                  the reader's x_t from every side's job graph on every build (128) — all bitwise
  验收 5  CUDA Graph 显存占用                     shown, not judged: per quota the device memory the graphs hold, the capture time, the
                                                  process's peaks, beside the two-quota windows of Step 6.5.3
  验收 6  KV 版本正确性                           no reader mismatch; a refresh's periods all build one version, never the published one;
                                                  the next period's reader is the version just published; the versions alternate
  验收 7  在线决策开销                            every period's decision time (p99 at most 0.5 ms) and one lookup's own time in each table
  跑前预期（对照）                                shown: the table's plan, what the frozen model predicts, and how many periods ran the plan's own edges

    acc.py arguments --window NAME [--unlocked]      the acc_run.py options of a window (the tables of both windows for the lookups)
    acc.py check DIR --window NAME [--untimed]       a window read back
    acc.py windows | window-list | gate --window NAME | lead-in --window NAME | describe --window NAME
    acc.py table | expect --window NAME
"""
import argparse
import csv
import hashlib
import json
import os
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
REPLAY = (str(pathlib.Path(os.environ["DRYRUN_REAL"]) / "pi05" / "replay_run.py") if os.environ.get("DRYRUN_REAL") else   # a dry run's sandbox: its frozen copy holds the stub
          next((str(p) for p in (HERE / "code" / "pi05" / "replay_run.py", HERE / "pi05" / "replay_run.py", HERE.parent.parent / "pi05" / "replay_run.py")
                if p.exists()), None))    # as the pi05 candidates above: beside a frozen copy; this file in a frozen copy; the live tree
WINDOWS = "acc_windows.csv"               # the two windows, frozen before the run
BUDGET = 188.0                            # ms: P = D, the budget of the user's plan.md contrast (Step 7.2's record folder)
REFRESHES, LEAD_IN = 8, 8                 # the user's 5.2: 8 refreshes a smoke; k = 4 → lead-in k · ceil(8 / k) = 8
QUOTAS = list(range(1, 8))                # every co-run quota's graphs are captured in both windows
TPCS, LAYERS, STEPS = 8, 18, 10
BLOCKS = ["siglip"] + [f"pg{i}" for i in range(LAYERS)]
GATE_DECISION = 0.5                       # ms: a period's decision time, p99 (Step 6.2's gate)
# what the board measured for the same executor with the graphs of quotas 1 and 2 only (results/20261218-step653-l2, the
# 8 formal windows' medians): the process's peaks and the capture's time — beside which the seven quotas' cost is read
TWO_QUOTA = {"capture_seconds": 21.2, "peak_rss_gib": 18.52, "torch_max_allocated_gib": 7.24, "torch_max_reserved_gib": 15.89,
             "decision_ms_median": 0.0204, "decision_ms_p99": 0.0426, "decision_ms_max": 0.123}
WANTED = {"quotas": QUOTAS, "sub_blocks": 19, "versions": 2, "witness_periods": 16, "masked_vlm_graphs": 266,
          "masked_job_graphs": 14, "unmasked_graphs": 40}
COUNTS = {"masked_vlm": 266, "masked_expert_steps": 14, "masked_job": 14, "unmasked_vlm": 38, "unmasked_expert_steps": 2, "unmasked_job": 2}
KEPT = ("板子", "GPU", "模型与 checkpoint", "模型代码", "模型精度", "输入布局", "batch", "Expert", "VLM 切分", "外部干扰",
        "GPU 频率", "CPU 频率", "EMC 频率", "KV", "初始测量周期", "查: VLM 实际 prefix shape",
        "查: Expert 读取的 KV 长度", "查: Expert 注意力掩码", "他人进程的采样点（每 5 秒一个）")
OWN = ("执行方式", "原计划与刷新", "每拍按表执行", "验收 1", "验收 2", "验收 3", "验收 4", "验收 6", "验收 7", "预热段（lead-in）")
SHOWN = ("验收 5", "跑前预期（对照）")
NOTE = "m3's set read through its own check, then the acceptance's seven items: what the executor records and what acc_run.py adds"


def table(name):
    for base in TABLES:
        if (base / name).exists():
            return base / name
    raise SystemExit(f"{name} is beside neither this script nor its frozen copy")


def windows():
    return list(csv.DictReader(open(table(WINDOWS))))


def window(name):
    for w in windows():
        if w["window"] == name:
            return w
    raise SystemExit(f"{name} is not a window of {WINDOWS}")


def policy(name=None):
    """The online policy of a window's table (of every table's where no window is named: the first window's)."""
    w = window(name) if name else windows()[0]
    return online_policy.Policy(table(w["table"]))


def quotas(name=None):
    """The VLM quotas a window's table can launch — its plan's and every allowed edge's (8 is the serial side)."""
    one = policy(name)
    return sorted({e.q for edges in one.allowed.values() for e in edges if e.q != 8} | set(one.plan_quotas))


def edge_text(edge):
    return f"{edge.label} {edge.j - edge.i} 块 @ {edge.q}/{TPCS - edge.q}" if edge.q != TPCS else f"{edge.label} {edge.j - edge.i} 块 串行"


def arguments(name, locked=True):
    """The acc_run.py options of window `name`: m3's fixed ones under the single-layer split, and the online mode's."""
    w = window(name)
    one = policy(name)
    budget = float(w["budget_ms"])
    if budget != BUDGET or one.period != one.deadline != budget or one.menu != quotas(name):
        raise SystemExit(f"{name}: this batch's windows run at P = D = {budget:g} ms on their table, whose menu is {one.menu}")
    files = [table(x["table"]) for x in windows()]
    options = ["--acc-tables", ",".join(str(f) for f in files), "--",
               "--layout", m3.LAYOUT, "--num-steps", str(m3.STEPS), "--steps", str(m3.STEPS),
               "--block-layers", ",".join("1" for _ in range(LAYERS)), "--period-ms", w["budget_ms"],
               "--lifecycle", "--versions", str(m3.VERSIONS),
               "--co-run", "online", "--online-table", str(table(w["table"])), "--policy", "full",
               "--first-tick-loss", "0", "--online-quotas", ",".join(str(q) for q in QUOTAS),
               "--refresh-release", "after", "--append", "none"]
    return options + (["--expect-clocks", m3.CLOCKS_OPTION] if locked else [])


def gate(name):
    return int(window(name)["gate_lo"]), int(window(name)["gate_hi"])


def lead_in(name):
    return int(window(name)["lead_in"])


def dist(values):
    """min / median / p99 / max of a list of numbers, or None."""
    values = sorted(float(v) for v in values)
    if not values:
        return None
    return {"n": len(values), "min": values[0], "median": values[len(values) // 2], "p99": values[min(len(values) - 1, int(0.99 * len(values)))],
            "max": values[-1]}


def say(d, digits=3, unit=""):
    return "—" if d is None else f"{d['median']:.{digits}f} / p99 {d['p99']:.{digits}f} / max {d['max']:.{digits}f}{unit}"


def rows_of(folder, kind, period_ms):
    path = folder / f"{kind}_P{period_ms:g}.csv"
    return list(csv.DictReader(open(path))) if path.exists() else []


def nominal(one):
    """The table's own path from prefix 0 when nothing is lost, and what the frozen table says of it: k, the publication
    (the last edge's), the smallest of the edges' two slacks."""
    prefix, edges = 0, []
    while prefix < online_policy.END:
        decision = one.decide("full", prefix, 0.0)
        if decision["status"] != "RUN":
            break
        edges.append(decision["edge"])
        prefix = decision["edge"].j
    return {"edges": [e.id for e in edges], "k": len(edges),
            "publish_ms": (len(edges) - 1) * one.period + edges[-1].publish if edges else None,
            "min_slack_ms": min((min(one.period - one.margin - e.joint, one.deadline - one.expert_margin - e.expert) for e in edges), default=None)}


def expect(name):
    """What the frozen table and the Step 7.2 record say before the window runs."""
    w, one = window(name), policy(name)
    return {"window": name, "scheme": w["scheme"], "table": w["table"], "sha256": hashlib.sha256(table(w["table"]).read_bytes()).hexdigest(),
            "plan": " | ".join(one.plan[p] for p in sorted(one.plan, key=int)), "launchable_quotas": quotas(name),
            "captured_quotas": QUOTAS, "coverage": WANTED, "nominal": nominal(one), "gate_ms": gate(name), "lead_in": lead_in(name),
            "refreshes": int(w["refreshes"]), "budget_ms": float(w["budget_ms"]), "with_two_quotas": TWO_QUOTA}


def check(folder, name, untimed=False, stub=False):
    """Read a window back -> (rows, failed, figures): m3's rows that hold for this batch, then this acceptance's. `failed`
    holds the rows that must and do not; `figures` what the window measured, for the record afterwards. `stub`: a window
    the dry run wrote on a fake board (dryrun_acc.sh) with as many refreshes as it was given — m3's rows are shown, not
    judged, and the refresh count is the tool's own."""
    folder, w = pathlib.Path(folder), window(name)
    one = policy(name)
    period_ms = float(w["budget_ms"])
    lead_in_ = int(w["lead_in"])
    m3.SPLIT = [1] * LAYERS                 # the single-layer split: m3's "VLM 切分" row is read against it
    rows, failed = m3.check(folder, "fixed", period_ms, untimed=untimed)
    rows = [(i + 1,) + r[1:] for i, r in enumerate(r for r in rows if r[1] in KEPT)]   # m3's rows, numbered on
    failed = [r for r in rows if not r[4] and r[5]]         # among them the ones that must and do not hold
    summary = json.load(open(folder / "summary_replay.json"))
    env = summary["environment"]
    runs = list(summary["runs"].values())
    run = runs[0] if runs else {}
    on, co, life = env.get("online") or {}, env.get("co_run") or {}, run.get("lifecycle") or {}
    acc = env.get("acceptance") or {}
    periods, lead = rows_of(folder, "periods", period_ms), rows_of(folder, "leadin", period_ms)
    refresh, unfinished = rows_of(folder, "refreshes", period_ms), rows_of(folder, "incomplete", period_ms)
    menu = quotas(name)
    counted = [r for r in periods if r["refresh"] != ""]
    refreshes = int(env.get("refreshes") or 0) if stub else int(w["refreshes"])

    def row(what, fixed, read, ok, must=True):
        rows.append((len(rows) + 1, what, fixed, read, bool(ok), must))

    def bad_list(off):
        return f"偏离 {len(off)} 个" + (f": {off[:2]}" if off else "")

    # the mode and what the window ran on
    digest = hashlib.sha256(table(w["table"]).read_bytes()).hexdigest()
    row("执行方式", f"{w['window']}（{w['scheme']}）：acc_run.py 包着未改动的 replay_run.py，online，策略 full，决策表 {w['table']} 的 sha256；"
        f"可发射的配额 {menu}，捕获 1–7 全部七档；P = D = {period_ms:g} ms，δ = 3 ms；无损失、无追加、释放 after；单层切分，两版本 KV",
        f"{co.get('mode')}；策略 {on.get('policy')}，表 {pathlib.PurePosixPath(str(on.get('table'))).name} sha256 {str(on.get('table_sha256'))[:16]}…；"
        f"可发射 {on.get('menu_quotas')}，捕获 {on.get('quotas_captured')}；P = {on.get('period_ms')}，D = {on.get('deadline_ms')}，δ = {on.get('margin_ms')}；"
        f"首拍延迟 {on.get('first_tick_loss_ms')}，按拍 { {int(t): x for t, x in (on.get('tick_losses_ms') or {}).items()} }，序列 "
        f"{(on.get('loss_sequence') or {}).get('name')}；追加 {on.get('append')}，释放 {on.get('refresh_release')}；切分 {env.get('block_layers')}；"
        f"版本 {(env.get('lifecycle') or {}).get('versions')}；验收块 {'在' if acc else '缺'}（{acc.get('seconds')} s）",
        co.get("mode") == "online" and on.get("policy") == "full" and on.get("table_sha256") == digest
        and pathlib.PurePosixPath(str(on.get("table"))).name == w["table"] and on.get("menu_quotas") == menu
        and on.get("quotas_captured") == QUOTAS and on.get("period_ms") == on.get("deadline_ms") == period_ms
        and on.get("margin_ms") == 3.0 and on.get("first_tick_loss_ms") == 0.0 and not on.get("tick_losses_ms")
        and on.get("loss_sequence") is None and on.get("append") == "none" and on.get("refresh_release") == "after"
        and env.get("block_layers") == [1] * LAYERS and (env.get("lifecycle") or {}).get("versions") == m3.VERSIONS
        and bool(acc))

    # the table's plan, and every refresh's work
    plan = [one.plan[p] for p in sorted(one.plan, key=int)]
    nom = nominal(one)
    mine = {}
    for r in periods:
        if r["refresh"] != "":
            mine[r["refresh"]] = mine.get(r["refresh"], 0) + int(r["layers"])
    ks = [int(r["k"]) for r in refresh]
    off = [f"刷新 {r['refresh']}: {r['layers']} 层（周期合计 {mine.get(r['refresh'])}），Expert 任务 {r['expert_jobs']}，k = {r['k']}, 状态 {r['status']}"
           for r in refresh if int(r["layers"]) != LAYERS or mine.get(r["refresh"]) != LAYERS or int(r["expert_jobs"]) != int(r["k"]) or r["status"] != "complete"]
    off += [f"未完成的刷新 {r['refresh']}: {r['layers']} 层，{r['status']}" for r in unfinished]
    row("原计划与刷新", f"表的原计划 {' | '.join(plan)}（{nom['k']} 拍）；{refreshes} 个刷新都完成，每个 {LAYERS} 层；无未完成的刷新",
        f"回放记录 {' | '.join(e.split('/')[1] for e in (on.get('plan') or []))}，{on.get('plan_periods')} 拍；完成的刷新 {len(refresh)}，"
        f"未完成 {len(unfinished)}，k {dict(sorted(Counter(ks).items()))}；L_total {sum(mine.values())}（摘要 {run.get('layers_completed')}）；{bad_list(off)}",
        on.get("plan") == plan and on.get("plan_periods") == len(plan) and not off and len(refresh) == refreshes == env.get("refreshes")
        and run.get("layers_completed") == LAYERS * refreshes and not unfinished and bool(periods))

    # every period's work is the table's decision at that period's (prefix, d)
    off, executed, origins = [], Counter(), Counter()
    for r in periods + lead:
        prefix, d = int(r["prefix"]), float(r["d_ms"])
        try:
            dec = one.decide("full", prefix, d)
        except ValueError as why:
            off.append(f"#{r['period']}: 前缀 {prefix} 在 d = {d:.3f} 无路（{why}），记录 {r['status']} {r['edge']}（{r['origin']}）")
            continue
        got = (r["status"], r["edge"], r["origin"])
        wanted = (dec["status"], dec["edge"].id if dec["edge"] else "", dec["origin"])
        if got != wanted:
            off.append(f"#{r['period']}: 记录 {got[0]} {got[1]}（{got[2]}），表在 d = {d:.3f} 给 {wanted[0]} {wanted[1]}（{wanted[2]}）")
            continue
        origins[dec["origin"]] += 1
        names = r["blocks"].split("+") if r["blocks"] else []
        if dec["status"] == "RUN":
            e = dec["edge"]
            executed[e.id] += 1
            side = ("serial", TPCS, TPCS) if e.q == TPCS else ("co-run", e.q, TPCS - e.q)
            marks = ("0" if e.q == TPCS else "1") * (e.j - e.i)
            if names != BLOCKS[prefix:e.j] or (r["execution"], int(r["vlm_tpcs"]), int(r["expert_tpcs"])) != side \
                    or r["restricted"] != marks or int(r["layers"]) != e.layers or int(r["n_blocks"]) != e.j - e.i \
                    or r["appended"] != "" or int(r["pause"]) != 0:
                off.append(f"#{r['period']}: {r['blocks']} 跑了 {r['execution']} {r['vlm_tpcs']}/{r['expert_tpcs']}，"
                           f"表说 {e.id}：{side[1]}/{side[2]}，{e.j - e.i} 个子块，限制 {r['restricted']}")
        elif names or r["execution"] != "serial" or int(r["vlm_tpcs"]) != TPCS or int(r["pause"]) != 1 or r["restricted"] != "":
            off.append(f"#{r['period']}: 暂停 {got[0]} 却有 VLM 工作 {r['blocks']}（{r['execution']} {r['vlm_tpcs']}/{r['expert_tpcs']}）")
    along = sum(1 for r in counted if r["tick"] and int(r["tick"]) <= nom["k"] and r["edge"] == nom["edges"][int(r["tick"]) - 1])
    row("每拍按表执行", f"每个计费拍与预热拍的状态、边、来源 = 冻结表在它自己的 (prefix, d) 上的决定；发射的边跑它的子块、它的配额（VLM/Expert 的 TPC）"
        f"与限制标记；暂停 = 只在全 TPC 上跑 Expert 任务；表可发射的配额 ⊆ 捕获的 1–7",
        f"{len(periods)} 个计费拍 + {len(lead)} 个预热拍；来源 {dict(origins)}；发射的边 {dict(sorted(executed.items(), key=lambda kv: -kv[1]))}；"
        f"其中原计划自己的边 {along} / {len(counted)} 个计费拍；{bad_list(off)}",
        not off and bool(periods) and set(menu) <= set(QUOTAS))

    # ---- 验收 1: every quota captured ------------------------------------------------------------------------
    proof = co.get("proof") or {}
    sides, coverage = proof.get("sides") or {}, proof.get("coverage")
    cap = acc.get("capture") or {}
    counts = cap.get("graphs") or {}
    per_quota = cap.get("by_quota") or {}
    off = []
    if on.get("quotas_captured") != QUOTAS:
        off.append(f"捕获的配额 {on.get('quotas_captured')}")
    if coverage != WANTED:
        off.append(f"覆盖 {coverage}")
    if counts != COUNTS:
        off.append(f"捕获日志的计数 {counts}")
    for q in QUOTAS:
        mine_q = per_quota.get(str(q)) or {}
        want = {"vlm": 2 * LAYERS + 2, "expert": 2, "job": 2}
        got = {k: (mine_q.get(k) or {}).get("graphs") for k in want}
        if got != want or mine_q.get("versions") != [0, 1]:
            off.append(f"q{q}: {got}，版本 {mine_q.get('versions')}")
    text = "；".join(f"q{q}: {per_quota[q]['vlm']['graphs']} 张 VLM 图、{per_quota[q]['expert']['graphs']} 张 Expert 步图、{per_quota[q]['job']['graphs']} 张作业图"
                     for q in QUOTAS if q in per_quota)
    row("验收 1", f"1–7 TPC 全部捕获：quotas_captured = 1–7；见证覆盖 {WANTED}；捕获日志 {COUNTS}（每档每版本 19 张 VLM 图、1 张 Expert 步图、1 张作业图）；"
        f"每一侧的作业图 = 它的步图（作业检查）；所有捕获的图都被回放过（见证拍、作业检查、定时回放）",
        f"捕获 {on.get('quotas_captured')}；覆盖 {coverage}；日志 {counts}；{text or '无捕获日志'}；作业图 = 步图 {env.get('expert_job_equal_to_steps')}；"
        f"捕获 {cap.get('seconds')} s（摘要 {env.get('capture_seconds')} s）；{bad_list(off)}",
        not off and env.get("expert_job_equal_to_steps") is True and bool(cap))

    # ---- 验收 2: the SMs the VLM's graphs ran on --------------------------------------------------------------
    off, vlm_checked = [], 0
    for q in QUOTAS:
        part = sides.get(str(q))
        if not part:
            off.append(f"q{q}: 无见证")
            continue
        vlm_sms = list(range(2 * q))
        for side_label, one_side in [("v0", part)] + [(f"v{k}", x) for k, x in (part.get("versions") or {}).items()]:
            if one_side["wrong"]:
                off.append(f"q{q} {side_label}: 越界 {one_side['wrong']}")
            outside = [b for b in BLOCKS if one_side["sms"].get(b) != vlm_sms]
            vlm_checked += len(BLOCKS) - len(outside)
            if outside:
                off.append(f"q{q} {side_label}: {outside[:3]} 不在 SM {vlm_sms}")
    unmasked = sides.get("serial") or {}
    both = list((unmasked.get("versions") or {"1": unmasked}).values()) if unmasked else []
    serial_ok = sorted(unmasked.get("names") or []) == sorted(BLOCKS) and len(both) == m3.VERSIONS - 1 and all(
        one_side["sms"].get(b) == list(range(2 * TPCS)) for one_side in [unmasked] + both for b in BLOCKS + ["expert"])
    if not serial_ok:
        off.append("串行: 不分区的各图没有都在全部 16 个 SM 上（两个版本）")
    row("验收 2", f"实际 SM 覆盖：每档 q、每个版本，全部 19 个子块的分区图都恰在 SM 0…2q−1（配额 q 的 2q 个 SM）上，无越界；不分区的图在全部 {2 * TPCS} 个 SM 上",
        f"恰在其配额 SM 上的 VLM 图 {vlm_checked} / {WANTED['masked_vlm_graphs']}；wrong {proof.get('wrong')}；不分区 {len(unmasked.get('names') or [])} 个子块 × "
        f"{len(both) + 1 if unmasked else 0} 个版本在 16 个 SM 上：{'是' if serial_ok else '否'}；{bad_list(off)}",
        not off and vlm_checked == WANTED["masked_vlm_graphs"] and proof.get("wrong") == {} and bool(sides))

    # ---- 验收 3: the Expert job's SMs, the partition ---------------------------------------------------------
    off, expert_checked, parts = [], 0, []
    for q in QUOTAS:
        part = sides.get(str(q))
        if not part:
            continue
        expert_sms = list(range(2 * q, 2 * TPCS))
        for side_label, one_side in [("v0", part)] + [(f"v{k}", x) for k, x in (part.get("versions") or {}).items()]:
            seen = one_side["sms"].get("expert")
            expert_checked += seen == expert_sms
            if seen != expert_sms:
                off.append(f"q{q} {side_label}: Expert 作业图在 SM {seen}")
            vlm, mine_e = set(one_side["vlm_sms"]), set(one_side["expert_sms"])
            if not (len(vlm) == 2 * q and len(mine_e) == 2 * (TPCS - q) and not vlm & mine_e and vlm | mine_e == set(range(2 * TPCS))):
                off.append(f"q{q} {side_label}: 两侧的 SM {sorted(vlm)} / {sorted(mine_e)} 不是 16 个 SM 的划分")
        parts.append(f"q{q}: VLM {part['vlm_sms'][0]}–{part['vlm_sms'][-1]}，Expert {part['expert_sms'][0]}–{part['expert_sms'][-1]}（{TPCS - q} TPC）")
    sides_run = Counter((int(r["vlm_tpcs"]), int(r["expert_tpcs"])) for r in periods if r["status"] == "RUN")
    off += [f"#{r['period']}: {r['vlm_tpcs']}/{r['expert_tpcs']}" for r in periods
            if r["status"] == "RUN" and int(r["vlm_tpcs"]) + int(r["expert_tpcs"]) != TPCS]
    row("验收 3", f"Expert 运行范围：每档 q、每个版本的作业图恰在 SM 2q–15（{TPCS} − q 个 TPC）上，与 VLM 的 SM 不相交、合起来是全部 16 个；"
        f"每个计费拍的 Expert TPC = {TPCS} − 边的配额",
        f"恰在其一侧 SM 上的作业图 {expert_checked} / {WANTED['masked_job_graphs']}；" + "；".join(parts)
        + f"；计费拍跑过的两侧 VLM/Expert TPC {dict(sorted(sides_run.items()))}；{bad_list(off)}",
        not off and expert_checked == WANTED["masked_job_graphs"] and bool(periods))

    # ---- 验收 4: the outputs ---------------------------------------------------------------------------------
    outputs = acc.get("outputs") or {}
    init = ((env.get("lifecycle") or {}).get("init_proof") or {}).get("A") or {}
    off = []
    if env.get("expert_job_equal_to_steps") is not True:
        off.append("作业图 ≠ 步图")
    if not (init.get("versions_bitwise_equal") and init.get("graphs_bitwise_equal")):
        off.append(f"初始证明 {init}")
    xt_periods = sum(r["xt_ok"] == "True" for r in periods + lead)
    if xt_periods != len(periods + lead) or not periods:
        off.append(f"逐拍 x_t 相等 {xt_periods} / {len(periods) + len(lead)}")
    layers, chain, x_t = outputs.get("layers") or {}, outputs.get("chain") or {}, outputs.get("x_t") or {}
    n_layers = n_chain = n_x = 0
    worst = 0.0
    for v, per in layers.items():
        for q, one_side in per.items():
            worst = max(worst, one_side["max_abs_diff"])
            n_layers += len(one_side["per_block"])
            if not one_side["bitwise_equal"]:
                off.append(f"v{v} q{q}: 子块 {one_side['differing']} 不逐位相等")
    for v, per in chain.items():
        for q, one_side in per.items():
            worst = max(worst, one_side["max_abs_diff"])
            n_chain += q != "unmasked"
            if not one_side["bitwise_equal"]:
                off.append(f"v{v} q{q}: 整次刷新的 KV/状态不逐位相等：{one_side['differing'][:3]}")
    for v, per in x_t.items():
        for build, reads in per.items():
            for read, one_side in reads.items():
                worst = max(worst, one_side["max_abs_diff"])
                n_x += 1
                if not one_side["bitwise_equal"]:
                    off.append(f"v{v} 建于 {build} 读于 {read}: x_t 不逐位相等")
    if sorted(outputs.get("quotas") or [], key=int) != [str(q) for q in QUOTAS] or set(x_t.get("0", {})) != {"unmasked", *[str(q) for q in QUOTAS]}:
        off.append(f"验收块覆盖的配额 {outputs.get('quotas')}，构建 {sorted(x_t.get('0', {}))}")
    row("验收 4", f"每层输出正确性：执行器自己的——初始证明（版本、图逐位）、作业检查、每拍读者 x_t 逐位 = 参考；acc_run.py 的——两个版本 × 七档："
        f"每个子块的配额图与不分区的基图自同一状态起逐位相同（{WANTED['masked_vlm_graphs']} 项），整次刷新在每档下建成的状态与不分区建成的一样"
        f"（14 项），每个建成（不分区 + 七档）× 每个读侧（串行 + 七档）的作业图 x_t = 参考（128 项）；判据：全部逐位相等",
        f"初始证明 版本 {init.get('versions_bitwise_equal')} / 图 {init.get('graphs_bitwise_equal')}；逐拍 x_t 相等 {xt_periods} / {len(periods) + len(lead)}；"
        f"子块 {n_layers} 项、整次刷新 {n_chain} 项、x_t {n_x} 项，最大 |差| {worst:g}；用时 {outputs.get('seconds', '—')} s；{bad_list(off)}",
        not off and n_layers == WANTED["masked_vlm_graphs"] and n_chain == 2 * len(QUOTAS) and n_x == 2 * (len(QUOTAS) + 1) ** 2 and bool(outputs))

    # ---- 验收 6: the KV versions -----------------------------------------------------------------------------
    off = []
    if life.get("version_mismatches") != 0:
        off.append(f"读者错配 {life.get('version_mismatches')}")
    if life.get("readers_checked") != len(counted) or not counted:
        off.append(f"校验的读者 {life.get('readers_checked')} / 计费拍 {len(counted)}")
    if life.get("publishes") != len(refresh):
        off.append(f"发布 {life.get('publishes')} / 完成的刷新 {len(refresh)}")
    build_of = {r["refresh"]: r["build_version"] for r in refresh}
    for r in counted:
        b = r["build_version"]
        if b == "":
            off.append(f"#{r['period']}: 无在建版本")
            continue
        if b == r["reader_version"]:
            off.append(f"#{r['period']}: 在建的 {b} 就是已发布的读者")
        if r["refresh"] in build_of and build_of[r["refresh"]] != b:
            off.append(f"#{r['period']}: 刷新 {r['refresh']} 的在建版本 {b} ≠ 记录的 {build_of[r['refresh']]}")
    by_period = {r["period"]: r for r in periods + lead}
    for a, b in zip(refresh, refresh[1:]):          # the period after a publish reads the version just built; the versions alternate
        after = by_period.get(str(int(b["release_period"])))
        if after is None or after["reader_version"] != a["build_version"]:
            off.append(f"刷新 {b['refresh']} 的首拍读者 {after['reader_version'] if after else '—'} ≠ 刚发布的 {a['build_version']}")
        if a["build_version"] == b["build_version"]:
            off.append(f"刷新 {a['refresh']} 与 {b['refresh']} 建在同一个版本 {a['build_version']}")
    versions_built = sorted({r["build_version"] for r in refresh})
    if versions_built != sorted(str(v) for v in range(m3.VERSIONS)):
        off.append(f"建过的版本 {versions_built}")
    row("验收 6", f"KV 版本正确性：每个计费拍校验读者版本，错配 0；一次刷新的每一拍都建在同一个版本上，且不是已发布的那个；发布之后的那一拍读者 = 刚建成的版本；"
        f"相邻刷新交替使用 {m3.VERSIONS} 个版本",
        f"校验 {life.get('readers_checked')} 个读者，错配 {life.get('version_mismatches')}；发布 {life.get('publishes')}；建成的版本 {dict(sorted(Counter(r['build_version'] for r in refresh).items()))}；"
        f"首个读者在新版本上 {sum(r['t_consume_ms'] != '' for r in refresh[:-1])} / {max(len(refresh) - 1, 0)} 个刷新；{bad_list(off)}",
        not off)

    # ---- 验收 7: the decision's own time ---------------------------------------------------------------------
    decisions = dist(r["decision_ms"] for r in periods + lead)
    lookups = (acc.get("decision") or {}).get("tables") or {}
    off = [] if decisions and decisions["p99"] <= GATE_DECISION and decisions["n"] == len(periods) + len(lead) else ["每拍的决策时间"]
    if len(lookups) != len(windows()):
        off.append(f"查表计时覆盖的表 {sorted(lookups)}")
    row("验收 7", f"在线决策开销：每拍查表与提交的时间，p99 至多 {GATE_DECISION:g} ms；另计每张表里一次查表自己的时间（每个前缀 × 延迟 0–20 ms，各 100 次，板上同一进程）",
        f"每拍 {say(decisions, 4)} ms（两档时 中位 {TWO_QUOTA['decision_ms_median']:.4f} / p99 {TWO_QUOTA['decision_ms_p99']:.4f}）；"
        + "；".join(f"{name_}: 中位 {t['median_us']:.1f} / p99 {t['p99_us']:.1f} / max {t['max_us']:.1f} µs（n = {t['n']}）" for name_, t in lookups.items())
        + f"；{bad_list(off)}",
        not off)

    # the lead-in
    row("预热段（lead-in）", f"{lead_in_} 个周期，不计数", f"{len(lead)} 个周期（摘要 {env.get('lead_in_periods')}）",
        len(lead) == lead_in_ == env.get("lead_in_periods"))

    # ---- 验收 5 (shown): the cost of the captures ------------------------------------------------------------
    memory = env.get("memory") or {}
    per_text = []
    for q in QUOTAS:
        mine_q = per_quota.get(str(q))
        if mine_q and "vlm" in mine_q:
            per_text.append(f"q{q}: 每张 VLM 图 中位 {mine_q['vlm']['reserved_mib']['median']:.0f} MiB（{mine_q['vlm']['reserved_mib']['min']:.0f}–{mine_q['vlm']['reserved_mib']['max']:.0f}），"
                            f"Expert 步图 {mine_q['expert']['reserved_mib']['median']:.0f}，作业图 {mine_q['job']['reserved_mib']['median']:.0f} MiB；"
                            f"{mine_q.get('block_seconds', 0) + mine_q.get('job_seconds', 0):.1f} s")
    masked_gib = sum((per_quota[str(q)].get("vlm", {}).get("reserved_bytes", 0) + per_quota[str(q)].get("expert", {}).get("reserved_bytes", 0)
                      + per_quota[str(q)].get("job", {}).get("reserved_bytes", 0)) for q in QUOTAS if str(q) in per_quota) / 2 ** 30
    unmasked_gib = sum((per_quota["serial"].get(k, {}).get("reserved_bytes", 0)) for k in ("vlm", "expert", "job")) / 2 ** 30 if "serial" in per_quota else None
    mem = cap.get("memory_gib") or {}
    end = acc.get("memory") or {}
    calls = {q: sum(v.get(k, 0) for k in ("block_reserved_bytes", "set_reserved_bytes", "job_reserved_bytes")) for q, v in per_quota.items()}
    nan = float("nan")
    if cap:
        split = (f"结束时 {end.get('reserved_gib', nan):.2f} GiB 预留 = 图池 {end.get('graph_pools_gib', nan):.2f} GiB（{end.get('graph_pool_segments', '—')} 段）+ 其余段 "
                 f"{end.get('other_segments_gib', nan):.2f} GiB（在用 {end.get('other_live_gib', nan):.2f}，分配器缓存 {end.get('other_segments_gib', 0) - end.get('other_live_gib', 0):.2f}）；"
                 if not end.get("error") else f"结束时分配器各段的划分未读到（{end['error']}）；")
        read_5 = (f"捕获前后 torch 预留 {mem.get('reserved_at_first_capture', nan):.2f} → {mem.get('reserved_after_capture', nan):.2f} GiB"
                  f"（已分配 {mem.get('allocated_at_first_capture', nan):.2f} → {mem.get('allocated_after_capture', nan):.2f}）；"
                  + split
                  + f"捕获调用留下的预留增量：七档 {sum(v for q, v in calls.items() if q != 'serial') / 2 ** 30:.2f} GiB，不分区 {calls.get('serial', 0) / 2 ** 30:.2f} GiB；"
                  + f"捕获 {cap.get('seconds')} s（摘要 {env.get('capture_seconds')} s）；峰值 RSS {memory.get('peak_rss_gib', '—')} GiB；torch 最大已分配 {memory.get('torch_max_allocated_gib', '—')} / 预留 {memory.get('torch_max_reserved_gib', '—')} GiB；"
                  + "；".join(per_text))
    else:
        read_5 = "未记录（无验收块的捕获记录）"
    row("验收 5", f"CUDA Graph 显存占用（只记录，不判定）：捕获七档前后 torch 的预留；结束时分配器各段的划分——CUDA 图自己的图池，与其余段（模型的在用张量，其余是分配器缓存：每次捕获前的预热运行在各条捕获流上留下的空闲段）；"
        f"每档的捕获时间与预热后留下的预留增量；进程峰值；对照 Step 6.5.3 的两档窗口"
        f"（捕获 {TWO_QUOTA['capture_seconds']} s；峰值 RSS {TWO_QUOTA['peak_rss_gib']} GiB；torch 最大已分配 {TWO_QUOTA['torch_max_allocated_gib']} / 预留 {TWO_QUOTA['torch_max_reserved_gib']} GiB）",
        read_5, True, must=False)

    # ---- shown: the frozen table's expectation beside what ran ----------------------------------------------
    ready = run.get("ready_wall_ms") or {}
    kv = (run.get("online") or {}).get("kv_ready_ms") or {}
    action = (run.get("online") or {}).get("t_action_ms") or {}
    row("跑前预期（对照）", f"表的原计划 {' | '.join(e.split('/')[1] for e in nom['edges'])}，{nom['k']} 拍；冻结模型（五模型保守预测）：KV 发布 {(nom['publish_ms'] or 0):.1f} ms，"
        f"最小余量 {nom['min_slack_ms']:.3f} ms；P = D = {period_ms:g} ms，δ = 3 ms；无损失时每拍走原计划自己的边",
        f"计费拍中原计划自己的边 {along} / {len(counted)}；k {dict(sorted(Counter(ks).items()))}；KV 就绪（发布 → 主机通知）中位 {ready.get('median', float('nan')):.1f} ms，"
        f"p99 {ready.get('p99', float('nan')):.1f}；首个动作 中位 {action.get('median', float('nan')):.1f} ms；违约：周期 {run.get('period_violations')} / {run.get('periods')}，"
        f"Expert {run.get('expert_violations')}；d 中位 {dist([float(r['d_ms']) for r in counted])['median'] if counted else float('nan'):.2f} ms",
        True, must=False)
    figures = {"window": name, "scheme": w["scheme"], "table": w["table"], "table_sha256": digest, "plan": plan, "nominal": nom,
               "k": dict(sorted(Counter(ks).items())), "along_plan": along, "periods": len(periods), "origins": dict(origins),
               "edges_run": dict(sorted(executed.items(), key=lambda kv: -kv[1])), "sides_run": {f"{a}/{b}": n for (a, b), n in sorted(sides_run.items())},
               "decision_ms": decisions, "lookups": lookups, "memory": memory, "capture": cap, "counts": counts, "coverage": coverage,
               "outputs": {"layers": {f"v{v}q{q}": [x["bitwise_equal"], x["max_abs_diff"]] for v, per in layers.items() for q, x in per.items()},
                           "chain": {f"v{v}q{q}": [x["bitwise_equal"], x["max_abs_diff"]] for v, per in chain.items() for q, x in per.items()},
                           "x_t": {f"v{v} {b}>{r}": [x["bitwise_equal"], x["max_abs_diff"]] for v, per in x_t.items() for b, reads in per.items() for r, x in reads.items()},
                           "max_abs_diff": worst},
               "ready_wall_ms": ready, "kv_ready_ms": kv, "t_action_ms": action, "period_violations": run.get("period_violations"),
               "expert_violations": run.get("expert_violations"), "warm_up": run.get("warm_up"), "acceptance_seconds": acc.get("seconds"),
               "memory_split": end, "capture_calls_reserved_gib": calls,
               "lifecycle": {k: life.get(k) for k in ("readers_checked", "version_mismatches", "publishes", "build_version_histogram")}}
    failed = failed + [r for r in rows[len(rows) - len(OWN) - len(SHOWN):] if not r[4] and r[5]]
    return rows, ([r for r in failed if r[1] in OWN] if stub else failed), figures


def render(rows, failed, folder, name):
    lines = [f"Step 7.3 functional acceptance ({NOTE}) — {folder.name} ({name}): " + ("PASS" if not failed else f"FAIL, {len(failed)} condition(s) not met")]
    for number, what, fixed, read, ok, must in rows:
        lines.append(f"  {'ok  ' if ok else ('FAIL' if must else 'note')} {number:02d} {what} 固定: {fixed}  |  实测: {read}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    one = sub.add_parser("arguments")
    one.add_argument("--window", required=True)
    one.add_argument("--unlocked", action="store_true", help="without the lock: no --expect-clocks")
    two = sub.add_parser("check")
    two.add_argument("folder", type=pathlib.Path)
    two.add_argument("--window", required=True)
    two.add_argument("--untimed", action="store_true", help="run without the lock: frequencies shown, not judged")
    two.add_argument("--stub", action="store_true", help="a window the dry run wrote on a fake board (dryrun_acc.sh): m3's rows are shown, not judged")
    sub.add_parser("windows")
    sub.add_parser("window-list", help="name refreshes lead_in — as the driver reads them")
    three = sub.add_parser("gate")
    three.add_argument("--window", required=True)
    four = sub.add_parser("lead-in")
    four.add_argument("--window", required=True)
    five = sub.add_parser("describe")
    five.add_argument("--window", required=True)
    six = sub.add_parser("expect")
    six.add_argument("--window", required=True)
    sub.add_parser("table")
    sub.add_parser("tables", help="the decision tables of both windows, one a line: the paths the wrapper times")
    args = parser.parse_args()
    if args.command == "arguments":
        print(" ".join(arguments(args.window, locked=not args.unlocked)))
    elif args.command == "windows":
        for w in windows():
            print(f"{w['window']:12s} {w['scheme']:8s} {w['table']:34s} P = {w['budget_ms']} ms, {w['refreshes']} refreshes, lead-in {w['lead_in']}, gate {w['gate_lo']}-{w['gate_hi']} ms")
    elif args.command == "window-list":
        for w in windows():
            print(w["window"], w["refreshes"], w["lead_in"])
    elif args.command == "gate":
        print("%d,%d" % gate(args.window))
    elif args.command == "lead-in":
        print(lead_in(args.window))
    elif args.command == "tables":
        for x in windows():
            print(table(x["table"]))
    elif args.command == "describe":
        w, one_ = window(args.window), policy(args.window)
        nom = nominal(one_)
        print(f"{w['window']}（{w['scheme']}）: policy full on {w['table']}（可发射的配额 {quotas(args.window)}），捕获 1–7；P = D = {w['budget_ms']} ms；"
              f"原计划 {' | '.join(one_.plan[p] for p in sorted(one_.plan, key=int))}，{nom['k']} 拍，冻结模型上 KV 发布 {nom['publish_ms']:.1f} ms；"
              f"{w['refreshes']} refreshes, lead-in {w['lead_in']}；Expert 门槛 {w['gate_lo']}-{w['gate_hi']} ms")
    elif args.command == "table":
        for x in windows():
            path = table(x["table"])
            one_ = online_policy.Policy(path)
            print(f"{path.name} sha256 {hashlib.sha256(path.read_bytes()).hexdigest()}; P = {one_.period:g}, D = {one_.deadline:g}, δ = {one_.margin:g} ms; "
                  f"{len(one_.edges)} 条边；原计划 " + " | ".join(one_.plan[p] for p in sorted(one_.plan, key=int))
                  + f"；规则 {one_.table.get('dispatch_rule')}；menu_quotas {one_.menu}；表 {sorted(one_.tables)}；策略 {one_.policies}")
    else:
        if args.command == "expect":
            print(json.dumps(expect(args.window), indent=1, ensure_ascii=False))
            return
        rows, failed, _ = check(args.folder, args.window, untimed=args.untimed, stub=args.stub)
        print(render(rows, failed, args.folder, args.window))
        sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
