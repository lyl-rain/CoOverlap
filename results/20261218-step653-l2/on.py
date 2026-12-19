#!/usr/bin/env python3
"""Step 6.5.3's fixed conditions, options and check (results/20261218-step653-l2) — Step 6.5.2's on.py for the user's L2
validation of 2026-12-18 (the second priority of their Step 6.5.2: "L2 3 独立新序列 Full-Q2、Full 6"): the check as
Step 6.5.1 left it (the row of every refresh's work holding the layers conserved as amendment A1 reads them, the two
calibres, the KV update interval and the effective refreshes), the environment L2 (every period a loss drawn uniformly
from 0 to 20 ms), three new sequences (seeds 20261224–26), the same two policies (Full-Q2 and Full), 250 refreshes a
window, the two policies alternating — and, in the figures, the eight statistics the user asked for with it: the first
action's mean and p95 / p99 (the median jumps when the k distribution straddles two periods' counts), the refreshes
completed within the first 180 s of the counted window and those on time within five among them, the longest run of
consecutive pauses, the layers the given-up refreshes had computed, the periods run under each quota, the whole k
distribution. Everything else is as Step 6.5 froze it: one budget (P = D = 180 ms), one decision table with three tables,
the losses of a whole replay from one file a round (--loss-sequence). The base is Step 6.2's:
the board, the checkpoint and its precision, the 561 layout, ten Expert steps a period as one graph, two KV versions
with the publish time recorded, the clocks, the SM mask — m3.py's set, read through its own check — and the online
mode's own: the single-layer split (19 sub-blocks), the frozen decision table, and what a window is read for.

The policies of the user's table (pi05/online_policy.py), all starting from the original plan SigLIP+2 | 6 | 6 | 4
at 2/6 and keeping its edge while it passes the two gates; every window captures the graphs of quotas 1 and 2
(--online-quotas 1,2). This batch's windows run Full-Q2 and Full; the rest are named for the tables and the test windows:
    Fixed        the plan's edge whatever the delay (origin plan-over when it is not admitted)
    Quota        the quota table: the plan's layer boundaries at another quota; no pause — a forced edge
    Layers       the menu table (layers and quota); no pause — a forced edge
    Full-Q2      the fixedq table: fewer layers beside the job at 2/6, a serial period, or a pause (Step 6.4's B)
    Full         the menu table: those and the quota-1 edges, or a pause (Step 6.4's Full)
    Full+Return  Full with --append R2 (Step 6.3's rule: full-GPU layers appended while the period's time allows)
The losses: every period n of a replay — the n-th period release since its start, the lead-in's periods included —
takes line n of the window's sequence file after its release (a refresh's first period: after its snapshot), before the
policy is asked; the clock and the deadline unchanged; every policy of an environment reads the same file, so period n
costs them all the same whatever their refreshes' lengths and pauses.

    on.py arguments --window NAME [--unlocked]      the replay_run.py options of a window
    on.py check DIR --window NAME [--untimed]       a window read back
    on.py windows | window-list                     the windows as text | as the driver reads them
    on.py gate | lead-in | table | describe --window NAME | expect --window NAME

What `check` adds to m3's rows (the judged ones must hold):
  执行方式                  the mode, the policy, the append and the sequence file as the window's; the table's sha256 the
                            frozen file's; no first-period or named-period loss beside the sequence
  原计划                    the table's original plan and its periods; the graphs captured for both quotas; the five
                            policies the table carries
  每次刷新的工作量          every completed refresh 18 layers, its Expert jobs and denoise steps its own period count;
                            a refresh given up: the layers it advanced (appended ones included), fewer than 18; the
                            window's PaliGemma layers conserved — L_total = 18 × completed + Σ (unfinished) (A1)
  查: 每拍按策略执行        every counted and lead-in period's status, edge and origin = what the frozen table gives at
                            that period's (prefix, d); a launched edge's sub-blocks, quota (the VLM's and the Expert's
                            TPCs) and restricted marks; a pause = the Expert job alone on all TPCs
  查: 扰动序列              Step 6.5: every counted period's and lead-in period's recorded value is its release number's
                            line of the sequence file; the time waited lies in value..value+2 ms; that period's d holds
                            it; each refresh's recorded load is the sum over its periods; the file's sha256 the frozen
                            one's
  查: 追加的层              with an append (Step 6.3): what the rule gives at the measured time both sides were done;
                            without one: no period asked the rule
  查: 决策开销              the decision's own time: p99 at most 0.5 ms
  查: 分区的见证            each captured quota (1 and 2): the Expert job's graphs on SMs 2q..15, all 19 sub-blocks'
                            on 0..2q-1, both versions; the unmasked graphs on all 16 SMs; the coverage counted
  查: 读者与新 KV 的首次使用  every period's reader checked, no mismatch (version correctness); the first reader of each
                            new version at k*P; the first action's Expert response
  预热段（lead-in）          as many periods as the lead-in, uncounted
  未完成的刷新              shown with what the sequence gives on the frozen times (not judged: a refresh may be abandoned)
  查: Expert 任务的尾      per kind of period (its sub-blocks and its quota), the Expert job's p99 over its median at
                            most 15 ms
and, shown to be read afterwards and not judged: each kind of period's GPU work, the TPC quota and the PaliGemma
layers each period of a refresh ran, the process's memory, the figures beside what the sequence gives on the frozen times
— with, since Step 6.5.3, the first action's mean and tail, the refreshes of the first 180 s, the longest run of pauses,
the given-up refreshes' layers and the periods under each quota.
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
for CANDIDATE in (HERE / "tests", HERE.parent.parent / "tests"):   # the loop as written, on a virtual clock: the frozen copy's tests/, the live tree's
    if (CANDIDATE / "online_fake.py").exists():
        sys.path.insert(0, str(CANDIDATE))
        break
import m3  # noqa: E402
import online_policy  # noqa: E402
import online_fake  # noqa: E402

TABLES = (HERE, HERE / "code")            # the batch folder, or the frozen copy beside this script
REPLAY = (str(pathlib.Path(os.environ["DRYRUN_REAL"]) / "pi05" / "replay_run.py") if os.environ.get("DRYRUN_REAL") else   # a dry run's sandbox: its frozen copy holds the stub
          next((str(p) for p in (HERE / "code" / "pi05" / "replay_run.py", HERE / "pi05" / "replay_run.py", HERE.parent.parent / "pi05" / "replay_run.py")
                if p.exists()), None))    # as the pi05 candidates above: beside a frozen copy; this file in a frozen copy; the live tree
PERIODS = (180.0,)                        # this batch's Expert period (the table's P and D): the user's Step 6.5 conditions
DEFAULT_TABLE = "table_P180.json"         # the table where no window is named
SEQUENCES = "on_sequences.json"           # the sequence files as they were made: names, rules, seeds, sha256
REFRESHES, LEAD_IN = 250, 8               # a window: 250 counted refreshes after 8 lead-in periods (the user's choice of 2026-12-17)
# the smoke stage, before the windows: a smoke of three refreshes — each policy twice, each of the three new files at least
# once (the first time they run on the board; L2 is also the environment where refreshes are given up)
SMOKES = ("s653-N1-FullQ2", "s653-N1-Full", "s653-N2-Full", "s653-N3-FullQ2")
SMOKE_REFRESHES = 3
# the warm-up's Expert job, as replay_run.py --expect-expert-ms takes it (a PaliGemma layer beside the whole Expert job
# under 2/6: the table says 154.64 ms; the board measured 154.9 on 2026-12-16) — Step 6.2's gate, -3 % / +3.5 %
EXPERT_GATE = (150, 160)
GATE_TAIL = 15.0                          # ms: a kind of period's Expert job, p99 over its median
GATE_DECISION = 0.5                       # ms: the decision's own time, p99
LOSS_OVER = 2.0                           # ms: a loss taken at most this much over its value (a sleep's overshoot)
LAYERS = 18
BLOCKS = ["siglip"] + [f"pg{i}" for i in range(LAYERS)]
# the user's table: the label -> (the policy of replay_run.py, its append)
POLICIES = {"Fixed": ("fixed", "none"), "Quota": ("quota", "none"), "Layers": ("layers", "none"),
            "Full-Q2": ("fixedq", "none"), "Full": ("full", "none"), "Full+Return": ("full", "R2")}
TAGS = {"Fixed": "Fixed", "Quota": "Quota", "Layers": "Layers", "Full-Q2": "FullQ2", "Full": "Full", "Full+Return": "FullRet"}
POLICIES_INV = {(policy_name, append): text for text, (policy_name, append) in POLICIES.items()}     # (the policy, its append) -> the label
ENVIRONMENTS = ("L2",)
ENVIRONMENT_TEXT = {"L2": "每拍独立、均匀随机 0–20 ms", "test": "构造的测试序列（不上板）"}
ROUNDS = ("N1", "N2", "N3")              # the user's table of 2026-12-18: a window's column `round`; a round = one sequence file
ROUND_TEXT = {"N1": "新序列 1，种子 20261224", "N2": "新序列 2，种子 20261225", "N3": "新序列 3，种子 20261226"}
WINDOW_S = 180.0                          # the first this many seconds of the counted window: the refreshes completed in a time the plan needs for all 250
PATIENCE = 14                             # periods: a refresh still pausing after this many is given up as stuck (replay_run.py: periods > 3 × k_plan + 2), so a
                                          # completed refresh runs 15 periods at most; a KV interval longer than PATIENCE × P holds a refresh given up or one of full length
LABELS = ("Full-Q2", "Full")             # the batch's two policies: Full − Full-Q2 is the dynamic quota's own value
FORMAL, TEST = "r", "test"               # the groups of on_windows_frozen.csv: the board's windows; the stubs' (never on the board)
TESTS = {"T1": "t653-abandon", "T2": "t653-abandon-append", "T3": "t653-abandon-none"}     # given up after 2 layers; after an append; with nothing advanced
# what the board measured for a kind of period with BLOCK graphs — the cycle by events (period_response_ms -
# wake_late_ms) — beside which the single-layer composition is shown (the same references as Step 6.1's bp.py)
REFERENCE = {(2, True, 2): 173.368, (6, False, 2): 170.404, (4, False, 2): 163.802}
KEPT = ("板子", "GPU", "模型与 checkpoint", "模型代码", "模型精度", "输入布局", "batch", "Expert", "VLM 切分", "外部干扰",
        "GPU 频率", "CPU 频率", "EMC 频率", "KV", "CUDA Graph", "初始测量周期", "查: VLM 实际 prefix shape",
        "查: Expert 读取的 KV 长度", "查: Expert 注意力掩码", "他人进程的采样点（每 5 秒一个）")
OWN = ("执行方式", "原计划", "每次刷新的工作量", "查: 每拍按策略执行", "查: 扰动序列", "查: 追加的层", "查: 决策开销", "查: 分区的见证",
       "查: 读者与新 KV 的首次使用", "预热段（lead-in）", "未完成的刷新", "查: Expert 任务的尾")
SHOWN = ("查: 各周期的 GPU 工作量", "查: 每拍的配额与推进", "显存与内存", "跑前预期（对照）")
NOTE = "m3's set read through its own check, then Step 6.5.3's own: the single-layer split, the frozen decision table, " \
       "the loss sequence every window of a round reads, every period's decision and its quota, the layers conserved"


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
    graphs every window captures."""
    one = policy(name)
    return sorted({e.q for edges in one.allowed.values() for e in edges if e.q != 8} | set(one.plan_quotas))


def windows(group=None):
    """The windows of on_windows_frozen.csv — every one (the board's and the test windows') where no group is named."""
    out = list(csv.DictReader(open(table("on_windows_frozen.csv"))))
    return [w for w in out if group is None or w["group"] == group]


def formal():
    """The board's windows, in the driver's order (the test windows' stubs never run there)."""
    return windows(FORMAL)


def window(name):
    for w in windows():
        if w["window"] == name:
            return w
    raise SystemExit(f"{name} is not a window of on_windows_frozen.csv")


def label(name):
    """A window's policy as the user's table names it (Full+Return: the full policy with the append R2)."""
    w = window(name)
    for text, (policy_name, append) in POLICIES.items():
        if policy_name == w["policy"] and append == w["append"]:
            return text
    raise SystemExit(f"{name}: policy {w['policy']} with append {w['append']} is not one of this batch's")


def sequence_values(name):
    """The window's sequence file as the tool reads it: [ms], the line n the loss of period n."""
    return [float(line.split("#", 1)[0]) for line in table(window(name)["sequence"]).read_text().splitlines()
            if line.split("#", 1)[0].strip()]


def sequence_meta(name=None, filename=None):
    """on_sequences.json's record of a sequence file: {rule, seed, sha256, periods, ...}."""
    meta = json.loads(table(SEQUENCES).read_text())
    return meta["files"][filename or window(name)["sequence"]]


def arguments(name, locked=True):
    """The replay_run.py options of window `name`: m3's fixed ones under the single-layer split, and the online mode's."""
    w = window(name)
    one = policy(name)
    if float(w["budget_ms"]) not in PERIODS or one.period != one.deadline != float(w["budget_ms"]) or w["release"] != "after":
        raise SystemExit(f"{name}: this batch's windows run at P = D = {w['budget_ms']} ms with the table of that budget, "
                         "--refresh-release after")
    if (w["policy"], w["append"]) not in POLICIES.values() or w["loss_ms"] != "0" or w["tick_loss"]:
        raise SystemExit(f"{name}: this batch's windows run one of the six policies with --loss-sequence alone")
    options = ["--layout", m3.LAYOUT, "--num-steps", str(m3.STEPS), "--steps", str(m3.STEPS),
               "--block-layers", ",".join("1" for _ in range(LAYERS)), "--period-ms", w["budget_ms"],
               "--lifecycle", "--versions", str(m3.VERSIONS),
               "--co-run", "online", "--online-table", str(table(w["table"])), "--policy", w["policy"],
               "--first-tick-loss", w["loss_ms"], "--online-quotas", ",".join(str(q) for q in quotas(name)),
               "--refresh-release", w["release"], "--append", w["append"], "--append-overhead", w["overhead"],
               "--loss-sequence", str(table(w["sequence"]))]
    return options + (["--expect-clocks", m3.CLOCKS_OPTION] if locked else [])


def quantile(values, q):
    s = sorted(values)
    pos = q * (len(s) - 1)
    low = int(pos)
    return s[low] + (s[min(low + 1, len(s) - 1)] - s[low]) * (pos - low)


def dist(values):
    """n, min, median, mean, p95, p99, max — of the values that are not empty."""
    values = [float(v) for v in values if v not in ("", None)]
    if not values:
        return None
    return {"n": len(values), "min": min(values), "median": quantile(values, 0.5), "mean": sum(values) / len(values),
            "p95": quantile(values, 0.95), "p99": quantile(values, 0.99), "max": max(values)}


def runs_of(flags):
    """The lengths of the runs of True in `flags`."""
    out, run = [], 0
    for flag in list(flags) + [False]:
        if flag:
            run += 1
        elif run:
            out.append(run)
            run = 0
    return out


def say(d, digits=2):
    if d is None:
        return "—"
    return f"{d['median']:.{digits}f}（p99 {d['p99']:.{digits}f}，max {d['max']:.{digits}f}，n = {d['n']}）"


def histogram(values):
    return dict(sorted(Counter(str(v) for v in values).items(), key=lambda kv: (len(kv[0]), kv[0])))


def edge_text(edge):
    """An edge as the expectations and the tables write it: its work, then its quota as VLM/Expert TPCs (serial = 8/8)."""
    if edge is None:
        return "—"
    return f"{edge.label} @{edge.q}/{m3.BOARD['tpcs'] - edge.q}"


# ---- what the sequence gives on the frozen times ------------------------------------------------------------

def simulate(name, refreshes=None, lead_in=None):
    """The window's policy over its sequence on the frozen times — the loop as written (pi05/replay_run.py's
    online_replay, through tests/online_fake.py) on a virtual clock, a fake replay whose period times are the table's:
    -> (the counted rows, the lead-in's rows, the completed refreshes, the incomplete ones)."""
    w = window(name)
    if REPLAY is None:
        raise SystemExit("replay_run.py is beside neither this script nor the frozen copy")
    return online_fake.World(REPLAY).run(
        policy(name), w["policy"], float(w["loss_ms"]), refreshes=refreshes or int(w["refreshes"]), lead_in=lead_in or int(w["lead_in"]),
        jitter=0.0, append=w["append"], append_overhead=float(w["overhead"]), release_every=None, refresh_release=w["release"],
        loss_sequence={"values": sequence_values(name), "sha256": sequence_meta(name)["sha256"], "name": w["sequence"]})[1:5]


def expect(name, refreshes=None, lead_in=None):
    """The figures the window's sequence gives on the frozen times (the same figures_of as a measured window's)."""
    periods, lead, refresh, unfinished = simulate(name, refreshes, lead_in)
    return figures_of(periods, refresh, unfinished)


def new_stats_text(f):
    """Step 6.5.3's statistics of one window's figures, as row 36 shows them (the user's list of 2026-12-18)."""
    def one(d, key):
        return "—" if d is None else f"{d[key]:.1f}"
    action = f["t_action_ms"]
    return (f"首个动作 均值 {one(action, 'mean')} / p95 {one(action, 'p95')} / p99 {one(action, 'p99')} ms；"
            f"前 {WINDOW_S:g} s 完成的刷新 {f['in_180s_completed']}，其中按时五拍 {f['in_180s_ontime_five']}；"
            f"最长连续暂停 {f['longest_pause_run']} 拍（暂停段 {f['pause_runs']}）；"
            f"被放弃的刷新 {len(f['unfinished_where'])} 个、已算 {f['unfinished_layers_total']} 层；"
            f"KV 间隔超过 {PATIENCE} 拍的 {f['kv_gap_over_patience']} 个（其中含被放弃的刷新 {f['kv_gap_over_patience_given_up']} 个）；"
            f"配额的周期 {'；'.join(f'{k} ×{v}' for k, v in f['quotas_run'].items())}")


# ---- the check ---------------------------------------------------------------------------------------------

def rows_of(folder, name, period_ms):
    path = folder / f"{name}_P{period_ms:g}.csv"
    return list(csv.DictReader(open(path))) if path.exists() else []


def kind_of(names):
    """A period's kind as REFERENCE's key: (its PaliGemma layers, whether it carries SigLIP) — read with the quota."""
    return sum(n != "siglip" for n in names), names[0] == "siglip" if names else False


def index_of(row, lead_in):
    """A period row's release number since the replay's start: the counted rows are numbered from the lead-in's end."""
    return int(row["period"]) + (int(lead_in) if row["refresh"] != "" else 0)


def check(folder, name, untimed=False):
    """Read a window back -> (rows, failed, figures): m3's rows that hold for this step, then this step's own. `failed`
    holds the rows that must and do not; `figures` what the window measured, for the table afterwards."""
    folder, w = pathlib.Path(folder), window(name)
    one = policy(name)
    period_ms = float(w["budget_ms"])
    loss, append, overhead = float(w["loss_ms"]), w["append"], float(w["overhead"])
    lead_in = int(w["lead_in"])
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
    menu = quotas(name)
    seq = sequence_values(name)
    meta = sequence_meta(name)

    def row(what, fixed, read, ok, must=True):
        rows.append((len(rows) + 1, what, fixed, read, bool(ok), must))

    def bad_list(off):
        return f"偏离 {len(off)} 个" + (f": {off[:2]}" if off else "")

    # the mode and what the policy ran on
    digest = hashlib.sha256(table(w["table"]).read_bytes()).hexdigest()
    got_seq = on.get("loss_sequence") or {}
    row("执行方式", f"online，策略 {w['policy']}（{label(name)}），追加 {append}（h {overhead:g} ms），损失全部来自序列 {w['sequence']}"
        f"（sha256 {meta['sha256'][:16]}…，{meta['periods']} 项；{meta['rule']}），首拍延迟 0、无按拍注入；P = {period_ms:g} ms，释放 after；决策表 {w['table']} 的 sha256",
        f"{co.get('mode')}；策略 {on.get('policy')}，追加 {on.get('append')}（h {on.get('append_overhead_ms')} ms），序列 "
        f"{got_seq.get('name')} sha256 {str(got_seq.get('sha256'))[:16]}…，{got_seq.get('periods')} 项，首拍延迟 {on.get('first_tick_loss_ms')} ms，"
        f"按拍注入 { {int(t): x for t, x in (on.get('tick_losses_ms') or {}).items()} } ms，释放 {on.get('refresh_release')}；表 "
        f"{pathlib.PurePosixPath(str(on.get('table'))).name} sha256 {str(on.get('table_sha256'))[:16]}",
        co.get("mode") == "online" and on.get("policy") == w["policy"] and on.get("append") == append
        and on.get("append_overhead_ms") == overhead and on.get("refresh_release") == "after"
        and got_seq.get("name") == w["sequence"] and got_seq.get("sha256") == meta["sha256"] and got_seq.get("periods") == meta["periods"] == len(seq)
        and on.get("first_tick_loss_ms") == loss == 0.0 and not on.get("tick_losses_ms")
        and on.get("table_sha256") == digest and on.get("period_ms") == on.get("deadline_ms") == period_ms
        and pathlib.PurePosixPath(str(on.get("table"))).name == w["table"])
    plan = [one.plan[p] for p in sorted(one.plan)]
    plan_text = " | ".join(edge_text(one.edges[e]) for e in plan)
    row("原计划", f"{plan_text}，{len(plan)} 拍；六种策略都捕获配额 {menu} 的图（决策表 menu_quotas）；表里有 quota、menu、fixedq 三张表",
        f"回放记录 {' | '.join(e.split('/')[1] for e in (on.get('plan') or []))}，{on.get('plan_periods')} 拍；捕获的配额 "
        f"{on.get('quotas_captured')}，表里的 {on.get('menu_quotas')}",
        on.get("plan") == plan and on.get("plan_periods") == len(plan) and on.get("quotas_captured") == menu
        and sorted(one.tables) == ["fixedq", "menu", "quota"] and on.get("menu_quotas") == menu
        and one.policies == ("fixed", "quota", "layers", "full", "fixedq"))

    # every refresh's work, and the window's layers conserved — amendment A1 as the user accepted it on 2026-12-18
    # (Step 6.5's frozen row held the total as 18 × the completed refreshes and refused every window in which a refresh
    # was given up: the layers it had advanced count). Three clauses: the summary's total is the period rows' sum; each
    # refresh's own period rows sum to what its row says (a completed one 18, a given-up one fewer, appended layers in);
    # the total is 18 × completed + the layers the given-up ones advanced.
    ks = [int(r["k"]) for r in refresh]
    mine = {}
    for r in periods:
        if r["refresh"] != "":
            mine[r["refresh"]] = mine.get(r["refresh"], 0) + int(r["layers"])
    layers_total = sum(mine.values())
    unfinished_layers = [int(r["layers"]) for r in unfinished]
    off = [f"刷新 {r['refresh']}: {r['layers']} 层（它的周期合计 {mine.get(r['refresh'])}），Expert 任务 {r['expert_jobs']}，去噪步 {r['denoise_steps']}，k = {r['k']}"
           f"{'' if int(r['discarded_layers']) == 0 else '，丢弃 ' + r['discarded_layers']}"
           for r in refresh if int(r["layers"]) != LAYERS or mine.get(r["refresh"]) != LAYERS or int(r["expert_jobs"]) != int(r["k"])
           or int(r["denoise_steps"]) != m3.STEPS * int(r["k"]) or int(r["discarded_layers"]) != 0]
    off += [f"未完成的刷新 {r['refresh']}: {r['layers']} 层（它的周期合计 {mine.get(r['refresh'])}），Expert 任务 {r['expert_jobs']}，去噪步 {r['denoise_steps']}，k = {r['k']}"
            for r in unfinished if not 0 <= int(r["layers"]) < LAYERS or mine.get(r["refresh"]) != int(r["layers"])
            or int(r["expert_jobs"]) != int(r["k"]) or int(r["denoise_steps"]) != m3.STEPS * int(r["k"])]
    conserved = layers_total == LAYERS * len(refresh) + sum(unfinished_layers)
    row("每次刷新的工作量", f"每个完成的刷新 {LAYERS} 层；被放弃的刷新记它推进的层数（含追加的层，少于 {LAYERS}）；Expert 任务 = 去噪步/{m3.STEPS} = 它的周期数 k；"
        f"丢弃 0；整窗 L_total = {LAYERS} × 完成 + Σ 未完成（修正 A1）",
        f"{len(refresh)} 个完成的刷新，{len(unfinished)} 个未完成（层数 {unfinished_layers}），k {histogram(ks)}；L_total {layers_total}"
        f"（摘要 {run.get('layers_completed')}）= {LAYERS} × {len(refresh)} + {sum(unfinished_layers)}；{bad_list(off)}",
        not off and bool(refresh) and conserved and run.get("layers_completed") == layers_total)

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

    # Step 6.5: the loss sequence — every period takes its release number's line of the file, before the policy is asked
    off, overhang = [], []
    for r in periods + lead:
        if r["tick"] == "":
            continue
        index = index_of(r, lead_in)
        if index >= len(seq) or r.get("seq_ms", "") == "" or float(r["seq_ms"]) != seq[index]:
            off.append(f"第 {r['period']} 周期（序号 {index}）: 记录 {r.get('seq_ms')}，序列里是 {seq[index] if index < len(seq) else '—'}")
            continue
        x = seq[index]
        if r["loss_ms"] == "" or not (x - 1e-6 <= float(r["loss_ms"]) <= x + LOSS_OVER) or float(r["d_ms"]) < x - 0.5:
            off.append(f"第 {r['period']} 周期（序号 {index}）: 序列 {x:.3f} ms，等待 {r['loss_ms']} ms，d {r['d_ms']}")
        else:
            overhang.append(float(r["loss_ms"]) - x)
    for r in refresh + unfinished:
        mine = [x for x in periods if x["refresh"] == r["refresh"]]
        want = sum(seq[index_of(x, lead_in)] for x in mine)
        if abs(float(r.get("seq_loss_ms", 0.0)) - want) > 1e-5:
            off.append(f"刷新 {r['refresh']}: 记录的负载 {r.get('seq_loss_ms')} ms，周期里是 {want:.3f} ms")
    indexes = [index_of(r, lead_in) for r in periods + lead if r["tick"] != ""]
    seq_dist = dist(seq[i] for i in indexes)
    row("查: 扰动序列",
        f"每个周期（计费与预热）带序列 {w['sequence']} 里它释放序号的那一项：等待落在该项…该项+{LOSS_OVER:g} ms，该拍的 d 含它；"
        f"刷新的负载 = 各拍之和；文件的 sha256 与 {SEQUENCES} 相同",
        f"{len(indexes)} 个周期（计费 {len(periods)} + 预热 {len(lead)}），序号 {min(indexes) if indexes else '–'}–{max(indexes) if indexes else '–'} / {len(seq)}；"
        f"这些周期的序列值 {say(seq_dist, 3)} ms，等待超出序列 "
        + ("—" if not overhang else f"{min(overhang):.3f}–{max(overhang):.3f} ms") + f"；{bad_list(off)}",
        not off and bool(periods) and len(indexes) == len(periods) + len(lead))

    # Step 6.3: the appended layers — what the frozen table's rule gives at the time both sides were done, per period
    off, asked, appended_rows = [], 0, []
    for r in periods + lead:
        count = len(r["appended"].split("+")) if r["appended"] else 0
        both = r.get("both_done_ms", "")
        e = one.edges[r["edge"]] if r["edge"] else None
        if both != "":
            asked += 1
            want = one.append(append, e.j, float(both), overhead) if e is not None and e.j < online_policy.END else 0
            if want != count:
                off.append(f"#{r['period']}: 双方完成于 {float(both):.2f} ms，{append} 规则给 {want} 层，记录追加 {count}（{r['appended'] or '无'}）")
        elif count or (append != "none" and e is not None and e.j < online_policy.END
                       and r["execution"] == "co-run" and r["status"] == "RUN"):
            off.append(f"#{r['period']}: 该问追加规则而没问（追加 {r['appended'] or '无'}）")
        if count:
            appended_rows.append(r)
            if r.get("append_gap_ms", "") == "" or r.get("append_host_ms", "") == "":
                off.append(f"#{r['period']}: 追加了层而没有追加开销的测量")
    appended_by_refresh = {}
    for r in periods:
        if r["appended"]:
            appended_by_refresh[r["refresh"]] = appended_by_refresh.get(r["refresh"], 0) + len(r["appended"].split("+"))
    off += [f"刷新 {r['refresh']}: 周期合计 {appended_by_refresh.get(r['refresh'], 0)} 层，记录 {r['appended_layers']}" for r in refresh
            if int(r["appended_layers"]) != appended_by_refresh.get(r["refresh"], 0)]
    appended_layers = sum(len(r["appended"].split("+")) for r in appended_rows)
    row("查: 追加的层",
        "追加 none：没有周期问规则，没有层追加" if append == "none" else
        f"每个共跑周期（刷新末拍除外）在双方完成时问 {append} 规则（冻结表，h = {overhead:g} ms）：追加的层数 = 规则在那一拍实测的双方完成时刻给的数；"
        f"追加的层是刷新里紧接着的子块、不分区；串行边不问；刷新的追加层数 = 各拍之和",
        f"问了 {asked} 个周期（计费 + 预热），追加 {len(appended_rows)} 个周期共 {appended_layers} 层，每个完成的刷新 "
        f"{appended_layers / len(refresh) if refresh else 0:.3f} 层；{bad_list(off)}",
        not off and bool(periods) and (append == "none" or asked > 0))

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
        for side_label, one_side in [("v0", part)] + [(f"v{k}", x) for k, x in (part.get("versions") or {}).items()]:
            if one_side["wrong"]:
                off.append(f"q{q} {side_label}: {one_side['wrong']}")
            if one_side["sms"].get("expert") != expert_sms:
                off.append(f"q{q} {side_label}: Expert 在 SM {one_side['sms'].get('expert')}")
            outside = [b for b in BLOCKS if one_side["sms"].get(b) != vlm_sms]
            if outside:
                off.append(f"q{q} {side_label}: {outside[:3]} 不在 SM {vlm_sms}")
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
    row("预热段（lead-in）", f"{w['lead_in']} 个周期，不计数；其中的刷新照常决策、照常带序列的损失，完成即发布，到点丢弃",
        f"{len(lead)} 个周期（摘要 {env.get('lead_in_periods')}），来源 {dict(Counter(r['origin'] for r in lead))}，"
        f"负载合计 {sum(float(r['seq_ms']) for r in lead if r.get('seq_ms', '') != ''):.3f} ms",
        len(lead) == lead_in == env.get("lead_in_periods"))

    # unfinished refreshes beside what the sequence gives on the frozen times
    started = len(refresh) + len(unfinished) or int(w["refreshes"])
    _p, _l, exp_refresh, exp_incomplete = simulate(name, started, lead_in)     # as many refreshes as the window started
    exp_unfinished = len(exp_incomplete)
    row("未完成的刷新", "对照（不判定）：同一序列在冻结时间上给出的未完成刷新数；放弃（NO_REFRESH_PATH）是被允许的结局",
        f"{len(unfinished)} 个: {dict(Counter(r['status'] for r in unfinished))}（记录的 k {histogram(r['k'] for r in unfinished)}）；冻结时间上 {exp_unfinished} 个",
        not unfinished, must=False)

    # a kind of period's GPU work and its Expert job's tail — a kind is its sub-blocks AND its quota
    kinds, text, tail_bad = {}, [], []
    for blocks, execution, q in sorted({(r["blocks"], r["execution"], int(r["vlm_tpcs"])) for r in periods if r["blocks"]},
                                       key=lambda k: (len(k[0].split("+")), k[0], k[2])):
        label_ = f"{blocks} @{q}/{m3.BOARD['tpcs'] - q}" if execution == "co-run" else f"{blocks} 串行"
        mine = [r for r in periods if (r["blocks"], r["execution"], int(r["vlm_tpcs"])) == (blocks, execution, q)]   # the Expert job is the same, appended or not
        clean = [r for r in mine if r["appended"] == ""]                  # the cycle only where nothing was appended
        cyc = [float(r["period_response_ms"]) - float(r["wake_late_ms"]) for r in clean]
        expert = [float(r["expert_ms"]) for r in mine]
        layers, sig = kind_of(blocks.split("+"))
        kinds[label_] = {"n": len(mine), "n_clean": len(clean), "q": q, "execution": execution, "cycle": quantile(cyc, 0.5) if cyc else None,
                         "cycle_p99": quantile(cyc, 0.99) if cyc else None,
                         "expert": quantile(expert, 0.5), "expert_p99": quantile(expert, 0.99), "tail": quantile(expert, 0.99) - quantile(expert, 0.5),
                         "layers": layers, "siglip": sig, "appended": sum(r["appended"] != "" for r in mine)}
        line = f"{label_}: Expert {kinds[label_]['expert']:.2f}，n = {len(mine)}"
        if cyc:
            line = f"{label_}: 周期 {kinds[label_]['cycle']:.2f}（p99 {kinds[label_]['cycle_p99']:.2f}；无追加的 {len(clean)} 拍），Expert {kinds[label_]['expert']:.2f}，n = {len(mine)}"
        if (layers, sig, q) in REFERENCE and cyc:
            line += f"；块图实测 {REFERENCE[(layers, sig, q)]:.2f}（仅对照）: {kinds[label_]['cycle'] - REFERENCE[(layers, sig, q)]:+.2f} ms"
        text.append(line)
        if kinds[label_]["tail"] > GATE_TAIL:
            tail_bad.append(f"{label_}: Expert p99 比中位数高 {kinds[label_]['tail']:.1f} ms")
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
    row("查: 每拍的配额与推进", "每拍实际跑的配额（执行方式 VLM TPC/Expert TPC）与它推进的 PaliGemma 层数；Fixed / Quota 只应有 2/6，Full-Q2 有 2/6 与串行 8/8，Layers / Full 多 1/7",
        "；".join(tick_text) or "未记录", True, must=False)

    memory = env.get("memory") or {}
    row("显存与内存", "单层图的配额 1、2、不分区与串行的图都在六种策略的进程里: 记录峰值常驻内存与 torch 的峰值显存",
        f"图捕获 {env.get('capture_seconds', '—')} s；峰值 RSS {memory.get('peak_rss_gib', '—')} GiB；torch 最大已分配 "
        f"{memory.get('torch_max_allocated_gib', '—')} / 预留 {memory.get('torch_max_reserved_gib', '—')} GiB；加载 {env.get('load_seconds')}", True, must=False)

    # the figures beside what the sequence gives on the frozen times
    exp = figures_of(list(_p), list(exp_refresh), list(exp_incomplete))
    exp_text = (f"冻结时间上：k {exp['k']}；按时四拍且零违约 {exp['within_four_rate']:.1f} %，按时五拍且零违约 {exp['within_five_rate']:.1f} %（启动口径 {exp['within_five_of_started']:.1f} %）；"
                f"KV 更新间隔 中位 {say(exp['kv_gap_ms'])} ms，有效刷新 {exp['effective_per_s']:.3f} /s；"
                f"首拍 Expert 违约 {exp['first_tick']['expert_rate']:.1f} %，全部周期 Expert {exp['periods']['expert_rate']:.1f} % / 联合 {exp['periods']['joint_rate']:.1f} %；"
                f"KV 就绪 {say(exp['kv_ready_ms'])}，首个动作 {say(exp['t_action_ms'])} ms；暂停 {sum(exp['pauses'].values())}，追加 {exp['appended_layers']} 层，完成 {exp['completion_rate']:.1f} %；"
                + new_stats_text(exp))
    row("跑前预期（对照）", exp_text,
        f"实测：首拍决策 {got['first_decision']}；k {got['k']}；按时四拍且零违约 {got['within_four_rate']:.1f} %，按时五拍且零违约 {got['within_five_rate']:.1f} %（启动口径 {got['within_five_of_started']:.1f} %）；"
        f"KV 更新间隔 中位 {say(got['kv_gap_ms'])} ms，有效刷新 {got['effective_per_s']:.3f} /s；"
        f"首拍 Expert 违约 {got['first_tick']['expert_rate']:.1f} %，全部周期 Expert {got['periods']['expert_rate']:.1f} % / 联合 {got['periods']['joint_rate']:.1f} %；"
        f"KV 就绪 {say(got['kv_ready_ms'])}，首个动作 {say(got['t_action_ms'])} ms；暂停 {sum(got['pauses'].values())}，追加 {got['appended_layers']} 层，完成 {got['completion_rate']:.1f} %；"
        + new_stats_text(got),
        True, must=False)
    firsts = [r for r in periods if r["tick"] == "1"]
    figures = {"window": name, "env": w["env"], "label": label(name), "policy": w["policy"], "append": append, "sequence": w["sequence"],
               "sequence_sha256": meta["sha256"], **got, "expected": exp, "kinds": kinds, "memory": memory,
               "decision_ms": decisions, "snapshot_ms": dist(r["snapshot_ms"] for r in firsts),
               "loss_overhang_ms": dist(overhang), "seq_ms": seq_dist, "d_first_ms": dist(r["d_ms"] for r in firsts),
               "d_by_tick": {t: dist(r["d_ms"] for r in periods if r["tick"] == str(t)) for t in sorted({int(r["tick"]) for r in periods if r["tick"]})},
               "observation_age_ms": dist(r["obs_age_ms"] for r in periods), "unfinished": len(unfinished),
               "capture_seconds": env.get("capture_seconds"), "periods_run": len(indexes),
               "edges_run": dict(sorted(executed.items(), key=lambda kv: -kv[1]))}
    return rows, failed + [r for r in rows[len(rows) - len(OWN) - len(SHOWN):] if not r[4] and r[5]], figures


def figures_of(periods, refresh, unfinished):
    """The step's figures from a window's rows: the first period's and all periods' Expert and joint violation rates, the
    periods a refresh took, the four- and five-period rates (k at most, and k at most with no period over P), the
    completion rate, the pauses, the KV's ready time, the first consumption and reader, the first action on the new KV,
    the inherited backlog, the appended layers, what each period of a refresh ran; Step 6.5.1's: the four- and five-period
    rates over every STARTED refresh (a given-up one is not on time), the intervals between two consecutive KV
    publishes (the KV update interval), and over the counted window's wall-clock span the refreshes completed and the
    ones on time within five, a second."""
    first = [r for r in periods if str(r["tick"]) == "1"]       # the CSV's rows carry text, the loop's own numbers
    ks = [int(r["k"]) for r in refresh]
    started = len(refresh) + len(unfinished)

    def held(value):       # the rows as the tool writes them to CSV ("True") and as the loop holds them (True)
        return value is True or value == "True"

    def rate(group, key):
        return 100.0 * sum(not held(r[key]) for r in group) / len(group) if group else float("nan")

    by_tick = {}
    for r in periods:
        if r["tick"] == "":
            continue
        one = by_tick.setdefault(str(r["tick"]), {"n": 0, "sides": Counter(), "layers": [], "blocks": Counter()})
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
    clean = [all(held(x["on_time"]) and held(x["expert_on_time"]) for x in groups.get(r["refresh"], [])) for r in refresh]
    # Step 6.5.1's: the KV update interval between two consecutive publishes (release clock + the publish time), and the
    # counted window's span on the wall clock: the first counted period's release to the last one's response
    number = lambda r, key: float(r[key]) if r.get(key, "") not in ("", None) else None    # noqa: E731
    releases = [number(r, "release_ms") for r in periods if number(r, "release_ms") is not None]
    ends = [number(r, "release_ms") + number(r, "period_response_wall_ms") for r in periods
            if number(r, "release_ms") is not None and number(r, "period_response_wall_ms") is not None]
    span_s = (max(ends) - min(releases)) / 1000.0 if releases and ends else None
    def within(limit, group):
        """The share (×100) of `group` refreshes — every started one, or the completed ones — on time within `limit` periods."""
        return 100.0 * sum(1 for c, k in zip(clean, ks) if c and k <= limit) / (group if group else float("nan"))
    # Step 6.5.3's (the user's 6.3 of 2026-12-18): the on-time rate at every limit from 4 to 8 periods (where the gain of one
    # policy over the other sits in the k distribution); the refreshes published within the first WINDOW_S seconds of the
    # counted window (a refresh's publish instant on the release clock) and those on time within five among them; the runs
    # of consecutive pauses; the given-up refreshes — the layers they had computed and where they sat; the longest KV
    # interval and the refreshes it spans
    limits = (4, 5, 6, 7, 8)
    published = [(int(r["release_period"]) * PERIODS[0] + number(r, "t_publish_ms"), int(r["release_period"]), c, int(k), int(r["refresh"]))
                 for r, c, k in zip(refresh, clean, ks) if number(r, "t_publish_ms") is not None]   # (the instant, the release period, on time, k, the refresh)
    early = [(c, k) for t, _p, c, k, _i in published if t <= WINDOW_S * 1000.0]
    pause_runs = runs_of([str(r["pause"]) == "1" for r in periods])
    pubs = sorted(published)
    gaps = [b[0] - a[0] for a, b in zip(pubs, pubs[1:])]
    longest = max(range(len(gaps)), key=lambda i: gaps[i]) if gaps else None
    long_gaps = [i for i, g in enumerate(gaps) if g > PATIENCE * PERIODS[0]]
    unfinished_where = [{"refresh": int(r["refresh"]), "release_period": int(r["release_period"]), "layers": int(r["layers"]),
                         "pauses": int(r["pauses"]), "k": int(r["k"]), "status": r["status"]} for r in unfinished]
    return {"first_tick": {"n": len(first), "expert_rate": rate(first, "expert_on_time"), "joint_rate": rate(first, "on_time")},
            "periods": {"n": len(periods), "expert_rate": rate(periods, "expert_on_time"), "joint_rate": rate(periods, "on_time"),
                        "pauses": sum(int(r["pause"]) for r in periods)},
            "refreshes_started": started, "refreshes_completed": len(refresh),
            "completion_rate": 100.0 * len(refresh) / started if started else float("nan"),
            "unfinished_layers": [int(r["layers"]) for r in unfinished],            # what each given-up refresh had advanced
            "layers_total": sum(int(r["layers"]) for r in periods if r["refresh"] != ""),     # the window's PaliGemma layers, as its period rows count them
            "incomplete": dict(sorted(Counter(r["status"] for r in unfinished).items())),
            "k": histogram(ks), "k_median": quantile(ks, 0.5) if ks else None, "k_p99": quantile(ks, 0.99) if ks else None,
            "within_plan_rate": 100.0 * sum(k <= 4 for k in ks) / len(ks) if ks else float("nan"),
            "within_four_rate": 100.0 * sum(c and k <= 4 for c, k in zip(clean, ks)) / len(ks) if ks else float("nan"),
            "within_five_rate": 100.0 * sum(c and k <= 5 for c, k in zip(clean, ks)) / len(ks) if ks else float("nan"),
            "within_four_of_started": within(4, started), "within_five_of_started": within(5, started),
            "kv_gap_ms": dist(gaps), "window_span_s": span_s,
            "effective_per_s": len(refresh) / span_s if span_s else None, "effective_per_min": 60.0 * len(refresh) / span_s if span_s else None,
            "ontime_per_s": sum(1 for c, k in zip(clean, ks) if c and k <= 5) / span_s if span_s else None,      # on time within five, a second
            "pauses": dict(sorted(Counter(r["status"] for r in periods if str(r["pause"]) == "1").items())),      # CSV text or the loop's own 1
            "refreshes_with_a_pause": sum(int(r["pauses"]) > 0 for r in refresh),
            "origins": dict(sorted(Counter(r["origin"] for r in periods if r["origin"]).items())),
            "first_decision": Counter(f"{r['edge'].split('/')[1]}（{r['origin']}）" if r["edge"] else r["status"] for r in first).most_common(1)[0][0] if first else "—",
            "kv_ready_ms": dist(r["t_publish_ms"] for r in refresh), "t_consume_ms": dist(r["t_consume_ms"] for r in refresh),
            "t_action_ms": dist(r["t_action_ms"] for r in refresh),
            "first_reader_ms": dist(float(r["t_publish_ms"]) + float(r["t_consume_ms"]) for r in refresh if r["t_consume_ms"] != ""),
            "backlog_ms": dist(r["wake_late_ms"] for r in periods), "inherited_ms": dist(backlog),
            "quotas_run": quotas_run, "by_tick": {t: by_tick[t] for t in sorted(by_tick, key=int)},
            "appended_layers": sum(len(r["appended"].split("+")) for r in periods if r["appended"]),
            "seq_loss_ms": dist(r["seq_loss_ms"] for r in refresh),
            # Step 6.5.3's
            "within_by_limit": {str(limit): within(limit, len(ks)) for limit in limits},               # completed, on time within N and no period over P
            "within_started_by_limit": {str(limit): within(limit, started) for limit in limits},      # every started refresh in the denominator
            "in_180s_completed": len(early), "in_180s_ontime_five": sum(1 for c, k in early if c and k <= 5),
            "pause_runs": dict(sorted(Counter(pause_runs).items())), "longest_pause_run": max(pause_runs) if pause_runs else 0,
            "unfinished_layers_total": sum(int(r["layers"]) for r in unfinished), "unfinished_where": unfinished_where,
            "kv_gap_span": ({"from": pubs[longest][1], "to": pubs[longest + 1][1], "ms": gaps[longest],
                             "refreshes_between": pubs[longest + 1][4] - pubs[longest][4] - 1} if longest is not None else None),   # the refreshes started and not published between the two
            "kv_gap_over_patience": len(long_gaps),                                         # the KV intervals longer than PATIENCE periods …
            "kv_gap_over_patience_given_up": sum(1 for i in long_gaps if pubs[i + 1][4] - pubs[i][4] > 1)}    # … with a refresh given up inside


def render(rows, failed, folder, name):
    lines = [f"Step 6.5.3 fixed conditions ({NOTE}) — {folder.name} ({name}): " + ("PASS" if not failed else f"FAIL, {len(failed)} condition(s) not met")]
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
    three.add_argument("--refreshes", type=int, default=None, help="fewer than the window's (the dry run, a smoke)")
    four = sub.add_parser("describe", help="a window as the driver's log names it: one line")
    four.add_argument("--window", required=True)
    args = parser.parse_args()
    if args.command == "arguments":
        print(" ".join(arguments(args.window, locked=not args.unlocked)))
    elif args.command == "windows":
        for w in windows(args.group or FORMAL):
            print(f"{w['window']:22s} {w['round']} {w['env']} {label(w['window']):11s} policy {w['policy']:6s} append {w['append']:4s} {w['sequence']:11s} P = {w['budget_ms']} ms, "
                  f"{w['refreshes']} refreshes, lead-in {w['lead_in']}; 冻结时间上 k 中位 {w['k_median']}，按时五拍且零违约 {w['within_five']} %，"
                  f"超期周期 {w['joint_late']} %，KV 就绪 {w['kv_p50']}，首个动作 {w['action_p50']}")
    elif args.command == "window-list":     # what the driver reads: name policy budget refreshes lead_in — the board's windows
        for w in windows(args.group or FORMAL):
            print(w["window"], w["policy"], w["budget_ms"], w["refreshes"], w["lead_in"])
    elif args.command == "gate":
        print("%d,%d" % EXPERT_GATE)
    elif args.command == "lead-in":
        print(LEAD_IN)
    elif args.command == "smokes":
        for name_ in SMOKES:
            print(name_)
    elif args.command == "describe":
        w = window(args.window)
        print(f"window {w['window']}: {w['env']}（{ENVIRONMENT_TEXT[w['env']]}），第 {w['round']} 轮（{ROUND_TEXT.get(w['round'], w['round'])}），policy {w['policy']}（{label(args.window)}），append {w['append']}，"
              f"the sequence {w['sequence']}, P = {w['budget_ms']} ms on {w['table']}；冻结时间上：k 中位 {w['k_median']}，按时五拍且零违约 {w['within_five']} %，"
              f"超期周期 {w['joint_late']} %，KV 就绪 {w['kv_p50']}，首个动作 {w['action_p50']}")
    elif args.command == "table":
        for name in sorted({w["table"] for w in windows()}):
            path = table(name)
            one_ = online_policy.Policy(path)
            print(f"{path.name} sha256 {hashlib.sha256(path.read_bytes()).hexdigest()}; P = {one_.period:g}, D = {one_.deadline:g}, δ = {one_.margin:g} ms; "
                  f"{len(one_.edges)} edges; 原计划 " + " | ".join(edge_text(one_.edges[one_.plan[p]]) for p in sorted(one_.plan))
                  + f"；策略 {one_.policies}；各表可发射的配额 "
                  + "，".join(f"{policy_name} {sorted({e.q for e in edges if e.q != 8} | {8 if any(e.q == 8 for e in edges) else 0})}"
                              for policy_name, edges in one_.allowed.items())
                  + f"；追加规则 { {m: len(d) for m, d in one_.append_rules.items()} }")
        meta = json.loads(table(SEQUENCES).read_text())
        for filename, one_ in meta["files"].items():
            print(f"{filename} sha256 {one_['sha256'][:16]}…: {one_['rule']}; {one_['periods']} 项，均值 {one_['mean_ms']} ms，最大 {one_['max_ms']} ms")
    else:
        if args.command == "expect":
            print(json.dumps(expect(args.window, args.refreshes), indent=1, default=str))
            return
        rows, failed, _ = check(args.folder, args.window, untimed=args.untimed)
        print(render(rows, failed, args.folder, args.window))
        sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
