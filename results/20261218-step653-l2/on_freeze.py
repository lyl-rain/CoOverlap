#!/usr/bin/env python3
"""Freezes Step 6.5.3 for the board (results/20261218-step653-l2): the decision table, the three new L2 loss sequences with
their record, the window list and the expectations — the user's L2 validation of 2026-12-18 ("我同意你已经设计好的 L2
实验方案 … 扰动类型 每拍独立均匀随机0–20 ms；随机种子 20261224、20261225、20261226；策略 Full-Q2、Full；…窗口数量 6 …
两个策略交替执行，全部保持现有调度逻辑"), the second priority of their Step 6.5.2.

    python3 -B on_freeze.py          (in the batch folder, on the Mac; after make_pins.sh)

1. Checks that this batch is made of what it says, and changes nothing it was told not to:
   - the table is what on_tables.py compiles from codex/'s frozen copies (Step 6.2's copies, byte for byte) with
     Step 6.2's compiler, objective, guard profile and margin — the same table as Step 6.5's and 6.5.2's, byte for byte;
   - the three sequences are what make_sequences.py writes from their fixed seeds by Step 6.5's L2 rule — a rule checked
     against that batch's own file of its L2 seed — the test sequences as defined, on_sequences.json their record;
   - the tree's pi05/replay_run.py and online_policy.py are the versions the tests ran on (md5), m3.py the version
     Step 6.2's drivers pinned, and driver.sh's pins are those (make_pins.sh wrote them);
   - on_windows_frozen.csv is what make_windows.py and on.expect give (nothing edited by hand);
   - Step 6.4's, Step 6.5's and Step 6.5.2's frozen files still carry the hashes of their on_frozen.sha256.
2. Writes on_expectations.txt — the checks on the table, the sequences, the 6 windows with their deterministic
   expectations on the frozen times, each sequence's difference, the first round's figures beside them, the stages on
   the board, how to read them — and on_frozen.sha256 over the frozen files; on_frozen.meta.json says how and when.
   Once: a frozen file is never re-frozen here.
"""
import csv
import hashlib
import json
import pathlib
import re
import sys
from datetime import datetime

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent / "pi05"))
import on                                       # noqa: E402
import make_sequences                           # noqa: E402
import make_windows                             # noqa: E402
import on_table                                 # noqa: E402
import on_tables                                # noqa: E402

ROOT = HERE.parent.parent
S64 = HERE.parent / "20261217-step64-quota"     # Step 6.4: read, never written
S65 = HERE.parent / "20261217-step65-random"    # Step 6.5: read, never written (its L2 rule and its L2 windows are this batch's reference)
S652 = HERE.parent / "20261218-step652-l3"      # Step 6.5.2: read, never written
TABLE = "table_P180.json"
SEQUENCES = ("seq_N1.txt", "seq_N2.txt", "seq_N3.txt")
TESTS = ("seq_T1.txt", "seq_T2.txt", "seq_T3.txt")
FROZEN = (TABLE, "on_windows_frozen.csv", "on_sequences.json", *SEQUENCES, *TESTS, "on_expectations.txt")
PINS = {"REPLAY_MD5": "replay_run.py", "POLICY_MD5": "online_policy.py", "M3_MD5": "m3.py"}
SMOKES = {"s653-N1-FullQ2": "Full-Q2 在新序列 1 下（三条新文件第一次在板上运行）：减层、串行周期与暂停",
          "s653-N1-Full": "Full 在新序列 1 下：换配额（1/7）、减层与暂停",
          "s653-N2-Full": "Full 在新序列 2 下",
          "s653-N3-FullQ2": "Full-Q2 在新序列 3 下"}
ROUNDS = tuple(on.ROUNDS)
LABELS = tuple(on.LABELS)


def sha256(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def md5(path):
    return hashlib.md5(pathlib.Path(path).read_bytes()).hexdigest()


def sequences_as_made():
    """The sequence files and their record against make_sequences.py — and the rule against Step 6.5's own L2 file; -> on_sequences.json."""
    meta = json.loads((HERE / "on_sequences.json").read_text())
    source = make_sequences
    if (meta["length"], meta["top_ms"]) != (source.LENGTH, source.TOP_MS) or meta["rule"] != source.RULE:
        raise SystemExit("on_sequences.json's definition is not make_sequences.py's: the record and the script were edited apart")
    if set(meta["files"]) != set(SEQUENCES) | set(TESTS):
        raise SystemExit("on_sequences.json does not record exactly the batch's six sequence files")
    for name in list(source.ROUNDS) + list(source.TESTS):
        values = source.make(name)
        filename = source.ROUNDS[name][0] if name in source.ROUNDS else source.TESTS[name][0]
        path = HERE / filename
        if source.values_of(path.read_text()) != values:
            raise SystemExit(f"{filename} is not what make_sequences.py gives: not freezing an edited sequence")
        record = source.record_of(name, meta["files"][filename]["rule"], values, sha256(path))
        if {k: v for k, v in meta["files"][filename].items() if k != "run_lengths"} != json.loads(json.dumps({k: v for k, v in record.items() if k != "run_lengths"})):
            raise SystemExit(f"on_sequences.json's record of {filename} is not the file's")
    original = S65 / source.ORIGINAL
    if not original.exists() or source.uniform(source.ORIGINAL_SEED) != source.values_of(original.read_text()):
        raise SystemExit("the rule does not reproduce Step 6.5's seq_L2.txt: these are not sequences of that batch's L2")
    if sha256(original) != json.loads((S65 / "on_sequences.json").read_text())["files"][source.ORIGINAL]["sha256"] \
            or sha256(original) != meta["original_checked"]["sha256"]:
        raise SystemExit("Step 6.5's seq_L2.txt is not the file that batch froze")
    return meta


def windows_as_made():
    """The window list against make_windows.py and on.expect; -> (the rows as the CSV has them, each window's figures)."""
    with open(HERE / "on_windows_frozen.csv") as f:
        listed = list(csv.DictReader(f))
    windows = make_windows.windows()
    base_columns = make_windows.COLUMNS[:len(windows[0])]
    if [{k: str(v) for k, v in r.items()} for r in windows] != [{k: l[k] for k in base_columns} for l in listed] \
            or set(listed[0]) != set(make_windows.COLUMNS):
        raise SystemExit("on_windows_frozen.csv's first columns are not what make_windows.py writes: not freezing an edited list")
    figures = {}
    for w, line in zip(windows, listed):
        e = figures[w["window"]] = on.expect(w["window"])
        want = make_windows.expectation_of(e)
        if any(line[k] != v for k, v in want.items()):
            raise SystemExit(f"{w['window']}: the window list's expectation is not on.expect's: not freezing an edited list "
                             f"({ {k: (line[k], v) for k, v in want.items() if line[k] != v} })")
    return listed, figures


def as_made():
    """What this batch is made of, checked; -> (the table's sha256, the window rows, each window's figures, the code's md5s)."""
    if json.loads((HERE / TABLE).read_text()) != on_tables.build():
        raise SystemExit(f"{TABLE} is not what on_tables.py compiles from the frozen copies: not freezing an edited table")
    for older in (S65, S652):
        if (older / TABLE).exists() and (older / TABLE).read_bytes() != (HERE / TABLE).read_bytes():
            raise SystemExit(f"the table is not {older.name}'s file: the user's condition is that everything stays as it was")
    for older in (S64, S65, S652):
        for line in (older / "on_frozen.sha256").read_text().splitlines():
            want, name = line.split()
            if sha256(older / name) != want:
                raise SystemExit(f"{older.name}: its {name} no longer carries the hash of its on_frozen.sha256: that batch was edited")
    sequences_as_made()
    code = {name: md5(ROOT / "pi05" / name) for name in PINS.values()}
    driver = (HERE / "driver.sh").read_text()
    for pin, name in PINS.items():
        got = re.search(rf"^{pin}=(\S+)", driver, re.M).group(1)
        if got != code[name]:
            raise SystemExit(f"driver.sh's {pin} is {got}, the tree's pi05/{name} is {code[name]}: run make_pins.sh after the last edit")
    if code["replay_run.py"] != "f336918f1ced5d2e4c9fba1d6b51e72e" or code["online_policy.py"] != "423914d8c8492882c9859cb196b3f134" \
            or code["m3.py"] != "395729d5b59725296b35a0b76dcf85e0":
        raise SystemExit("pi05/replay_run.py, online_policy.py or m3.py is not the version Steps 6.5 and 6.5.2 ran on: the user's condition is the existing scheduling logic")
    attempts = int(re.search(r"^ATTEMPTS=(\d+)", driver, re.M).group(1))
    rows, figures = windows_as_made()
    return sha256(HERE / TABLE), rows, figures, code, attempts


def used_periods(window):
    """How many period releases the window uses on the frozen times (its last period's release number + 1)."""
    periods, lead, _refresh, _unfinished = on.simulate(window)
    return max(on.index_of(r, on.LEAD_IN) for r in periods + lead if r["tick"] != "") + 1


def row25_history():
    """What Step 6.5 met at the check's row 25 under L2: its attempts on the three pausing policies, how many carried a wait
    more than LOSS_OVER over its value, the largest overshoots, the waits an attempt has — and the waits an L3 window of Step
    6.5.2 has (a sleep a period at a loss)."""
    out = {"attempts": 0, "hit": 0, "over": [], "waits": []}
    for name in ("s65-L2-FullQ2-r1", "s65-L2-Full-r1", "s65-L2-FullRet-r1"):
        for attempt in (1, 2, 3, 4):
            path = S65 / f"{name}.attempt{attempt}" / f"periods_P{on.PERIODS[0]:g}.csv"
            if not path.exists():
                continue
            over = [float(r["loss_ms"]) - float(r["seq_ms"]) for r in csv.DictReader(open(path)) if r["seq_ms"] and r["loss_ms"]]
            out["attempts"], out["waits"] = out["attempts"] + 1, out["waits"] + [len(over)]
            if max(over) > on.LOSS_OVER:
                out["hit"], out["over"] = out["hit"] + 1, out["over"] + [max(over)]
    out["l3_waits"] = [sum(1 for r in csv.DictReader(open(path)) if r["seq_ms"] and float(r["seq_ms"]) > 0)
                       for path in sorted(S652.glob("s652-*/periods_P180.csv"))] if S652.is_dir() else []
    return out


def expectations(digest, rows, figures, checks, sequences, when, code, attempts):
    """The frozen expectations' text: the table's checks, the sequences, the windows with what they give on the frozen
    times, each sequence's difference, the first round beside them, the check, the stage on the board and how to read it."""
    table = json.loads((HERE / TABLE).read_text())
    board = [w for w in rows if w["group"] == on.FORMAL]
    tests = [w for w in rows if w["group"] == on.TEST]
    by = {(w["round"], w["label"]): w for w in rows}
    cell = lambda r, label: figures[by[(r, label)]["window"]]  # noqa: E731
    T = on_table
    L = [f"Step 6.5.3 — 跑前预期（冻结 {when:%Y-%m-%d %H:%M}）：L2 验证 — Full-Q2 与 Full，三条新序列，6 窗", "=" * 100,
         "你的指示（2026-12-18）：\"我同意你已经设计好的 L2 实验方案。\" 配置：扰动每拍独立均匀随机 0–20 ms；种子 20261224、20261225、20261226；",
         "    策略 Full-Q2、Full；周期预算 180 ms；安全余量 3 ms；性能模型原五模型 guard；每窗 250 刷新；预热 8；机会式追加关闭；6 窗；",
         "    两个策略交替执行，全部保持现有调度逻辑。三个问题：(1) 动态配额在连续随机时间损失下是否仍然有效；(2) 首轮观察到的 155 ms 动作改善",
         "    能否重复；(3) 零违约情况下是否存在过长的刷新停滞。新增统计：首个动作平均耗时与 p95 / p99；前 180 s 完成刷新数与其中五拍内合格数；",
         "    最长连续暂停周期数；被放弃刷新已计算层数；各配额使用次数；完整 k 分布。两种口径同时报告。",
         "配置 = Step 6.5 / 6.5.2 的，一项未改：P = D = 180 ms，X = 0（损失全部来自序列文件），Expert 每周期 10 步，周期安全余量 3 ms，",
         "    五模型 guard；每窗 250 刷新，lead-in 8；同一决策表、同一组捕获的图（配额 1、2）；机会式追加关闭。",
         "两个策略（只差表）：",
         "    Full-Q2      policy fixedq   fixedq 表：只在配额 2（与串行一侧）减层 — 串行周期、暂停",
         "    Full         policy full     menu 表：减层、换配额（含 1/7）、暂停",
         "三条序列与顺序（每条序列一个文件，该序列的两窗读同一个；按周期释放序号逐拍注入）：",
         "    N1  seq_N1.txt  种子 20261224      规则：每一拍独立地服从均匀分布 0–20 ms — Step 6.5 的 L2（首轮那条序列的种子是 20261219）",
         "    N2  seq_N2.txt  种子 20261225",
         "    N3  seq_N3.txt  种子 20261226",
         "顺序（驱动按它跑）：N1 Full-Q2、Full；N2 Full、Full-Q2；N3 Full-Q2、Full — 两个策略交替，相邻两条序列互换先后：",
         "    板上若有随时间的单向漂移，不会整个落在某一个策略的一侧。",
         f"决策表 {TABLE} sha256 {digest}（与 Step 6.5 / 6.5.2 冻结的同一个文件），由 Step 6.2 的编译器（Codex 的 decisions.compile_table）从 codex/ 的冻结副本编出："
         f"quota 表 {len(table['allowed']['quota'])} 条边，menu 表 {len(table['allowed']['menu'])} 条，fixedq 表 {len(table['allowed']['fixedq'])} 条。",
         "代码：pi05/replay_run.py " + code["replay_run.py"] + "，pi05/online_policy.py " + code["online_policy.py"] + "，pi05/m3.py " + code["m3.py"]
           + " — 都是 Step 6.5 / 6.5.2 的版本，未改（调度逻辑一项未动）。", ""]

    # ---- 1. the table's checks --------------------------------------------------------------------------------------
    L += ["1. 表的检查（on_tables.check：网格 = (前缀, d)，步长 0.25 ms，d ≤ 40 ms；admitted = origin 为 plan / replan 的发射）"]
    for label, c in checks.items():
        L.append(f"   {label}: {c}")
    L.append("")

    # ---- 2. the sequences -------------------------------------------------------------------------------------------
    L.append(f"2. 序列（每条序列一个文件，各 {sequences['length']} 拍；种子固定；make_sequences.py 写出，on_sequences.json 记录；哈希见 on_frozen.sha256）")
    for filename in SEQUENCES:
        r = sequences["files"][filename]
        L.append(f"   {filename:11s} {r['round_or_test']}（{r['rule']}）：种子 {r['seed']}，sha256 {r['sha256'][:16]}…，均值 {r['mean_ms']:.3f} ms（前 1000 拍 {r['mean_first_1000_ms']:.3f}），"
                 f"{r['min_ms']:.3f}–{r['max_ms']:.3f} ms")
    o = sequences["original_checked"]
    L.append(f"   规则的核对：同一规则取种子 {o['seed']} 给出 Step 6.5 的 seq_L2.txt 逐值相同（sha256 {o['sha256'][:16]}…，那批 on_sequences.json 的记录 {o['rule']}）。")
    for filename in TESTS:
        r = sequences["files"][filename]
        L.append(f"   {filename:11s} {r['round_or_test']}（{r['rule']}）：sha256 {r['sha256'][:16]}…，{r['periods']} 项，{r['runs_of_loss']} 段 {r['run_lengths']} — 只给测试窗，不上板")
    L.append("")

    # ---- 3. the windows ---------------------------------------------------------------------------------------------
    L += ["3. 六窗与它们在冻结时间上的结果（on.expect：真实循环在虚拟时钟上读冻结表 — 这是待检验的预期，不是结果）",
          "   窗口                   序列 策略       policy/append  启动/完成/放弃  k 中位 {分布}                          按时四拍 %  按时五拍 %（启动口径）  超期 %  暂停  KV 就绪 p50/p99   首个动作 中位/均值/p95/p99"]
    for w in board:
        e = figures[w["window"]]
        L.append(f"   {w['window']:22s} {w['round']:3s} {w['label']:8s} {w['policy']:6s}/{w['append']:4s} "
                 f"250/{250 - int(w['unfinished'])}/{w['unfinished']}      {w['k_median']:>4s} {w['k_hist']:<34s} "
                 f"{w['within_four']:>8s} {w['within_five']:>8s}（{w['within_five_started']:>5s}）      {w['joint_late']:>6s} {w['pauses']:>5s}  {w['kv_p50']:>8s}/{w['kv_p99']:<8s} "
                 f"{w['action_p50']:>7s}/{w['action_mean']}/{w['action_p95']}/{w['action_p99']}")
    L += ["   新增的统计量（冻结时间上）：窗口 → 前 180 s 完成 / 其中按时五拍；最长连续暂停；被放弃的刷新（已算层数）；超过 14 拍的 KV 间隔（其中含被放弃的刷新）；配额的周期数"]
    for w in board:
        e = figures[w["window"]]
        L.append(f"     {w['window']:22s} {w['in_180s_completed']:>4s} / {w['in_180s_ontime_five']:>3s}；{w['longest_pause_run']:>3s} 拍；"
                 f"{w['unfinished']} 个（{w['unfinished_layers'] or '—'}）；{e['kv_gap_over_patience']} 个（{e['kv_gap_over_patience_given_up']}）；" + "，".join(f"{k} ×{v}" for k, v in e["quotas_run"].items())
                 + f"；KV 间隔 中位/最大 {w['kv_gap_median']}/{w['kv_gap_max']}，最长的一段 {T.span_text(e)}")
    given = {label: sum(int(by[(r, label)]["unfinished"]) for r in ROUNDS) for label in LABELS}
    L.append(f"   “启动/完成/放弃”一栏：冻结时间上三条序列共放弃 Full-Q2 {given['Full-Q2']} 个、Full {given['Full']} 个刷新 — L2 下被放弃的刷新是常态，")
    L.append("   所以启动口径（被放弃的不算按时）与完成口径在预期上就不同，两个口径并排报。")
    L.append("")

    # ---- 4. each sequence's difference on the frozen times --------------------------------------------------------------
    L.append("4. 每条序列的差 Full − Full-Q2（冻结时间上；实测后 on_table.py 给出同一组差）")
    for r in ROUNDS:
        a, b = cell(r, "Full"), cell(r, "Full-Q2")
        L.append(f"   {r}（{on.ROUND_TEXT[r]}）")
        for title, fn, digits, unit in T.DIFFS:
            if title.startswith("联合违约"):
                L.append(f"      {title:30s} {fn(a, b)[0]:.2f} 对 {fn(a, b)[1]:.2f} %")
                continue
            L.append(f"      {title:30s} {fn(a, b):+.{digits}f}{unit}")
    rate_c = [cell(r, "Full")["within_five_rate"] - cell(r, "Full-Q2")["within_five_rate"] for r in ROUNDS]
    rate_s = [cell(r, "Full")["within_five_of_started"] - cell(r, "Full-Q2")["within_five_of_started"] for r in ROUNDS]
    L.append("")
    L.append(f"   三条序列的按时五拍差：完成口径 均值 {sum(rate_c) / 3:+.1f}，最小 {min(rate_c):+.1f}，最大 {max(rate_c):+.1f} 个百分点；启动口径 均值 {sum(rate_s) / 3:+.1f}，最小 {min(rate_s):+.1f}，最大 {max(rate_s):+.1f}。")
    waits = (min(figures[w["window"]]["periods"]["n"] for w in board) + on.LEAD_IN, max(figures[w["window"]]["periods"]["n"] for w in board) + on.LEAD_IN)
    longest = max(board, key=lambda w: used_periods(w["window"]))
    L += [f"   序列每个 {sequences['length']} 拍：冻结时间上最长的一窗 {longest['window']} 用到第 {used_periods(longest['window'])} 拍。", ""]

    # ---- 5. the first round beside ---------------------------------------------------------------------------------------
    first, original = T.first_figures(), T.original_figures()
    L.append("5. 首轮对照（Step 6.5 的 L2：原始序列，每格一窗，按 A1 读）— 你表里的三个数从哪里来")
    if first and original and "Full" in first and "Full-Q2" in first and "Full" in original and "Full-Q2" in original:
        a, b = first["Full"][1][0], first["Full-Q2"][1][0]
        oa, ob = original["Full"], original["Full-Q2"]
        L.append(f"   首轮实测：按时五拍 Full {a['within_five_rate']:.1f} 对 Full-Q2 {b['within_five_rate']:.1f} %（差 {a['within_five_rate'] - b['within_five_rate']:+.1f} 个百分点）；"
                 f"KV 就绪 {T.kv(a):.1f} 对 {T.kv(b):.1f}（{T.kv(a) - T.kv(b):+.1f} ms）；首个动作 中位 {T.act(a):.1f} 对 {T.act(b):.1f}（{T.act(a) - T.act(b):+.1f} ms），"
                 f"均值 {T.act(a, 'mean'):.1f} 对 {T.act(b, 'mean'):.1f}（{T.act(a, 'mean') - T.act(b, 'mean'):+.1f}），p95 {T.act(a, 'p95'):.1f} 对 {T.act(b, 'p95'):.1f}（{T.act(a, 'p95') - T.act(b, 'p95'):+.1f}），"
                 f"p99 {T.act(a, 'p99'):.1f} 对 {T.act(b, 'p99'):.1f}（{T.act(a, 'p99') - T.act(b, 'p99'):+.1f}）；k 中位 {a['k_median']:g} 对 {b['k_median']:g}。")
        L.append(f"   冻结时间上：按时五拍 {oa['within_five_rate']:.1f} 对 {ob['within_five_rate']:.1f} %（{oa['within_five_rate'] - ob['within_five_rate']:+.1f}）；"
                 f"KV 就绪 {T.kv(oa) - T.kv(ob):+.1f} ms；首个动作 中位 {T.act(oa) - T.act(ob):+.1f}，均值 {T.act(oa, 'mean') - T.act(ob, 'mean'):+.1f}，"
                 f"p95 {T.act(oa, 'p95') - T.act(ob, 'p95'):+.1f}，p99 {T.act(oa, 'p99') - T.act(ob, 'p99'):+.1f} ms；k 中位 {oa['k_median']:g} 对 {ob['k_median']:g}。")
        L.append(f"   首个动作的中位数由 k 的中位数定（(k − 1) × 180 + 一拍的尾）：板上的 k 中位是 {b['k_median']:g} 对 {a['k_median']:g}，中位数之差就量化成 {T.act(a) - T.act(b):+.0f} ms；"
                 f"模型里是 {ob['k_median']:g} 对 {oa['k_median']:g}，{T.act(oa) - T.act(ob):+.1f} ms。")
        L.append("   同一批记录的其余三个统计量：" + "，".join(f"{text} {T.act(a, key) - T.act(b, key):+.1f} ms" for text, key in T.ACTION_KEYS if key != "median")
                 + " — 所以均值、p95、p99 与中位数一起报。")
        for r in ROUNDS:
            a, b = cell(r, "Full"), cell(r, "Full-Q2")
            L.append(f"   新序列 {r} 在冻结时间上：k 中位 {b['k_median']:g} 对 {a['k_median']:g}；首个动作 中位 {T.act(a) - T.act(b):+.1f}，均值 {T.act(a, 'mean') - T.act(b, 'mean'):+.1f}，"
                     f"p95 {T.act(a, 'p95') - T.act(b, 'p95'):+.1f}，p99 {T.act(a, 'p99') - T.act(b, 'p99'):+.1f} ms；"
                     f"最长 KV 间隔 {T.gap(a, 'max') - T.gap(b, 'max'):+.0f} ms（放弃 {T.given(a)} 对 {T.given(b)} 个）。")
    else:
        L.append("   （Step 6.5 的文件夹或它的 L2 记录不在旁边：这一节不出。）")
    L.append("")

    # ---- 6. the check ---------------------------------------------------------------------------------------------------
    history = row25_history()
    L += ["6. 检查器（Step 6.5.1 的，未改）与第 25 行",
          "   第 23 行「每次刷新的工作量」按修正 A1 判三条：摘要的 layers_completed = 计费周期行的层数之和；每个刷新自己的周期行层数之和 = 它的刷新行",
          "   （完成的 18；被放弃的 = 它推进的层数，含追加的层，少于 18）；L_total = 18 × N_completed + Σ L_unfinished。L2 下每一条序列在冻结时间上",
          "   都有被放弃的刷新 — 这一批的每一个正式窗都会走到这一行判三种结局的地方。",
          "   三个测试窗（不上板；它们的桩 = 真实循环在表的时间上跑它们的序列；与 Step 6.5.2 的相同）：",
          "     t653-abandon          第 1 个计费刷新推进 2 层（SigLIP+2）后连暂停 14 拍被放弃：L_total = 18 × 249 + 2",
          "     t653-abandon-append   （Full + 追加 R2）SigLIP+2、3 层 @1/7（其中 1 层是追加的）后连暂停 13 拍被放弃：18 × 249 + 5",
          "     t653-abandon-none     从第 1 拍起连暂停 15 拍被放弃，没有推进：18 × 249 + 0",
          "   test_on.py 对它们的桩跑整份检查，再对层数的六种错各判一次（每一种都被第 23 行拒绝）。",
          "   第 25 行「扰动序列」要求每一拍的等待落在序列值…序列值 + 2 ms。宿主机 time.sleep 的唤醒延迟偶有 2–3.4 ms：L2 的一个窗每一拍都等待",
          f"   （冻结时间上 {waits[0]}–{waits[1]} 拍；L3 的窗约 {history['l3_waits'][0] if history['l3_waits'] else '—'} 次），Step 6.5 的 L2 {history['attempts']} 次尝试里有 {history['hit']} 次撞上这一行"
          + (f"（最大超出 {min(history['over']):.2f}–{max(history['over']):.2f} ms）" if history["over"] else "") + "。",
          f"   所以这一批的窗可能要跑不止一次：驱动对每个窗最多试 {attempts} 次；一窗的结果 = 第一次通过整份检查的尝试；只被第 25 行拒的尝试",
          "   留在 .attemptN 里，结果里单独报（同一序列同一策略的重复读数），不算这一窗的结果。第 25 行的门槛未改。", ""]

    # ---- 7. the stages ----------------------------------------------------------------------------------------------
    L += ["7. 上板分两级",
          "   冒烟级（锁频，各 3 个刷新，整份检查读回）— 每个策略各两次，每条新序列至少一次："]
    for window, what in SMOKES.items():
        L.append(f"     {window:16s} {what}")
    L += ["   正式级：第 3 节的 6 窗，各 250 刷新，lead-in 8，按上面的顺序。", ""]

    # ---- 8. how to read ---------------------------------------------------------------------------------------------
    action = {key: [T.act(cell(r, "Full"), key) - T.act(cell(r, "Full-Q2"), key) for r in ROUNDS] for key in ("median", "mean", "p95", "p99")}
    gaps = [T.gap(cell(r, "Full"), "max") - T.gap(cell(r, "Full-Q2"), "max") for r in ROUNDS]
    long_q, long_qg = ([cell(r, "Full-Q2")[key] for r in ROUNDS] for key in ("kv_gap_over_patience", "kv_gap_over_patience_given_up"))
    long_f, long_fg = ([cell(r, "Full")[key] for r in ROUNDS] for key in ("kv_gap_over_patience", "kv_gap_over_patience_given_up"))
    L += ["8. 读法（跑之前写下）",
          "  - 这是待检验的预期，不是结果；以实测为准。每一拍的决策由那一拍实测的 d 查冻结表做出，检查逐拍按实测重算；实测与预期按窗并排给出。",
          "  - 三个问题，我这样读（接受与否由你定）：",
          "    问题 1「是否仍然有效」  = 每一条序列里 Full − Full-Q2 的「按时五拍且零违约」差，两种口径分别看；三种序列里为正的个数一起报。",
          f"      冻结时间上的预期：完成口径 {rate_c[0]:+.1f}、{rate_c[1]:+.1f}、{rate_c[2]:+.1f} 个百分点，启动口径 {rate_s[0]:+.1f}、{rate_s[1]:+.1f}、{rate_s[2]:+.1f}。",
          "    问题 2「155 ms 能否重复」= 首个动作之差的四个统计量（中位、均值、p95、p99）分开读，各报三条序列里为负（Full 早）的个数；",
          f"      「155 ms 那一类的差」指中位之差到半个周期（{T.HALF_PERIOD:g} ms）以上 — 它只在两个策略的 k 中位相差 1 时出现。",
          "      冻结时间上的预期：" + "；".join(f"{text} {action[key][0]:+.0f} / {action[key][1]:+.0f} / {action[key][2]:+.0f} ms" for text, key in T.ACTION_KEYS)
          + f"；k 中位 {' / '.join(f'{cell(r, 'Full-Q2')['k_median']:g} 对 {cell(r, 'Full')['k_median']:g}' for r in ROUNDS)}（Full-Q2 对 Full）。",
          "      也就是说，模型说：" + "；".join(f"{r} 的中位差 {action['median'][i]:+.0f} ms（k 中位 {cell(r, 'Full-Q2')['k_median']:g} 对 {cell(r, 'Full')['k_median']:g}）" for i, r in enumerate(ROUNDS))
          + f"；均值差 {min(action['mean']):+.0f} … {max(action['mean']):+.0f} ms；p99 上 Full 反而晚 {min(action['p99']):+.0f} … {max(action['p99']):+.0f} ms。",
          f"    问题 3「是否有过长的停滞」= 零违约（联合违约率）之下，每窗的最长 KV 更新间隔、它跨过的刷新、超过 {on.PATIENCE} 拍（{on.PATIENCE * on.PERIODS[0]:g} ms）的间隔数、",
          "      最长连续暂停、被放弃的刷新与它们已算的层数；再看动态配额有没有带来 Full-Q2 没有的停滞：Full 的最长间隔比 Full-Q2 长过一拍（180 ms）的序列数。",
          f"      冻结时间上的预期：最长间隔之差（Full − Full-Q2）{gaps[0]:+.0f} / {gaps[1]:+.0f} / {gaps[2]:+.0f} ms；被放弃 Full-Q2 {given['Full-Q2']} 个、Full {given['Full']} 个；两条策略联合违约都是 0。",
          f"      超过 {on.PATIENCE} 拍的间隔只有两种来处：其间有被放弃的刷新，或后一个刷新自己跑满 15 拍（回路上限）。这一项的个数我不预设方向，两个来处分开数：冻结时间上",
          f"      Full-Q2 {long_q[0]} / {long_q[1]} / {long_q[2]} 个（其中含被放弃的刷新 {long_qg[0]} / {long_qg[1]} / {long_qg[2]}），Full {long_f[0]} / {long_f[1]} / {long_f[2]} 个（{long_fg[0]} / {long_fg[1]} / {long_fg[2]}）—",
          f"      总数上 Full 不少于 Full-Q2 的序列 {sum(x >= y for x, y in zip(long_f, long_q))} / 3；含被放弃刷新的间隔 Full 更少的序列 {sum(x < y for x, y in zip(long_fg, long_qg))} / 3。",
          f"  - 前 {on.WINDOW_S:g} s = 原计划（k = 4）跑完 250 个刷新的时间；一个刷新按它的发布时刻（释放时钟 + t_publish_ms）计入。",
          "  - 两种口径并排报；本批的预期里两个口径不同（有被放弃的刷新）。",
          "  - 首轮对照（第 5 节）：Step 6.5 的 L2 是同一条原始序列上的一窗一格；这一批的三条新序列回答那三个问题在那之上是否成立。",
          "  - 若实测与冻结时间在某条序列上差一个 k 中位（首轮就差过：Full-Q2 板上 8、模型 7），中位数之差会整体跳一拍；均值、p95、p99 不受影响。",
          "  （本文件由 on_freeze.py 生成；冻结后不再改动。）"]
    return "\n".join(L) + "\n"


def main():
    if (HERE / "on_frozen.sha256").exists():
        raise SystemExit("on_frozen.sha256 is already here: the table, the window list, the sequences and the expectations are frozen")
    digest, rows, figures, code, attempts = as_made()
    checks = on_tables.check(on.policy())
    sequences = sequences_as_made()
    when = datetime.now()
    print("the table is what on_tables.py compiles from the frozen copies (and Step 6.5's file); the sequences are what make_sequences.py gives "
          "by Step 6.5's L2 rule; the window list is what make_windows.py and on.expect give; the tree's replay_run.py, online_policy.py and m3.py are driver.sh's pins")
    print(f"the window list: {len([w for w in rows if w['group'] == on.FORMAL])} windows on the board, {len([w for w in rows if w['group'] == on.TEST])} test windows")
    (HERE / "on_expectations.txt").write_text(expectations(digest, rows, figures, checks, sequences, when, code, attempts))
    with open(HERE / "on_frozen.sha256", "w") as f:
        for name in FROZEN:
            f.write(f"{sha256(HERE / name)}  {name}\n")
    meta = {"when": when.strftime("%Y-%m-%d %H:%M:%S"), "step": "6.5.3", "table_sha256": digest, "windows": len([w for w in rows if w["group"] == on.FORMAL]),
            "test_windows": len([w for w in rows if w["group"] == on.TEST]), "refreshes": on.REFRESHES, "lead_in": on.LEAD_IN, "code": code, "attempts": attempts,
            "policies": {label: {"policy": on.POLICIES[label][0], "append": on.POLICIES[label][1]} for label in LABELS},
            "rounds": {r: {"sequence": s, "seed": sequences["files"][s]["seed"], "sha256": sequences["files"][s]["sha256"]} for r, s in zip(ROUNDS, SEQUENCES)},
            "rule": sequences["rule"], "original_checked": sequences["original_checked"],
            "period_ms": 180.0, "expert_gate_ms": list(on.EXPERT_GATE), "margin_ms": 3.0, "capture_quotas": on.quotas(),
            "codex": on_tables.verified_copies(), "check_row_23": "L_total = 18 × completed + Σ (the given-up refreshes' layers) — amendment A1, accepted 2026-12-18",
            "statistics": ["first action: mean, p95, p99", f"refreshes completed in the first {on.WINDOW_S:g} s, and on time within five among them",
                           "longest run of consecutive pauses", "layers computed by the given-up refreshes", "periods under each quota", "the whole k distribution"],
            "smokes": [{"window": w, "refreshes": on.SMOKE_REFRESHES} for w in on.SMOKES]}
    (HERE / "on_frozen.meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1) + "\n")
    print((HERE / "on_frozen.sha256").read_text().rstrip())
    print(f"frozen at {when:%Y-%m-%d %H:%M:%S}: on_expectations.txt, on_frozen.sha256, on_frozen.meta.json")


if __name__ == "__main__":
    main()
