#!/usr/bin/env python3
"""Freezes Step 6.5.2 for the board (results/20261218-step652-l3): the decision table, the four rounds' loss sequences
with their record, the window list and the expectations — the user's "Step 6.5.2：关键实验重复验证 … 只重复真正决定
论文结论的条件。第一优先级：L3 动态配额独立收益 … R2 原始序列 Full-Q2、Full 250；R3 新种子1 …；R4 新种子2 …；
R5 新种子3 … 共 8 个窗口 … 所有参数保持不变，两个策略交替运行" of 2026-12-18, after their Step 6.5.1 of the same day
(acceptance of amendment A1; the checker's row of every refresh's work carrying the layers a given-up refresh advanced).

    python3 -B on_freeze.py          (in the batch folder, on the Mac; after make_pins.sh)

1. Checks that this batch is made of what it says, and changes nothing it was told not to:
   - the table is what on_tables.py compiles from codex/'s frozen copies (Step 6.2's copies, byte for byte) with
     Step 6.2's compiler, objective, guard profile and margin — the same table as Step 6.5's, byte for byte;
   - R2's sequence file is Step 6.5's original (its sha256 as that batch froze it; what its rule gives for its seed),
     R3–R5 what make_sequences.py writes from their fixed seeds, the test sequences as defined, on_sequences.json their record;
   - the tree's pi05/replay_run.py and online_policy.py are the versions the tests ran on (md5), m3.py the version
     Step 6.2's drivers pinned, and driver.sh's pins are those (make_pins.sh wrote them);
   - on_windows_frozen.csv is what make_windows.py and on.expect give (nothing edited by hand);
   - Step 6.4's and Step 6.5's frozen files still carry the hashes of their on_frozen.sha256.
2. Writes on_expectations.txt — the checks on the table, the sequences, the 8 windows with their deterministic
   expectations on the frozen times, the rounds' differences, the stages on the board, how to read them — and
   on_frozen.sha256 over the frozen files; on_frozen.meta.json says how and when. Once: a frozen file is never
   re-frozen here.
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
S65 = HERE.parent / "20261217-step65-random"    # Step 6.5: read, never written (its seq_L3.txt is R2's, its two L3 windows R2's comparison)
TABLE = "table_P180.json"
SEQUENCES = ("seq_L3.txt", "seq_R3.txt", "seq_R4.txt", "seq_R5.txt")
TESTS = ("seq_T1.txt", "seq_T2.txt", "seq_T3.txt")
FROZEN = (TABLE, "on_windows_frozen.csv", "on_sequences.json", *SEQUENCES, *TESTS, "on_expectations.txt")
PINS = {"REPLAY_MD5": "replay_run.py", "POLICY_MD5": "online_policy.py", "M3_MD5": "m3.py"}
SMOKES = {"s652-R2-FullQ2": "Full-Q2 在 Step 6.5 的原始序列下（同一文件第一次在这个批次文件夹里运行）：减层、串行周期与暂停",
          "s652-R3-Full": "Full 在新种子 1 的序列下：换配额（1/7）、减层与暂停",
          "s652-R4-FullQ2": "Full-Q2 在新种子 2 的序列下",
          "s652-R5-Full": "Full 在新种子 3 的序列下"}


def sha256(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def md5(path):
    return hashlib.md5(pathlib.Path(path).read_bytes()).hexdigest()


def kv(f):
    return f["kv_ready_ms"]["median"] if f["kv_ready_ms"] else float("nan")


def act(f):
    return f["t_action_ms"]["median"] if f["t_action_ms"] else float("nan")


def gap(f):
    return f["kv_gap_ms"]["max"] if f["kv_gap_ms"] else float("nan")


def sequences_as_made():
    """The sequence files and their record against make_sequences.py; -> on_sequences.json."""
    meta = json.loads((HERE / "on_sequences.json").read_text())
    source = make_sequences
    if (meta["length"], meta["burst_ms"], meta["gap_min"], meta["gap_max"]) != (source.LENGTH, source.BURST_MS, source.GAP_MIN, source.GAP_MAX) \
            or meta["rule"] != source.RULE:
        raise SystemExit("on_sequences.json's definition is not make_sequences.py's: the record and the script were edited apart")
    if set(meta["files"]) != set(SEQUENCES) | set(TESTS):
        raise SystemExit("on_sequences.json does not record exactly the batch's seven sequence files")
    for name in list(source.ROUNDS) + list(source.TESTS):
        values = source.make(name)
        filename = source.ROUNDS[name][0] if name in source.ROUNDS else source.TESTS[name][0]
        path = HERE / filename
        if [float(l.split("#", 1)[0]) for l in path.read_text().splitlines() if l.split("#", 1)[0].strip()] != values:
            raise SystemExit(f"{filename} is not what make_sequences.py gives: not freezing an edited sequence")
        record = source.record_of(name, meta["files"][filename]["rule"], values, sha256(path))
        if {k: v for k, v in meta["files"][filename].items() if k != "run_lengths"} != json.loads(json.dumps({k: v for k, v in record.items() if k != "run_lengths"})):
            raise SystemExit(f"on_sequences.json's record of {filename} is not the file's")
    if sha256(HERE / source.ORIGINAL) != source.ORIGINAL_SHA256:
        raise SystemExit("seq_L3.txt is not Step 6.5's original sequence: not freezing it as R2's")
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
    if (S65 / TABLE).exists() and (S65 / TABLE).read_bytes() != (HERE / TABLE).read_bytes():
        raise SystemExit("the table is not Step 6.5's file: the user's condition is that all parameters stay unchanged")
    for older in (S64, S65):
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
    if code["m3.py"] != "395729d5b59725296b35a0b76dcf85e0":
        raise SystemExit("pi05/m3.py is not the version Step 6.2's drivers pinned: this batch reads its fixed conditions through it")
    rows, figures = windows_as_made()
    return sha256(HERE / TABLE), rows, figures, code


def r1_figures():
    """Step 6.5's windows over the sequence of R2, as on_table reads them ({} where that folder is not beside)."""
    try:
        return on_table.r1_figures()
    except (OSError, KeyError, ValueError):
        return {}


def r1_text():
    r1 = r1_figures()
    if not r1:
        return "（Step 6.5 的文件夹不在旁边）"
    return "；".join(f"{label} 按时五拍 {f['within_five_rate']:.1f} %、KV 就绪 {kv(f):.2f} ms、首个动作 {act(f):.2f} ms"
                   for label, f in r1.items() if label in on.LABELS) + "。"


def drift_text():
    r1 = r1_figures()
    if "Quota" not in r1 or "Fixed" not in r1:
        return "（读不到 Step 6.5 的 Fixed / Quota 两窗）"
    a, b = r1["Quota"], r1["Fixed"]
    return (f"{a['within_five_rate'] - b['within_five_rate']:+.1f} 个百分点，KV 就绪 {kv(a) - kv(b):+.2f} ms，首个动作 {act(a) - act(b):+.2f} ms，"
            f"超期周期 {a['periods']['joint_rate'] - b['periods']['joint_rate']:+.1f} 个百分点 — 一个差要大过它才算策略的差别。")


def expectations(digest, rows, figures, checks, sequences, when, code):
    """The frozen expectations' text: the table's checks, the sequences, the windows with what they give on the frozen
    times, each round's difference, the check's corrected row, the stage on the board and how to read it."""
    table = json.loads((HERE / TABLE).read_text())
    board = [w for w in rows if w["group"] == on.FORMAL]
    by = {(w["round"], w["label"]): w for w in rows}
    cell = lambda r, label: figures[by[(r, label)]["window"]]  # noqa: E731
    L = [f"Step 6.5.2 — 跑前预期（冻结 {when:%Y-%m-%d %H:%M}）：L3 下动态配额独立收益的重复验证 — Full-Q2 与 Full，四轮，8 窗", "=" * 100,
         "你的指示（2026-12-18）：\"不建议把全部 24 个窗口重新跑三遍。只重复真正决定论文结论的条件。第一优先级：L3 动态配额独立收益 …",
         "    原始序列的重复用于排除板端状态漂移，新序列用于验证泛化能力。所有参数保持不变，两个策略交替运行\"",
         "配置 = Step 6.5 的，一项未改：P = D = 180 ms，X = 0（损失全部来自序列文件），Expert 每周期 10 步，周期安全余量 3 ms，",
         "    五模型 guard；每窗 250 刷新，lead-in 8；同一决策表、同一组捕获的图（配额 1、2）。",
         "两个策略（只差表）：",
         "    Full-Q2      policy fixedq   fixedq 表：只在配额 2（与串行一侧）减层 — 串行周期、暂停",
         "    Full         policy full     menu 表：减层、换配额（含 1/7）、暂停",
         "四轮与序列（每轮一个文件，该轮的两个窗读同一个；按周期释放序号逐拍注入）：",
         "    R2  seq_L3.txt  Step 6.5 的原始序列，原样（种子 20261220）— 同一个序列隔一天再跑：排除板端状态的漂移",
         "    R3  seq_R3.txt  同一规则的新序列，种子 20261221      规则：连续 2–4 拍各 20 ms（三种长度等可能），间隙 2–10 拍（等可能），",
         "    R4  seq_R4.txt  同一规则的新序列，种子 20261222      第一段是间隙 — Step 6.5 的 L3，你的两个选择（20 ms、2–10 拍）",
         "    R5  seq_R5.txt  同一规则的新序列，种子 20261223",
         "顺序（驱动按它跑）：R2 Full-Q2、Full；R3 Full、Full-Q2；R4 Full-Q2、Full；R5 Full、Full-Q2 — 两个策略交替，",
         "    相邻两轮互换先后：板上若有随时间的单向漂移，不会整个落在某一个策略的一侧。",
         f"决策表 {TABLE} sha256 {digest}（与 Step 6.5 冻结的同一个文件），由 Step 6.2 的编译器（Codex 的 decisions.compile_table）从 codex/ 的冻结副本编出："
         f"quota 表 {len(table['allowed']['quota'])} 条边，menu 表 {len(table['allowed']['menu'])} 条，fixedq 表 {len(table['allowed']['fixedq'])} 条。",
         "代码：pi05/replay_run.py " + code["replay_run.py"] + "，pi05/online_policy.py " + code["online_policy.py"] + "，pi05/m3.py " + code["m3.py"]
           + " — 都是 Step 6.5 的版本，未改。", ""]

    # ---- 1. the table's checks --------------------------------------------------------------------------------------
    L += ["1. 表的检查（on_tables.check：网格 = (前缀, d)，步长 0.25 ms，d ≤ 40 ms；admitted = origin 为 plan / replan 的发射）"]
    for label, c in checks.items():
        L.append(f"   {label}: {c}")
    L.append("")

    # ---- 2. the sequences -------------------------------------------------------------------------------------------
    L.append("2. 序列（每轮一个文件，各 4096 拍；种子固定；make_sequences.py 写出，on_sequences.json 记录；哈希见 on_frozen.sha256）")
    for filename in SEQUENCES:
        r = sequences["files"][filename]
        L.append(f"   {filename:11s} {r['round_or_test']}（{r['rule']}）：种子 {r['seed']}，sha256 {r['sha256'][:16]}…，均值 {r['mean_ms']:.3f} ms，"
                 f"有损失的拍 {100 * r['share_over_zero']:.1f} %，连续段 {r['runs_of_loss']} 段 {r['run_lengths']}")
    for filename in TESTS:
        r = sequences["files"][filename]
        L.append(f"   {filename:11s} {r['round_or_test']}（{r['rule']}）：sha256 {r['sha256'][:16]}…，{r['periods']} 项，{r['runs_of_loss']} 段 {r['run_lengths']} — 只给测试窗，不上板")
    L.append("")

    # ---- 3. the windows ---------------------------------------------------------------------------------------------
    L += ["3. 八窗与它们在冻结时间上的结果（on.expect：真实循环在虚拟时钟上读冻结表 — 这是待检验的预期，不是结果）",
          "   窗口                   轮 策略       policy/append  序列         启动/完成/放弃  k 中位 {分布}            按时四拍 %  按时五拍 %  超期 %  暂停  KV 就绪 p50/p99   首个动作 p50/p99  KV 间隔 中位/最大   有效刷新 /s"]
    for w in board:
        L.append(f"   {w['window']:22s} {w['round']} {w['label']:8s} {w['policy']:6s}/{w['append']:4s} {w['sequence']:11s} "
                 f"250/{250 - int(w['unfinished'])}/{w['unfinished']}      {w['k_median']:>4s} {w['k_hist']:<24s} "
                 f"{w['within_four']:>8s} {w['within_five']:>9s} {w['joint_late']:>8s} {w['pauses']:>5s}  {w['kv_p50']:>8s}/{w['kv_p99']:<8s} {w['action_p50']:>8s}/{w['action_p99']:<8s} "
                 f"{w['kv_gap_median']:>7s}/{w['kv_gap_max']:<8s} {w['effective_per_s']}")
    L.append("   “启动/完成/放弃”一栏的放弃数：冻结时间上四轮的两个策略都没有被放弃的刷新 — 所以启动口径与完成口径在预期上相同。")
    L.append("")

    # ---- 4. each round's difference on the frozen times --------------------------------------------------------------
    L.append("4. 每轮的差 Full − Full-Q2（冻结时间上；实测后 on_table.py 给出同一组差）")
    for r in on.ROUNDS:
        a, b = cell(r, "Full"), cell(r, "Full-Q2")
        L.append(f"   {r}（{on.ROUND_TEXT[r]}）")
        L.append(f"      按时五拍且零违约 {a['within_five_rate']:.1f} − {b['within_five_rate']:.1f} = {a['within_five_rate'] - b['within_five_rate']:+.1f} 个百分点"
                 f"（启动口径 {a['within_five_of_started'] - b['within_five_of_started']:+.1f}）；按时四拍 {a['within_four_rate'] - b['within_four_rate']:+.1f}；"
                 f"联合违约 {a['periods']['joint_rate']:.1f} 对 {b['periods']['joint_rate']:.1f} %")
        L.append(f"      KV 就绪 {kv(a) - kv(b):+.2f} ms；首个动作 {act(a) - act(b):+.2f} ms；KV 更新间隔 最大 {gap(a) - gap(b):+.2f} ms"
                 f"（中位 {a['kv_gap_ms']['median'] - b['kv_gap_ms']['median']:+.2f}）；有效刷新 {a['effective_per_s'] - b['effective_per_s']:+.3f} /s，"
                 f"按时刷新 {a['ontime_per_s'] - b['ontime_per_s']:+.3f} /s；k 中位 {a['k_median']:g} 对 {b['k_median']:g}")
    rates = [cell(r, "Full")["within_five_rate"] - cell(r, "Full-Q2")["within_five_rate"] for r in on.ROUNDS]
    L += ["", f"   四轮的按时五拍差：均值 {sum(rates) / 4:+.1f}，最小 {min(rates):+.1f}，最大 {max(rates):+.1f} 个百分点 — 三条新序列上的差（{rates[1]:+.1f}、{rates[2]:+.1f}、{rates[3]:+.1f}）",
          "   与原始序列上的（" + f"{rates[0]:+.1f}" + "）同一方向、同一量级：这是“泛化”在冻结时间上的预期。", ""]
    longest = max(board, key=lambda w: used_periods(w["window"]))
    L += [f"   序列每个 {sequences['length']} 拍：冻结时间上最长的一窗 {longest['window']} 用到第 {used_periods(longest['window'])} 拍。", ""]

    # ---- 5. the check's corrected row ---------------------------------------------------------------------------------
    L += ["5. 检查器（Step 6.5.1，你的第 1、2 条）",
          "   第 23 行「每次刷新的工作量」按修正 A1 判三条：摘要的 layers_completed = 计费周期行的层数之和；每个刷新自己的周期行层数之和 = 它的刷新行",
          "   （完成的 18；被放弃的 = 它推进的层数，含追加的层，少于 18）；L_total = 18 × N_completed + Σ L_unfinished。Step 6.5 冻结的那一行把第三条",
          "   写成 18 × N_completed，在被放弃的刷新上必然不成立 — 那一批的三个暂停型窗因此被拒。其余 35 行的判定未改",
          "   （“跑前预期”一行多显示两种口径与两个新指标）。",
          "   三个测试窗（不上板；它们的桩 = 真实循环在表的时间上跑它们的序列）让这一行有了每一种结局的样本：",
          "     t652-abandon          第 1 个计费刷新推进 2 层（SigLIP+2）后连暂停 14 拍被放弃：L_total = 18 × 249 + 2",
          "     t652-abandon-append   （Full + 追加 R2）SigLIP+2、3 层 @1/7（其中 1 层是追加的）后连暂停 13 拍被放弃：18 × 249 + 5",
          "     t652-abandon-none     从第 1 拍起连暂停 15 拍被放弃，没有推进：18 × 249 + 0",
          "   test_on.py 对它们的桩跑整份检查（都通过；按 Step 6.5 的那一条，前两个会被拒），再对层数的六种错各判一次：被放弃的刷新记多一层、",
          "   记成 18 层、漏掉追加的层、完成的刷新记了丢弃的层、一个周期多记一层（摘要随它变）、摘要的 layers_completed 多 1 — 每一种都被第 23 行拒绝。",
          "   两种口径（全部启动刷新 / 仅完成刷新）与两个新指标（最大 KV 更新间隔、单位时间有效刷新）进了 on.py 的数字与 on_table.py 的表（你的第 4、5 条）。", ""]

    # ---- 6. the stages ----------------------------------------------------------------------------------------------
    L += ["6. 上板分两级",
          "   冒烟级（锁频，各 3 个刷新，整份检查读回）— 每个序列文件各一次、每个策略各两次："]
    for window, what in SMOKES.items():
        L.append(f"     {window:16s} {what}")
    L += ["   正式级：第 3 节的 8 窗，各 250 刷新，lead-in 8，按上面的顺序。", ""]

    # ---- 7. how to read ---------------------------------------------------------------------------------------------
    L += ["7. 读法（跑之前写下）",
          "  - 这是待检验的预期，不是结果；以实测为准。每一拍的决策由那一拍实测的 d 查冻结表做出，检查逐拍按实测重算；实测与预期按窗并排给出。",
          "  - R2 的两窗与 Step 6.5 的两窗（s65-L3-FullQ2-r1、s65-L3-Full-r1，2026-12-17 21:18–21:31）是同一个序列、同一套参数，隔一天：",
          "    R2 − R1 是板上漂移的尺度。R1 的实测（2026-12-17）：" + r1_text(),
          "    Step 6.5 在同一条路径上量到的漂移（Quota − Fixed，L3）：按时五拍 " + drift_text(),
          "  - 一个差算“复现”，我按这三条读（接受与否由你定）：(a) 每一轮里 Full − Full-Q2 的按时五拍差为正，两种口径同号；",
          "    (b) 首个动作早一个 Expert 周期（约 −180 ms）；(c) 两个策略的联合违约都是 0（暂停型策略不以超期换按时）。",
          "    幅度：四轮的均值与最小、最大一起报；三条新序列上的差若落在原始序列的差的附近（冻结时间上 " + f"{min(rates[1:]):.1f}–{max(rates[1:]):.1f}" +
          "    对 " + f"{rates[0]:.1f}" + " 个百分点），泛化成立。",
          "  - 按时四拍口径（k ≤ 4）下冻结时间上的差并不都为正：R2 +0.4、R3 −3.6、R4 −1.6、R5 +1.2 个百分点 — Full 的 4 拍刷新在新序列上少几个；",
          "    这一口径一并报，不挑口径。",
          "  - KV 就绪的中位数由 k 的中位数定（(k − 1) × 180 + 一拍的尾），所以它的差是量化的（约 −125 或 −180 ms）；单个刷新的差别看 p99 与 KV 更新间隔。",
          "  - 两个口径在本批应当相同（预期没有被放弃的刷新）；若实测出现被放弃的刷新，两个口径并排报，按 A1 的第 23 行读。",
          "  （本文件由 on_freeze.py 生成；冻结后不再改动。）"]
    return "\n".join(L) + "\n"


def used_periods(window):
    """How many period releases the window uses on the frozen times (its last period's release number + 1)."""
    periods, lead, _refresh, _unfinished = on.simulate(window)
    return max(on.index_of(r, on.LEAD_IN) for r in periods + lead if r["tick"] != "") + 1


def main():
    if (HERE / "on_frozen.sha256").exists():
        raise SystemExit("on_frozen.sha256 is already here: the table, the window list, the sequences and the expectations are frozen")
    digest, rows, figures, code = as_made()
    checks = on_tables.check(on.policy())
    sequences = sequences_as_made()
    when = datetime.now()
    print("the table is what on_tables.py compiles from the frozen copies (and Step 6.5's file); the sequences are what make_sequences.py gives "
          "(R2's = Step 6.5's original); the window list is what make_windows.py and on.expect give; the tree's replay_run.py, online_policy.py and m3.py are driver.sh's pins")
    print(f"the window list: {len([w for w in rows if w['group'] == on.FORMAL])} windows on the board, {len([w for w in rows if w['group'] == on.TEST])} test windows")
    (HERE / "on_expectations.txt").write_text(expectations(digest, rows, figures, checks, sequences, when, code))
    with open(HERE / "on_frozen.sha256", "w") as f:
        for name in FROZEN:
            f.write(f"{sha256(HERE / name)}  {name}\n")
    meta = {"when": when.strftime("%Y-%m-%d %H:%M:%S"), "step": "6.5.2", "table_sha256": digest, "windows": len([w for w in rows if w["group"] == on.FORMAL]),
            "test_windows": len([w for w in rows if w["group"] == on.TEST]), "refreshes": on.REFRESHES, "lead_in": on.LEAD_IN, "code": code,
            "policies": {label: {"policy": on.POLICIES[label][0], "append": on.POLICIES[label][1]} for label in on.LABELS},
            "rounds": {r: {"sequence": s, "seed": sequences["files"][s]["seed"], "sha256": sequences["files"][s]["sha256"]} for r, s in zip(on.ROUNDS, SEQUENCES)},
            "original_of": "results/20261217-step65-random seq_L3.txt, sha256 " + make_sequences.ORIGINAL_SHA256,
            "period_ms": 180.0, "expert_gate_ms": list(on.EXPERT_GATE), "margin_ms": 3.0, "capture_quotas": on.quotas(),
            "codex": on_tables.verified_copies(), "check_row_23": "L_total = 18 × completed + Σ (the given-up refreshes' layers) — amendment A1, accepted 2026-12-18",
            "smokes": [{"window": w, "refreshes": on.SMOKE_REFRESHES} for w in on.SMOKES]}
    (HERE / "on_frozen.meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1) + "\n")
    print((HERE / "on_frozen.sha256").read_text().rstrip())
    print(f"frozen at {when:%Y-%m-%d %H:%M:%S}: on_expectations.txt, on_frozen.sha256, on_frozen.meta.json")


if __name__ == "__main__":
    main()
