#!/usr/bin/env python3
"""Freezes Step 6.5 for the board (results/20261217-step65-random): the decision table, the four loss sequences with
their record, the window list and the expectations — the user's "四、Step 6.5：验证随机扰动下的调度性能 … 比较以下策略"
of 2026-12-17, with their three choices of that day (L3 at 20 ms a perturbed period, gaps of 2–10 periods, 250
refreshes a window).

    python3 -B on_freeze.py          (in the batch folder, on the Mac; after make_pins.sh)

1. Checks that this batch is made of what it says, and changes nothing it was told not to:
   - the table is what on_tables.py compiles from codex/'s frozen copies (Step 6.2's copies, byte for byte) with
     Step 6.2's compiler, objective, guard profile and margin — only the edge sets (three tables) are this step's;
   - the four sequence files are what make_sequences.py writes from its fixed seed, and on_sequences.json their record;
   - the tree's pi05/replay_run.py and online_policy.py are the versions the tests ran on (md5), m3.py the version
     Step 6.2's drivers pinned, and driver.sh's pins are those (make_pins.sh wrote them);
   - on_windows_frozen.csv is what make_windows.py and on.expect give (nothing edited by hand);
   - Step 6.4's frozen files still carry the hashes of its on_frozen.sha256.
2. Writes on_expectations.txt — the checks on the table, the sequences, the 24 windows with their deterministic
   expectations on the frozen times, the stages on the board, how to read them — and on_frozen.sha256 over the
   frozen files; on_frozen.meta.json says how and when. Once: a frozen file is never re-frozen here.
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
import on_tables                                # noqa: E402

ROOT = HERE.parent.parent
S64 = HERE.parent / "20261217-step64-quota"     # Step 6.4: read, never written (it ran before this batch)
TABLE = "table_P180.json"
FROZEN = (TABLE, "on_windows_frozen.csv", "on_sequences.json", "seq_L0.txt", "seq_L1.txt", "seq_L2.txt", "seq_L3.txt", "on_expectations.txt")
PINS = {"REPLAY_MD5": "replay_run.py", "POLICY_MD5": "online_policy.py", "M3_MD5": "m3.py"}
SMOKES = {"s65-L3-Fixed-r1": "Fixed 在突发序列下：原计划的边照跑、超期照记 — 先验证序列注入本身（各策略里最短的一条路径）",
          "s65-L3-Quota-r1": "Quota：在这套表上与 Fixed 逐拍相同 — 两窗读同一个序列，差值 = 板上漂移的尺度",
          "s65-L2-Layers-r1": "Layers：连续损失下的强制回退（减层，不改配额）",
          "s65-L2-FullQ2-r1": "Full-Q2：固定配额 2 下的减层、串行周期与暂停",
          "s65-L2-Full-r1": "Full：换配额（1/7）、减层与暂停",
          "s65-L1-FullRet-r1": "Full+Return：机会式追加 R2 在轻度波动下"}
PAIRS = (("Full-Q2 − Fixed", "Full-Q2", "Fixed", "减层、串行周期与暂停对原计划"),
         ("Full − Full-Q2", "Full", "Full-Q2", "动态配额的独立价值（你的消融组）"),
         ("Full+Return − Full", "Full+Return", "Full", "机会式追加"),
         ("Layers − Full", "Layers", "Full", "无可发射的边时：强制发射对暂停"),
         ("Quota − Fixed", "Quota", "Fixed", "只换配额不换层数"))


def sha256(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def md5(path):
    return hashlib.md5(pathlib.Path(path).read_bytes()).hexdigest()


def kv(f):
    return f["kv_ready_ms"]["median"] if f["kv_ready_ms"] else float("nan")


def act(f):
    return f["t_action_ms"]["median"] if f["t_action_ms"] else float("nan")


def sequences_as_made():
    """The four sequence files and their record against make_sequences.py; -> on_sequences.json."""
    meta = json.loads((HERE / "on_sequences.json").read_text())
    source = make_sequences
    if (meta["length"], meta["seed"], meta["burst_ms"], meta["gap_min"], meta["gap_max"]) != \
            (source.LENGTH, source.SEED, source.BURST_MS, source.GAP_MIN, source.GAP_MAX):
        raise SystemExit("on_sequences.json's definition is not make_sequences.py's: the record and the script were edited apart")
    if set(meta["files"]) != {f"seq_{env}.txt" for env in source.ENVIRONMENTS}:
        raise SystemExit("on_sequences.json does not record exactly the four environments' files")
    for env, what in source.ENVIRONMENTS.items():
        values = source.make(env)
        path = HERE / f"seq_{env}.txt"
        if path.read_text() != source.text_of(env, what, values):
            raise SystemExit(f"seq_{env}.txt is not what make_sequences.py writes from its seed: not freezing an edited sequence")
        record = source.record_of(env, what, values, sha256(path))
        if meta["files"][path.name] != json.loads(json.dumps(record)):      # as JSON writes it: the run lengths' keys are text there
            raise SystemExit(f"on_sequences.json's record of {path.name} is not the file's")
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
    for line in (S64 / "on_frozen.sha256").read_text().splitlines():
        want, name = line.split()
        if sha256(S64 / name) != want:
            raise SystemExit(f"Step 6.4's {name} no longer carries the hash of its on_frozen.sha256: that batch was edited")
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


def expectations(digest, rows, figures, checks, sequences, when, code):
    """The frozen expectations' text: the table's checks, the sequences, the windows with what they give on the frozen
    times, the stage on the board and how to read it."""
    policy = on.policy()
    table = json.loads((HERE / TABLE).read_text())
    by = {(w["env"], w["label"]): w for w in rows}
    cell = lambda env, label: figures[by[(env, label)]["window"]]  # noqa: E731
    L = [f"Step 6.5 — 跑前预期（冻结 {when:%Y-%m-%d %H:%M}）：随机扰动下的调度性能，四个环境 × 六种策略，24 窗", "=" * 100,
         "配置 = 你的 Step 6.5（2026-12-17）：P = D = 180 ms，X = 0（损失全部来自序列文件），Expert 每周期 10 步，周期安全余量 3 ms，",
         "    五模型 guard；每窗 250 刷新，lead-in 8（你的三个选择：L3 每拍 20 ms、间隙 2–10 拍、250 刷新）。",
         "六个策略：同一原计划（SigLIP+2 | 6 | 6 | 4，2/6）、同一组捕获的图（配额 1、2）、同一性能模型 / 目标函数 / 安全余量；只差表、暂停与追加：",
         "    Fixed        policy fixed     原计划的边，不管 d（不准入时按 plan-over 照跑）",
         "    Quota        policy quota     quota 表：原计划的层边界换配额（1、2、8）；无暂停，无可准入的边时强制发射",
         "    Layers       policy layers    menu 表（层数与配额都变）；无暂停，强制发射",
         "    Full-Q2      policy fixedq   fixedq 表：只在配额 2（与串行一侧）减层 — 串行周期、暂停",
         "    Full         policy full     menu 表：减层、换配额（含 1/7）、暂停",
         "    Full+Return  policy full + --append R2   Full 加机会式追加（Step 6.3 的 R2）",
         "每拍的损失：第 n 次周期释放（从回放开始数，lead-in 的 8 拍在内）后、问策略之前等上序列第 n 行的毫秒数（刷新首拍在快照之后）；",
         "    释放时钟与截止时间不变；策略在该拍的 d 里看到它，不知道后面的拍。同一环境的六窗读同一个文件：第 n 拍对各策略代价相同。",
         f"决策表 {TABLE} sha256 {digest}，由 Step 6.2 的编译器（Codex 的 decisions.compile_table）从 codex/ 的冻结副本编出（与 Step 6.2、",
         f"    6.4 同一组副本）：quota 表 {len(table['allowed']['quota'])} 条边 {sum(len(v) for v in table['tables']['quota'].values())} 行，"
         f"menu 表 {len(table['allowed']['menu'])} 条边 {sum(len(v) for v in table['tables']['menu'].values())} 行，"
         f"fixedq 表 {len(table['allowed']['fixedq'])} 条边 {sum(len(v) for v in table['tables']['fixedq'].values())} 行；"
         f"追加规则 R2 {len(table['append']['R2'])} 个前缀、R3 {len(table['append']['R3'])} 个前缀（本批只用 R2）。",
         "代码：pi05/replay_run.py " + code["replay_run.py"] + "（加 --loss-sequence），pi05/online_policy.py " + code["online_policy.py"]
           + "（Step 6.4 的版本，未改），pi05/m3.py " + code["m3.py"] + "。", ""]

    # ---- 1. the table's checks --------------------------------------------------------------------------------------
    L += ["1. 表的检查（on_tables.check：网格 = (前缀, d)，步长 0.25 ms，d ≤ 40 ms； admitted = origin 为 plan / replan 的发射）"]
    for label, c in checks.items():
        L.append(f"   {label}: {c}")
    L.append("")

    # ---- 2. the sequences -------------------------------------------------------------------------------------------
    L.append("2. 四个序列（每个 4096 拍；种子固定；make_sequences.py 写出，on_sequences.json 记录；哈希见 on_frozen.sha256）")
    for name, r in sequences["files"].items():
        L.append(f"   {name:11s} {r['environment']}（{r['rule']}）：种子 {r['seed']}，sha256 {r['sha256'][:16]}…，均值 {r['mean_ms']:.3f} ms，"
                 f"最大 {r['max_ms']:g} ms，有损失的拍 {100 * r['share_over_zero']:.1f} %，连续段 {r['runs_of_loss']} 段 {r['run_lengths'] or ''}")
    L.append("")

    # ---- 3. the windows ---------------------------------------------------------------------------------------------
    L += ["3. 24 窗与它们在冻结时间上的结果（on.expect：真实循环在虚拟时钟上读冻结表 — 这是待检验的预期，不是结果）",
          "   窗口                   环境 策略          policy/append      序列        k 中位 {分布}            按时四拍 %  按时五拍 %  "
          "首拍Expert违约 %  全部Expert违约 %  联合违约 %  暂停  追加层  未完成  KV就绪 p50/p99    首个动作 p50/p99"]
    for w in rows:
        L.append(f"   {w['window']:22s} {w['env']}  {w['label']:11s} {w['policy']:6s}/{w['append']:4s}  {w['sequence']:11s} {w['k_median']:>4s} {w['k_hist']:<22s} "
                 f"{w['within_four']:>8s} {w['within_five']:>9s} {w['first_expert_late']:>12s} {w['expert_late']:>12s} {w['joint_late']:>8s} "
                 f"{w['pauses']:>5s} {w['appended_layers']:>5s} {w['unfinished']:>5s}  {w['kv_p50']:>8s}/{w['kv_p99']:<8s} {w['action_p50']:>8s}/{w['action_p99']}")
    L.append("")

    # ---- 4. reading the frozen-time figures --------------------------------------------------------------------------
    L.append("4. 五个差（冻结时间上；实测后 on_table.py 给出同一组差）")
    for env in on.ENVIRONMENTS:
        L.append(f"   {env}（{on.ENVIRONMENT_TEXT[env]}）")
        for title, a, b, what in PAIRS:
            fa, fb = cell(env, a), cell(env, b)
            L.append(f"      {title:17s} 按时五拍且零违约 {fa['within_five_rate']:.1f} − {fb['within_five_rate']:.1f} = {fa['within_five_rate'] - fb['within_five_rate']:+.1f} 个百分点；"
                     f"联合违约 {fa['periods']['joint_rate']:.1f} 对 {fb['periods']['joint_rate']:.1f} %；KV 就绪 {kv(fa) - kv(fb):+.2f} ms；"
                     f"首个动作 {act(fa) - act(fb):+.2f} ms；k 中位 {fa['k_median']:g} 对 {fb['k_median']:g} — {what}")
    longest = max(rows, key=lambda w: used_periods(w["window"]))
    L += ["",
          f"   序列每个 {sequences['length']} 拍：冻结时间上最长的一窗 {longest['window']} 用到第 {used_periods(longest['window'])} 拍。", ""]

    # ---- 5. the stages ----------------------------------------------------------------------------------------------
    L += ["5. 上板分两级",
          "   冒烟级（锁频，各 3 个刷新，整份检查读回）— 序列注入第一次在板上运行，六种策略各一窗："]
    for window, what in SMOKES.items():
        L.append(f"     {window:18s} {what}")
    L += ["   正式级：第 3 节的 24 窗，各 250 刷新，lead-in 8，冻结顺序 L0、L1、L2、L3 各环境的六窗（Fixed、Quota、Layers、Full-Q2、Full、Full+Return）相邻运行。", ""]

    # ---- 6. how to read ---------------------------------------------------------------------------------------------
    L += ["6. 读法",
          "  - 这是待检验的预期，不是结果。冻结时间与板上的差别，Step 6.4 的六窗对它们自己的冻结预期给出尺度：E2 里 Full − B 的 KV 就绪差 −123.65 ms",
          "    （预期 −124.71），首个动作差 −180.38 ms（预期 −180.00）；1/7 一侧的 Expert 任务板上 152.65–152.70 ms（冻结 150.87，慢 1.7–1.8 ms）。",
          "    以实测为准 — 每一拍的决策由那一拍实测的 d 查冻结表做出，检查逐拍按实测重算；实测与预期按窗并排给出。",
          "  - 每拍延迟是构造的（释放后 time.sleep）；该拍的 d 含它；按周期释放序号注入 — 暂停的周期、lead-in 的周期也各带自己那一拍的损失；",
          "    一个刷新没跑到的周期不注入（提前完成、被放弃）。同一环境里六窗的第 n 拍是同一个损失，策略之间的比较是配对的。",
          "  - 「按时 N 拍且零违约」= 拍数 ≤ N 且该刷新各拍 Expert 与联合都不超期的刷新占比；Fixed / Quota 保持 4 拍，但以违约计。",
          "    首个动作 = 新 KV 上第一个动作的 Expert 任务完成时刻，由 k 拍完成的刷新在第 k·P 之后的那一拍读决定。",
          f"  - L0 的六窗在冻结时间上逐拍相同（k 4，按时五拍 100 %，KV 就绪 {cell('L0', 'Fixed')['kv_ready_ms']['median']:.2f} ms）；每个环境里 Quota 与 Fixed 也相同",
          "    （原计划的层边界上没有别的配额被准入或强制选中）：它们在板上的差 = 板上漂移的尺度，读其它差之前先看它们。",
          "  - 冻结时间上 Full-Q2 / Full / Full+Return 在三个有损失的环境里都不超期（联合违约 0 %），Fixed / Quota / Layers 有超期；代价是 KV 更晚、",
          "    首个动作更晚。三个指标（按时率、KV 就绪、首个动作）要一起读：单看任何一个都会把一种策略说成全好或全坏。",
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
    print("the table is what on_tables.py compiles from the frozen copies; the sequences are what make_sequences.py writes; "
          "the window list is what make_windows.py and on.expect give; the tree's replay_run.py, online_policy.py and m3.py are driver.sh's pins")
    print(f"the window list: {len(rows)} windows")
    (HERE / "on_expectations.txt").write_text(expectations(digest, rows, figures, checks, sequences, when, code))
    with open(HERE / "on_frozen.sha256", "w") as f:
        for name in FROZEN:
            f.write(f"{sha256(HERE / name)}  {name}\n")
    meta = {"when": when.strftime("%Y-%m-%d %H:%M:%S"), "step": "6.5", "table_sha256": digest, "windows": len(rows),
            "refreshes": on.REFRESHES, "lead_in": on.LEAD_IN, "code": code,
            "policies": {label: {"policy": p, "append": a} for label, (p, a) in on.POLICIES.items()},
            "environments": {env: on.ENVIRONMENT_TEXT[env] for env in on.ENVIRONMENTS},
            "sequences": {name: {k: r[k] for k in ("environment", "rule", "seed", "sha256", "periods", "mean_ms", "max_ms", "share_over_zero")}
                          for name, r in sequences["files"].items()},
            "period_ms": 180.0, "expert_gate_ms": list(on.EXPERT_GATE), "margin_ms": 3.0, "capture_quotas": on.quotas(),
            "codex": on_tables.verified_copies(),
            "smokes": [{"window": w, "refreshes": on.SMOKE_REFRESHES} for w in on.SMOKES]}
    (HERE / "on_frozen.meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1) + "\n")
    print((HERE / "on_frozen.sha256").read_text().rstrip())
    print(f"frozen at {when:%Y-%m-%d %H:%M:%S}: on_expectations.txt, on_frozen.sha256, on_frozen.meta.json")


if __name__ == "__main__":
    main()
