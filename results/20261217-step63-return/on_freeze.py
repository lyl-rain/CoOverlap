#!/usr/bin/env python3
"""Freezes Step 6.3 for the board (results/20261217-step63-return): the three decision tables, the window list and the
expectations — after the user's approval in principle of 2026-12-16 ("原则批准6.3，排在6.2第二轮之后。先修复追加块
检查器，完成端到端假GPU测试，再做板端追加冒烟和实际追加开销测量。正式配置建议共6窗：190 ms，X=0，R0/R2/R3。
200 ms，X=0，R0/R2/静态三拍k3_D。静态三拍为SigLIP+2|8|8，配额2/3/3。统一执行粒度，使用同预算优化静态方案做
对照。6.3正式上板前先汇报修改后的配置及冒烟结果。暂不修改性能模型、调度目标函数和安全余量。").

    python3 -B on_freeze.py          (in the batch folder, on the Mac)

1. Checks that this batch changes nothing it was told not to, and is made of what it says:
   - the three tables are what make_tables.py compiles by Step 6.2's compiler (on_tables.py: round 1's file, byte for
     byte) from codex/'s frozen copies with the period replaced — the guard profile (the five fits' maximum), δ = 3 ms,
     D = P and the objective as in Step 6.2; only the period, the capture menu and (in one table) the plan differ;
   - round 2's frozen files (the batch that runs before this one) still carry the hashes of its on_frozen.sha256;
   - the tree's pi05/replay_run.py is the version whose append path the fake-GPU tests ran on (md5), and
     online_policy.py and m3.py are the versions Step 6.2's drivers pinned;
   - on_windows_frozen.csv is what make_windows.py writes (nothing edited by hand).
2. Writes on_expectations.txt — the rules, the six windows with their deterministic expectations, the append's
   thresholds and slacks on the frozen times, what the comparisons answer, the smoke stage — and on_frozen.sha256 over
   the five files; on_frozen.meta.json says how and when. Once: a frozen file is never re-frozen here.
"""
import csv
import hashlib
import json
import pathlib
import sys
from datetime import datetime

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_tables  # noqa: E402
import make_windows  # noqa: E402
import on  # noqa: E402
import online_policy  # noqa: E402

ROOT = HERE.parent.parent
R2 = HERE.parent / "20261217-step62-r2"            # round 2: read, never written
CODE = {"replay_run.py": "c1df2ff276f184f99178c50d9b4a0659", "online_policy.py": "5c9962b21f08a0c3db09095ab350a28b",
        "m3.py": "395729d5b59725296b35a0b76dcf85e0"}   # replay_run.py: the append's cost recorded (Step 6.3); the others: Step 6.2's pins
SAME = {"on_tables.py": "ebce7c25616072954ad8fed099585cf4"}     # byte for byte round 1's and round 2's compiler
TABLES = ("table_P190.json", "table_P200.json", "table_P200_k3D.json")
FROZEN = TABLES + ("on_windows_frozen.csv", "on_expectations.txt")
MODE_CN = {"R0": "R0 不归还", "R2": "R2 能放就放", "R3": "R3 缩短才放", "k3D": "静态三拍 k3_D"}
SMOKES = (("s63-R0-P190-r1", 2, "原计划在 190 ms 的第一个板窗：对 Step 6.1 同预算 k4_ref 的可比性"),
          ("s63-k3D-P200-r1", 2, "静态三拍：配额 3 的图第一次在板上捕获（3/5 的 Expert 任务、q3 的见证）"),
          ("s63-R2-P200-r1", 2, "追加第一次上板：两拍追加（2 层、1 层），k = 3"))
OVERHEAD = (("s63-R2-P190-r1", 40, "每刷新三次追加、每次 1 层：120 个追加周期"),
            ("s63-R2-P200-r1", 24, "每刷新两次追加（2 层、1 层）：48 个追加周期 — 开销是否随追加层数变"))


def sha256(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def md5(path):
    return hashlib.md5(pathlib.Path(path).read_bytes()).hexdigest()


def as_made():
    """What this batch is made of, checked; -> (the tables' sha256, the window rows)."""
    built = make_tables.tables()
    digests = {}
    for name in TABLES:
        path = HERE / name
        if json.loads(path.read_text()) != built[name]:
            raise SystemExit(f"{name} is not what make_tables.py compiles: not freezing an edited table")
        digests[name] = sha256(path)
    if (R2 / "on_frozen.sha256").exists():
        for line in (R2 / "on_frozen.sha256").read_text().splitlines():
            want, name = line.split()
            if sha256(R2 / name) != want:
                raise SystemExit(f"round 2's {name} no longer carries the hash of its on_frozen.sha256: round 2 was edited")
    for name, want in CODE.items():
        got = md5(ROOT / "pi05" / name)
        if got != want:
            raise SystemExit(f"the tree's pi05/{name} is md5 {got}, not {want}: this batch would not run the code its tests ran on")
    if md5(HERE / "on_tables.py") != SAME["on_tables.py"]:
        raise SystemExit("on_tables.py is not Step 6.2's compiler (round 1's file): not freezing")
    rows = make_windows.windows()
    with open(HERE / "on_windows_frozen.csv") as f:
        listed = list(csv.DictReader(f))
    if [{k: str(v) for k, v in r.items()} for r in rows] != listed:
        raise SystemExit("on_windows_frozen.csv is not what make_windows.py writes: not freezing an edited list")
    return digests, rows


def threshold(one, mode, prefix, count, overhead):
    """The latest both-done time (ms since the release) at which the rule still appends `count` layers after the edge
    that ends at `prefix` — for R2 (as many as fit) by the rule's own tail; None where the rule has no such count."""
    rules = one.append_rules[mode][str(prefix)]
    tail = next((float(t) for n, t in rules if int(n) == count), None)
    if tail is None:
        return None
    at = one.append(mode, prefix, 0.0, overhead)
    low, high = 0.0, one.period
    if one.append(mode, prefix, high, overhead) == count:      # the rule does not fall below this count in the period
        return high
    while high - low > 1e-4:
        mid = (low + high) / 2
        low, high = (mid, high) if one.append(mode, prefix, mid, overhead) >= count else (low, mid)
    return low


def expectations(digests, rows, when):
    """The frozen expectations' text."""
    policies = {name: online_policy.Policy(HERE / name) for name in TABLES}
    h = float(rows[0]["overhead"])
    L = [f"Step 6.3 — 跑前预期（冻结 {when:%Y-%m-%d %H:%M}）：机会式资源归还 R0 / R2 / R3 与同预算静态三拍，6 窗", "=" * 100,
         "配置 = 你的建议（2026-12-16）：190 ms，X = 0，R0 / R2 / R3；200 ms，X = 0，R0 / R2 / 静态三拍 k3_D（SigLIP+2 | 8 | 8，配额 2/3/3）；",
         "统一执行粒度（单层子块 19 个，SM mask），同预算优化静态方案做对照。不改性能模型、调度目标函数与安全余量（δ = 3 ms，guard = 五个模型的最大值）。",
         "决策表由 Step 6.2 的编译器（on_tables.py，第一轮的文件）从 Codex 冻结的调度器编出，只换了周期（P = D）、捕获菜单（1、2、3）和一张表的原计划："]
    for name in TABLES:
        one = policies[name]
        L.append(f"  {name}  sha256 {digests[name]}")
        L.append(f"      P = D = {one.period:g} ms，δ = {one.margin:g} ms，原计划 "
                 + " | ".join(f"{one.edges[one.plan[p]].label} @{one.edges[one.plan[p]].q}/{8 - one.edges[one.plan[p]].q}" for p in sorted(one.plan))
                 + "；" + (one.table.get("note") or ""))
    L += ["",
          "1. 三条归还规则（都在一拍内、双方都完成之后决定；追加的层 = 刷新里紧接着的子块，全 GPU、不分区，在本拍的 VLM 流上接着跑）",
          "   R0  不归还：原计划的四拍（SigLIP+2 | 6 | 6 | 4，VLM 2/6），刷新末拍的发布时刻 = KV 完成事件。",
          "   R2  能放就放：双方完成时刻 both 之后，在 h + tail(n) + δ 放得进本周期的最大的 n 层（tail(n) = n 个单层图在全 GPU 上的时间，冻结表）；",
          "       问的时机 = 每个共跑周期（刷新末拍与串行边不问）；n 由实测的 both 决定，不是由表上的时间决定。",
          "   R3  缩短才放：只追加能让余下刷新少一拍的层数（冻结表的 bonus 顺序里第一个放得进的），放不进就不追加。",
          f"   h（追加自身的开销：规则 + 发射 + 通知）在决策里取 {h:g} ms；板上的实测（append_gap_ms / append_host_ms）由冒烟级测出，正式级前汇报。",
          "",
          "2. 六个窗口与冻结时间上的确定性轨迹（on.simulate：稳态的一次刷新；路径里的 [+n] = 那一拍追加的层数）",
          "   序 窗口                 P    规则  策略   路径                                  k  追加/刷新  KV就绪   首个动作  超期E/J  表"]
    for r in rows:
        L.append(f"  {int(r['order']):2d} {r['window']:20s} {r['budget_ms']:>4s}  {r['mode']:4s}  {r['policy']:6s} {r['path']:38s} {r['k_expected']}     "
                 f"{int(r['appended_per_refresh']):>3d}      {float(r['kv_ready_ms']):7.2f}  {float(r['first_action_ms']):8.2f}    "
                 f"{r['expert_late_per_refresh']}/{r['joint_late_per_refresh']}     {r['table']}")
    L += ["  （KV 就绪 = t_publish：刷新末拍的发布时刻，自释放起；首个动作 = 新 KV 上第一个动作的 Expert 任务完成；E / J = Expert 响应 / 联合响应超期的拍数。）",
          "",
          "3. 各比较回答什么（按冻结表的预期）",
          "  - 190 ms，R2 − R0：同一预算、同一原计划下，归还把 KV 完成事件提前多少 — 预期 −27.65 ms（681.18 → 653.53），k 仍是 4，首个动作的时间不变",
          "    （动作在第 5 拍读新 KV，追加不改变它在哪一拍就绪）。",
          "  - 200 ms，R2 − R0：预期刷新从 4 拍缩到 3 拍，KV 就绪 −144.71 ms（711.18 → 566.47），首个动作 −200 ms（974.49 → 774.49，早一个周期）。",
          "  - 200 ms，R2 对静态三拍 k3_D：同预算的动态归还对离线优化好的静态方案 — 预期首个动作相同（都在第 4 拍），KV 就绪 R2 晚 11.25 ms",
          "    （566.47 对 555.22：静态方案把 18 层均成 8 | 8，末拍发布 155.2）。静态三拍的 8 层拍在 3/5 配额下 188.8 ms，余量约 11 ms。",
          "  - 200 ms，R2 的路径：第 1 拍追加 2 层后前缀是 5，重规划取 7@3（VLM 3 个 TPC、Expert 5 个）；它再追加 1 层后余下 6 层按冻结的目标函数取 6@2",
          "    （Expert 171.2 / 联合 171.9，发布 166.5），而不追加时余下 7 层取 7@3（发布 135.9）— 第 2 拍的追加不再缩短刷新（已是 3 拍），KV 就绪反而比不追加晚",
          "    30.5 ms（566.5 对 535.9）。把刷新缩到 3 拍的是第 1 拍的追加。第 2 拍的决定余量只有 0.50 ms（第 4 节），板上落在哪一边以实测为准。",
          "  - R3 在两个预算下都不触发（冻结表里没有一种追加能缩短余下的刷新）：R3 窗实测应与 R0 相同 — 它同时是 R0 的重复窗，两者之差 = 本批板上漂移的尺度。",
          "  - 每窗同时报告：首拍与全部周期的 Expert / 联合违约、首拍最小实测余量、KV 完成事件、首次消费、首个动作完成时间（Step 6.2 的口径）。",
          "",
          f"4. 追加的阈值与余量（冻结时间上，h = {h:g} ms）：both 最多多晚还能放 n 层；与冻结表的 both 之差 = 这一拍追加决定的余量",
          "   窗口                 拍  边                    both(表)   能放 n 的最晚 both：n = 1        2        3    决定 n  余量(再晚多少仍放 n)  下一层还差"]
    for r in rows:
        if r["append"] == "none":
            continue
        one = on.policy(r["window"])
        result = on.simulate(one, r["policy"], float(r["loss_ms"]), append=r["append"], overhead=float(r["overhead"]))
        for p in result["periods"]:
            if not p["edge"]:
                continue
            e = one.edges[p["edge"]]
            both = max(e.expert, e.publish - 0.496) + one.table["overheads"]["join_ms"]
            n = p["appended"]
            if e.j >= online_policy.END:
                L.append(f"   {r['window']:20s} {p['tick']:2d}  {e.label:20s}   —        （刷新末拍：不问）")
                continue
            rules = one.append_rules[r["append"]][str(e.j)]
            limits = {c: threshold(one, r["append"], e.j, c, h) for c in (1, 2, 3)}
            cols = "".join(f"{limits[c]:8.2f}  " if limits[c] is not None else f"{'—':>8s}  " for c in (1, 2, 3))
            # the latest both that still gives n (its slack: how much later both could come), and the next count the rule
            # would give — R2: n + 1; R3: the first candidate in bonus order — and how much earlier both would have to be
            down = limits.get(n) if n else (threshold(one, r["append"], e.j, n, h) if n else None)
            after = n + 1 if r["append"] == "R2" else next((int(c) for c, _ in rules if int(c) > n), None)
            if r["append"] == "R3" and not n:
                after = int(rules[0][0])                      # nothing appended: the first candidate in bonus order
            up = threshold(one, r["append"], e.j, after, h) if after else None
            L.append(f"   {r['window']:20s} {p['tick']:2d}  {e.label:20s}  {both:7.2f}    {cols}   {n}     "
                     f"{'—' if down is None else f'{down - both:8.2f}':>8s}                 "
                     f"{'—' if up is None else f'{both - up:6.2f}' + ('' if r['append'] == 'R2' else f'（要放 {after} 层）')}")
    L += ["  （R3 的候选按 bonus 顺序：能一次放完的 n、再少的 n……，每个都要 both + h + tail(n) + δ ≤ P；两个预算下最近的候选也差 25 ms 以上。）",
          "",
          "   路径对 both 的敏感性：板上的双方完成比表晚 s ms（等价于 h 大 s ms）时，R2 的确定性轨迹（每条边的配额写在边后）—"]
    for r in rows:
        if r["append"] != "R2":
            continue
        one = on.policy(r["window"])
        L.append(f"   {r['window']}")
        for shift in (-1, 0, 1, 2, 3, 4, 6):
            result = on.simulate(one, r["policy"], 0.0, append="R2", overhead=h + shift)
            path = " | ".join((p["edge"].split("/")[1] + f"@{p['edge'].split('/')[2]}" if p["edge"] else p["status"]) + (f"[+{p['appended']}]" if p["appended"] else "")
                              for p in result["periods"])
            L.append(f"      s = {shift:+d} ms: {path:52s} k {result['k']}" + ("" if result["completed"] else "（未完成）")
                     + f"；KV {result['kv_ready_ms']:.1f}，首个动作 {result['first_action_ms']:.1f}" + ("" if result["joint_late"] == 0 else f"；联合超期 {result['joint_late']} 拍"))
    L += ["  （冻结时间的已知偏差：Expert 一侧板上偏高 1–2 ms、VLM 一侧偏低 2–4 ms — both 取两者较晚的一个再过 join。路径以实测为准；每一拍追加几层由那一拍实测的 both 当场决定，检查按实测重算。）",
          "",
          "5. 上板分两级（你的顺序：先冒烟与实测开销，汇报后再正式）",
          "   冒烟级（锁频，各 2 个刷新，整份检查读回）："]
    for window, refreshes, what in SMOKES:
        L.append(f"     {window:20s} {what}")
    L.append("   开销测量（锁频，整份检查读回；读 append_gap_ms = GPU 时钟上从双方完成到第一个追加图开始，append_host_ms = 主机时钟上规则 + 发射）：")
    for window, refreshes, what in OVERHEAD:
        L.append(f"     {window:20s} {refreshes} 刷新：{what}")
    L += ["   正式级：第 2 节的六窗，各 250 刷新，lead-in 8。冒烟级之后、正式级之前，把修改后的配置与冒烟结果汇报。",
          "",
          "6. 读法",
          "  - 冻结时间有 1–4 ms 的已知偏差（Step 6.2 第一轮：Expert 一侧偏高 1–2 ms，VLM 一侧偏低 2–4 ms）；追加的层数由实测的 both 当场决定，所以路径可能与表不同，",
          "    以实测为准；第 4 节的余量说明哪一拍的决定离阈值近。",
          "  - 追加后的那一拍主指标 = 原边的联合响应之后再加追加层的尾巴；每拍的联合违约按它算（计入该拍的最终周期响应）。",
          "  - 粒度：本批的每个拍由单层图组成；Step 6.1 同预算的四拍计划是块图（SigLIP+1 | 6 | 6 | 5），同层的拍两者之差 = 组合粒度的代价（出表时并列）。",
          "  - 检查器（on.py）已按执行器实际写的列修正：`blocks` 是边自己的子块，`appended` 是追加的层（Step 6.2 的检查把 blocks 读成边 + 追加，任何有追加的窗都会被判失败；",
          "    2026-12-17 在任何追加上板之前发现）。端到端假 GPU 测试（tests/test_online_append_e2e.py：真实执行器 + 真实循环 + 本批的检查，360 项）在上板前通过。",
          "  （本文件由 on_freeze.py 生成；冻结后不再改动。）"]
    return "\n".join(L) + "\n"


def main():
    if (HERE / "on_frozen.sha256").exists():
        raise SystemExit("on_frozen.sha256 is already here: the tables, the window list and the expectations are frozen")
    digests, rows = as_made()
    when = datetime.now()
    print("the three tables are what make_tables.py compiles by Step 6.2's compiler; round 2's frozen files are as round 2 froze them; "
          "the tree's replay_run.py, online_policy.py and m3.py are this batch's pins")
    print(f"the window list: {len(rows)} windows as make_windows.py writes them")
    text = expectations(digests, rows, when)
    (HERE / "on_expectations.txt").write_text(text)
    with open(HERE / "on_frozen.sha256", "w") as f:
        for name in FROZEN:
            f.write(f"{sha256(HERE / name)}  {name}\n")
    meta = {"when": when.strftime("%Y-%m-%d %H:%M:%S"), "step": "6.3", "tables_sha256": digests, "windows": len(rows), "code": CODE,
            "same_as_step62": SAME, "append_overhead_ms": float(rows[0]["overhead"]), "periods_ms": sorted({float(r["budget_ms"]) for r in rows}),
            "expert_gate_ms": list(on.EXPERT_GATE), "refreshes": on.REFRESHES, "lead_in": on.LEAD_IN, "margin_ms": 3.0,
            "codex": make_tables.on_tables.verified_copies(),
            "smokes": [{"window": w, "refreshes": n, "what": t} for w, n, t in SMOKES],
            "overhead": [{"window": w, "refreshes": n, "what": t} for w, n, t in OVERHEAD]}
    (HERE / "on_frozen.meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1) + "\n")
    print((HERE / "on_frozen.sha256").read_text().rstrip())
    print(f"frozen at {when:%Y-%m-%d %H:%M:%S}: on_expectations.txt, on_frozen.sha256, on_frozen.meta.json")


if __name__ == "__main__":
    main()
