#!/usr/bin/env python3
"""Freezes Step 6.2's second round for the board (results/20261217-step62-r2): the decision table, the window list and
the expectations — after the user's review of round 1 ("Step 6.2 第一轮结果通过评审，接受主要实验结果，以下修改后
继续", 2026-12-16): "新建独立批次目录并冻结窗口表，策略交替执行。保持第一轮结果、代码和冻结表不变。"

    python3 -B on_freeze.py          (in the batch folder, on the Mac)

1. Checks that round 1 is kept as it was and round 2 runs on the same things:
   - online_table.json is byte for byte round 1's frozen table (its sha256 against round 1's on_frozen.sha256) and what
     on_tables.py compiles from codex/'s frozen copies;
   - the tree's pi05/replay_run.py, online_policy.py and m3.py are the versions round 1's driver pinned;
   - on.py, on_fixture.py and on_tables.py are byte for byte round 1's (the check, the stubs, the compiler);
   - round 1's three frozen files still carry the hashes of its on_frozen.sha256 (nothing of round 1 was edited).
2. Checks that on_windows_frozen.csv is what make_windows.py writes from the proposal (nothing edited by hand).
3. Writes on_expectations.txt — the same table's decision intervals, the 36 windows with their deterministic
   expectations in the proposal's order, round 1's measurements of the repeated cells read from round 1's own
   windows (the baseline of every repeat), and what this round is to verify — and on_frozen.sha256 over the three
   files; on_frozen.meta.json says how and when. Once: a frozen file is never re-frozen here.
"""
import csv
import hashlib
import json
import pathlib
import sys
from collections import Counter
from datetime import datetime

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_windows  # noqa: E402
import on  # noqa: E402
import on_tables  # noqa: E402
import online_policy  # noqa: E402

ROOT = HERE.parent.parent
R1 = HERE.parent / "20261216-step62-online"          # round 1: read, never written
CODE = {"replay_run.py": "ce138b70c9278ffbd179b026d4c4c8d3", "online_policy.py": "5c9962b21f08a0c3db09095ab350a28b",
        "m3.py": "395729d5b59725296b35a0b76dcf85e0"}   # round 1's driver's pins: the code this round runs too
SAME = {"on.py": "54e9e4d27b9e14ff23b62bc4ae94b749", "on_tables.py": "ebce7c25616072954ad8fed099585cf4"}   # byte for byte round 1's files
STUB = {"on_fixture.py": "598f3c2a2adb0a1791e7d5fec86291a1"}   # round 1's on_fixture.py plus its fix of 2026-12-17 (a stub of a window with violations
                                    # kept the template's no_violation_bound): written after the freeze, not a frozen file
FROZEN = ("online_table.json", "on_windows_frozen.csv", "on_expectations.txt")
ORIGIN_CN = {"plan": "原计划", "plan-over": "原计划（超预算照跑）", "replan": "重规划", "forced": "强制回退"}


def sha256(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def md5(path):
    return hashlib.md5(pathlib.Path(path).read_bytes()).hexdigest()


def as_made():
    """Round 1 as it was, round 2 on the same table, code and check; the window list as its script writes it."""
    digest = sha256(HERE / "online_table.json")
    r1_frozen = dict(line.split()[::-1] for line in (R1 / "on_frozen.sha256").read_text().splitlines())
    if r1_frozen.get("online_table.json") != digest:
        raise SystemExit("online_table.json is not byte for byte round 1's frozen table: not freezing")
    for name, want in r1_frozen.items():
        if sha256(R1 / name) != want:
            raise SystemExit(f"round 1's {name} no longer carries the hash of its on_frozen.sha256: round 1 was edited")
    table, quota_allowed, menu_allowed = on_tables.build(tuple(on.quotas()))
    if hashlib.sha256((json.dumps(table, indent=1) + "\n").encode()).hexdigest() != digest:
        raise SystemExit("online_table.json is not what on_tables.py compiles from codex/: not freezing an edited table")
    for name, want in CODE.items():
        got = md5(ROOT / "pi05" / name)
        if got != want:
            raise SystemExit(f"the tree's pi05/{name} is md5 {got}, not round 1's pinned {want}: this round would not run round 1's code")
    for name, want in {**SAME, **STUB}.items():
        got = md5(HERE / name)
        if got != want or md5(R1 / name) != want:
            raise SystemExit(f"{name} is md5 {got} (round 1's {md5(R1 / name)}), not {want}: this round would not read its windows with round 1's check")
    rows = make_windows.windows()
    with open(HERE / "on_windows_frozen.csv") as f:
        listed = list(csv.DictReader(f))
    if [{k: str(v) for k, v in r.items()} for r in rows] != listed:
        raise SystemExit("on_windows_frozen.csv is not what make_windows.py writes from the proposal: not freezing an edited list")
    return digest, rows, (table, quota_allowed, menu_allowed)


def first_ticks(name):
    """Round 1's first periods in window `name`, from its periods CSV: the decisions, the Expert and joint responses."""
    rows = [r for r in csv.DictReader(open(R1 / name / "periods_P180.csv")) if r["tick"] == "1"]
    joint = [float(r["period_response_wall_ms"]) for r in rows]
    expert = [float(r["expert_response_ms"]) for r in rows]
    d = [float(r["d_ms"]) for r in rows]
    return {"n": len(rows), "origins": dict(Counter(r["origin"] for r in rows)),
            "edges": dict(Counter(r["edge"].split("/")[1] if r["edge"] else r["status"] for r in rows)),
            "expert_max": max(expert), "joint_median": on.quantile(joint, 0.5), "joint_p99": on.quantile(joint, 0.99), "joint_max": max(joint),
            "d_median": on.quantile(d, 0.5), "d_max": max(d)}


def expectations(rows, built, when):
    """The frozen expectations' text: `built` what on_tables.build returns (the table, the two allowed sets)."""
    policy = online_policy.Policy(built[0])
    r1_text = on_tables.expect_text(built[0], on_tables.check(policy, *built[1:]), on_tables.change_points(policy))
    head = r1_text.split("\n3. 每个 (策略, X) 的预期")[0]
    head = "\n".join(
        [f"Step 6.2 第二轮 — 跑前预期（冻结 {when:%Y-%m-%d %H:%M}）：36 窗，重复格与临界格，按冻结时间算", "=" * 100,
         "本文件与第一轮的 on_expectations.txt（2026-12-16 16:08 冻结）用同一张决策表（online_table.json 逐字节相同）、同一组执行代码与检查；",
         "第 1、2 节与它相同。窗口 = 评审建议表的 36 行，顺序不变，策略交替；第 4 节起是本轮自己的。"]
        + head.splitlines()[2:])
    L = [head.rstrip("\n"), ""]
    L += ["3. 本轮的窗口与预期（评审建议表 round2-proposal.csv 的顺序，策略交替；重复 2、3 的格子在第一轮测过一次，那一窗是重复 1）",
          "   序 窗口                    策略     X  重复  首拍决策            决策表在 d = X                      k  ≤4拍  暂停  首拍E/J  每刷新E/J   KV就绪  首个动作  第一轮同格"]
    for r in rows:
        late = lambda a, b: f"{'超' if a else '内'}/{'超' if b else '内'}"   # noqa: E731
        L.append(f"  {int(r['order']):3d} {r['window']:23s} {r['policy']:7s} {int(r['loss_ms']):2d}   {r['repeat']}   {r['first_decision']:17s} {r['nominal']:26s}"
                 f" {r['k_expected']}   {'是' if int(r['k_expected']) <= 4 else '否':^4s}  {r['pauses']:3d}   "
                 f"{late(r['first_tick_expert_late'], r['first_tick_joint_late'])}     {r['expert_late_per_refresh']}/{r['joint_late_per_refresh']}        "
                 f"{r['kv_ready_ms']:7.2f}  {r['first_action_ms']:7.2f}   {r['round1'] or '—'}")
    L.append("  （首拍决策 = 决策表在稳态首拍的决定，pl = 原计划、fo = 强制回退、re = 重规划；E/J = Expert 响应 / 联合响应是否超 180 ms。）")
    L.append("")
    # round 1's measurements of the repeated cells: its own table (on_results.csv) and its windows' first periods
    results = {r["window"]: r for r in csv.DictReader(open(R1 / "on_results.csv"))}
    cells = {}
    for r in rows:
        if r["round1"]:
            cells.setdefault((r["policy"], r["loss_ms"]), []).append(r)
    L += ["4. 重复格的第一轮实测（重复 1；读自第一轮的 on_results.csv 与各窗的周期 CSV，这一轮的对照基线）",
          "  策略     X   第一轮窗口            首拍E% 全周期E% 联合%  k            KV就绪 中位/p99   首个动作 中位/p99   首拍联合响应 中位/p99/max"]
    for (name, loss), group in sorted(cells.items(), key=lambda kv: (float(kv[0][1]), online_policy.POLICIES.index(kv[0][0]))):
        w = group[0]["round1"]
        r, t = results[w], first_ticks(w)
        origins = "、".join(f"{ORIGIN_CN.get(k, k)} {v}" for k, v in t["origins"].items())
        edges = "、".join(f"{k} ×{v}" for k, v in t["edges"].items())
        L.append(f"  {name:7s} {int(loss):2d}  {w:22s}  {float(r['first_tick_expert_rate']):6.1f}  {float(r['periods_expert_rate']):8.1f}  {float(r['periods_joint_rate']):6.1f}  "
                 f"{r['k']:11s} {float(r['kv_ready_median']):7.2f} / {float(r['kv_ready_p99']):6.2f}  {float(r['first_action_median']):7.2f} / {float(r['first_action_p99']):7.2f}   "
                 f"{t['joint_median']:7.3f} / {t['joint_p99']:7.3f} / {t['joint_max']:7.3f}")
        L.append(f"            首拍决策：{edges}；来源：{origins}；首拍 d 中位 {t['d_median']:.3f}、最大 {t['d_max']:.3f} ms")
    L.append("")
    R = {w: (results[w], first_ticks(w)) for w in results}
    fx, qx = R["s62-fixed-x5-r1"], R["s62-quota-x5-r1"]
    ly, fl = R["s62-layers-x5-r1"], R["s62-full-x5-r1"]
    l10 = R["s62-layers-x10-r1"]
    kv_l, kv_f = float(ly[0]["kv_ready_median"]), float(fx[0]["kv_ready_median"])
    spans = on_tables.change_points(policy)

    def start_of(name, origin, label):     # where a policy's first decision with this origin and edge begins, in ms of d
        return next(s for s, (status, edge, orig) in spans[name] if orig == origin and edge and edge.split("/")[1] == label)

    forced_at = next(s for s, (status, _, _) in spans["full"] if status == "DEFER_ONE_TICK")     # 8.46: layers is forced from here
    over_d = R["s62-layers-x10-r1"][1]["d_median"] - 10                                        # the first tick's d over X (round 1, measured)
    L += ["5. 本轮要验证的（评审意见，2026-12-16；数字读自第一轮的窗口）",
          f"  - X = 5：动态减层（重规划到 SigLIP+1）把 VLM 完成事件推后 {kv_l - kv_f:.1f} ms（KV 就绪 {kv_l:.1f} 对固定计划的 {kv_f:.1f}），但观测到的联合违约是 "
          f"{float(ly[0]['periods_joint_rate']):.1f} % / {float(fl[0]['periods_joint_rate']):.1f} %（减层 / 完整调度器），四周期刷新保持 "
          f"{float(ly[0]['within_plan_rate']):.1f} %；固定计划 / 仅改配额在第一轮的联合违约 {float(fx[0]['periods_joint_rate']):.1f} % / {float(qx[0]['periods_joint_rate']):.1f} %"
          f"（首拍联合响应最慢 {fx[1]['joint_max']:.2f} / {qx[1]['joint_max']:.2f} ms）。不能直接判定减层没有收益：本轮每格补到三窗，看联合违约与首个动作时间的三窗分布。",
          f"  - X = 10 减层：第一轮 {l10[1]['n']} 次首拍里强制回退 {l10[1]['origins'].get('forced', 0)} 次，最慢联合响应 {l10[1]['joint_max']:.3f} ms，余量 "
          f"{on.PERIOD - l10[1]['joint_max']:.3f} ms — 本轮的重点核对对象（补两窗）。",
          f"  - X = 6 / 7 / 8：减层的起点（决策表 {start_of('layers', 'replan', 'SigLIP+1'):.2f} ms 起减到 SigLIP+1，{start_of('layers', 'replan', 'SigLIP'):.2f} ms 起减到 SigLIP），"
          f"每格首测；X = 8 的首拍 d 比 X 高约 {over_d:.2f} ms，离 {forced_at:.2f} ms 的强制分界约 {forced_at - 8 - over_d:.1f} ms。",
          "  - X = 9 / 11：减层只能强制回退、完整调度器暂停（DEFER）的分界两侧，各首测一窗。",
          "  - 首拍决策与 k 的众数应与第 3 节一致；另报告实际分布与偏离预期的次数（偏离 = “每拍按策略执行”那一行通过，而首拍的边或 k 与冻结预期不同）。"]
    L += ["", "6. 读法",
          "  - 同一格的三窗（第一轮一窗、本轮两窗）之间的差，是板上漂移的尺度；先看它，再看实测与预期之差。冻结时间有 1–4 ms 的已知偏差（第一轮：Expert 一侧",
          "    偏高 1–2 ms，VLM 一侧偏低 2–4 ms），临界格以实测为准。",
          "  - 每窗 250 刷新、lead-in 8、P = 180 ms、δ = 3 ms、五模型 guard、配额菜单 1 与 2、延迟在每个刷新第 1 拍的快照准备之后注入一次：与第一轮相同，本轮不改。",
          "  - 门槛（Expert 预热 150–160 ms）与粒度读数（单层图组合对块图 −0.71…−0.07 ms）是第一轮冻结前的结论（第一轮 on_expectations.txt 第 5 节），本轮沿用，不重测。",
          "  - 冒烟 4 个（各 2 个刷新）：固定计划 X = 5（对第一轮同格的可比性）、仅改配额 X = 20、减层 X = 10、完整调度器 X = 10。",
          "  （本文件由 on_freeze.py 生成；冻结后不再改动。）"]
    return "\n".join(L) + "\n"


def main():
    if (HERE / "on_frozen.sha256").exists():
        raise SystemExit("on_frozen.sha256 is already here: the table, the window list and the expectations are frozen")
    digest, rows, built = as_made()
    when = datetime.now()
    print(f"online_table.json sha256 {digest} = round 1's frozen table, and what on_tables.py compiles; the tree's replay_run.py, "
          f"online_policy.py and m3.py are round 1's pins; on.py, on_fixture.py, on_tables.py are round 1's files")
    print(f"the window list: {len(rows)} windows as make_windows.py writes them from the proposal (sha256 {make_windows.PROPOSAL_SHA256[:16]})")
    text = expectations(rows, built, when)
    (HERE / "on_expectations.txt").write_text(text)
    with open(HERE / "on_frozen.sha256", "w") as f:
        for name in FROZEN:
            f.write(f"{sha256(HERE / name)}  {name}\n")
    meta = {"when": when.strftime("%Y-%m-%d %H:%M:%S"), "round": "r2", "table_sha256": digest, "windows": len(rows),
            "table_is_round1": True, "code": CODE, "same_as_round1": SAME, "proposal_sha256": make_windows.PROPOSAL_SHA256,
            "expert_gate_ms": list(on.EXPERT_GATE), "refreshes": on.REFRESHES, "lead_in": on.LEAD_IN, "period_ms": on.PERIOD,
            "margin_ms": 3.0, "codex": on_tables.verified_copies(), "smokes": ["s62-fixed-x5-r2p2", "s62-quota-x20-r2p2", "s62-layers-x10-r2p2", "s62-full-x10-r2p2"]}
    (HERE / "on_frozen.meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1) + "\n")
    print((HERE / "on_frozen.sha256").read_text().rstrip())
    print(f"frozen at {when:%Y-%m-%d %H:%M:%S}: on_expectations.txt, on_frozen.sha256, on_frozen.meta.json")


if __name__ == "__main__":
    main()
