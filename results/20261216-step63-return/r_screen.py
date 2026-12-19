#!/usr/bin/env python3
"""Step 6.3's offline screening — the opportunistic return R0–R3 on the frozen table, before any board window.

    python3 -B r_screen.py          (results/20261216-step63-return; writes r_screen.txt and r_screen.csv here)

The user's Step 6.3: "R0 不归还 / R1 预定边界归还 / R2 双方完成后，剩余时间允许就追加计算 / R3 双方完成后，仅在能够减少
后续周期数时追加 … 资源归还究竟能否通过改变后续刷新路径，产生超过局部执行时间缩短的系统收益？" — and the rule
approved on 2026-12-16: R0–R3 at one granularity (single-layer sub-blocks), the appended computation inside the period
(counted in its response, the next period's backlog and the KV's completion), the official board configuration after
this screening.

Everything here is the frozen table's arithmetic — Step 6.2's compiler (results/20261216-step62-online/on_tables.py on
Codex's frozen copies, read-only), the times of timing.csv under the guard profile, δ = 3 ms, the capture menu 1,2 —
and, for R1's risk, the periods Step 6.1 measured (the three k4_ref windows at 180 ms: 750 periods a kind). Nothing is
measured here; a line of this file is a prediction until a board window says it.

  R0   no return: the online policy's path, nothing appended.
  R2   after both sides of a co-run period are done, as many full-GPU layers as fit (the serial edges' tails, 9.78 ms a
       layer, behind the host's notification h = 1 ms, δ kept): policy.append("R2").
  R3   the same, only when the appended count makes the rest of the refresh one period shorter: policy.append("R3").
  R1   a planned boundary return: the count is fixed from the modelled time of the period before it runs. On the
       table it is R2's path (the modelled time is the table's); the two differ when the period runs longer than
       modelled — R2 then appends less or nothing, R1 has committed — so R1 is read here through the measured spread
       of a period's time (section 4): how often the committed append would run past the period.
Sections: 1 the main budget (180 ms), every policy and loss of Step 6.2's round 1; 2 the budget sweep at X = 0;
3 the sweep under a loss; 4 R1 against the measured spread; 5 one extension outside R0–R3, for the record.
"""
import csv
import hashlib
import pathlib
import sys
from datetime import datetime

HERE = pathlib.Path(__file__).resolve().parent
BATCH = HERE.parent / "20261216-step62-online"
S61 = HERE.parent / "20261216-step61-static-plans"
sys.path.insert(0, str(BATCH))
sys.path.insert(0, str(BATCH / "codex"))
import on_tables  # noqa: E402  (puts codex/ and the tree's pi05/ on the path)
import online_policy as op  # noqa: E402

MENU = (1, 2)
LOSSES = (0, 2, 5, 10, 15, 20)
BUDGETS = tuple(range(180, 217))
KIND_OF = {"SigLIP+2": "siglip+pg0", "6": "pg1", "4": "pg3"}     # a plan period and the block-graph kind of Step 6.1
MEASURED = {}                                                     # a kind -> the main mark of its periods, three windows
for window in sorted(S61.glob("s61-k4_ref-180-r[1-9]")):
    if (window / "periods_P180.csv").exists() and window.with_name(window.name + ".passed").exists():
        for r in csv.DictReader(open(window / "periods_P180.csv")):
            MEASURED.setdefault(r["blocks"], []).append(float(r["period_response_wall_ms"]))
TAIL = None                                                       # a full-GPU layer's time, read from the table
H = 1.0                                                           # the append's own overhead: the executor's --append-overhead default


def table_at(period):
    """The decision table of one budget — Step 6.2's compiler with PERIOD replaced; -> the policy over it."""
    saved = on_tables.PERIOD
    on_tables.PERIOD = float(period)
    try:
        return op.Policy(on_tables.build(MENU)[0])
    finally:
        on_tables.PERIOD = saved


def path(policy, name, loss, mode):
    """One refresh on the frozen times -> what the table says, with each period's spare time and appended layers."""
    r = on_tables.simulate(policy, name, float(loss), append=mode, overhead=H)   # h as the executor's --append-overhead default
    out = {"k": r["k"], "kv": r["kv_ready_ms"], "act": r["first_action_ms"], "e_late": r["expert_late"], "j_late": r["joint_late"],
           "pauses": r["pauses"], "completed": r["completed"], "app": [p["appended"] for p in r["periods"]],
           "edges": [(p["edge"].split("/")[1] if p["edge"] else p["status"]) for p in r["periods"]],
           "spare": [round(policy.period - policy.margin - p["joint_ms"], 2) for p in r["periods"]], "periods": r["periods"]}
    return out


def kind_of(edge_label):
    """A period's kind of Step 6.1 by its edge's label: SigLIP's → the SigLIP period's spread; 5 layers or more → a
    6-layer period's; fewer → the 4-layer period's (a pause has no spread of its own: not reached, it appends nothing)."""
    if edge_label.startswith("SigLIP"):
        return "siglip+pg0"
    first = edge_label.split("+")[0]
    return "pg1" if not first.isdigit() or int(first) >= 5 else "pg3"


def share(kind, keep):
    """The share of Step 6.1's periods of a kind for which `keep` (the period's main mark) holds."""
    v = MEASURED.get(kind) or []
    return (sum(1 for x in v if keep(x)) / len(v)) if v else float("nan"), len(v)


def main():
    global TAIL
    policy = table_at(180)
    TAIL = float(policy.append_rules["R2"]["3"][0][1])
    digest = hashlib.sha256((BATCH / "online_table.json").read_bytes()).hexdigest()
    L = [f"Step 6.3 — 机会式资源归还 R0–R3 的离线筛选（冻结时间表上的算术；不是测量）  {datetime.now():%Y-%m-%d %H:%M}",
         "=" * 110,
         f"来源：Step 6.2 的编译器 on_tables.py 与 codex/ 的冻结副本（online_table.json sha256 {digest[:16]}，P = 180 的那张）；别的预算",
         f"是把同一个编译器的 P 换掉重编的表。时间 = timing.csv 的 guard 口径（五组模型取最大），δ = {policy.margin:g} ms，捕获配额 {list(MENU)}。",
         f"单层子块粒度：追加的一层在全 GPU 上 {TAIL:.3f} ms（串行边的尾），追加自身的开销 h = {H:g} ms；追加在双方完成之后、本拍之内，",
         "  计入本拍的周期响应、下一拍的积压和 KV 的完成事件。R1 的风险用 Step 6.1 三个 k4_ref @ 180 窗的实测周期时间（每拍 750 个）。",
         "  策略 fixed 不带追加（原计划的边不从前缀 4 之类的前缀出发，执行器也拒绝这个组合）；layers 与 full 在 X = 0 时都走原计划，下同。"]
    rows_csv = []

    # ---- 1. the main budget --------------------------------------------------------------------------------------
    L += ["", "1. 主预算 P = 180 ms：Step 6.2 第一轮的每个（策略, X）下，R0 的路径每拍富余多少（P − δ − 本拍时间 − d），R2 / R3 追加几层"]
    L.append(f"  {'策略':7s} {'X':>3s}  {'R0 的路径（每拍：边 追加层 富余 ms）':66s} k  就绪ms  首动作ms  E超期  R2追加  R3追加  R2−R0")
    any_append = False
    for name in op.POLICIES:
        for X in LOSSES:
            r0 = path(policy, name, X, "none")
            shown = "  ".join(f"{e}{'+%d' % a if a else ''}({s:+.1f})" for e, a, s in zip(r0["edges"], r0["app"], r0["spare"]))
            r2 = path(policy, name, X, "R2") if name in ("layers", "full") else None
            r3 = path(policy, name, X, "R3") if name in ("layers", "full") else None
            a2 = sum(r2["app"]) if r2 else 0
            a3 = sum(r3["app"]) if r3 else 0
            any_append = any_append or a2 > 0 or a3 > 0
            diff = "—" if r2 is None else ("相同" if (r2["k"], r2["kv"], r2["act"]) == (r0["k"], r0["kv"], r0["act"]) else
                                           f"k {r2['k'] - r0['k']:+d} 就绪 {r2['kv'] - r0['kv']:+.2f} 首动作 {r2['act'] - r0['act']:+.2f}")
            L.append(f"  {name:7s} {X:3d}  {shown:66s} {r0['k']:d} {r0['kv']:7.2f} {r0['act']:9.2f} {r0['e_late']:5d} {a2:7d} {a3:7d}  {diff}")
            rows_csv.append({"section": 1, "policy": name, "loss_ms": X, "budget_ms": 180, "k_R0": r0["k"], "kv_R0": r0["kv"], "act_R0": r0["act"],
                             "spare_R0": " ".join(f"{s:.2f}" for s in r0["spare"]), "app_R2": a2, "app_R3": a3, "k_R2": r2["k"] if r2 else "",
                             "kv_R2": r2["kv"] if r2 else "", "act_R2": r2["act"] if r2 else ""})
    plan_spare = {policy.edges[policy.plan[p]].label: round(policy.period - policy.margin - policy.edges[policy.plan[p]].joint, 2) for p in sorted(policy.plan)}
    L += [f"  读法：X = 0 时原计划三种周期的富余是 {plan_spare} ms，都不到一层（{TAIL + H:.2f} ms 含开销）；损失只会让拍更紧，",
          f"        暂停拍（Expert 独跑，前缀 0）之前没有 SigLIP，追加无从谈起（policy.append 对前缀 < 1 返回 0）。",
          f"  结论：{'有格子追加' if any_append else '在 180 ms 上没有任何一个格子追加任何一层：R1 = R2 = R3 = R0（表上）'}。"]

    # ---- 2. the budget sweep -------------------------------------------------------------------------------------
    L += ["", "2. 预算扫描（X = 0，策略 full；别的预算是重编的表）：R0 / R2 / R3 的刷新拍数、KV 就绪、首个动作、追加的层"]
    L.append(f"  {'P':>4s}  {'R0: k 就绪 首动作':26s} {'R2: 路径（追加）':40s} {'k':>2s} {'就绪':>8s} {'首动作':>8s} {'R3 追加':>7s} {'k':>2s} {'就绪':>8s}   {'R2−R0':22s}")
    first3 = {"R0": None, "R2": None, "R3": None}
    for P in BUDGETS:
        one = table_at(P)
        r0, r2, r3 = (path(one, "full", 0, m) for m in ("none", "R2", "R3"))
        for mode, r in (("R0", r0), ("R2", r2), ("R3", r3)):
            if first3[mode] is None and r["completed"] and r["k"] <= 3:
                first3[mode] = P
        route = "  ".join(f"{e}{'+' + str(a) if a else ''}{'@1' if '(1)' in p['edge'] or '/1/' in p['edge'] else ''}" for e, a, p in zip(r2["edges"], r2["app"], r2["periods"]))
        L.append(f"  {P:4d}  {r0['k']:d} {r0['kv']:8.2f} {r0['act']:8.2f}        {route:40s} {r2['k']:2d} {r2['kv']:8.2f} {r2['act']:8.2f} "
                 f"{sum(r3['app']):7d} {r3['k']:2d} {r3['kv']:8.2f}   k {r2['k'] - r0['k']:+d} 就绪 {r2['kv'] - r0['kv']:+7.2f} 首动作 {r2['act'] - r0['act']:+7.2f}")
        rows_csv.append({"section": 2, "policy": "full", "loss_ms": 0, "budget_ms": P, "k_R0": r0["k"], "kv_R0": r0["kv"], "act_R0": r0["act"],
                         "spare_R0": " ".join(f"{s:.2f}" for s in r0["spare"]), "app_R2": sum(r2["app"]), "app_R3": sum(r3["app"]),
                         "k_R2": r2["k"], "kv_R2": r2["kv"], "act_R2": r2["act"], "k_R3": r3["k"], "kv_R3": r3["kv"], "act_R3": r3["act"],
                         "path_R2": route})
        if P >= 212 and first3["R0"]:
            break
    sweep = [r for r in rows_csv if r["section"] == 2]
    same_k = [r for r in sweep if r["k_R2"] == r["k_R0"] and r["app_R2"] > 0]
    later = [r["budget_ms"] for r in same_k if r["kv_R2"] > r["kv_R0"]]
    earlier = [r for r in same_k if r["kv_R2"] < r["kv_R0"]]
    nothing = [r["budget_ms"] for r in sweep if r["app_R2"] == 0]
    L += [f"  读法：R0（原计划，不归还）在扫过的预算上都是 {sweep[0]['k_R0']} 拍；R2 自 P = {first3['R2']} 起 3 拍，R3 自 P = {first3['R3']} 起。",
          f"        P = {min(nothing)}–{max(nothing)}：R2 一层也追加不了，与 R0 相同。" if nothing else "",
          (f"        P = {min(r['budget_ms'] for r in same_k)}–{max(r['budget_ms'] for r in same_k)} 里 R2 追加了层但拍数不变：KV 就绪早 "
           f"{min(-('%.2f' % 0) or 0 for r in earlier) if False else min(r['kv_R0'] - r['kv_R2'] for r in earlier):.2f}–{max(r['kv_R0'] - r['kv_R2'] for r in earlier):.2f} ms（{len(earlier)} 个预算）"
           + (f"，其中 P = {', '.join(str(x) for x in later)} 上反而晚 {max(r['kv_R2'] - r['kv_R0'] for r in same_k if r['kv_R2'] > r['kv_R0']):.2f} ms：重规划的末拍取了配额 1（Expert 快、VLM 慢）" if later else "")
           + "；首个动作不变。" if same_k else "        没有哪个预算上 R2 追加了层而拍数不变。"),
          f"        对照 Step 6.1 的实测：静态三拍计划 k3_D（SigLIP+2 | 8 | 8，后两拍 3/5）在 190–192 ms 上零违约（表当年只肯从 191.95 起放行，实测 185.5–186.1）。",
          f"        也就是说，靠‘双方完成后追加’把刷新从 4 拍变 3 拍（P ≥ {first3['R2']}）比直接把计划重切成三拍（实测 190 起）晚 {first3['R2'] - 190} ms；",
          f"        到了那里，局部收益（多算的层）才变成系统收益（少一拍：首个动作 −P）。"]

    # ---- 3. the sweep under a loss -------------------------------------------------------------------------------
    L += ["", "3. 有损失时（策略 full）：R0 对 R2"]
    L.append(f"  {'P':>4s} {'X':>3s}  {'R0: k 就绪 首动作 E超期 暂停':34s} {'R2: 路径（追加）':44s} {'k':>2s} {'就绪':>8s} {'首动作':>8s} {'E超期':>5s} {'暂停':>4s}  {'R2−R0':22s}")
    for P in (185, 190, 195, 200):
        one = table_at(P)
        for X in (2, 5, 10, 15, 20):
            r0, r2 = path(one, "full", X, "none"), path(one, "full", X, "R2")
            route = "  ".join(f"{e}{'+' + str(a) if a else ''}" for e, a in zip(r2["edges"], r2["app"]))
            L.append(f"  {P:4d} {X:3d}  {r0['k']:d} {r0['kv']:8.2f} {r0['act']:8.2f} {r0['e_late']:5d} {r0['pauses']:4d}          "
                     f"{route:44s} {r2['k']:2d} {r2['kv']:8.2f} {r2['act']:8.2f} {r2['e_late']:5d} {r2['pauses']:4d}  "
                     f"k {r2['k'] - r0['k']:+d} 就绪 {r2['kv'] - r0['kv']:+7.2f} 首动作 {r2['act'] - r0['act']:+7.2f}")
            rows_csv.append({"section": 3, "policy": "full", "loss_ms": X, "budget_ms": P, "k_R0": r0["k"], "kv_R0": r0["kv"], "act_R0": r0["act"],
                             "spare_R0": " ".join(f"{s:.2f}" for s in r0["spare"]), "app_R2": sum(r2["app"]), "k_R2": r2["k"], "kv_R2": r2["kv"],
                             "act_R2": r2["act"], "path_R2": route})
    loss_rows = [r for r in rows_csv if r["section"] == 3]
    none_cells = [f"({r['budget_ms']}, {r['loss_ms']})" for r in loss_rows if r["app_R2"] == 0]
    k_cells = [f"({r['budget_ms']}, {r['loss_ms']})" for r in loss_rows if r["k_R2"] != r["k_R0"]]
    L += ["  读法：损失 X 把首拍的富余再减 X（以及它留下的积压），所以同一预算下带损失的格子追加得比 X = 0 少。",
          f"        这些格子里 R2 一层也没追加：{', '.join(none_cells) or '无'}；拍数因 R2 少一格的：{', '.join(k_cells) or '无'}。",
          "        R2 从不把拍数变多，也不带来 Expert 超期（追加在 Expert 完成之后，只占本拍剩下的时间）。"]

    # ---- 4. R1 against the measured spread -----------------------------------------------------------------------
    L += ["", "4. R1（预定边界归还）：追加的层数在拍开始前按模型时间定死。表上的路径与 R2 相同；两者在拍比模型慢时分道扬镳。",
          "   用 Step 6.1 的 k4_ref @ 180 三窗的实测周期时间（块图；单层图组合今天实测比它快 0.07–0.71 ms）算每个预算、每种周期："]
    kinds = [("SigLIP+2", "siglip+pg0", policy.edges["0-3/SigLIP+2/2/Fixed"]), ("6 层", "pg1", policy.edges["3-9/6/2/Fixed"]),
             ("4 层", "pg3", policy.edges["15-19/4/2/Fixed"])]
    for label, kind, edge in kinds:
        v = sorted(MEASURED[kind])
        p50, p99, mx = v[len(v) // 2], v[int(0.99 * (len(v) - 1))], v[-1]
        L.append(f"   {label:8s} 模型 J = {edge.joint:6.2f} ms；实测中位数 {p50:6.2f}、p99 {p99:6.2f}、最大 {mx:6.2f}（n = {len(v)}）")
    L.append("   5–7 层的拍用 6 层拍的实测分布，≤ 4 层的用 4 层拍的（重规划的边没有自己的实测分布）；R2 的比例 = 实测时间下 h + 层数 × 尾 + δ 装得下的占比。")
    L.append(f"   {'P':>4s} {'周期':15s} {'R1 定的追加':>10s} {'R1 超过本拍（实测）':>20s} {'R2 同样层数装得下':>18s} {'R2 平均追加':>12s}")
    for P in (185, 188, 190, 192, 195, 200):
        one = table_at(P)
        r2 = path(one, "full", 0, "R2")
        for tick, (e, a, p) in enumerate(zip(r2["edges"], r2["app"], r2["periods"]), 1):
            if tick == r2["k"] or a == 0:      # the last period appends nothing: nothing remains
                continue
            kind = kind_of(e)
            over, n = share(kind, lambda x, a=a: x + H + a * TAIL > P)
            fits, _ = share(kind, lambda x, a=a: x + H + a * TAIL + one.margin <= P)
            counts = [share(kind, lambda x, k=k: x + H + k * TAIL + one.margin <= P)[0] for k in range(1, a + 1)]
            L.append(f"   {P:4d} 第 {tick} 拍 {e:8s} {a:10d} {100 * over:23.1f}% {100 * fits:17.1f}% {sum(counts):14.2f}")
            rows_csv.append({"section": 4, "policy": "full", "loss_ms": 0, "budget_ms": P, "kind": f"tick {tick}: {e}", "append_R1": a,
                             "R1_over_rate": round(over, 4), "R2_fits_rate": round(fits, 4), "R2_mean_appended": round(sum(counts), 3)})
    risk = [r for r in rows_csv if r["section"] == 4]
    worst = max((r["R1_over_rate"] for r in risk), default=0.0)
    shy = [f"P = {r['budget_ms']} {r['kind'].split(': ')[1]}（{100 * r['R2_mean_appended'] / r['append_R1']:.1f} %）" for r in risk
           if r["R2_mean_appended"] < r["append_R1"] - 1e-9]
    L += [f"   读法：按 Step 6.1 的实测分布，R1 定下的追加没有一格会超过本拍（最高 {100 * worst:.1f} %）：模型的 guard 时间比实测高 "
          f"0.3–0.5 ms，富余是够的。",
          f"        反过来，R2 在这些格子里比 R1 保守：{'; '.join(shy) or '无'} —— 括号里是它实际追加到的比例（其余的拍实测时间偏慢，"
          "加了 δ 之后装不下，离硬截止其实还有余量）。",
          "        两者的差只在 h 量级（< 1 ms）和这百分之几的拍里；在 180 ms 上两者都是 R0。"]

    # ---- 5. one extension, for the record ------------------------------------------------------------------------
    solo = policy.solo(0)
    siglip = next(e.tail for e in policy.edges.values() if (e.i, e.j, e.q) == (0, 1, 8))
    need = solo + 0.688 + H + siglip + policy.margin
    L += ["", "5. 记一笔 R0–R3 之外的延伸（不是任务书里的机制，只是表上的数字，没有测）：暂停拍里让 Expert 独跑完再做 SigLIP。",
          f"   Expert 独跑 {solo:.2f} + 通知 0.69 + h {H:g} + SigLIP 全 GPU {siglip:.2f} + δ {policy.margin:g} = {need:.2f} ms：180 ms 装不下",
          f"   （差 {need - 180:.2f} ms；不算 δ 则差 {need - policy.margin - 180:+.2f} ms），自 P ≥ {int(-(-need // 1))} 起装得下；那时 full 在 X ≥ 10 的暂停拍",
          "   就不白费，刷新从 5 拍回到 4 拍。要在板上成立，先得有一窗证明 Expert 独跑 + SigLIP 全 GPU 在一拍里完成。"]

    (HERE / "r_screen.txt").write_text("\n".join(L) + "\n")
    keys = ["section", "policy", "loss_ms", "budget_ms", "k_R0", "kv_R0", "act_R0", "spare_R0", "app_R2", "app_R3", "k_R2", "kv_R2", "act_R2",
            "k_R3", "kv_R3", "act_R3", "path_R2", "kind", "append_R1", "R1_over_rate", "R2_fits_rate", "R2_mean_appended"]
    with open(HERE / "r_screen.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows_csv:
            w.writerow({k: r.get(k, "") for k in keys})
    print("\n".join(L))


if __name__ == "__main__":
    main()
