#!/usr/bin/env python3
"""Step 6.4's table (results/20261217-step64-quota) — the six windows read on the Mac after the batch: the user's list
of what to record (实际 TPC 配额, 每拍 PG 推进层数, Expert 违约率, 联合违约率, 完整刷新周期数 k, 按时五拍完成率, KV 就绪
时间, 新 KV 首次读取时间, 首个新 KV 动作完成时间, 继承积压, 版本正确性), a row a window; then per window what each
period of a refresh ran (the edge, its TPC quota, the PaliGemma layers it advanced, its response); then the three
comparisons (E1, E2, E3: B against Full) beside what the frozen table expects of each.

    python3 -B on_table.py [the batch folder]      (default: this script's folder) -> on_table.txt, on_results.csv
A window not measured (or not passed its check) is named as such and left out of the comparisons.
"""
import csv
import json
import pathlib
import sys

HERE = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else pathlib.Path(__file__).resolve().parent).resolve()
for CANDIDATE in (HERE / "code" / "pi05", HERE / "pi05", HERE.parent.parent / "pi05"):
    if (CANDIDATE / "online_policy.py").exists():
        sys.path.insert(0, str(CANDIDATE))
        break
sys.path.insert(0, str(HERE))
import on  # noqa: E402

SIDE = {"fixedq": "B 固定配额", "dynq": "Full 动态配额"}
EXPERIMENTS = {"E1": "第二拍 20 ms（单次扰动对照）", "E2": "第二、三拍各 20 ms（核心验证）", "E3": "第二、三拍各 8 ms（轻度扰动对照）"}


def wide(rows, key, minimum=0):
    texts = [str(r[key]) for r in rows]
    return max([minimum] + [sum(2 if ord(c) > 0x2e7f else 1 for c in t) for t in texts])


def grid(rows, cells, head, width):
    """A fixed-width table: `cells` a list of column texts per row, `head` the column names, `width` the column widths."""
    L = ["  " + "  ".join(h.ljust(w) for h, w in zip(head, width))]
    for row, texts in zip(rows, cells):
        L.append("  " + "  ".join(t.ljust(w - sum(2 if ord(c) > 0x2e7f else 1 for c in t) + len(t)) for t, w in zip(texts, width)))
    return L


def read(name, base=HERE):
    """One window: its check's verdict and figures -> a row (None where it was not measured or did not pass)."""
    folder = base / name
    w = on.window(name)
    if not (folder / "summary_replay.json").exists():
        return {"window": name, "exp": w["exp"], "policy": w["policy"], "check": "未测得", "tick_loss": w["tick_loss"],
                "expected_path": w["path"], "k_expected": int(w["k_expected"]),
                "kv_ready_expected": float(w["kv_ready_ms"]), "action_expected": float(w["first_action_ms"])}
    rows, failed, f = on.check(folder, name)
    summary = json.load(open(folder / "summary_replay.json"))
    run = list(summary["runs"].values())[0]
    life = run.get("lifecycle") or {}
    periods = on.rows_of(folder, "periods", 180.0)
    refresh = on.rows_of(folder, "refreshes", 180.0)
    by_tick = []
    for tick, one in f["by_tick"].items():
        mine = [r for r in periods if r["tick"] == tick]
        response = on.dist(r["period_response_wall_ms"] for r in mine)
        expert = on.dist(r["expert_ms"] for r in mine)
        top = next(iter(one["edges"]))
        by_tick.append({"tick": tick, "n": one["n"], "edges": one["edges"], "edge": label_of(top),
                        "sides": "，".join(f"{s} ×{c}" for s, c in one["sides"].items()),
                        "pg_median": one["layers_median"], "pg_min": one["layers_min"], "pg_max": one["layers_max"],
                        "response_median": response["median"], "response_p99": response["p99"], "expert_median": expert["median"],
                        "loss_ms": on.dist(r["loss_ms"] for r in mine if r["loss_ms"] != "") if tick != "1" else None,
                        "d_median": on.dist(r["d_ms"] for r in mine)["median"]})
    return {"window": name, "exp": w["exp"], "policy": w["policy"], "check": "PASS" if not failed else "FAIL",
            "failed": [r[1] for r in failed], "figures": f, "by_tick": by_tick, "rows": len(rows),
            "k_median": f["k_median"], "k_hist": json.dumps(f["k"]), "k_expected": int(w["k_expected"]),
            "within_five": f["within_five_rate"], "within_plan": f["within_plan_rate"],
            "expert_rate": f["periods"]["expert_rate"], "joint_rate": f["periods"]["joint_rate"],
            "first_tick_expert": f["first_tick"]["expert_rate"], "first_tick_joint": f["first_tick"]["joint_rate"],
            "completion": f["completion_rate"], "started": f["started"],
            "kv_ready_median": f["kv_ready_ms"]["median"], "kv_ready_p99": f["kv_ready_ms"]["p99"],
            "reader_median": f["first_reader_ms"]["median"], "reader_p99": f["first_reader_ms"]["p99"],
            "consume_median": f["t_consume_ms"]["median"],
            "action_median": f["t_action_ms"]["median"], "action_p99": f["t_action_ms"]["p99"],
            "backlog_max": f["inherited_ms"]["max"], "mismatches": life.get("version_mismatches"),
            "readers_checked": life.get("readers_checked"), "xt": sum(r["xt_ok"] == "True" for r in periods), "periods": len(periods),
            "injections": f["injections"], "injections_expected": f["injections_expected"],
            "tick_loss_taken": "；".join(f"第 {t} 拍 {d['min']:.3f}–{d['max']:.3f}" for t, d in f["tick_loss_taken_ms"].items() if d),
            "sides": "；".join(f"{s} ×{c}" for s, c in f["quotas_run"].items()),
            "pg_by_tick": " | ".join(f"{x['pg_median']:g}" for x in by_tick),
            "path": " | ".join(x["edge"] for x in by_tick),
            "min_margin_ms": min(180.0 - float(r["period_response_wall_ms"]) for r in periods),
            "min_expert_margin_ms": min(180.0 - float(r["expert_response_ms"]) for r in periods),
            "kv_ready_expected": float(w["kv_ready_ms"]), "action_expected": float(w["first_action_ms"]),
            "expected_path": w["path"], "tick_loss": w["tick_loss"]}


def label_of(blocks):
    """A period's work as the tables name it: SigLIP+n, or the count of its PaliGemma layers; a pause by its status."""
    if not blocks or blocks in on.online_policy.PAUSES:
        return blocks or "—"
    names = blocks.split("+")
    return f"SigLIP+{len(names) - 1}" if names[0] == "siglip" else str(len(names))


def cell(r, key, digits=2):
    return "—" if r is None or r.get(key) in (None, "") else (f"{r[key]:.{digits}f}" if isinstance(r[key], float) else str(r[key]))


def table(base=HERE):
    """The six windows as read from `base` -> (the text, the rows)."""
    got = [read(w["window"], base) for w in on.windows()]
    L = ["Step 6.4 — 动态 TPC 配额调整的独立价值（板上实测）：B 固定配额（fixedq）对 Full 动态配额（dynq），P = 180 ms，X = 0，每窗 50 刷新",
         "=" * 118,
         "两种策略同一原计划（SigLIP+2 | 6 | 6 | 4，2/6）、同一组捕获的图（配额 1、2）、同一性能模型（guard）、同一目标函数与安全余量（δ = 3 ms）；",
         "只差表里可发射的边：B = 配额 2 的边 + 串行；Full 再加配额 1 的边（1/7）。各拍延迟在每个刷新的第 2（、3）拍释放之后、问策略之前注入，",
         "释放时钟不变，每刷新每拍一次，暂停不重复注入。" + f"决策表 table_P180.json sha256 {on.hashlib.sha256(on.table('table_P180.json').read_bytes()).hexdigest()[:16]}",
         f"已测得 {sum(r['check'] != '未测得' for r in got)} / 6 窗，其中通过检查 {sum(r['check'] == 'PASS' for r in got)} 窗；预期 = 冻结表在冻结时间上的确定性轨迹（on_windows_frozen.csv）。",
         ""]
    # 1. a row a window — the user's list
    head = ["窗口", "实验", "策略", "检查", "k 中位 {分布} / 预期", "按时五拍 %", "Expert 违约 %", "联合违约 %", "KV 就绪 中位/p99", "新 KV 首次读取 中位/p99",
            "首个动作 中位/p99", "继承积压 max", "版本正确", "注入 次/应有"]
    cells, width_source = [], []
    for r in got:
        measured = r["check"] != "未测得"
        cells.append([r["window"], r["exp"], SIDE[r["policy"]], r["check"],
                      "—" if not measured else f"{r['k_median']:g} {r['k_hist']} / {r['k_expected']}",
                      cell(r, "within_five", 1), cell(r, "expert_rate", 2), cell(r, "joint_rate", 2),
                      "—" if not measured else f"{r['kv_ready_median']:.2f} / {r['kv_ready_p99']:.2f}",
                      "—" if not measured else f"{r['reader_median']:.2f} / {r['reader_p99']:.2f}",
                      "—" if not measured else f"{r['action_median']:.2f} / {r['action_p99']:.2f}",
                      cell(r, "backlog_max"), "—" if not measured else f"错配 {r['mismatches']}；x_t 相等 {r['xt']}/{r['periods']}",
                      "—" if not measured else f"{r['injections']}/{r['injections_expected']}"])
        width_source.append(cells[-1])
    width = [max(wide(width_source, i), len(h)) + 2 for i, h in enumerate(head)]
    L.append("1. 每窗一行（你的指标清单；时间单位 ms；按时五拍 = 拍数 ≤ 5 且各拍 Expert 与联合都不超期的刷新占比；违约 = 响应超过 180 ms）")
    L += grid(got, cells, head, width)
    L.append("  （新 KV 首次读取 = KV 完成事件 + 首次消费，即首个读者被释放的时刻；首个动作 = 新 KV 上第一个动作的 Expert 任务完成；继承积压 = 上一拍主指标超出周期的部分，本拍继承。）")
    L.append("")
    # 2. per window: what each period ran
    L.append("2. 实际 TPC 配额与每拍 PG 推进层数（计费周期；配额 = 执行方式 VLM TPC/Expert TPC）")
    for r in got:
        L.append(f"  {r['window']} — {r['exp']} {EXPERIMENTS[r['exp']]}，{SIDE[r['policy']]}，--tick-loss {r['tick_loss']}；预期路径 {r['expected_path']}（k {r['k_expected']}）")
        if r["check"] == "未测得":
            continue
        L.append(f"     实际跑过的配额：{r['sides']}；每拍 PG 层中位：{r['pg_by_tick']}；各拍延迟实测 {r['tick_loss_taken'] or '—'}；完成 {r['completion']:.1f} %")
        head = ["拍", "边（最多的）", "配额", "PG 层 中位 (min–max)", "该拍响应 p50/p99", "Expert p50", "d 中位", "次数"]
        cells = [[x["tick"], x["edge"], x["sides"], f"{x['pg_median']:g} ({x['pg_min']}–{x['pg_max']})",
                  f"{x['response_median']:.2f} / {x['response_p99']:.2f}", f"{x['expert_median']:.2f}", f"{x['d_median']:.2f}", str(x["n"])] for x in r["by_tick"]]
        L += ["  " + line for line in grid(r["by_tick"], cells, head, [max(wide(cells, i), len(h)) + 2 for i, h in enumerate(head)])]
        L.append(f"     最小余量：联合 {r['min_margin_ms']:.2f} ms，Expert {r['min_expert_margin_ms']:.2f} ms；KV 就绪 预期 {r['kv_ready_expected']:.2f}，首个动作 预期 {r['action_expected']:.2f}")
        L.append("")
    # 3. the comparisons
    L.append("3. 三个比较：Full − B（实测 / 冻结表预期；只对通过检查的窗做差）")
    head = ["实验", "k：B → Full", "按时五拍 %：B → Full", "Δk", "Δ按时五拍", "ΔKV 就绪 中位 (p99)", "Δ新 KV 首次读取", "Δ首个动作 中位 (p99)", "Δ最小联合余量", "读法"]
    cells = []
    notes = {"E1": "单次扰动：两边都 5 拍、同一拍读新 KV，差别只在被扰动的那一拍推进了几层",
             "E2": "核心：Full 把刷新从 6 拍缩到 5 拍，首个动作早一个周期（180 ms）",
             "E3": "轻度扰动：两边同一策略路径，1/7 不被触发"}
    for exp in ("E1", "E2", "E3"):
        b, f = (next(r for r in got if r["exp"] == exp and r["policy"] == "fixedq"), next(r for r in got if r["exp"] == exp and r["policy"] == "dynq"))
        if b["check"] != "PASS" or f["check"] != "PASS":
            cells.append([exp, "—", "—", "—", "—", "—", "—", "—", "—", f"未做差（B {b['check']}，Full {f['check']}）"])
            continue
        ekb, ekf = b["kv_ready_expected"], f["kv_ready_expected"]
        cells.append([exp, f"{b['k_median']:g} → {f['k_median']:g}（预期 {b['k_expected']} → {f['k_expected']}）",
                      f"{b['within_five']:.0f} → {f['within_five']:.0f}", f"{f['k_median'] - b['k_median']:+g}",
                      f"{f['within_five'] - b['within_five']:+.1f}",
                      f"{f['kv_ready_median'] - b['kv_ready_median']:+.2f} ({f['kv_ready_p99'] - b['kv_ready_p99']:+.2f}) / 预期 {ekf - ekb:+.2f}",
                      f"{f['reader_median'] - b['reader_median']:+.2f} ({f['reader_p99'] - b['reader_p99']:+.2f})",
                      f"{f['action_median'] - b['action_median']:+.2f} ({f['action_p99'] - b['action_p99']:+.2f}) / 预期 {f['action_expected'] - b['action_expected']:+.2f}",
                      f"{f['min_margin_ms'] - b['min_margin_ms']:+.2f}", notes[exp]])
    L += grid(got, cells, head, [max(wide(cells, i), len(h)) + 2 for i, h in enumerate(head)])
    L += ["",
          "4. 读法",
          "  - 每个窗口是一次锁频窗、50 个刷新；同一实验的两窗相邻运行（B 先、Full 后），板上的漂移以 Step 6.3 的重复窗为尺度（p50 ≈ 0.1 ms）。",
          "  - 各拍延迟是构造出来的（time.sleep），d 里含它；决策按冻结表在那一拍实测的 d 上做出，检查逐拍按实测重算。",
          "  - 1/7 这一侧第一次在板上发射（之前只捕获过）：它的周期时间以实测为准；冻结时间上 2 层 @1/7 在 d = 20 ms 时 Expert 余量 9.1 ms、联合余量 5.4 ms。",
          "  - 「按时五拍」把拍数与超期合在一起看：一个 6 拍的刷新即使零违约也不算按时五拍。",
          "  （本文件由 on_table.py 生成。）"]
    rows = [{k: v for k, v in r.items() if k not in ("figures", "by_tick")} for r in got]
    return "\n".join(L) + "\n", rows


if __name__ == "__main__":
    text, rows = table()
    (HERE / "on_table.txt").write_text(text)
    with open(HERE / "on_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(text, end="")
