#!/usr/bin/env python3
"""实验三's table (results/20261214-return-pair): what the five local pairings E0–E4 said, and the three ablations
the user derives from them — every figure from return_pairs.csv, which pi05/return_pair.py wrote on the board.

Sections:
  1  per configuration: n, the joint completion (makespan) p50 / p95 / p99, the Expert job, block6, the tail, and
     the user's Δt = block6_done − expert_done (its median, and how often it was positive — the Expert finished
     before the block, the boundary's best case for a return);
  2  the return (E4): how many of the 30 runs returned (case A of the user's sketch) and how many did not (case
     B); each case's own tail and joint times — "如果大多数样本属于情况B，说明当前6+1切分与2/6配额组合难以产生
     有效归还"; the tail's SMs as the witness saw them, per case;
  3  the ablations on the medians of the joint completion: H_split = E2 − E1, H_stepwise = E3 − E2, G_return =
     E3 − E4, G_net = E1 − E4 — the user's formulas, with A6 holding the VLM work at 7 layers on both sides;
  4  every run (one line), the witness's SM strings included.

Usage: return_pair_table.py <run folder> [--out DIR]
"""
import argparse
import csv
import json
import pathlib
import statistics

CONFIGS = ("E0", "E1", "E2", "E3", "E4")
MAIN = "joint_done_ms"


def q(values, p):
    s = sorted(values)
    pos = p * (len(s) - 1)
    low = int(pos)
    return s[low] + (s[min(low + 1, len(s) - 1)] - s[low]) * (pos - low)


def med(values):
    return statistics.median(values) if values else float("nan")


def fnum(x):
    return float(x) if x not in ("", None) else float("nan")


def load(folder):
    rows = list(csv.DictReader(open(pathlib.Path(folder) / "return_pairs.csv")))
    if rows and "iteration" not in rows[0]:
        raise SystemExit(f"{folder / 'return_pairs.csv'}: the header is not the runner's (config, iteration, "
                         "expert_done_ms, ...) — nothing to read")
    for r in rows:
        r["iteration"] = int(r["iteration"])
        for k in ("expert_done_ms", "block6_done_ms", "tail_start_ms", "tail_done_ms", "joint_done_ms", "dt_ms",
                  "return_latency_ms"):
            r[k] = fnum(r[k])
        r["returned"] = True if r["returned"] == "True" else False if r["returned"] == "False" else None
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=pathlib.Path)
    ap.add_argument("--out", type=pathlib.Path)
    args = ap.parse_args()
    rows = load(args.folder)
    env = {}
    if (pathlib.Path(args.folder) / "summary_return_pair.json").exists():
        env = json.load(open(pathlib.Path(args.folder) / "summary_return_pair.json")).get("environment", {})
    by = {name: [r for r in rows if r["config"] == name] for name in CONFIGS}
    missing = [name for name in CONFIGS if not by[name]]
    out = [f"实验三 — the elastic-return pairings of {args.folder}"
           + (f" (splits {env.get('splits')}, VLM {env.get('vlm_tpcs')} TPCs, the Expert job {env.get('expert_steps')} steps, "
              f"{env.get('iters')} measured rounds after {env.get('warmup')} warm-ups each, layout {env.get('layout')})" if env else ""),
           "times are CUDA-event ms from the start line; the joint = the makespan (both sides done); "
           "Δt = block6_done − expert_done (positive: the Expert finished first, the boundary's best case)",
           f"missing configurations: {missing or 'none'}",
           "",
           "1. 每个配置：joint p50/p95/p99，Expert 任务，block6，尾块，Δt 的中位数与其为正的次数",
           f"{'配置':6s} {'n':>3s} {'joint p50':>9s} {'p95':>8s} {'p99':>8s} {'Expert p50':>10s} {'block6 p50':>10s} "
           f"{'尾块 p50':>9s} {'Δt 中位数':>9s} {'Δt>0':>6s}"]
    med_of = {}
    for name in CONFIGS:
        rs = by[name]
        if not rs:
            continue
        joint = [r[MAIN] for r in rs]
        med_of[name] = med(joint)
        out.append(f"{name:6s} {len(rs):3d} {med(joint):9.2f} {q(joint, .95):8.2f} {q(joint, .99):8.2f} "
                   f"{med([r['expert_done_ms'] for r in rs]):10.2f} {med([r['block6_done_ms'] for r in rs]):10.2f} "
                   f"{med([r['tail_done_ms'] for r in rs]):9.2f} {med([r['dt_ms'] for r in rs]):+9.2f} "
                   f"{sum(r['dt_ms'] > 0 for r in rs):4d}/{len(rs)}")

    e4 = by["E4"]
    if e4:
        ret = [r for r in e4 if r["returned"]]
        kept = [r for r in e4 if r["returned"] is False]
        out += ["", "2. E4 的归还（情况 A = returned，情况 B = 尾块留在受限配额）",
                f"   returned {len(ret)}/{len(e4)}（情况 A），not returned {len(kept)}/{len(e4)}（情况 B）"]
        for label, group in (("情况 A（returned）", ret), ("情况 B（not returned）", kept)):
            if group:
                out.append(f"   {label:14s} n {len(group):2d}  joint 中位数 {med([r[MAIN] for r in group]):7.2f}  "
                           f"尾块 中位数 {med([r['tail_done_ms'] for r in group]):7.2f}  "
                           f"Δt 中位数 {med([r['dt_ms'] for r in group]):+6.2f}")
        tail_sms = {}
        for r in e4:
            tail_sms.setdefault("returned" if r["returned"] else "not returned", {}).setdefault(r["tail_sms"], 0)
            tail_sms["returned" if r["returned"] else "not returned"][r["tail_sms"]] += 1
        for case, counts in tail_sms.items():
            out.append(f"   尾块实际 SM（{case}）: " + "; ".join(f"{sms or '—'} ×{n}" for sms, n in sorted(counts.items(), key=lambda t: -t[1])))
        block_sms = {r["block_sms"] for r in e4}
        expert_sms = {r["expert_sms"] for r in e4}
        out.append(f"   block6 的 SM（30 次应全相同）: {'; '.join(sorted(block_sms))};   Expert 的 SM: {'; '.join(sorted(expert_sms))}")

    if len(med_of) == len(CONFIGS):
        h_split = med_of["E2"] - med_of["E1"]
        h_step = med_of["E3"] - med_of["E2"]
        g_return = med_of["E3"] - med_of["E4"]
        g_net = med_of["E1"] - med_of["E4"]
        out += ["", "3. 消融（各中位数之差，ms；正 = 后者更慢/前者更快，按用户的公式）",
                f"   H_split    = T_E2 − T_E1 = {med_of['E2']:.2f} − {med_of['E1']:.2f} = {h_split:+.2f}   （切分开销；A6：两边都是 7 层）",
                f"   H_stepwise = T_E3 − T_E2 = {med_of['E3']:.2f} − {med_of['E2']:.2f} = {h_step:+.2f}   （逐块提交开销）",
                f"   G_return   = T_E3 − T_E4 = {med_of['E3']:.2f} − {med_of['E4']:.2f} = {g_return:+.2f}   （资源归还收益）",
                f"   G_net      = T_E1 − T_E4 = {med_of['E1']:.2f} − {med_of['E4']:.2f} = {g_net:+.2f}   （最终净收益）"]

    out += ["", "4. 每次运行（150 行）: 配置, 轮次, Expert, block6, 尾块起点→终点, joint, Δt, returned, 尾块 SM",
            f"   {'配置':6s} {'轮':>3s} {'Expert':>8s} {'block6':>8s} {'尾块':>17s} {'joint':>8s} {'Δt':>7s} {'ret':>5s}  尾块 SM"]
    for r in rows:
        tail = f"{r['tail_start_ms']:7.2f}→{r['tail_done_ms']:6.2f}" if r["tail_start_ms"] == r["tail_start_ms"] else f"{'—':>17s}"
        out.append(f"   {r['config']:6s} {r['iteration']:3d} {r['expert_done_ms']:8.2f} {r['block6_done_ms']:8.2f} "
                   f"{tail} {r[MAIN]:8.2f} {r['dt_ms']:+7.2f} {str(r['returned']):>5s}  {r['tail_sms'] or '—'}")
    text = "\n".join(out) + "\n"
    print(text, end="")
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "return_pair_table.txt").write_text(text)


if __name__ == "__main__":
    main()
