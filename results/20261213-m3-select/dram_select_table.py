#!/usr/bin/env python3
"""Relate the measured DRAM bandwidth (solo + co-run), Expert interference, and
net co-execution gain to the plan selector's choices (SEL-1 and SEL-2).

Pure offline synthesis over already-measured, same-calibre batches on the AGX Orin
(contract layout 561, k = 8 split, N = 10, clocks locked, SM mask):
  - results/20261212-dram/cells/quota_dram.csv + counters.json        (solo DRAM)
  - results/20261213-m3-dram/dram/quota_dram.csv + dram_table.txt     (co-run DRAM)
  - results/20261213-pair-grid/pair_grid.csv + quota-alones/quota.csv (pair timing & interference)
  - results/20261213-m3-select/plans/plan_{SEL-1,SEL-2}.csv           (selector output)
  - results/20261213-m3-select/plan-*-P180-r*/summary_replay.json     (replay check)
"""
import argparse
import csv
import json
import pathlib
import re
import statistics
import unicodedata

PEAK_GBPS = 204.8
BLOCKS = ["siglip", "pg0", "pg1", "pg2", "pg3", "pg4", "pg5", "pg6"]
KINDS = [
    ("SigLIP", ["siglip"]),
    ("PG 3层", ["pg0", "pg2", "pg4", "pg6"]),
    ("PG 2层", ["pg1", "pg3", "pg5"]),
]
KIND_OF = {b: label for label, bs in KINDS for b in bs}


def wide(text):
    return sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in text)


def pad(text, width, right=False):
    fill = " " * max(0, width - wide(text))
    return fill + text if right else text + fill


def read_solo_dram(path):
    out = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            out[r["block"], int(r["tpcs"])] = {
                "ms": float(r["ms"]),
                "gpu_gbps": float(r["gpu_gbps"]),
                "pct_peak": float(r["gpu_gbps"]) / PEAK_GBPS * 100.0,
                "mb": float(r["mb_per_replay"]),
                "read_pct": float(r["gpu_read_pct"]),
                "write_pct": float(r["gpu_write_pct"]),
            }
    return out


def read_solo_counters(path):
    doc = json.load(open(path))
    out = {}
    for r in doc["ranges"]:
        m = re.fullmatch(r"cell (\S+) (\d+)", r["text"])
        if m:
            out[m.group(1), int(m.group(2))] = {
                "read_p95": float(r["2"]["p95"]),
                "read_max": float(r["2"]["max"]),
                "write_p95": float(r["3"]["p95"]),
            }
    return out


def read_corun_dram(csv_path, txt_path):
    out = {}
    with open(csv_path) as f:
        for r in csv.DictReader(f):
            b = r["block"]
            if b.startswith("co-"):
                b = b[3:]
            out[b, int(r["tpcs"])] = {
                "ms": float(r["ms"]),
                "gpu_gbps": float(r["gpu_gbps"]),
                "pct_peak": float(r["gpu_gbps"]) / PEAK_GBPS * 100.0,
                "mb": float(r["mb_per_replay"]),
                "read_pct": float(r["gpu_read_pct"]),
                "write_pct": float(r["gpu_write_pct"]),
            }
    pat = re.compile(
        r"^cell co-(\S+)\s+(\d+)\s+.*?gpu_r\s+[\d.]+\s+\[\s*[\d.]+,\s*([\d.]+)\]\s+max\s+(\d+)"
        r"\s+gpu_w\s+[\d.]+\s+\[\s*[\d.]+,\s*([\d.]+)\]\s+max\s+(\d+)"
    )
    with open(txt_path) as f:
        for line in f:
            m = pat.match(line)
            if m:
                key = (m.group(1), int(m.group(2)))
                if key in out:
                    out[key]["read_p95"] = float(m.group(3))
                    out[key]["read_max"] = float(m.group(4))
                    out[key]["write_p95"] = float(m.group(5))
    return out


def read_quota_alones(path):
    out = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            out[r["block"], int(r["tpcs"])] = float(r["median"])
    return out


def read_pair_grid(path):
    out = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            key = (r["block_id"], r["mode"], int(r["vlm_tpcs"]))
            out[key] = {
                "expert_ms": float(r["expert_done_ms"]),
                "vlm_ms": float(r["vlm_done_ms"]),
                "joint_ms": float(r["joint_done_ms"]),
                "joint_p99": float(r["joint_done_ms_p99"]),
                "overlap_ms": float(r["overlap_ms"]),
                "expert_slowdown": float(r["expert_slowdown"]),
                "net_gain_ms": float(r["net_gain_ms"]),
            }
    return out


def read_plan(path):
    plan = {}
    with open(path) as f:
        lines = [ln for ln in f if not ln.lstrip().startswith("#")]
    for r in csv.DictReader(lines):
        if r["execution"] == "serial":
            plan[r["block"]] = ("serial", None)
        else:
            q = int(r["vlm_tpcs"])
            plan[r["block"]] = (f"{q}/{8 - q}", q)
    return plan


def read_replay_medians(select_dir):
    out = {}
    for scheme in ("S", "F", "SEL-1", "SEL-2"):
        per_block = {b: [] for b in BLOCKS}
        for r in (1, 2, 3):
            p = select_dir / f"plan-{scheme}-P180-r{r}" / "summary_replay.json"
            if not p.exists():
                continue
            by_b = json.load(open(p))["runs"]["P=180"]["by_block"]
            for b in BLOCKS:
                per_block[b].append(float(by_b[b]["period_response_wall_ms"]["median"]))
        out[scheme] = {b: statistics.median(vs) for b, vs in per_block.items() if vs}
    return out


def cell_metrics(block, q, solo_dram, solo_cnt, corun_dram, alones, grid):
    ser = grid[block, "serial", 8]
    dual = grid[block, "dual", 8]
    cell = grid[block, "fixed", q]

    e_ser = ser["expert_ms"]
    v_ser = ser["joint_ms"] - e_ser
    e_alone_q = alones["expert", 8 - q] * 10.0

    delta_e_total = cell["expert_ms"] - e_ser
    r_e_total_pct = delta_e_total / e_ser * 100.0
    delta_e_quota = e_alone_q - e_ser
    delta_e_interf = cell["expert_ms"] - e_alone_q
    r_e_vs_quota_pct = delta_e_interf / e_alone_q * 100.0
    interf_rate_pct = delta_e_interf / cell["overlap_ms"] * 100.0

    sd8 = solo_dram[block, 8]
    sdq = solo_dram[block, q]
    ed_q = solo_dram["expert", 8 - q]
    cd = corun_dram[block, q]

    solo_sum_gbps = sdq["gpu_gbps"] + ed_q["gpu_gbps"]
    mb_alone = sdq["mb"] + ed_q["mb"] * 10.0
    gbps_ratio = cd["gpu_gbps"] / solo_sum_gbps
    mb_ratio = cd["mb"] / mb_alone

    overlap_gbps = None
    if cell["vlm_ms"] < cell["expert_ms"]:
        tail_ms = cd["ms"] - cell["vlm_ms"]
        if tail_ms > 0:
            est_overlap_mb = cd["mb"] - ed_q["gpu_gbps"] * tail_ms
            overlap_gbps = est_overlap_mb / cell["vlm_ms"]

    dual_r_e_pct = (dual["expert_ms"] - e_ser) / e_ser * 100.0

    return {
        "block": block,
        "kind": KIND_OF[block],
        "q": q,
        "solo8_gbps": sd8["gpu_gbps"],
        "solo8_pct": sd8["pct_peak"],
        "solo8_mb": sd8["mb"],
        "solo8_r_p95": solo_cnt[block, 8]["read_p95"],
        "soloq_gbps": sdq["gpu_gbps"],
        "corun_gbps": cd["gpu_gbps"],
        "corun_pct": cd["pct_peak"],
        "corun_r_p95": cd.get("read_p95"),
        "solo_sum_gbps": solo_sum_gbps,
        "gbps_ratio": gbps_ratio,
        "mb_ratio": mb_ratio,
        "overlap_gbps_est": overlap_gbps,
        "dual_r_e_pct": dual_r_e_pct,
        "dual_gain_ms": dual["net_gain_ms"],
        "r_e_total_pct": r_e_total_pct,
        "r_e_vs_quota_pct": r_e_vs_quota_pct,
        "delta_e_total": delta_e_total,
        "delta_e_quota": delta_e_quota,
        "delta_e_interf": delta_e_interf,
        "interf_rate_pct": interf_rate_pct,
        "v_ser_ms": v_ser,
        "v_co_ms": cell["vlm_ms"],
        "e_co_ms": cell["expert_ms"],
        "joint_ms": cell["joint_ms"],
        "serial_ms": ser["joint_ms"],
        "overlap_ms": cell["overlap_ms"],
        "gain_ms": cell["net_gain_ms"],
        "ends_last": "VLM" if cell["vlm_ms"] > cell["expert_ms"] else "Expert",
    }


def med(items, key):
    vals = [x[key] for x in items if x[key] is not None]
    return statistics.median(vals) if vals else None


def rng(items, key):
    vals = [x[key] for x in items if x[key] is not None]
    return (min(vals), max(vals)) if vals else (None, None)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=pathlib.Path, default=pathlib.Path(__file__).resolve().parents[2])
    ap.add_argument("--out", type=pathlib.Path)
    args = ap.parse_args()
    root = args.root

    solo_dram = read_solo_dram(root / "results/20261212-dram/cells/quota_dram.csv")
    solo_cnt = read_solo_counters(root / "results/20261212-dram/cells/counters.json")
    corun_dram = read_corun_dram(
        root / "results/20261213-m3-dram/dram/quota_dram.csv",
        root / "results/20261213-m3-dram/dram/dram_table.txt",
    )
    alones = read_quota_alones(root / "results/20261213-pair-grid/quota-alones/quota.csv")
    grid = read_pair_grid(root / "results/20261213-pair-grid/pair_grid.csv")
    sel_dir = root / "results/20261213-m3-select"
    plan_sel1 = read_plan(sel_dir / "plans/plan_SEL-1.csv")
    plan_sel2 = read_plan(sel_dir / "plans/plan_SEL-2.csv")
    replay = read_replay_medians(sel_dir)

    expert8 = solo_dram["expert", 8]
    expert8_cnt = solo_cnt["expert", 8]
    max_corun = max(corun_dram.values(), key=lambda x: x["gpu_gbps"])

    lines = [
        "M3 补充分析表 — DRAM 访存特征、Expert 干扰程度与 plan_selector 选择结果对照（全部复用已有数据）",
        "统一口径：AGX Orin 64GB，合同布局 561，k=8 切分，N=10，锁频，libsmctrl SM Mask，峰值 DRAM 标定 100% = 204.8 GB/s（流式拷贝 189.7 GB/s）。",
        "数据来源：独占 DRAM = results/20261212-dram/cells/quota_dram.csv + counters.json；"
        "共执行 DRAM = results/20261213-m3-dram/dram/quota_dram.csv + dram_table.txt；",
        "          配对干扰与净收益 = results/20261213-pair-grid/pair_grid.csv + quota-alones/quota.csv；"
        "计划与回放 = results/20261213-m3-select/plans + plan-*-P180-r*。",
        f"参考基线：Expert 单独 10 步 @8 TPCs = {alones['expert', 8]*10:.2f} ms（串行格 {grid['siglip', 'serial', 8]['expert_ms']:.2f}–{grid['pg4', 'serial', 8]['expert_ms']:.2f} ms），"
        f"独占 DRAM = {expert8['gpu_gbps']:.1f} GB/s（{expert8['pct_peak']:.1f}% 峰值，10 kHz 读 p95 = {expert8_cnt['read_p95']:.0f}%），单次总量 {expert8['mb']*10:.0f} MB；",
        f"          Expert 单独 10 步 @7 TPCs = {alones['expert', 7]*10:.2f} ms（{solo_dram['expert', 7]['gpu_gbps']:.1f} GB/s），"
        f"@6 TPCs = {alones['expert', 6]*10:.2f} ms（{solo_dram['expert', 6]['gpu_gbps']:.1f} GB/s）。",
        "",
        "1. 核心关联表（按三类子块汇总；多块时取中位数，净收益括号内为同类范围）",
        "   说明：R_E(总) = 相对全 GPU 独占 Expert 的总变慢（含配额缩减 + 跨流干扰）；R_E(纯干扰) = 相对同配额独占 Expert 的纯共跑变慢（剥离配额缩减）；",
        "         带宽/流量均为 GPU 源读+写实测值；SEL-1 候选 {serial, 2/6}，SEL-2 候选 {serial, 1/7..7/1}，余量阈值 1.0 ms。",
    ]

    hdr1 = " ".join([
        pad("子块类", 7),
        pad("独占8TPC GB/s(%峰)", 18, True),
        pad("单次MB", 7, True),
        pad("配额", 5, True),
        pad("共跑GB/s(%峰)", 14, True),
        pad("MB放大", 6, True),
        pad("Expert R_E总", 12, True),
        pad("纯干扰(vs配额)", 17, True),
        pad("净收益 G(ms)", 21, True),
        pad("SEL-1", 9, True),
        pad("SEL-2", 9, True),
    ])
    lines.append(hdr1)
    lines.append("-" * wide(hdr1))

    summary_specs = [
        ("SigLIP", ["siglip"], 2, plan_sel1["siglip"][0], plan_sel2["siglip"][0]),
        ("PG 3层", ["pg0", "pg2", "pg4", "pg6"], 2, plan_sel1["pg0"][0], plan_sel2["pg0"][0]),
        ("PG 2层", ["pg1", "pg3", "pg5"], 2, plan_sel1["pg1"][0], "—(选1/7)"),
        ("PG 2层", ["pg1", "pg3", "pg5"], 1, "—(无1/7)", plan_sel2["pg1"][0]),
    ]
    kind_stats = {}
    for kind, bs, q, s1, s2 in summary_specs:
        ms = [cell_metrics(b, q, solo_dram, solo_cnt, corun_dram, alones, grid) for b in bs]
        kind_stats[kind, q] = ms
        g_lo, g_hi = rng(ms, "gain_ms")
        g_str = f"{ms[0]['gain_ms']:+.2f}" if len(ms) == 1 else f"{med(ms, 'gain_ms'):+.2f} ({g_lo:+.2f}..{g_hi:+.2f})"
        lines.append(" ".join([
            pad(kind, 7),
            pad(f"{med(ms, 'solo8_gbps'):5.1f} ({med(ms, 'solo8_pct'):4.1f}%)", 18, True),
            pad(f"{med(ms, 'solo8_mb'):6.0f}", 7, True),
            pad(f"{q}/{8 - q}", 5, True),
            pad(f"{med(ms, 'corun_gbps'):5.1f} ({med(ms, 'corun_pct'):4.1f}%)", 14, True),
            pad(f"×{med(ms, 'mb_ratio'):.2f}", 6, True),
            pad(f"{med(ms, 'r_e_total_pct'):+.1f}%", 12, True),
            pad(f"{med(ms, 'r_e_vs_quota_pct'):+.1f}% (+{med(ms, 'delta_e_interf'):.1f}ms)", 17, True),
            pad(g_str, 21, True),
            pad(s1, 9, True),
            pad(s2, 9, True),
        ]))

    lines += [
        "",
        "2. 净收益恒等式分解（中位数，ms）：",
        "   当 Expert 后完成（makespan = Expert_co）时：",
        "     G = T_serial − T_co = T_VLM_solo@8 − ΔE_quota(配额缩减固定代价) − ΔE_interf(纯共跑干扰代价)",
        "   当 VLM 后完成（1/7 下的 SigLIP 与 PG 3层）时，makespan = VLM_co，净收益由 T_serial − VLM_co 决定。",
    ]
    hdr2 = " ".join([
        pad("子块类", 7),
        pad("配额", 5, True),
        pad("可隐藏VLM", 9, True),
        pad("ΔE配额", 8, True),
        pad("ΔE干扰", 8, True),
        pad("重叠时长", 9, True),
        pad("单位重叠干扰", 12, True),
        pad("VLM同配额GB/s", 13, True),
        pad("后结束方", 8, True),
        pad("净收益G", 8, True),
        pad("推算重叠窗GB/s*", 15, True),
    ])
    lines.append(hdr2)
    lines.append("-" * wide(hdr2))
    decomp_specs = [
        ("SigLIP", ["siglip"], 2),
        ("PG 3层", ["pg0", "pg2", "pg4", "pg6"], 2),
        ("PG 2层", ["pg1", "pg3", "pg5"], 2),
        ("SigLIP", ["siglip"], 1),
        ("PG 3层", ["pg0", "pg2", "pg4", "pg6"], 1),
        ("PG 2层", ["pg1", "pg3", "pg5"], 1),
    ]
    for kind, bs, q in decomp_specs:
        ms = [cell_metrics(b, q, solo_dram, solo_cnt, corun_dram, alones, grid) for b in bs]
        kind_stats[kind, q] = ms
        ov_gbps = med(ms, "overlap_gbps_est")
        ov_str = "—" if ov_gbps is None else f"{ov_gbps:5.1f} ({ov_gbps / PEAK_GBPS * 100:.0f}%)"
        lines.append(" ".join([
            pad(kind, 7),
            pad(f"{q}/{8 - q}", 5, True),
            pad(f"+{med(ms, 'v_ser_ms'):.2f}", 9, True),
            pad(f"-{med(ms, 'delta_e_quota'):.2f}", 8, True),
            pad(f"-{med(ms, 'delta_e_interf'):.2f}", 8, True),
            pad(f"{med(ms, 'overlap_ms'):6.1f}ms", 9, True),
            pad(f"{med(ms, 'interf_rate_pct'):5.1f}%", 12, True),
            pad(f"{med(ms, 'soloq_gbps'):5.1f}", 13, True),
            pad(ms[0]["ends_last"], 8, True),
            pad(f"{med(ms, 'gain_ms'):+.2f}", 8, True),
            pad(ov_str, 15, True),
        ]))
    lines.append("   * 推算重叠窗 GB/s = (整格实测 MB − Expert 同配额独占 GB/s × VLM 结束后的 Expert 尾段 ms) / 重叠 ms；仅算术推算，非独立 nsys 切片。")

    lines += [
        "",
        "3. 逐子块明细（8 个子块在 2/6、1/7 及 SEL-2 所选配额下的 DRAM、干扰、网格净收益与板上回放实测验证）",
    ]
    hdr3 = " ".join([
        pad("block", 6),
        pad("类", 6),
        pad("独占GB/s", 8, True),
        pad("读p95", 5, True),
        pad("dual R_E", 8, True),
        pad("2/6干扰", 7, True),
        pad("2/6 G", 7, True),
        pad("1/7干扰", 7, True),
        pad("1/7 G", 7, True),
        pad("SEL-2", 5, True),
        pad("共跑GB/s", 8, True),
        pad("共/独之和", 9, True),
        pad("共跑读p95", 9, True),
        pad("回放SEL-2省S", 12, True),
    ])
    lines.append(hdr3)
    lines.append("-" * wide(hdr3))
    for b in BLOCKS:
        m2 = cell_metrics(b, 2, solo_dram, solo_cnt, corun_dram, alones, grid)
        m1 = cell_metrics(b, 1, solo_dram, solo_cnt, corun_dram, alones, grid)
        s2_lbl, s2_q = plan_sel2[b]
        mc = m2 if s2_q == 2 else m1
        rep_gain = replay["S"][b] - replay["SEL-2"][b]
        lines.append(" ".join([
            pad(b, 6),
            pad(KIND_OF[b], 6),
            pad(f"{m2['solo8_gbps']:5.1f}", 8, True),
            pad(f"{m2['solo8_r_p95']:3.0f}%", 5, True),
            pad(f"{m2['dual_r_e_pct']:+.1f}%", 8, True),
            pad(f"{m2['r_e_vs_quota_pct']:+.1f}%", 7, True),
            pad(f"{m2['gain_ms']:+.2f}", 7, True),
            pad(f"{m1['r_e_vs_quota_pct']:+.1f}%", 7, True),
            pad(f"{m1['gain_ms']:+.2f}", 7, True),
            pad(s2_lbl, 5, True),
            pad(f"{mc['corun_gbps']:5.1f}", 8, True),
            pad(f"{mc['gbps_ratio']:.2f}", 9, True),
            pad(f"{mc['corun_r_p95']:3.0f}%", 9, True),
            pad(f"{rep_gain:+.2f} ms", 12, True),
        ]))

    s_sig2 = kind_stats["SigLIP", 2][0]
    s_sig1 = kind_stats["SigLIP", 1][0]
    s_pg3_2 = kind_stats["PG 3层", 2]
    s_pg3_1 = kind_stats["PG 3层", 1]
    s_pg2_2 = kind_stats["PG 2层", 2]
    s_pg2_1 = kind_stats["PG 2层", 1]
    rep_sig_gain = replay["S"]["siglip"] - replay["SEL-2"]["siglip"]

    lines += [
        "",
        "4. 与“访存重子块独占执行”规则的逐项核对（仅列实测数值与对照，路线取舍归学生）",
        f"   (a) 排序相反：三类子块中，独占带宽最高（{s_sig2['solo8_gbps']:.1f} GB/s，{s_sig2['solo8_pct']:.1f}% 峰值；屋顶普查中更大屋顶为访存）、"
        f"单次总量最大（{s_sig2['solo8_mb']:.0f} MB）、对 Expert 纯干扰最重（2/6 下 +{s_sig2['r_e_vs_quota_pct']:.1f}% / +{s_sig2['delta_e_interf']:.1f} ms，"
        f"无分区 dual +{s_sig2['dual_r_e_pct']:.1f}%）的 SigLIP，共执行净收益反而最大（网格 {s_sig2['gain_ms']:+.2f} ms，回放实测 {rep_sig_gain:+.2f} ms）。",
        f"       若按“访存最重→独占”把 SigLIP 切回串行，每次刷新会直接损失约 11 ms，且其周期从 {replay['SEL-2']['siglip']:.2f} ms 退回 {replay['S']['siglip']:.2f} ms"
        "（P=180 ms 下 S 方案 20/6000 次违约全部落在 SigLIP）。",
        f"   (b) 独占选择并非由“访存更重”触发：SEL-1 唯一判给独占的 PG 2层，其独占带宽（{med(s_pg2_2, 'solo8_gbps'):.1f} GB/s）与 PG 3层"
        f"（{med(s_pg3_2, 'solo8_gbps'):.1f} GB/s）一致（同层结构、不同层数），且 2/6 下对 Expert 的纯干扰（+{med(s_pg2_2, 'r_e_vs_quota_pct'):.1f}% / +{med(s_pg2_2, 'delta_e_interf'):.1f} ms）"
        "反而是三类里最低的。它在 2/6 下净收益归零，原因是可隐藏耗时仅 "
        f"{med(s_pg2_2, 'v_ser_ms'):.1f} ms，摊不平 Expert 从 8→6 TPC 的固定配额缩减代价（{med(s_pg2_2, 'delta_e_quota'):.1f} ms）加跨流干扰（{med(s_pg2_2, 'delta_e_interf'):.1f} ms）；",
        f"       放开 1/7 后，Expert 8→7 TPC 配额缩减代价降至 {med(s_pg2_1, 'delta_e_quota'):.1f} ms，总代价低于 {med(s_pg2_1, 'v_ser_ms'):.1f} ms，"
        f"立刻转为 {med(s_pg2_1, 'gain_ms'):+.2f} ms 正收益，因此 SEL-2 下 8 个子块全部共跑、无一独占。",
        f"   (c) 内存总线未饱和，但跨流干扰速率与 VLM 带宽同向变化：全部 56 个共执行格子的最高整格实测带宽为 {max_corun['gpu_gbps']:.1f} GB/s"
        f"（{max_corun['pct_peak']:.1f}% 峰值，低于 SigLIP 全 GPU 独占 {s_sig2['solo8_gbps']:.1f} GB/s），10 kHz 读带宽 p95 为 75–80%（低于 SigLIP 独占 85%），"
        f"推算重叠窗均值约 {s_sig2['overlap_gbps_est']:.1f} / {med(s_pg3_2, 'overlap_gbps_est'):.1f} / {med(s_pg2_2, 'overlap_gbps_est'):.1f} GB/s（~60% 峰值）。",
        f"       单次共执行总字节量为两段独占之和的 ×{s_sig2['mb_ratio']:.2f}–×{med(s_pg3_2, 'mb_ratio'):.2f}（2/6）与 ×{med(s_pg2_1, 'mb_ratio'):.2f}（1/7 PG 2层；无缓存硬件计数器，仅记录已测字节放大）。",
        f"       按单位重叠时间折算，VLM 从 2 TPC 降到 1 TPC 时其独占带宽约减半（SigLIP {s_sig2['soloq_gbps']:.1f}→{s_sig1['soloq_gbps']:.1f}、PG {med(s_pg3_2, 'soloq_gbps'):.1f}→{med(s_pg3_1, 'soloq_gbps'):.1f} GB/s），"
        f"对 Expert 的单位重叠干扰速率同比例减半（SigLIP {s_sig2['interf_rate_pct']:.1f}%→{s_sig1['interf_rate_pct']:.1f}%、PG 3层 {med(s_pg3_2, 'interf_rate_pct'):.1f}%→{med(s_pg3_1, 'interf_rate_pct'):.1f}%、PG 2层 {med(s_pg2_2, 'interf_rate_pct'):.1f}%→{med(s_pg2_1, 'interf_rate_pct'):.1f}%）。",
        "   (d) 选择器口径说明：plan_selector.py 按实测配对净收益 G（> 1.0 ms 余量阈值）选择，已同时计入可隐藏时间、配额缩减代价与真实访存/跨流干扰；"
        "若未来其他布局或负载下某子块因访存干扰过重使 ΔE_quota + ΔE_interf ≥ T_VLM_solo，选择器会自动将其判回 serial（独占）。",
        "       本工况（561 / k=8）实测不支持用独占 DRAM 带宽单指标决定独占执行；这与任务书“共执行是否值得保留，由真实负载测量决定，不由算力/带宽标签预设”一致。",
    ]

    text = "\n".join(lines) + "\n"
    if args.out:
        args.out.write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
