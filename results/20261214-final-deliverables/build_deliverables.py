#!/usr/bin/env python3
"""Unified Step 4 deliverable generator (results/20261214-final-deliverables):
Produces the 3 tables (.txt + .csv) and 4 figures (.png + .pdf) purely from raw measured batches:
  Table 1 / Fig 1: Sub-block DRAM, Expert interference, gain decomposition & offline quota selection
  Fig 2:           Empirical CDF of period_response_wall_ms (S / F / SEL-1 / SEL-2, 24000 periods at P=180)
  Table 2 / Fig 3: Ablation comparison (Part A: task book's 4 ablations + Dual-vs-Fixed spatial partition;
                   Part B: A6/A7/A8 & L=5 split-position)
  Table 3 / Fig 4: Real budget sweep & backlog statistics (158..180 ms, short test + 169/179 fill + 160/162 expansion)

Run with ~/miniforge3/envs/pytorch/bin/python -W error::UserWarning build_deliverables.py
"""
import argparse
import csv
import json
import pathlib
import re
import statistics
import unicodedata

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["PingFang SC", "Hiragino Sans", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

PEAK_GBPS = 204.8
BLOCKS = ["siglip", "pg0", "pg1", "pg2", "pg3", "pg4", "pg5", "pg6"]
KINDS = [
    ("SigLIP", ["siglip"]),
    ("PG 3层", ["pg0", "pg2", "pg4", "pg6"]),
    ("PG 2层", ["pg1", "pg3", "pg5"]),
]
KIND_OF = {b: lbl for lbl, bs in KINDS for b in bs}
SCHEMES = ["S", "F", "SEL-1", "SEL-2"]
SCHEME_COLORS = {"S": "#6e6e6e", "F": "#1f77b4", "SEL-1": "#2ca02c", "SEL-2": "#d62728"}
SCHEME_LABELS = {
    "S": "S（全串行）",
    "F": "F（固定 2/6）",
    "SEL-1": "SEL-1（选择性执行）",
    "SEL-2": "SEL-2（选择性配额）",
}


def wide(text):
    return sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in str(text))


def pad(text, width, right=False):
    s = str(text)
    fill = " " * max(0, width - wide(s))
    return fill + s if right else s + fill


def quantile(values, q):
    s = sorted(values)
    pos = q * (len(s) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def p3(values):
    return quantile(values, 0.50), quantile(values, 0.95), quantile(values, 0.99)


def slope(values):
    n = len(values)
    if n < 2:
        return 0.0
    mx = (n - 1) / 2.0
    my = statistics.fmean(values)
    return sum((i - mx) * (y - my) for i, y in enumerate(values)) / sum((i - mx) ** 2 for i in range(n))


def longest_run(flags):
    best = cur = 0
    for f in flags:
        cur = cur + 1 if f else 0
        if cur > best:
            best = cur
    return best


def read_solo_dram(path):
    out = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            out[r["block"], int(r["tpcs"])] = {
                "ms": float(r["ms"]),
                "gbps": float(r["gpu_gbps"]),
                "pct": float(r["gpu_gbps"]) / PEAK_GBPS * 100.0,
                "mb": float(r["mb_per_replay"]),
            }
    return out


def read_solo_counters(path):
    doc = json.load(open(path))
    out = {}
    for r in doc["ranges"]:
        m = re.fullmatch(r"cell (\S+) (\d+)", r["text"])
        if m:
            out[m.group(1), int(m.group(2))] = {"read_p95": float(r["2"]["p95"]), "write_p95": float(r["3"]["p95"])}
    return out


def read_corun_dram(csv_path, txt_path):
    out = {}
    with open(csv_path) as f:
        for r in csv.DictReader(f):
            b = r["block"][3:] if r["block"].startswith("co-") else r["block"]
            out[b, int(r["tpcs"])] = {
                "ms": float(r["ms"]),
                "gbps": float(r["gpu_gbps"]),
                "pct": float(r["gpu_gbps"]) / PEAK_GBPS * 100.0,
                "mb": float(r["mb_per_replay"]),
            }
    pat = re.compile(
        r"^cell co-(\S+)\s+(\d+)\s+.*?gpu_r\s+[\d.]+\s+\[\s*[\d.]+,\s*([\d.]+)\]"
    )
    with open(txt_path) as f:
        for line in f:
            m = pat.match(line)
            if m and (m.group(1), int(m.group(2))) in out:
                out[m.group(1), int(m.group(2))]["read_p95"] = float(m.group(3))
    return out


def read_quota_alones(path):
    return {(r["block"], int(r["tpcs"])): float(r["median"]) for r in csv.DictReader(open(path))}


def read_pair_grid(path):
    out = {}
    for r in csv.DictReader(open(path)):
        out[r["block_id"], r["mode"], int(r["vlm_tpcs"])] = {
            "expert": float(r["expert_done_ms"]),
            "vlm": float(r["vlm_done_ms"]),
            "joint": float(r["joint_done_ms"]),
            "joint_p99": float(r["joint_done_ms_p99"]),
            "overlap": float(r["overlap_ms"]),
            "slow": float(r["expert_slowdown"]),
            "gain": float(r["net_gain_ms"]),
        }
    return out


def read_plan(path):
    lines = [ln for ln in open(path) if not ln.lstrip().startswith("#")]
    out = {}
    for r in csv.DictReader(lines):
        if r["execution"] == "serial":
            out[r["block"]] = ("serial", None)
        else:
            q = int(r["vlm_tpcs"])
            out[r["block"]] = (f"{q}/{8 - q}", q)
    return out


# ---------- TABLE 1 + FIG 1: Sub-block DRAM, Interference & Quota Selection ----------

def build_table1_and_fig1(root, out_dir):
    solo_dram = read_solo_dram(root / "results/20261212-dram/cells/quota_dram.csv")
    solo_cnt = read_solo_counters(root / "results/20261212-dram/cells/counters.json")
    corun_dram = read_corun_dram(
        root / "results/20261213-m3-dram/dram/quota_dram.csv",
        root / "results/20261213-m3-dram/dram/dram_table.txt",
    )
    alones = read_quota_alones(root / "results/20261213-pair-grid/quota-alones/quota.csv")
    grid = read_pair_grid(root / "results/20261213-pair-grid/pair_grid.csv")
    sel_dir = root / "results/20261213-m3-select"
    plan_s1 = read_plan(sel_dir / "plans/plan_SEL-1.csv")
    plan_s2 = read_plan(sel_dir / "plans/plan_SEL-2.csv")

    # Replay medians (3 windows at P=180)
    replay = {}
    for scheme in SCHEMES:
        per_b = {b: [] for b in BLOCKS}
        for r in (1, 2, 3):
            by_b = json.load(open(sel_dir / f"plan-{scheme}-P180-r{r}/summary_replay.json"))["runs"]["P=180"]["by_block"]
            for b in BLOCKS:
                per_b[b].append(float(by_b[b]["period_response_wall_ms"]["median"]))
        replay[scheme] = {b: statistics.median(vs) for b, vs in per_b.items()}

    rows_csv = []
    for b in BLOCKS:
        ser = grid[b, "serial", 8]
        dual = grid[b, "dual", 8]
        c1 = grid[b, "fixed", 1]
        c2 = grid[b, "fixed", 2]
        c3 = grid[b, "fixed", 3]
        e_ser = ser["expert"]
        v_ser = ser["joint"] - e_ser
        e7 = alones["expert", 7] * 10.0
        e6 = alones["expert", 6] * 10.0
        re_dual = (dual["expert"] - e_ser) / e_ser * 100.0
        re_tot_2 = (c2["expert"] - e_ser) / e_ser * 100.0
        re_int_2 = (c2["expert"] - e6) / e6 * 100.0
        de_q2 = e6 - e_ser
        de_i2 = c2["expert"] - e6
        re_tot_1 = (c1["expert"] - e_ser) / e_ser * 100.0
        re_int_1 = (c1["expert"] - e7) / e7 * 100.0
        de_q1 = e7 - e_ser
        de_i1 = c1["expert"] - e7

        s1_lbl, _ = plan_s1[b]
        s2_lbl, s2_q = plan_s2[b]
        sd8 = solo_dram[b, 8]
        sdq = solo_dram[b, s2_q]
        edq = solo_dram["expert", 8 - s2_q]
        cd = corun_dram[b, s2_q]
        mb_ratio = cd["mb"] / (sdq["mb"] + edq["mb"] * 10.0)
        gbps_ratio = cd["gbps"] / (sdq["gbps"] + edq["gbps"])
        rep_gain_s2 = replay["S"][b] - replay["SEL-2"][b]

        if b == "siglip":
            reason = "独占耗时39.8ms>2/6总代价28.7ms→+11.15ms；1/7下VLM拉长至197.6ms反亏-19.9ms"
        elif KIND_OF[b] == "PG 3层":
            reason = "独占耗时~29.1ms>2/6总代价~22.8ms→+6.0..+6.8ms；1/7下VLM拉长至~167ms无收益"
        else:
            reason = "独占耗时~19.4ms摊不平2/6总代价~19.3ms(SEL-1退回serial)；1/7配额代价减半→+4.6..+5.4ms(SEL-2选1/7)"

        rows_csv.append({
            "block": b, "kind": KIND_OF[b],
            "solo_ms": round(v_ser, 2),
            "solo8_gbps": round(sd8["gbps"], 1), "solo8_pct_peak": round(sd8["pct"], 1),
            "solo8_mb": round(sd8["mb"], 0), "solo8_read_p95_pct": round(solo_cnt[b, 8]["read_p95"], 0),
            "dual_re_pct": round(re_dual, 1), "dual_gain_ms": round(dual["gain"], 2),
            "q2_re_total_pct": round(re_tot_2, 1), "q2_re_interf_pct": round(re_int_2, 1),
            "q2_de_quota_ms": round(de_q2, 2), "q2_de_interf_ms": round(de_i2, 2),
            "q2_gain_ms": round(c2["gain"], 2),
            "q1_re_total_pct": round(re_tot_1, 1), "q1_re_interf_pct": round(re_int_1, 1),
            "q1_de_quota_ms": round(de_q1, 2), "q1_de_interf_ms": round(de_i1, 2),
            "q1_gain_ms": round(c1["gain"], 2),
            "q3_gain_ms": round(c3["gain"], 2),
            "sel1_choice": s1_lbl, "sel2_choice": s2_lbl,
            "corun_gbps_at_sel2": round(cd["gbps"], 1), "corun_pct_peak": round(cd["pct"], 1),
            "corun_over_sum": round(gbps_ratio, 2), "corun_mb_ratio": round(mb_ratio, 2),
            "corun_read_p95_pct": round(cd["read_p95"], 0),
            "replay_sel2_vs_s_ms": round(rep_gain_s2, 2),
            "selection_reason": reason,
        })

    with open(out_dir / "table1_subblock_dram_interference_plan.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_csv[0].keys()))
        w.writeheader()
        w.writerows(rows_csv)

    # Pretty text table
    lines = [
        "表 1  子块干扰、访存特征与最终执行计划（全部复用已有锁频测量；561 布局，k=8，N=10，SM Mask，100% 峰值 = 204.8 GB/s）",
        "来源：独占 DRAM (20261212-dram) · 共执行 DRAM (20261213-m3-dram) · 配对网格 (20261213-pair-grid) · 计划回放 (20261213-m3-select，余量 1.0 ms)",
        "",
    ]
    hdr = " ".join([
        pad("子块", 6), pad("类别", 6), pad("独占ms", 6, True), pad("独占GB/s", 8, True),
        pad("读p95", 5, True), pad("单次MB", 6, True), pad("2/6纯干扰", 9, True), pad("2/6 G", 7, True),
        pad("1/7纯干扰", 9, True), pad("1/7 G", 7, True), pad("SEL-1", 6, True), pad("SEL-2", 5, True),
        pad("共跑GB/s", 8, True), pad("MB放大", 6, True), pad("回放省S", 8, True),
    ])
    lines += [hdr, "-" * wide(hdr)]
    for r in rows_csv:
        lines.append(" ".join([
            pad(r["block"], 6), pad(r["kind"], 6), pad(f"{r['solo_ms']:.2f}", 6, True),
            pad(f"{r['solo8_gbps']:.1f}", 8, True), pad(f"{r['solo8_read_p95_pct']:.0f}%", 5, True),
            pad(f"{r['solo8_mb']:.0f}", 6, True), pad(f"+{r['q2_re_interf_pct']:.1f}%", 9, True),
            pad(f"{r['q2_gain_ms']:+.2f}", 7, True), pad(f"+{r['q1_re_interf_pct']:.1f}%", 9, True),
            pad(f"{r['q1_gain_ms']:+.2f}", 7, True), pad(r["sel1_choice"], 6, True),
            pad(r["sel2_choice"], 5, True), pad(f"{r['corun_gbps_at_sel2']:.1f}", 8, True),
            pad(f"×{r['corun_mb_ratio']:.2f}", 6, True), pad(f"{r['replay_sel2_vs_s_ms']:+.2f}", 8, True),
        ]))
    lines += [
        "",
        "按子块选择依据（G = T_VLM_solo@8 − ΔE_quota − ΔE_interf，其中 Expert 8→6 配额代价 ~12.8 ms，8→7 约 ~7.0 ms；q≥3 全部更差或负收益）：",
        "  - SigLIP (2/6)：独占带宽最高 (115.7 GB/s, 56.5%)、单次流量最大 (4613 MB)、对 Expert 纯干扰最重 (+10.4%/+15.7 ms)，",
        "    但可隐藏耗时达 39.83 ms > (12.96+15.72) ms → 净收益 +11.15 ms 为全模型最高；1/7 下自身被拉长到 197.6 ms 超过 Expert (-19.9 ms)，故 SEL-1/SEL-2 均选 2/6。",
        "  - pg0/pg2/pg4/pg6 (PG 3层, 2/6)：独占带宽 92.7–93.7 GB/s，可隐藏 ~29.1 ms > 2/6 总代价 ~22.8 ms → 净收益 +5.96..+6.81 ms；",
        "    1/7 下自身拉长至 ~167 ms 略超 Expert (-0.53..+1.04 ms)，故均选 2/6。",
        "  - pg1/pg3/pg5 (PG 2层, SEL-1 选 serial / SEL-2 选 1/7)：独占带宽 93.1–94.8 GB/s（与 PG 3层一致），对 Expert 纯干扰最低 (+4.3..+4.5%)，",
        "    但在 2/6 下可隐藏耗时仅 ~19.4 ms，摊不平 12.7 ms 配额代价 + 6.6 ms 干扰 → 净收益 -0.39..+0.38 ms（低于 1.0 ms 阈值，SEL-1 判回 serial）；",
        "    放开 1/7 后配额代价降至 ~6.9 ms 且 VLM 在 113.5 ms 内结束 → 净收益转为 +4.55..+5.37 ms，SEL-2 全部选 1/7（全模型无一子块需要独占）。",
        "  - 总线饱和核对：56 个共执行格子最高整格实测带宽 111.6 GB/s (54.5% 峰值，读 p95 75–80%)，总线未饱和，不支持仅按独占 DRAM 带宽标签决定独占。",
    ]
    (out_dir / "table1_subblock_dram_interference_plan.txt").write_text("\n".join(lines) + "\n")

    # ---- Figure 1: Offline Quota Selection (Left: gain heatmap; Right: gain decomposition + DRAM) ----
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(14.5, 5.8), gridspec_kw={"width_ratios": [1.35, 1.0]})

    cols = [("dual", 8, "dual\n8/8")] + [("fixed", q, f"{q}/{8 - q}") for q in range(1, 6)]
    mat = np.zeros((len(BLOCKS), len(cols)))
    for i, b in enumerate(BLOCKS):
        for j, (mode, q, _) in enumerate(cols):
            mat[i, j] = grid[b, mode, q]["gain"]

    im = axL.imshow(mat, cmap="RdYlGn", vmin=-25, vmax=15, aspect="auto")
    axL.set_xticks(range(len(cols)))
    axL.set_xticklabels([c[2] for c in cols], fontsize=9.5)
    axL.set_yticks(range(len(BLOCKS)))
    axL.set_yticklabels([f"{b} ({KIND_OF[b]})" for b in BLOCKS], fontsize=9.5)
    axL.set_xlabel("执行方式 / 配额（VLM TPC / Expert TPC；q6/q7 均 < −119 ms 略去）", fontsize=10)
    axL.set_title("(a) 逐子块相对串行的净收益 G (ms) 与计划选择", fontsize=11)
    for i, b in enumerate(BLOCKS):
        s2_lbl, s2_q = plan_s2[b]
        s1_lbl, s1_q = plan_s1[b]
        for j, (mode, q, _) in enumerate(cols):
            val = mat[i, j]
            txt_col = "white" if val < -18 else "black"
            tag = ""
            if mode == "fixed" and q == s2_q:
                tag = "\n★SEL-2"
                rect = plt.Rectangle((j - 0.48, i - 0.48), 0.96, 0.96, fill=False, edgecolor="#b22222", lw=2.2)
                axL.add_patch(rect)
            if mode == "fixed" and q == s1_q:
                tag = "\n★SEL-1/2" if q == s2_q else "\n■SEL-1"
            axL.text(j, i, f"{val:+.1f}{tag}", ha="center", va="center", fontsize=8.0,
                     color=txt_col, fontweight=600 if tag else "normal")
        if s1_q is None:
            axL.text(len(cols) - 0.35, i, "SEL-1: serial", ha="left", va="center", fontsize=7.8,
                     color="#1b5e20", fontweight=600)
    axL.set_xlim(-0.5, len(cols) + 0.55)
    cbar = fig.colorbar(im, ax=axL, fraction=0.036, pad=0.02)
    cbar.set_label("净收益 G = T_serial − T_co (ms)", fontsize=9)

    # Right panel: decomposition of SigLIP@2/6, PG3@2/6, PG2@2/6, PG2@1/7 + solo DRAM overlay
    cats = [
        ("SigLIP\n2/6\n(SEL-1/2)", ["siglip"], 2),
        ("PG 3层\n2/6\n(SEL-1/2)", ["pg0", "pg2", "pg4", "pg6"], 2),
        ("PG 2层\n2/6\n(SEL-1→serial)", ["pg1", "pg3", "pg5"], 2),
        ("PG 2层\n1/7\n(SEL-2)", ["pg1", "pg3", "pg5"], 1),
    ]
    xs = np.arange(len(cats))
    v_hide, dq, di, net_g, dram_solo = [], [], [], [], []
    for _, bs, q in cats:
        v_hide.append(statistics.median(grid[b, "serial", 8]["joint"] - grid[b, "serial", 8]["expert"] for b in bs))
        e_q = alones["expert", 8 - q] * 10.0
        dq.append(statistics.median(e_q - grid[b, "serial", 8]["expert"] for b in bs))
        di.append(statistics.median(grid[b, "fixed", q]["expert"] - e_q for b in bs))
        net_g.append(statistics.median(grid[b, "fixed", q]["gain"] for b in bs))
        dram_solo.append(statistics.median(solo_dram[b, 8]["gbps"] for b in bs))

    w = 0.34
    axR.bar(xs - w / 2, v_hide, width=w, color="#4e79a7", label="可隐藏 VLM 独占耗时")
    axR.bar(xs + w / 2, dq, width=w, color="#f28e2b", label="Expert 配额缩减代价 ΔE_quota")
    axR.bar(xs + w / 2, di, width=w, bottom=dq, color="#e15759", label="Expert 跨流干扰代价 ΔE_interf")
    for x, vh, qv, iv, g in zip(xs, v_hide, dq, di, net_g):
        top = max(vh, qv + iv)
        y_txt = top + 3.2 if x >= 2 else top + 1.3
        axR.text(x, y_txt, f"G = {g:+.2f} ms", ha="center", va="bottom", fontsize=8.6,
                 fontweight=600, color="#b22222" if g > 1.0 else "#444444",
                 bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.88), zorder=6)
    axR.set_xticks(xs)
    axR.set_xticklabels([c[0] for c in cats], fontsize=8.8)
    axR.set_ylabel("时间 (ms)", fontsize=10)
    axR.set_ylim(0, 50)
    axR.grid(axis="y", lw=0.35, alpha=0.6)
    axR.set_title("(b) 净收益恒等式分解 vs 独占 DRAM 带宽", fontsize=11)

    axR2 = axR.twinx()
    axR2.plot(xs, dram_solo, color="#222222", marker="D", lw=1.6, ms=6, linestyle="--", label="独占 8 TPC 带宽 (GB/s)")
    axR2.set_ylabel("独占 DRAM 带宽 (GB/s，峰值 204.8)", fontsize=9.5)
    axR2.set_ylim(55, 145)

    h1, l1 = axR.get_legend_handles_labels()
    h2, l2 = axR2.get_legend_handles_labels()
    axR.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.8, frameon=True, framealpha=0.9)

    fig.suptitle("图 1  不同子块的离线配额选择与访存/干扰分解（AGX Orin，561 布局，k=8，SM Mask）", fontsize=12.5, y=0.98)
    fig.subplots_adjust(left=0.09, right=0.93, top=0.87, bottom=0.14, wspace=0.28)
    fig.savefig(out_dir / "fig1_offline_quota_selection.png", dpi=200)
    fig.savefig(out_dir / "fig1_offline_quota_selection.pdf")
    plt.close(fig)


# ---------- FIG 2: Empirical CDF of Period Response Time (P = 180 ms, 24000 periods) ----------

def build_fig2(root, out_dir):
    sel_dir = root / "results/20261213-m3-select"
    pooled = {}
    for scheme in SCHEMES:
        vals = []
        for r in (1, 2, 3):
            with open(sel_dir / f"plan-{scheme}-P180-r{r}/periods_P180.csv") as f:
                for row in csv.DictReader(f):
                    vals.append(float(row["period_response_wall_ms"]))
        pooled[scheme] = np.sort(np.asarray(vals, dtype=float))

    fig, (ax, axZ) = plt.subplots(1, 2, figsize=(13.5, 5.2), gridspec_kw={"width_ratios": [1.55, 1.0]})
    for scheme in SCHEMES:
        arr = pooled[scheme]
        ys = np.arange(1, len(arr) + 1) / len(arr)
        lw = 2.2 if scheme in ("S", "SEL-2") else 1.8
        ls = "--" if scheme == "SEL-1" else "-"
        p50_v, p95_v, p99_v = p3(arr.tolist())
        lbl = f"{SCHEME_LABELS[scheme]}  p50={p50_v:.1f} / p95={p95_v:.1f} / p99={p99_v:.1f}"
        ax.plot(arr, ys, color=SCHEME_COLORS[scheme], lw=lw, ls=ls, label=lbl)
        axZ.plot(arr, ys, color=SCHEME_COLORS[scheme], lw=lw, ls=ls, label=scheme)

    for q, qlbl in ((0.50, "p50"), (0.95, "p95"), (0.99, "p99")):
        ax.axhline(q, color="#aaaaaa", lw=0.7, ls=":")
        ax.text(151.3, q + 0.008, qlbl, fontsize=8, color="#555555")
    ax.axvline(180.0, color="#b22222", lw=1.2, ls="--", label="预算 P = 180 ms")
    ax.set_xlim(151, 182)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("周期响应时间 period_response_wall_ms (ms)", fontsize=10)
    ax.set_ylabel("经验累积分布函数 (CDF)", fontsize=10)
    ax.set_title("(a) 全分布 CDF（每方案 3 窗口合并 6000 周期，共 24000 周期）", fontsize=10.5)
    ax.grid(True, lw=0.35, alpha=0.6)
    ax.legend(loc="lower right", fontsize=8.0, frameon=True, framealpha=0.92)

    # Annotate the three sub-block plateaus in clean whitespace
    ax.annotate("PG 2层 (3/8=37.5%)\nSEL-2 1/7 降至 ~153 ms", xy=(153.3, 0.22), xytext=(151.8, 0.62),
                arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.0), fontsize=8.2, color="#b22222",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
    ax.annotate("PG 3层 (4/8=50%)\n共跑 ~161.6 vs 串行 ~168 ms", xy=(161.7, 0.65), xytext=(161.8, 0.44),
                arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=1.0), fontsize=8.2, color="#1f4e79",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.88))
    ax.annotate("SigLIP (1/8=12.5%)\n共跑 ~168 vs 串行 ~178.6 ms", xy=(178.5, 0.93), xytext=(169.3, 0.74),
                arrowprops=dict(arrowstyle="->", color="#555555", lw=1.0), fontsize=8.2, color="#444444",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.88))

    # Right panel: zoom on upper tail (p86..p100)
    axZ.axhline(0.95, color="#aaaaaa", lw=0.7, ls=":")
    axZ.axhline(0.99, color="#aaaaaa", lw=0.7, ls=":")
    axZ.axvline(180.0, color="#b22222", lw=1.2, ls="--")
    axZ.text(177.2, 0.956, "P = 180 ms\nS 违约 20/6000\n其余 0/6000", ha="right", va="bottom",
             fontsize=8.4, color="#b22222", bbox=dict(boxstyle="round,pad=0.3", fc="#fff5f5", ec="#b22222", lw=0.8))
    axZ.set_xlim(166.5, 181.8)
    axZ.set_ylim(0.86, 1.005)
    axZ.set_xlabel("周期响应时间 (ms)", fontsize=10)
    axZ.set_ylabel("CDF (p86 – p100 尾部放大)", fontsize=10)
    axZ.set_title("(b) 尾部放大（SigLIP 周期主导 p95/p99）", fontsize=10.5)
    axZ.grid(True, lw=0.35, alpha=0.6)
    axZ.legend(loc="lower right", fontsize=8.5, frameon=True, framealpha=0.92)

    fig.suptitle("图 2  S、F、SEL-1、SEL-2 的周期响应时间 CDF（P = 180 ms，561 布局，k=8，锁频）", fontsize=12.5, y=0.98)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.87, bottom=0.13, wspace=0.20)
    fig.savefig(out_dir / "fig2_period_response_cdf.png", dpi=200)
    fig.savefig(out_dir / "fig2_period_response_cdf.pdf")
    plt.close(fig)


# ---------- TABLE 2 + FIG 3: Ablations (task book's four + local single-variable ones) ----------

def load_return_csv(path):
    by = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            by.setdefault(r["config"], []).append(r)
    return by


def load_pairs_csv(path):
    by = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            by.setdefault((r["mode"], int(r["quota"])), []).append(r)
    return by


def summarize_return_rows(rows):
    joints = [float(r["joint_done_ms"]) for r in rows]
    exps = [float(r["expert_done_ms"]) for r in rows]
    blks = [float(r["block6_done_ms"]) for r in rows]
    tails = [float(r["tail_done_ms"]) for r in rows]
    dts = [float(r["dt_ms"]) for r in rows]
    rets = [r["returned"] == "True" for r in rows if r["returned"] != ""]
    p50_j, p95_j, p99_j = p3(joints)
    return {
        "n": len(rows), "p50": p50_j, "p95": p95_j, "p99": p99_j,
        "expert_p50": quantile(exps, 0.5), "block_p50": quantile(blks, 0.5),
        "tail_p50": quantile(tails, 0.5), "dt_p50": quantile(dts, 0.5),
        "returned": f"{sum(rets)}/{len(rets)}" if rets else "—",
    }


def summarize_fixed_rows(rows):
    joints = [float(r["makespan_ms"]) for r in rows]
    exps = [float(r["expert_done_ms"]) for r in rows]
    vlms = [float(r["vlm_done_ms"]) for r in rows]
    p50_j, p95_j, p99_j = p3(joints)
    return {
        "n": len(rows), "p50": p50_j, "p95": p95_j, "p99": p99_j,
        "expert_p50": quantile(exps, 0.5), "block_p50": quantile(vlms, 0.5),
        "tail_p50": quantile(vlms, 0.5), "dt_p50": quantile([v - e for v, e in zip(vlms, exps)], 0.5),
        "returned": "—",
    }


def grid_cell_stats(cell):
    """A pairing-grid cell: its joint's median and p99 (the grid carries no p95)."""
    return {
        "n": 30, "p50": cell["joint"], "p95": None, "p99": cell["joint_p99"],
        "expert_p50": cell["expert"], "block_p50": cell["vlm"],
        "dt_p50": cell["vlm"] - cell["expert"], "returned": "—",
    }


def kind_median(cells, key):
    return statistics.median(c[key] for c in cells)


def refresh_sums(select_dir, scheme):
    """Per window: the sum of each refresh's 8 periods (main mark) -> {round: [sum, ...]}."""
    out = {}
    for r in (1, 2, 3):
        p = select_dir / f"plan-{scheme}-P180-r{r}" / "periods_P180.csv"
        if not p.exists():
            continue
        acc = {}
        for row in csv.DictReader(open(p)):
            if row.get("refresh") not in ("", None):
                acc[int(row["refresh"])] = acc.get(int(row["refresh"]), 0.0) + float(row["period_response_wall_ms"])
        out[r] = list(acc.values())
    return out


def period_marks(select_dir, scheme, blocks=None):
    vals = []
    for r in (1, 2, 3):
        p = select_dir / f"plan-{scheme}-P180-r{r}" / "periods_P180.csv"
        if not p.exists():
            continue
        vals.extend(
            float(row["period_response_wall_ms"])
            for row in csv.DictReader(open(p))
            if blocks is None or row["block"] in blocks
        )
    return vals


def paired_by_round(sums_a, sums_b):
    """a - b of each round's per-refresh median, for rounds both have -> [diff by round]."""
    return [statistics.median(sums_a[r]) - statistics.median(sums_b[r]) for r in sorted(set(sums_a) & set(sums_b))]


def fmt3(st):
    return f"{st['p50']:.2f}/{st['p95']:.2f}/{st['p99']:.2f}" if st.get("p95") is not None else f"{st['p50']:.2f} (p99 {st['p99']:.2f})"


def build_table2_and_fig3(root, out_dir):
    ret_dir = root / "results/20261214-return-pair"
    fix_dir = root / "results/20261214-fixed-cells"
    pos_dir = root / "results/20261214-split-pos"
    sel_dir = root / "results/20261213-m3-select"
    cond_dir = root / "results/20261213-m3-conditions"
    quota_dir = root / "results/20261213-m3-quota"
    grid = read_pair_grid(root / "results/20261213-pair-grid/pair_grid.csv")

    e_rows = load_return_csv(ret_dir / "measured/return_pairs.csv")
    c31 = load_return_csv(ret_dir / "C31/return_pairs.csv")
    d32 = load_return_csv(ret_dir / "D32/return_pairs.csv")
    l4 = {q: summarize_fixed_rows(rows) for (mode, q), rows in load_pairs_csv(fix_dir / "L4/pairs.csv").items() if mode == "fixed"}
    l5 = {q: summarize_fixed_rows(rows) for (mode, q), rows in load_pairs_csv(fix_dir / "L5/pairs.csv").items() if mode == "fixed"}
    pos = {tag: load_return_csv(pos_dir / tag / "return_pairs.csv") for tag in ("D14", "D23", "D41")
           if (pos_dir / tag / "return_pairs.csv").exists()}
    e = {name: summarize_return_rows(rows) for name, rows in e_rows.items()}
    f_c31, r_c31 = summarize_return_rows(c31["F"]), summarize_return_rows(c31["R"])
    f_d32, r_d32 = summarize_return_rows(d32["F"]), summarize_return_rows(d32["R"])
    ret = {  # label -> (split, quota, fixed, return, source)
        "1/7 3+1": ("3+1", 1, f_c31, r_c31, "20261214-return-pair/C31"),
        "1/7 3+2": ("3+2", 1, f_d32, r_d32, "20261214-return-pair/D32"),
    }
    if "D41" in pos:
        ret["1/7 4+1"] = ("4+1", 1, summarize_return_rows(pos["D41"]["F"]), summarize_return_rows(pos["D41"]["R"]), "20261214-split-pos/D41")
    ret["2/6 6+1"] = ("6+1", 2, e["E3"], e["E4"], "20261214-return-pair/measured")

    # ---- Replay level: plan batch per-refresh sums, paired by round ----
    sums = {s: refresh_sums(sel_dir, s) for s in SCHEMES}
    pooled_sum = {s: [v for r in sorted(sums[s]) for v in sums[s][r]] for s in SCHEMES if sums[s]}
    sum_q = {s: dict(zip(("p50", "p95", "p99"), p3(v))) for s, v in pooled_sum.items()}
    paired = {
        (a, b): paired_by_round(sums[a], sums[b])
        for a, b in (("F", "S"), ("SEL-1", "F"), ("SEL-2", "F"), ("SEL-2", "S"))
        if sums.get(a) and sums.get(b)
    }
    two_layer = {s: dict(zip(("p50", "p95", "p99"), p3(period_marks(sel_dir, s, ("pg1", "pg3", "pg5"))))) for s in ("F", "SEL-2")}
    k8 = {}
    for scheme, name in (("serial", "m3-serial-P180"), ("dual", "m3-dual-P180"),
                         ("fixed", "m3-fixed-P180"), ("return", "m3-return-P180")):
        p = cond_dir / name / "summary_replay.json"
        if p.exists():
            run = json.load(open(p))["runs"]["P=180"]
            per_rows = list(csv.DictReader(open(cond_dir / name / "periods_P180.csv")))
            ref_acc = {}
            for row in per_rows:
                rf = int(row["refresh"])
                ref_acc[rf] = ref_acc.get(rf, 0.0) + float(row["period_response_wall_ms"])
            w_p50, w_p95, w_p99 = p3([float(r["period_response_wall_ms"]) for r in per_rows])
            e_p50, e_p95, e_p99 = p3([float(r["expert_ms"]) for r in per_rows])
            s_p50, s_p95, s_p99 = p3(list(ref_acc.values()))
            ffile = (cond_dir / name).with_name(name + ".foreign")
            nf = len([x for x in ffile.read_text().splitlines() if x.strip()]) if ffile.exists() else 0
            k8[scheme] = {
                "periods": run["periods"], "refreshes": run["refreshes"], "violations": run["period_violations"],
                "ready_p50": run["ready_wall_ms"]["median"], "ready_p99": run["ready_wall_ms"]["p99"],
                "t_pub_p50": run["lifecycle"]["refresh_t_publish_ms"]["median"],
                "returns": run.get("returns"), "foreign": nf,
                "wall": {"p50": w_p50, "p95": w_p95, "p99": w_p99},
                "expert": {"p50": e_p50, "p95": e_p95, "p99": e_p99},
                "sum_wall": {"p50": s_p50, "p95": s_p95, "p99": s_p99},
                # the event-clock pieces per sub-block (a replay period = the Expert job, then / beside one sub-block)
                "blk_expert": {b: run["by_block"][b]["expert_ms"]["median"] for b in BLOCKS},
                "blk_vlm": {b: run["by_block"][b]["vlm_ms"]["median"] for b in BLOCKS},
                "wall_minus_cycle": quantile(
                    [float(r["period_response_wall_ms"]) - (float(r["period_response_ms"]) - float(r["wake_late_ms"])) for r in per_rows], 0.5),
                "notif": run["notification_after_events_ms"]["median"],
            }
    # the two tools' event-clock pieces against each other: the replay's (one whole-job Expert graph) against the
    # pairing grid's (ten single-step Expert graphs behind a start gate), the same sub-block and quota
    piece_gap = {}
    for gmode, rmode, q in (("serial", "serial", 8), ("dual", "dual", 8), ("fixed", "fixed", 2)):
        if rmode not in k8:
            continue
        piece_gap[gmode] = {
            "expert": max(abs(grid[b, gmode, q]["expert"] - k8[rmode]["blk_expert"][b]) for b in BLOCKS),
            "vlm": max(abs(grid[b, gmode, q]["vlm"] - k8[rmode]["blk_vlm"][b]) for b in BLOCKS),
        }
    pg_e = max(v["expert"] for v in piece_gap.values()) if piece_gap else 0.0
    # the sub-block's own time compares only where both tools time it beside the Expert (serial's is timed after it)
    pg_v = max(v["vlm"] for m, v in piece_gap.items() if m != "serial") if piece_gap else 0.0
    wmc = [k8[s]["wall_minus_cycle"] for s in ("serial", "dual", "fixed") if s in k8]
    wmc_lo, wmc_hi = (min(wmc), max(wmc)) if wmc else (0.0, 0.0)

    q4_rep = None
    p_q4 = quota_dir / "q4-fixed-P180" / "summary_replay.json"
    if p_q4.exists():
        run = json.load(open(p_q4))["runs"]["P=180"]
        per_rows = list(csv.DictReader(open(quota_dir / "q4-fixed-P180" / "periods_P180.csv")))
        ref_rows = list(csv.DictReader(open(quota_dir / "q4-fixed-P180" / "refreshes_P180.csv")))
        w_p50, w_p95, w_p99 = p3([float(r["period_response_wall_ms"]) for r in per_rows])
        e_p50, e_p95, e_p99 = p3([float(r["expert_ms"]) for r in per_rows])
        busy_vals = [float(r["busy_ms"]) for r in ref_rows]
        late_vals = [float(r["wake_late_ms"]) for r in per_rows]
        ffile4 = (quota_dir / "q4-fixed-P180").with_name("q4-fixed-P180.foreign")
        q4_rep = {
            "foreign": len([x for x in ffile4.read_text().splitlines() if x.strip()]) if ffile4.exists() else 0,
            "gap_expert": max(abs(grid[b, "fixed", 4]["expert"] - run["by_block"][b]["expert_ms"]["median"]) for b in BLOCKS),
            "gap_vlm": max(abs(grid[b, "fixed", 4]["vlm"] - run["by_block"][b]["vlm_ms"]["median"]) for b in BLOCKS),
            "periods": run["periods"], "refreshes": run["refreshes"],
            "violations": run["period_violations"], "late_refreshes": run["refreshes_with_a_late_period"],
            "ready_p50": run["ready_wall_ms"]["median"], "ready_p99": run["ready_wall_ms"]["p99"],
            "t_pub_p50": run["lifecycle"]["refresh_t_publish_ms"]["median"],
            "busy_p50": quantile(busy_vals, 0.5), "busy_min": min(busy_vals), "busy_max": max(busy_vals),
            "late_min": min(late_vals), "late_max": max(late_vals),
            "wall": {"p50": w_p50, "p95": w_p95, "p99": w_p99},
            "expert": {"p50": e_p50, "p95": e_p95, "p99": e_p99},
            "by_kind_expert": {
                "SigLIP": run["by_block"]["siglip"]["expert_ms"]["median"],
                "PG 3层": statistics.median(run["by_block"][b]["expert_ms"]["median"] for b in ("pg0", "pg2", "pg4", "pg6")),
                "PG 2层": statistics.median(run["by_block"][b]["expert_ms"]["median"] for b in ("pg1", "pg3", "pg5")),
            },
        }

    # ---- Pairing level: grid by sub-block kind ----
    kinds = {"SigLIP": ["siglip"], "PG 3层": ["pg0", "pg2", "pg4", "pg6"], "PG 2层": ["pg1", "pg3", "pg5"]}
    chosen_q = {"SigLIP": 2, "PG 3层": 2, "PG 2层": 1}
    even = {k: [grid_cell_stats(grid[b, "fixed", 4]) for b in bs] for k, bs in kinds.items()}
    dual_cells = {k: [grid_cell_stats(grid[b, "dual", 8]) for b in bs] for k, bs in kinds.items()}
    fixed2_cells = {k: [grid_cell_stats(grid[b, "fixed", 2]) for b in bs] for k, bs in kinds.items()}
    serial_cells = {k: [grid_cell_stats(grid[b, "serial", 8]) for b in bs] for k, bs in kinds.items()}
    chosen = {k: [grid_cell_stats(grid[b, "fixed", chosen_q[k]]) for b in bs] for k, bs in kinds.items()}
    sum_pred = {
        "4/4 均分": sum(c["p50"] for cs in even.values() for c in cs),
        "Dual（无分区）": sum(c["p50"] for cs in dual_cells.values() for c in cs),
        "F（全部 2/6）": sum(grid[b, "fixed", 2]["joint"] for b in BLOCKS),
        "SEL-2": sum(grid[b, "fixed", chosen_q[k]]["joint"] for k, bs in kinds.items() for b in bs),
        "S": sum(grid[b, "serial", 8]["joint"] for b in BLOCKS),
    }
    by_size = {  # layers -> {quota: [stats, ...]}; 4-7 layer blocks start from layer 2
        2: {2: [grid_cell_stats(grid[b, "fixed", 2]) for b in kinds["PG 2层"]], 1: [grid_cell_stats(grid[b, "fixed", 1]) for b in kinds["PG 2层"]]},
        3: {2: [grid_cell_stats(grid[b, "fixed", 2]) for b in kinds["PG 3层"]], 1: [grid_cell_stats(grid[b, "fixed", 1]) for b in kinds["PG 3层"]]},
        4: {2: [l4[2]], 1: [l4[1]]},
        5: {2: [l5[2]], 1: [l5[1]]},
        6: {2: [e["E0"]]},
        7: {2: [e["E1"]]},
    }
    best_fixed = {"L=4": l4[2]["p50"], "L=5": l5[2]["p50"]}
    # the overlapping cell of two batches: a 3-layer block at 1/7, the grid's four against return-pair's two
    g31 = [grid[b, "fixed", 1]["vlm"] for b in kinds["PG 3层"]]
    g31_lo, g31_hi = min(g31), max(g31)
    x31 = [f_c31["block_p50"], f_d32["block_p50"]]
    x31_lo, x31_hi = min(x31), max(x31)

    # ---------------- Table 2 ----------------
    def rng(vals):
        return " / ".join(f"{v:+.1f}" for v in vals) + f" → 中位数 {statistics.median(vals):+.1f} ms"

    lines = [
        "表 2  消融性能对照（AGX Orin，锁频，561 布局，N=10，SM Mask；分位数线性插值，ms；局部配对每格 30 次测量）",
        "",
        "A. 任务书 §5.2 完整执行器四项消融（去选择性、去归还、固定均分、固定子图粒度）及空间分区消融（Dual Stream vs Fixed）",
        "   （变量与已有测量的对应是我的整理，任务书未进一步定义“固定均分”；这里按“VLM 与 Expert 各 4 TPC 的均分配额”理解）",
        "",
        "  A1 去选择性   去掉 = F（所有子块固定 2/6，不做逐子块选择）",
        f"     保留 = SEL-2（逐子块选配额）  每次刷新累计 p50/p95/p99：{fmt3(sum_q['F'])} → {fmt3(sum_q['SEL-2'])}；按轮配对 SEL-2 − F：{rng(paired['SEL-2', 'F'])}",
        f"     保留 = SEL-1（逐子块选是否共跑）同上：{fmt3(sum_q['F'])} → {fmt3(sum_q['SEL-1'])}；按轮配对 SEL-1 − F：{rng(paired['SEL-1', 'F'])}（零结果：符号不稳）",
        f"     参考：S（全串行）{fmt3(sum_q['S'])}；按轮配对 F − S：{rng(paired['F', 'S'])}；SEL-2 − S：{rng(paired['SEL-2', 'S'])}",
        f"     受影响的只有 3 个 2 层块的周期：p50/p95/p99 F {fmt3(two_layer['F'])} → SEL-2 {fmt3(two_layer['SEL-2'])}",
        "     来源 results/20261213-m3-select（3 个独立窗口 × 2000 周期 / 方案，P = 180 ms）",
        "",
    ]
    if "fixed" in k8 and "return" in k8:
        lines += [
            "  A2 去归还     k = 8 周期回放：fixed → return，周期末就绪中位数 "
            f"{k8['fixed']['ready_p50']:.2f} → {k8['return']['ready_p50']:.2f} ms（{k8['return']['ready_p50'] - k8['fixed']['ready_p50']:+.2f}；"
            f"2000 周期内归还 {k8['return']['returns']} 次 —— 单子块周期里没有子块排在 Expert 之后）",
            "     局部配对（同配额、同切分；joint p50/p95/p99）：",
        ]
    for label, (split, q, f, r, src) in ret.items():
        lines.append(f"       {label:8s} {fmt3(f)} → {fmt3(r)}   G_return = {f['p50'] - r['p50']:+.2f} ms（归还 {r['returned']}）   {src}")
    lines += [
        f"       但相对最佳固定分区 2/6，1/7 归还仍落后：L = 4 时 G_best = {best_fixed['L=4']:.2f} − {r_c31['p50']:.2f} = {best_fixed['L=4'] - r_c31['p50']:+.2f} ms；"
        f"L = 5 时 G_best = {best_fixed['L=5']:.2f} − {r_d32['p50']:.2f} = {best_fixed['L=5'] - r_d32['p50']:+.2f} ms",
        "",
        "  A3 固定均分     4/4（VLM 与 Expert 各 4 TPC）对选择配额，逐子块 joint p50 (p99)：",
    ]

    def span_s(cs):
        lo, hi = min(c["p50"] for c in cs), max(c["p50"] for c in cs)
        return f"{lo:.2f}" if abs(hi - lo) < 1e-6 else f"{lo:.2f}–{hi:.2f}"

    for k in kinds:
        e_k, c_k, s_k = even[k], chosen[k], serial_cells[k]
        lines.append(
            f"       {k:7s} 4/4 {span_s(e_k)} → 选择配额 {chosen_q[k]}/{8 - chosen_q[k]} "
            f"{span_s(c_k)}   差 {kind_median(e_k, 'p50') - kind_median(c_k, 'p50'):+.2f} ms"
            f"（串行 {span_s(s_k)}）"
        )
    lines += [
        f"     配对网格算术和（单次刷新无排队下界，results/20261213-pair-grid，每格 30 次）："
        f"4/4 {sum_pred['4/4 均分']:.1f} · F {sum_pred['F（全部 2/6）']:.1f} · SEL-2 {sum_pred['SEL-2']:.1f} · S {sum_pred['S']:.1f}"
        f" → 4/4 比 SEL-2 多 {sum_pred['4/4 均分'] - sum_pred['SEL-2']:.1f} ms（慢于全串行 {sum_pred['4/4 均分'] - sum_pred['S']:+.1f} ms）",
    ]
    if q4_rep is not None:
        bk = q4_rep["by_kind_expert"]
        lines += [
            f"     板端回放复核（results/20261213-m3-quota/q4-fixed-P180，P = 180 ms，{q4_rep['periods']} 周期 = {q4_rep['refreshes']} 次刷新，"
            f"{q4_rep['foreign']} 外采样，锁频；整刷新全部 8 个子块都在 VLM 4 / Expert 4 TPC）：",
            f"       Expert 事件耗时 {bk['SigLIP']:.1f} / {bk['PG 3层']:.1f} / {bk['PG 2层']:.1f} ms（SigLIP / 3层 / 2层周期），每个都超过 180 ms 预算；",
            f"       事件分项与配对网格 4/4 格相差 Expert ≤ {q4_rep['gap_expert']:.2f} ms、子块自身 ≤ {q4_rep['gap_vlm']:.2f} ms；",
            f"       超期周期 {q4_rep['violations']}/{q4_rep['periods']}，迟到刷新 {q4_rep['late_refreshes']}/{q4_rep['refreshes']}；"
            f"每次刷新的 busy_ms（工具字段 = 各周期事件时长之和）中位数 {q4_rep['busy_p50']:.1f} ms（{q4_rep['busy_min']:.1f}–{q4_rep['busy_max']:.1f}），"
            f"比配对网格算术和 {sum_pred['4/4 均分']:.1f} ms 高 {q4_rep['busy_p50'] - sum_pred['4/4 均分']:.1f} ms",
            f"       壁钟口径因逐周期排队而失真：唤醒迟滞 {q4_rep['late_min']:.1f}–{q4_rep['late_max']:.1f} ms，周期壁钟 p50/p95/p99 {fmt3(q4_rep['wall'])} ms，"
            f"ready {q4_rep['ready_p50']:.2f} ms，§7.2 t_publish {q4_rep['t_pub_p50']:.2f} ms。",
        ]
    lines += [
        "",
        "  A4 固定子图粒度  块的层数对 joint p50（局部配对，30 次/格；2–7 层全部经 pair_run.Pair [f1cf439a]：Expert = 10 个单步图逐个 replay，StartGate + CUDA 事件）：",
    ]
    for q in (2, 1):
        parts = []
        for n in sorted(by_size):
            if q in by_size[n]:
                cs = by_size[n][q]
                parts.append(f"{n} 层 {statistics.median(c['p50'] for c in cs):.2f}")
        lines.append(f"       VLM {q}/{8 - q}：" + " · ".join(parts))
    lines += [
        "       2/6 下 2→6 层仍由 Expert 主导，每加一层 joint 只涨约 3–4 ms，到第 7 层 VLM 超过 Expert、一次涨 19 ms；",
        "       1/7 下 2 层由 Expert 主导（152.4 ms），3 层起 VLM 反超 Expert 成为瓶颈，3→4→5 层每加一层涨约 42 ms。",
        "       可比性核对（按各批冻结代码的 Expert 启动方式与计时口径）：",
        "         [严格可比 · 同批同进程同启动方式] 2 ↔ 3 层（配对网格 pair-a / pair-b）；4 ↔ 5 层（fixed-cells L4 / L5，同日，起始层均为第 2 层）；",
        "           6 ↔ 7 层（return-pair E0 / E1，同一进程）。组内差值可以直接相减。",
        f"         [趋势可比 · 跨批] 2–5 层 ↔ 6–7 层：启动方式与计时口径相同，但进程、日期、起始层不同（6/7 层的进程同时驻留两个 Pair 对象，"
        f"每次测量前清零 witness，在计时之外）。重叠格交叉核对 —— 3 层块在 1/7 的自身时间：配对网格 {g31_lo:.2f}–{g31_hi:.2f} ms，"
        f"return-pair 批 {x31_lo:.2f}–{x31_hi:.2f} ms。",
        f"         [不可混用] 周期回放（replay_run.py：Expert 整任务一张图、无 StartGate、壁钟主标记）对局部配对：同一子块同一配额的事件分项相差 "
        f"Expert ≤ {pg_e:.2f} ms、子块自身 ≤ {pg_v:.2f} ms，但壁钟周期比事件周期多 {wmc_lo:.2f}–{wmc_hi:.2f} ms（中位数，唤醒迟滞 ≈ 0.09 + 完成通知 ≈ 0.65），"
        f"且含跨周期排队。回放的壁钟数不与配对的 joint 相减。",
        "         [范围限制] 本批周期回放均为 k = 8；单拍 2–7 层配对给的是单拍缩放，不等价于换 k 的整刷新回放。4/5 层只测了 1/7、2/6、3/5，6/7 层只测了 2/6。",
        "       来源 2/3 层 = 20261213-pair-grid；4/5 层 = 20261214-fixed-cells L4/L5；6/7 层 = 20261214-return-pair E0/E1",
        "",
        "  A5 空间分区消融（普通 Dual Stream 无分区 vs Fixed 空间分区 / SEL-2）",
    ]
    if "dual" in k8 and "fixed" in k8 and "serial" in k8:
        kd, kf, ks = k8["dual"], k8["fixed"], k8["serial"]

        def kind_expert_diff(k):
            return [kf["blk_expert"][b] - kd["blk_expert"][b] for b in kinds[k]]

        lines += [
            f"     周期回放对照（results/20261213-m3-conditions，P = 180 ms，各 2000 周期 = 250 刷新，整任务单图 Expert，双缓冲 KV）：",
            f"       Dual  (两流不分区, {kd['foreign']}外采样)  周期壁钟 p50/p95/p99 {fmt3(kd['wall'])} · Expert {fmt3(kd['expert'])} · "
            f"Σ壁钟 {fmt3(kd['sum_wall'])} · ready {kd['ready_p50']:.2f} · t_publish {kd['t_pub_p50']:.2f} · 违约 {kd['violations']}",
            f"       Fixed (2/6 分区, {kf['foreign']}外采样)  周期壁钟 p50/p95/p99 {fmt3(kf['wall'])} · Expert {fmt3(kf['expert'])} · "
            f"Σ壁钟 {fmt3(kf['sum_wall'])} · ready {kf['ready_p50']:.2f} · t_publish {kf['t_pub_p50']:.2f} · 违约 {kf['violations']}",
            f"       空间分区相对 Dual 变化（Fixed − Dual）：周期 p50 {kf['wall']['p50'] - kd['wall']['p50']:+.2f} / "
            f"p95 {kf['wall']['p95'] - kd['wall']['p95']:+.2f} / p99 {kf['wall']['p99'] - kd['wall']['p99']:+.2f} ms；"
            f"Expert p50 {kf['expert']['p50'] - kd['expert']['p50']:+.2f} / p99 {kf['expert']['p99'] - kd['expert']['p99']:+.2f} ms；"
            f"每次刷新 Σ壁钟 {kf['sum_wall']['p50'] - kd['sum_wall']['p50']:+.2f} ms；ready {kf['ready_p50'] - kd['ready_p50']:+.2f} ms；",
            "       Expert 任务的事件耗时按子块类别（Fixed 2/6 − Dual）："
            + "；".join(
                f"{k} {min(kind_expert_diff(k)):+.2f}…{max(kind_expert_diff(k)):+.2f}" if len(kinds[k]) > 1 else f"{k} {kind_expert_diff(k)[0]:+.2f}"
                for k in kinds) + " ms",
            f"       发布时刻：Dual 的末子块 pg6 自身 {kd['blk_vlm']['pg6']:.1f} ms，Fixed 2/6 下 {kf['blk_vlm']['pg6']:.1f} ms，"
            f"t_publish 相差 {kf['t_pub_p50'] - kd['t_pub_p50']:+.2f} ms（{kf['t_pub_p50']:.2f} 对 {kd['t_pub_p50']:.2f}）；"
            f"而周期末就绪相差 {kf['ready_p50'] - kd['ready_p50']:+.2f} ms（{kf['ready_p50']:.2f} 对 {kd['ready_p50']:.2f}）。",
            f"       参考：同批 Serial Σ壁钟 {ks['sum_wall']['p50']:.2f} ms（Dual 比 Serial 少 {ks['sum_wall']['p50'] - kd['sum_wall']['p50']:.2f} ms，"
            f"Fixed 2/6 少 {ks['sum_wall']['p50'] - kf['sum_wall']['p50']:.2f} ms）；SEL-2 在 3 窗主批次为 {sum_q['SEL-2']['p50']:.2f} ms。",
        ]
    lines.append("     配对网格逐类对照（results/20261213-pair-grid，joint p50）：")
    for k in kinds:
        d_k, f2_k, c_k = dual_cells[k], fixed2_cells[k], chosen[k]
        lines.append(
            f"       {k:7s} Dual {span_s(d_k)} → Fixed 2/6 {span_s(f2_k)}（{kind_median(f2_k, 'p50') - kind_median(d_k, 'p50'):+.2f} ms）"
            f" → SEL-2 {chosen_q[k]}/{8 - chosen_q[k]} {span_s(c_k)}（相对 Dual {kind_median(c_k, 'p50') - kind_median(d_k, 'p50'):+.2f} ms）"
        )
    lines += [
        f"     配对网格算术和：S {sum_pred['S']:.1f} · Dual {sum_pred['Dual（无分区）']:.1f}（相对 S {sum_pred['Dual（无分区）'] - sum_pred['S']:+.1f}） · "
        f"Fixed 2/6 {sum_pred['F（全部 2/6）']:.1f}（相对 Dual {sum_pred['F（全部 2/6）'] - sum_pred['Dual（无分区）']:+.1f}） · "
        f"SEL-2 {sum_pred['SEL-2']:.1f}（相对 Dual {sum_pred['SEL-2'] - sum_pred['Dual（无分区）']:+.1f} ms）",
        "",
        "B. 局部单变量消融明细（实验三/四的 A6、A7、A8，实验 1A/1B 的等工作量对照，以及 5 层切块位置）",
        "",
    ]

    csv_rows = []

    def add_csv(section, var, name, quota, split, mode, n, p50v, p95v, p99v, exp_v, blk_v, dt_v, ret_s, delta_note, source):
        csv_rows.append({
            "section": section, "ablation_var": var, "config": name, "quota": quota, "split": split, "mode": mode,
            "n": n, "p50": round(p50v, 2), "p95": "" if p95v is None else round(p95v, 2),
            "p99": "" if p99v is None else round(p99v, 2),
            "expert_p50": "" if exp_v is None else round(exp_v, 2),
            "block1_p50": "" if blk_v is None else round(blk_v, 2),
            "dt_p50": "" if dt_v is None else round(dt_v, 2),
            "returned": ret_s, "delta_note": delta_note, "source": source,
        })

    for s, lbl, note in (
        ("S", "S 全串行（每次刷新累计）", "参考基线"),
        ("F", "F 固定 2/6（去选择性）", f"F − S 轮配对中位 {statistics.median(paired['F', 'S']):+.1f} ms"),
        ("SEL-1", "SEL-1 选择性执行", f"SEL-1 − F 轮配对中位 {statistics.median(paired['SEL-1', 'F']):+.1f} ms（零结果）"),
        ("SEL-2", "SEL-2 选择性配额", f"SEL-2 − F 轮配对中位 {statistics.median(paired['SEL-2', 'F']):+.1f} ms"),
    ):
        add_csv("A 任务书四消融+空间分区", "A1 去选择性", lbl, "plan", "k=8", "replay", 750,
                sum_q[s]["p50"], sum_q[s]["p95"], sum_q[s]["p99"], None, None, None, "—", note, "20261213-m3-select")
    if "fixed" in k8 and "return" in k8:
        add_csv("A 任务书四消融+空间分区", "A2 去归还", "k=8 回放 fixed 2/6（周期末就绪）", "2/6", "k=8", "replay/fixed", 250,
                k8["fixed"]["ready_p50"], None, k8["fixed"]["ready_p99"], None, None, None, "—", "对照", "20261213-m3-conditions/m3-fixed-P180")
        add_csv("A 任务书四消融+空间分区", "A2 去归还", "k=8 回放 return 2/6（周期末就绪）", "2/6", "k=8", "replay/return", 250,
                k8["return"]["ready_p50"], None, k8["return"]["ready_p99"], None, None, None, f"{k8['return']['returns']}/2000",
                f"{k8['return']['ready_p50'] - k8['fixed']['ready_p50']:+.2f} ms（0 次归还）", "20261213-m3-conditions/m3-return-P180")
    for k in kinds:
        e_k, c_k = even[k], chosen[k]
        add_csv("A 任务书四消融+空间分区", "A3 固定均分", f"{k} 4/4 均分（网格中位）", "4/4", k, "fixed", 30,
                kind_median(e_k, "p50"), None, kind_median(e_k, "p99"), None, None, None, "—",
                f"比选择配额 {chosen_q[k]}/{8 - chosen_q[k]} 慢 {kind_median(e_k, 'p50') - kind_median(c_k, 'p50'):+.2f} ms",
                "20261213-pair-grid")
        add_csv("A 任务书四消融+空间分区", "A3 固定均分", f"{k} 选择配额 {chosen_q[k]}/{8 - chosen_q[k]}（网格中位）",
                f"{chosen_q[k]}/{8 - chosen_q[k]}", k, "fixed", 30,
                kind_median(c_k, "p50"), None, kind_median(c_k, "p99"), None, None, None, "—",
                "SEL-2 所选配额", "20261213-pair-grid")
    if q4_rep is not None:
        add_csv("A 任务书四消融+空间分区", "A3 固定均分", "q4-fixed-P180 板端回放（64周期，壁钟周期响应）", "4/4", "k=8", "replay/fixed",
                q4_rep["periods"], q4_rep["wall"]["p50"], q4_rep["wall"]["p95"], q4_rep["wall"]["p99"],
                q4_rep["expert"]["p50"], None, None, "—",
                f"64/64违约，8/8刷新迟到，busy中位{q4_rep['busy_p50']:.1f}ms，ready {q4_rep['ready_p50']:.2f}ms，t_pub {q4_rep['t_pub_p50']:.2f}ms",
                "20261213-m3-quota/q4-fixed-P180")
    for n in sorted(by_size):
        for q in (2, 1):
            if q in by_size[n]:
                cs = by_size[n][q]
                src = "20261213-pair-grid" if n <= 3 else ("20261214-fixed-cells" if n <= 5 else "20261214-return-pair")
                tier = "pair_run 10单步Expert+StartGate; k=8前缀" if n <= 3 else ("pair_run 10单步Expert+StartGate; 起始层2" if n <= 5 else "return_pair包装双Pair 10单步Expert+StartGate; 起始层2")
                add_csv("A 任务书四消融+空间分区", "A4 固定子图粒度", f"{n} 层块 {q}/{8 - q} Fixed", f"{q}/{8 - q}", f"{n}", "fixed", 30,
                        kind_median(cs, "p50"), None if cs[0].get("p95") is None else kind_median(cs, "p95"),
                        kind_median(cs, "p99"), kind_median(cs, "expert_p50"), kind_median(cs, "block_p50"),
                        kind_median(cs, "dt_p50"), "—", tier, src)
    if "dual" in k8 and "fixed" in k8:
        kd, kf = k8["dual"], k8["fixed"]
        add_csv("A 任务书四消融+空间分区", "A5 空间分区", "m3-dual-P180 周期壁钟（Dual 无分区）", "8/8", "k=8", "replay/dual",
                kd["periods"], kd["wall"]["p50"], kd["wall"]["p95"], kd["wall"]["p99"], kd["expert"]["p50"], None, None, "—",
                f"Σ壁钟 {kd['sum_wall']['p50']:.2f}；ready {kd['ready_p50']:.2f}；t_pub {kd['t_pub_p50']:.2f}；{kd['foreign']}外采样",
                "20261213-m3-conditions/m3-dual-P180")
        add_csv("A 任务书四消融+空间分区", "A5 空间分区", "m3-fixed-P180 周期壁钟（Fixed 2/6 分区）", "2/6", "k=8", "replay/fixed",
                kf["periods"], kf["wall"]["p50"], kf["wall"]["p95"], kf["wall"]["p99"], kf["expert"]["p50"], None, None, "—",
                f"相对Dual p50 {kf['wall']['p50'] - kd['wall']['p50']:+.2f}/p99 {kf['wall']['p99'] - kd['wall']['p99']:+.2f}；Σ壁钟 {kf['sum_wall']['p50'] - kd['sum_wall']['p50']:+.2f}；t_pub {kf['t_pub_p50']:.2f}",
                "20261213-m3-conditions/m3-fixed-P180")
    for k in kinds:
        d_k, f2_k, c_k = dual_cells[k], fixed2_cells[k], chosen[k]
        add_csv("A 任务书四消融+空间分区", "A5 空间分区", f"{k} Dual 无分区（网格中位）", "8/8", k, "dual", 30,
                kind_median(d_k, "p50"), None, kind_median(d_k, "p99"), kind_median(d_k, "expert_p50"),
                kind_median(d_k, "block_p50"), kind_median(d_k, "dt_p50"), "—",
                f"Fixed 2/6 变 {kind_median(f2_k, 'p50') - kind_median(d_k, 'p50'):+.2f}；SEL-2 变 {kind_median(c_k, 'p50') - kind_median(d_k, 'p50'):+.2f} ms",
                "20261213-pair-grid")

    entries = []

    def add_b(var, name, quota, split, mode, st, delta_note, source):
        row = {
            "ablation_var": var, "config": name, "quota": quota, "split": split, "mode": mode,
            "n": st["n"], "p50": round(st["p50"], 2), "p95": None if st.get("p95") is None else round(st["p95"], 2),
            "p99": round(st["p99"], 2), "expert_p50": round(st["expert_p50"], 2), "block1_p50": round(st["block_p50"], 2),
            "dt_p50": round(st["dt_p50"], 2), "returned": st["returned"], "delta_note": delta_note, "source": source,
        }
        entries.append(row)
        add_csv("B 局部单变量", var, name, quota, split, mode, st["n"],
                st["p50"], st.get("p95"), st["p99"], st["expert_p50"], st["block_p50"], st["dt_p50"],
                st["returned"], delta_note, source)

    add_b("A6 切分开销", "E1 整块 7 层", "2/6", "7", "fixed/pipeline", e["E1"], "基线", "20261214-return-pair/measured")
    add_b("A6 切分开销", "E2 切分 6+1", "2/6", "6+1", "fixed/pipeline", e["E2"], f"H_split = {e['E2']['p50'] - e['E1']['p50']:+.2f} ms", "20261214-return-pair/measured")
    add_b("A7 提交方式", "E2 6+1 pipeline", "2/6", "6+1", "fixed/pipeline", e["E2"], "基线", "20261214-return-pair/measured")
    add_b("A7 提交方式", "E3 6+1 stepwise", "2/6", "6+1", "fixed/stepwise", e["E3"], f"H_step = {e['E3']['p50'] - e['E2']['p50']:+.2f} ms", "20261214-return-pair/measured")
    add_b("A8 弹性归还", "E4 6+1 归还", "2/6", "6+1", "return/stepwise", e["E4"], f"G_return = {e['E3']['p50'] - e['E4']['p50']:+.2f} ms（情况 B，0/30）", "20261214-return-pair/measured")
    add_b("A8 弹性归还", "C4 L=4 1/7 3+1 Fixed", "1/7", "3+1", "fixed/stepwise", f_c31, "同配额对照", "20261214-return-pair/C31")
    add_b("A8 弹性归还", "C5 L=4 1/7 3+1 Return", "1/7", "3+1", "return/stepwise", r_c31,
          f"G_return = {f_c31['p50'] - r_c31['p50']:+.2f}；G_best = {best_fixed['L=4'] - r_c31['p50']:+.2f}", "20261214-return-pair/C31")
    add_b("A8 弹性归还", "C2 L=4 2/6 4 Fixed（最佳固定）", "2/6", "4", "fixed/pipeline", l4[2], "L=4 最优固定分区", "20261214-fixed-cells/L4")
    add_b("A8 弹性归还", "C9 L=5 1/7 3+2 Fixed", "1/7", "3+2", "fixed/stepwise", f_d32, "同配额对照", "20261214-return-pair/D32")
    add_b("A8 弹性归还", "C10 L=5 1/7 3+2 Return", "1/7", "3+2", "return/stepwise", r_d32,
          f"G_return = {f_d32['p50'] - r_d32['p50']:+.2f}；G_best = {best_fixed['L=5'] - r_d32['p50']:+.2f}", "20261214-return-pair/D32")
    add_b("A8 弹性归还", "C7 L=5 2/6 5 Fixed（最佳固定）", "2/6", "5", "fixed/pipeline", l5[2], "L=5 最优固定分区", "20261214-fixed-cells/L5")
    add_b("切块位置 L=5", "L5 整块 5 层 1/7 Fixed", "1/7", "5", "fixed/pipeline", l5[1], "不切分基线", "20261214-fixed-cells/L5")
    for split_lbl, tag, src in (("1+4", "D14", "20261214-split-pos/D14"), ("2+3", "D23", "20261214-split-pos/D23"),
                                ("3+2", "D32", "20261214-return-pair/D32"), ("4+1", "D41", "20261214-split-pos/D41")):
        if tag == "D32":
            sf, sr = f_d32, r_d32
        elif tag in pos:
            sf, sr = summarize_return_rows(pos[tag]["F"]), summarize_return_rows(pos[tag]["R"])
        else:
            continue
        add_b("切块位置 L=5", f"L=5 {split_lbl} Fixed 1/7", "1/7", split_lbl, "fixed/stepwise", sf, f"相对整块 {sf['p50'] - l5[1]['p50']:+.2f}", src)
        add_b("切块位置 L=5", f"L=5 {split_lbl} Return 1/7", "1/7", split_lbl, "return/stepwise", sr,
              f"G_return = {sf['p50'] - sr['p50']:+.2f}；相对 2/6 最佳固定 {best_fixed['L=5'] - sr['p50']:+.2f}", src)

    with open(out_dir / "table2_four_ablations.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)

    hdr = " ".join([
        pad("消融变量", 12), pad("配置", 28), pad("配额", 5, True), pad("切分", 5, True),
        pad("p50", 7, True), pad("p95", 7, True), pad("p99", 7, True), pad("Expert", 7, True),
        pad("Δt", 7, True), pad("归还率", 7, True), "差值 / 对照结论",
    ])
    lines += [hdr, "-" * (wide(hdr) + 14)]
    for x in entries:
        lines.append(" ".join([
            pad(x["ablation_var"], 12), pad(x["config"], 28), pad(x["quota"], 5, True), pad(x["split"], 5, True),
            pad(f"{x['p50']:.2f}", 7, True), pad("—" if x["p95"] is None else f"{x['p95']:.2f}", 7, True),
            pad(f"{x['p99']:.2f}", 7, True), pad(f"{x['expert_p50']:.2f}", 7, True), pad(f"{x['dt_p50']:+.1f}", 7, True),
            pad(x["returned"], 7, True), x["delta_note"],
        ]))
    (out_dir / "table2_four_ablations.txt").write_text("\n".join(lines) + "\n")

    # ---------------- Figure 3: 2 x 3 ----------------
    fig, axes = plt.subplots(2, 3, figsize=(18.2, 10.4))

    def draw(ax, labels, stats_list, colors, ylim, notes=None, ref_lines=None, show_p95=True, value_fmt="{:.1f}",
             ylabel="完成时间 makespan (ms)", width=0.58):
        xs = np.arange(len(labels))
        p50s = [x["p50"] for x in stats_list]
        p95s = [x.get("p95") for x in stats_list]
        p99s = [x["p99"] for x in stats_list]
        ax.bar(xs, p50s, width=width, color=colors, alpha=0.85, zorder=2, label="p50")
        for x, a, b in zip(xs, p50s, p99s):
            if b > a + 0.05:
                ax.plot([x, x], [a, b], color="#222222", lw=1.1, zorder=3)
        if show_p95 and all(v is not None for v in p95s):
            ax.scatter(xs, p95s, marker="^", s=44, facecolors="white", edgecolors="black", lw=1.1, zorder=4, label="p95")
        ax.scatter(xs, p99s, marker="o", s=30, color="black", zorder=5, label="p99")
        span = ylim[1] - ylim[0]
        for x, v, t in zip(xs, p50s, p99s):
            ax.text(x, t + span * 0.014, value_fmt.format(v), ha="center", va="bottom", fontsize=8.2, fontweight=600)
        if notes:
            for x, txt in zip(xs, notes):
                if txt:
                    ax.text(x, ylim[0] + span * 0.03, txt, ha="center", va="bottom", fontsize=7.5, color="#222222",
                            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#cccccc", alpha=0.9), zorder=6)
        if ref_lines:
            for yv, col, lbl in ref_lines:
                ax.axhline(yv, color=col, ls="--", lw=1.2, label=lbl)
        ax.set_xticks(xs)
        ax.set_xticklabels(labels, fontsize=8.3)
        ax.set_ylim(*ylim)
        ax.set_ylabel(ylabel, fontsize=9.5)
        ax.grid(axis="y", lw=0.35, alpha=0.6)

    # (a) 去选择性 + 空间分区 (replay level): per-refresh cumulative time per scheme (+ m3-dual-P180)
    a_labels = ["S\n全串行", "Dual*\n无分区\n(单窗)", "F\n固定 2/6\n(去选择性)", "SEL-1\n选择性执行", "SEL-2\n选择性配额"]
    a_stats = [
        sum_q["S"],
        k8["dual"]["sum_wall"],
        sum_q["F"],
        sum_q["SEL-1"],
        sum_q["SEL-2"],
    ]
    a_colors = [SCHEME_COLORS["S"], "#9467bd", SCHEME_COLORS["F"], SCHEME_COLORS["SEL-1"], SCHEME_COLORS["SEL-2"]]
    a_notes = [
        "参考基线",
        f"vs同批F\n{k8['dual']['sum_wall']['p50'] - k8['fixed']['sum_wall']['p50']:+.1f}",
        f"F−S\n{statistics.median(paired['F', 'S']):+.1f}",
        f"SEL-1−F\n{statistics.median(paired['SEL-1', 'F']):+.1f}",
        f"SEL-2−F\n{statistics.median(paired['SEL-2', 'F']):+.1f}",
    ]
    draw(axes[0, 0], a_labels, a_stats, a_colors, (1262, 1340), notes=a_notes,
         ylabel="每次刷新累计执行时间 (ms)", value_fmt="{:.1f}", width=0.60)
    axes[0, 0].set_title("(a) A1 去选择性 & A5 空间分区（P=180；*Dual 为单窗 250 刷新）", fontsize=9.8)
    axes[0, 0].legend(loc="upper right", fontsize=7.8, ncol=3, frameon=True)

    # (b) 去归还: fixed vs return at same quota & split
    order = ["1/7 3+1", "1/7 3+2", "1/7 4+1", "2/6 6+1"]
    labels, stats_list, colors, notes = [], [], [], []
    for label in order:
        split, q, f, r, _ = ret[label]
        quota_lbl = label.split()[0]
        labels += [f"{quota_lbl}\n{split}\n固定", f"{quota_lbl}\n{split}\n归还"]
        stats_list += [f, r]
        colors += ["#9ecae1", "#d62728"]
        notes += ["", f"{f['p50'] - r['p50']:+.1f}\n{r['returned']}"]
    draw(axes[0, 1], labels, stats_list, colors, (156, 268), notes=notes, width=0.62)
    axes[0, 1].set_title("(b) A2 去归还：同配额同切分固定对归还（k=8 回放归还 0 次）", fontsize=9.8)
    axes[0, 1].legend(loc="upper right", fontsize=7.8, ncol=3, frameon=True)

    # (c) 固定均分 (4/4) & Dual 无分区 vs 选择配额: grouped bar chart (3 kinds x 4 bars)
    axC = axes[0, 2]
    k_names = list(kinds.keys())
    gx = np.arange(len(k_names))
    bw = 0.20
    series = [
        ("全串行", -1.5 * bw, "#6e6e6e", [kind_median(serial_cells[k], "p50") for k in k_names], [kind_median(serial_cells[k], "p99") for k in k_names]),
        ("Dual 无分区", -0.5 * bw, "#9467bd", [kind_median(dual_cells[k], "p50") for k in k_names], [kind_median(dual_cells[k], "p99") for k in k_names]),
        ("4/4 均分", +0.5 * bw, "#f28e2b", [kind_median(even[k], "p50") for k in k_names], [kind_median(even[k], "p99") for k in k_names]),
        ("选择配额 (2/6或1/7)", +1.5 * bw, "#2ca02c", [kind_median(chosen[k], "p50") for k in k_names], [kind_median(chosen[k], "p99") for k in k_names]),
    ]
    for idx_s, (slbl, off, col, p50s, p99s) in enumerate(series):
        xpos = gx + off
        axC.bar(xpos, p50s, width=bw * 0.90, color=col, alpha=0.86, zorder=2, label=slbl)
        for xp, a, b in zip(xpos, p50s, p99s):
            if b > a + 0.05:
                axC.plot([xp, xp], [a, b], color="#222222", lw=0.9, zorder=3)
            axC.scatter([xp], [b], marker="o", s=20, color="black", zorder=5, label="p99" if (idx_s == 0 and xp == xpos[0]) else None)
            axC.text(xp, b + 0.8, f"{a:.1f}", ha="center", va="bottom", fontsize=7.0, fontweight=600)
    q4_note = (
        f"4/4 网格算术和 {sum_pred['4/4 均分']:.1f} vs SEL-2 {sum_pred['SEL-2']:.1f}\n"
        f"q4-fixed-P180 (64周期): 64/64违约\n"
        f"busy {q4_rep['busy_p50']:.1f} · ready {q4_rep['ready_p50']:.1f} ms"
        if q4_rep else f"4/4 算术和 {sum_pred['4/4 均分']:.1f} vs SEL-2 {sum_pred['SEL-2']:.1f}"
    )
    axC.text(0.985, 0.975, q4_note, transform=axC.transAxes, ha="right", va="top", fontsize=7.2,
             bbox=dict(boxstyle="round,pad=0.22", fc="#fff8eb", ec="#f28e2b", lw=0.8))
    axC.set_xticks(gx)
    axC.set_xticklabels([f"{k}\n(选 {chosen_q[k]}/{8 - chosen_q[k]})" for k in k_names], fontsize=8.5)
    axC.set_ylim(145, 224)
    axC.set_ylabel("joint 完成时间 (ms)", fontsize=9.5)
    axC.set_title("(c) A3 固定均分 (4/4) & A5 Dual 无分区 vs 选择配额（配对网格）", fontsize=9.8)
    axC.grid(axis="y", lw=0.35, alpha=0.6)
    axC.legend(loc="upper left", fontsize=7.1, ncol=2, frameon=True, framealpha=0.92)

    # (d) 固定子图粒度: joint vs block layers at 2/6 and 1/7
    axD = axes[1, 0]
    xs = sorted(by_size)
    for q, col, lbl in ((2, "#1f77b4", "VLM 2/6"), (1, "#d62728", "VLM 1/7")):
        pts = [(n, statistics.median(c["p50"] for c in by_size[n][q]), max(c["p99"] for c in by_size[n][q])) for n in xs if q in by_size[n]]
        axD.plot([p[0] for p in pts], [p[1] for p in pts], color=col, marker="o", ms=6, lw=1.9, label=lbl, zorder=4)
        for n, v, t in pts:
            axD.plot([n, n], [v, t], color="#222222", lw=1.0, zorder=3)
            axD.scatter([n], [t], marker="o", s=22, color="black", zorder=5)
            if q == 1 and n == 2:
                axD.text(n, v - 2.6, f"{v:.1f}", ha="center", va="top", fontsize=7.9, fontweight=600, color=col)
            elif q == 1 and n in (3, 4):
                axD.text(n - 0.14, t + 1.8, f"{v:.1f}", ha="right", va="bottom", fontsize=7.9, fontweight=600, color=col)
            elif q == 1:
                axD.text(n, t + 2.4, f"{v:.1f}", ha="center", va="bottom", fontsize=7.9, fontweight=600, color=col)
            elif n == 2 or n >= 6:
                axD.text(n, t + 2.4, f"{v:.1f}", ha="center", va="bottom", fontsize=7.9, fontweight=600, color=col)
            else:
                axD.text(n, v - 3.4, f"{v:.1f}", ha="center", va="top", fontsize=7.9, fontweight=600, color=col)
    serial_ref = [grid["pg1", "serial", 8]["expert"] + n * (grid["pg1", "serial", 8]["joint"] - grid["pg1", "serial", 8]["expert"]) / 2 for n in xs]
    axD.plot(xs, serial_ref, color="#6e6e6e", ls="--", lw=1.2, label="串行参考（137.8 + 9.65 ms/层）")
    axD.axhline(180.0, color="#b22222", ls=":", lw=1.2, label="预算 D = 180 ms")
    axD.set_xlim(1.65, 7.35)
    axD.set_xticks(xs)
    axD.set_xticklabels([f"{n} 层" for n in xs], fontsize=9)
    axD.set_ylim(142, 266)
    axD.set_ylabel("joint 完成时间 (ms)", fontsize=9.5)
    axD.set_title("(d) A4 固定子图粒度：块层数对完成时间（4–7 层从第 2 层起）", fontsize=10.0)
    axD.grid(axis="y", lw=0.35, alpha=0.6)
    axD.legend(loc="upper left", fontsize=7.8, frameon=True, framealpha=0.92)

    # (e) User's A6 / A7 / A8 at (2/6, 6+1)
    draw(axes[1, 1], ["E1\n7 层\npipeline", "E2\n6+1\npipeline", "E3\n6+1\nstepwise", "E4\n6+1\n归还"],
         [e["E1"], e["E2"], e["E3"], e["E4"]], ["#6e6e6e", "#4e79a7", "#59a14f", "#e15759"], (176, 198),
         notes=["基线", f"A6 切分\n{e['E2']['p50'] - e['E1']['p50']:+.2f} ms", f"A7 提交\n{e['E3']['p50'] - e['E2']['p50']:+.2f} ms",
                f"A8 归还 {e['E4']['returned']}\n{e['E3']['p50'] - e['E4']['p50']:+.2f} ms"])
    axes[1, 1].set_title("(e) 局部消融 A6/A7/A8（2/6 6+1，各 30 次；Δt ≈ −3.4 ms，情况 B）", fontsize=10.0)
    axes[1, 1].legend(loc="upper right", fontsize=8, ncol=3, frameon=True)

    # (f) Split position at equal work L = 5 (1/7, return)
    sp = [("5\n整块 1/7\n固定", l5[1], "#6e6e6e", "不切分")]
    for split_lbl, tag in (("1+4", "D14"), ("2+3", "D23"), ("3+2", "D32"), ("4+1", "D41")):
        if tag == "D32":
            sf, sr = f_d32, r_d32
        elif tag in pos:
            sf, sr = summarize_return_rows(pos[tag]["F"]), summarize_return_rows(pos[tag]["R"])
        else:
            continue
        sp.append((f"{split_lbl}\n归还", sr, "#d62728" if sr["returned"].startswith("30/") else "#4e79a7",
                   f"{sr['returned']}\nΔt={sr['dt_p50']:+.0f}"))
    draw(axes[1, 2], [x[0] for x in sp], [x[1] for x in sp], [x[2] for x in sp], (150, 268),
         notes=[x[3] for x in sp], ref_lines=[(best_fixed["L=5"], "#2ca02c", f"L=5 最佳固定 2/6（{best_fixed['L=5']:.1f} ms）")])
    axes[1, 2].set_title("(f) 局部消融：等工作量 L = 5 切块位置（1/7 归还；蓝=情况 B，红=情况 A）", fontsize=10.0)
    axes[1, 2].legend(loc="upper right", fontsize=7.8, frameon=True)

    fig.suptitle("图 3  消融对照（柱 = p50，三角 = p95，圆点 = p99；(a)–(d) 任务书 §5.2 四项消融，(e)–(f) 局部单变量消融；AGX Orin，561 布局，锁频）", fontsize=11.8, y=0.985)
    fig.subplots_adjust(left=0.05, right=0.988, top=0.92, bottom=0.07, wspace=0.22, hspace=0.33)
    fig.savefig(out_dir / "fig3_univariate_ablation_quantiles.png", dpi=200)
    fig.savefig(out_dir / "fig3_univariate_ablation_quantiles.pdf")
    plt.close(fig)


# ---------- TABLE 3 + FIG 4: Real Budget Sweep & Backlog Statistics ----------

BUDGETS = [158, 160, 162, 167, 168, 169, 179, 180]
SHORT_DS, EXP_DS, HI_DS, MAIN_D = (158, 160, 162, 167, 168), (160, 162), (169, 179), 180
EXP_SCHEMES = ("F", "SEL-2")
SUSTAIN = {"S": 165.66, "F": 161.09, "SEL-1": 161.00, "SEL-2": 159.23}   # a scheme's per-period need at the 180 ms measurements


def read_window_stats(folder, period_ms):
    p_csv = folder / f"periods_P{period_ms:g}.csv"
    r_csv = folder / f"refreshes_P{period_ms:g}.csv"
    rows = list(csv.DictReader(open(p_csv)))
    refs = list(csv.DictReader(open(r_csv)))
    wall = [float(r["period_response_wall_ms"]) for r in rows]
    late = [float(r["wake_late_ms"]) for r in rows]
    cycle = [float(r["period_response_ms"]) - float(r["wake_late_ms"]) for r in rows]
    viol = [w > period_ms for w in wall]
    pubs = [float(r["t_publish_ms"]) for r in refs if r.get("t_publish_ms") not in ("", None)]
    ffile = folder.with_name(folder.name + ".foreign")
    foreign = len([x for x in ffile.read_text().splitlines() if x.strip()]) if ffile.exists() else 0
    wp50, wp95, wp99 = p3(wall)
    return {
        "window": folder.name, "periods": len(rows), "refreshes": len(refs),
        "violations": sum(viol), "miss_pct": sum(viol) / len(rows) * 100.0,
        "longest_run": longest_run(viol),
        "wall_p50": wp50, "wall_p95": wp95, "wall_p99": wp99,
        "cycle_p50": quantile(cycle, 0.5),
        "backlog_max": max(late), "backlog_end": quantile(late[-8:], 0.5),
        "backlog_slope_us": slope(late) * 1000.0,
        "t_pub_p50": quantile(pubs, 0.5) if pubs else None,
        "t_pub_slope": slope(pubs) if len(pubs) >= 2 else 0.0,
        "foreign": foreign,
        "late_series": late,
    }


def read_offline_miss(select_dir, budgets):
    """Miss(D) of the plan batch's 180 ms distributions (a lower bound on the board's rate: no backlog there)."""
    pooled = {}
    for s in SCHEMES:
        vals = []
        for r in (1, 2, 3):
            with open(select_dir / f"plan-{s}-P180-r{r}/periods_P180.csv") as f:
                vals.extend(float(row["period_response_wall_ms"]) for row in csv.DictReader(f))
        pooled[s] = vals
    return {(d, s): sum(v > d for v in pooled[s]) / len(pooled[s]) * 100.0 for d in budgets for s in SCHEMES}


def collect_windows(root):
    """The measured windows by calibre: short (D, scheme) -> [w]; expanded (D, scheme) -> [w r1, w r2, w r3];
    high (D, scheme) -> [w]; mainw scheme -> [w r1..r3]. A window not on disk is left out, never faked."""
    short, expanded, high, mainw = {}, {}, {}, {}
    sd, ed = root / "results/20261214-budget-sweep", root / "results/20261214-budget-expand"
    for d in SHORT_DS:
        for s in SCHEMES:
            w = sd / f"sweep-{s}-D{d}"
            if (w / f"periods_P{d}.csv").exists():
                short[d, s] = [read_window_stats(w, d)]
    for d in EXP_DS:
        for s in EXP_SCHEMES:
            ws = [read_window_stats(ed / f"exp-{s}-D{d}-x250-r{r}", d) for r in (1, 2, 3)
                  if (ed / f"exp-{s}-D{d}-x250-r{r}" / f"periods_P{d}.csv").exists()]
            if ws:
                expanded[d, s] = ws
    for d in HI_DS:
        for s in SCHEMES:
            w = ed / f"hi-{s}-D{d}-x100"
            if (w / f"periods_P{d}.csv").exists():
                high[d, s] = [read_window_stats(w, d)]
    sel = root / "results/20261213-m3-select"
    for s in SCHEMES:
        ws = [read_window_stats(sel / f"plan-{s}-P180-r{r}", 180) for r in (1, 2, 3)
              if (sel / f"plan-{s}-P180-r{r}" / "periods_P180.csv").exists()]
        if ws:
            mainw[s] = ws
    return short, expanded, high, mainw


def build_table3_and_fig4(root, out_dir):
    short, expanded, high, mainw = collect_windows(root)
    offline = read_offline_miss(root / "results/20261213-m3-select", BUDGETS)

    rows_csv = []
    for d in BUDGETS:
        for s in SCHEMES:
            cals = []
            if (d, s) in short:
                cals.append(("短测 1×200", short[d, s]))
            if (d, s) in expanded:
                cals.append((f"扩样 {len(expanded[d, s])}×2000", expanded[d, s]))
            if (d, s) in high:
                cals.append(("补点 1×800", high[d, s]))
            if d == MAIN_D and s in mainw:
                cals.append((f"主批次 {len(mainw[s])}×2000", mainw[s]))
            for cal, ws in cals:
                misses = [w["miss_pct"] for w in ws]
                miss_med = statistics.median(misses)
                rows_csv.append({
                    "D_ms": d, "scheme": s, "calibre": cal, "windows": len(ws),
                    "periods_total": sum(w["periods"] for w in ws),
                    "miss_pct_med": round(miss_med, 2),
                    "miss_pct_range": f"{min(misses):.2f}..{max(misses):.2f}" if len(ws) > 1 else "—",
                    "miss_pct_windows": "/".join(f"{m:.2f}" for m in misses),
                    "offline_miss_pct": round(offline[d, s], 2),
                    "longest_run_max": max(w["longest_run"] for w in ws),
                    "wall_p50": round(statistics.median(w["wall_p50"] for w in ws), 2),
                    "wall_p95": round(statistics.median(w["wall_p95"] for w in ws), 2),
                    "wall_p99": round(statistics.median(w["wall_p99"] for w in ws), 2),
                    "cycle_p50": round(statistics.median(w["cycle_p50"] for w in ws), 2),
                    "backlog_max_ms": round(max(w["backlog_max"] for w in ws), 2),
                    "backlog_end_med_ms": round(statistics.median(w["backlog_end"] for w in ws), 2),
                    "backlog_slope_us": round(statistics.median(w["backlog_slope_us"] for w in ws), 1),
                    "t_publish_p50_ms": round(statistics.median(w["t_pub_p50"] for w in ws), 2),
                    "t_publish_slope_ms": round(statistics.median(w["t_pub_slope"] for w in ws), 2),
                    "foreign_samples_per_window": "/".join(str(w["foreign"]) for w in ws),
                })

    with open(out_dir / "table3_budget_sweep_backlog.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_csv[0].keys()))
        w.writeheader()
        w.writerows(rows_csv)

    lines = [
        "表 3  真实预算扫描与积压统计（固定释放时钟，P = D，561 布局，k=8，N=10，SM Mask，锁频）",
        "可持续下限（180 ms 主批次的刷新均值 / 8，即每周期平均需求）：S 165.66 · F 161.09 · SEL-1 161.00 · SEL-2 159.23 ms —— 预算低于它的方案积压必然持续增长",
        "口径：短测 = results/20261214-budget-sweep（1 窗 × 200 周期）；扩样 = 20261214-budget-expand Phase B（3 个独立锁频窗 × 2000 周期）；",
        "      补点 = 同批 Phase A（1 窗 × 800 周期）；主批次 = 20261213-m3-select（3 窗 × 2000 周期）。离线% = 由 180 ms 主批次分布推算的无积压下界。",
        "注：多窗行的违约率取各窗中位数（括号内为三窗范围），wall 分位数与斜率取各窗中位数，积压最大与最长连续违约取各窗最大值；",
        "    外采样 = 窗口内 5 秒一次采样里含其他账户进程的次数（≥3 作废重跑，1–2 次保留并在此标出）。",
        "",
    ]
    hdr = " ".join([
        pad("D", 4, True), pad("方案", 6), pad("口径", 12), pad("违约率%(范围)", 21, True),
        pad("离线%", 6, True), pad("最长段", 6, True), pad("wall p50/p95/p99", 22, True),
        pad("积压最大/末", 14, True), pad("斜率µs/周", 9, True), pad("KV发布p50(斜率)", 18, True),
        pad("外采样", 6, True),
    ])
    lines += [hdr, "-" * wide(hdr)]
    for r in rows_csv:
        m_str = f"{r['miss_pct_med']:.2f}" if r["miss_pct_range"] == "—" else f"{r['miss_pct_med']:.2f} ({r['miss_pct_range']})"
        lines.append(" ".join([
            pad(r["D_ms"], 4, True), pad(r["scheme"], 6), pad(r["calibre"], 12), pad(m_str, 21, True),
            pad(f"{r['offline_miss_pct']:.2f}", 6, True), pad(r["longest_run_max"], 6, True),
            pad(f"{r['wall_p50']:.1f}/{r['wall_p95']:.1f}/{r['wall_p99']:.1f}", 22, True),
            pad(f"{r['backlog_max_ms']:.1f}/{r['backlog_end_med_ms']:.1f}", 14, True),
            pad(f"{r['backlog_slope_us']:+.1f}", 9, True),
            pad(f"{r['t_publish_p50_ms']:.1f} ({r['t_publish_slope_ms']:+.2f})", 18, True),
            pad(r["foreign_samples_per_window"], 6, True),
        ]))

    lines += [
        "",
        "2. 扩样单元格逐窗明细（250 刷新 = 2000 周期 / 窗）与按轮配对",
        "   " + " ".join([pad("D", 4, True), pad("方案", 6), pad("轮", 4, True), pad("违约率%", 9, True), pad("最长段", 7, True),
                          pad("积压最大/末(ms)", 17, True), pad("斜率µs/周期", 11, True), pad("wall p50/p95/p99", 23, True),
                          pad("KV发布斜率", 10, True), pad("外采样", 6, True)]),
    ]
    for d in EXP_DS:
        for s in EXP_SCHEMES:
            for i, w in enumerate(expanded.get((d, s), [])):
                lines.append("   " + " ".join([
                    pad(d, 4, True), pad(s, 6), pad(f"r{i + 1}", 4, True), pad(f"{w['miss_pct']:.2f}", 9, True),
                    pad(w["longest_run"], 7, True), pad(f"{w['backlog_max']:.1f}/{w['backlog_end']:.1f}", 17, True),
                    pad(f"{w['backlog_slope_us']:+.1f}", 11, True),
                    pad(f"{w['wall_p50']:.1f}/{w['wall_p95']:.1f}/{w['wall_p99']:.1f}", 23, True),
                    pad(f"{w['t_pub_slope']:+.2f}", 10, True), pad(w["foreign"], 6, True),
                ]))
    for d in EXP_DS:
        if (d, "F") in expanded and (d, "SEL-2") in expanded:
            diffs = [f["miss_pct"] - s["miss_pct"] for f, s in zip(expanded[d, "F"], expanded[d, "SEL-2"])]
            lines.append(f"   D = {d} 按轮配对（同一轮的 F 窗减 SEL-2 窗，违约率之差，百分点）: "
                         + " / ".join(f"{x:+.2f}" for x in diffs) + f" → 中位数 {statistics.median(diffs):+.2f}")
    (out_dir / "table3_budget_sweep_backlog.txt").write_text("\n".join(lines) + "\n")

    # ---- Figure 4: budget vs miss rate; the backlog at D = 160 ms (short test, 4 schemes; expansion, F vs SEL-2) ----
    def curve_windows(d, s):   # the windows a point draws: the largest calibre measured for the cell
        cands = [src[d, s] for src, hit in ((short, (d, s) in short), (expanded, (d, s) in expanded), (high, (d, s) in high))
                 if hit]
        if d == MAIN_D and s in mainw:
            cands.append(mainw[s])
        return max(cands, key=lambda ws: sum(w["periods"] for w in ws)) if cands else None

    fig, (axL, axM, axR) = plt.subplots(1, 3, figsize=(21.5, 5.7), gridspec_kw={"width_ratios": [1.5, 0.8, 0.95]})

    d_fine = [158.0 + 0.5 * k for k in range(45)]
    off_fine = read_offline_miss(root / "results/20261213-m3-select", d_fine)
    for s in SCHEMES:
        axL.plot(d_fine, [off_fine[d, s] for d in d_fine], color=SCHEME_COLORS[s], lw=1.0, ls=":", alpha=0.55)
    for s in SCHEMES:
        ds = [d for d in BUDGETS if curve_windows(d, s)]
        ys, lo, hi = [], [], []
        for d in ds:
            ms = [w["miss_pct"] for w in curve_windows(d, s)]
            m = statistics.median(ms)
            ys.append(m)
            lo.append(m - min(ms))
            hi.append(max(ms) - m)
        axL.errorbar(ds, ys, yerr=[lo, hi], color=SCHEME_COLORS[s], marker="o", ms=5.5, lw=2.0,
                     capsize=3.5, label=f"{SCHEME_LABELS[s]}（板上实测）")
    for val, col, txt in ((SUSTAIN["SEL-2"], "#d62728", "SEL-2 下限\n159.2"), (SUSTAIN["F"], "#1f77b4", "F 下限\n161.1"),
                          (SUSTAIN["S"], "#6e6e6e", "S 下限\n165.7")):
        axL.axvline(val, color=col, lw=0.9, ls="--", alpha=0.6)
        axL.text(val, 101.5, txt, ha="center", va="bottom", fontsize=7.5, color=col)
    axL.set_xlim(157.3, 180.8)
    axL.set_ylim(-3, 118)
    axL.set_xticks(range(158, 181, 2))
    axL.set_xlabel("周期预算 D = P (ms)", fontsize=10)
    axL.set_ylabel("周期违约率 (%)", fontsize=10)
    axL.set_title("(a) 板上真实违约率（实线；多窗为三窗范围）vs 离线无积压下界（点线）\n160/162 ms 的 F、SEL-2 取 3×2000 周期扩样，其余取单窗",
                  fontsize=9.8)
    axL.grid(True, lw=0.35, alpha=0.6)
    axL.legend(loc="upper right", fontsize=8.0, frameon=True, framealpha=0.92)

    for s in SCHEMES:
        if (160, s) not in short:
            continue
        w = short[160, s][0]
        axM.plot(np.arange(1, len(w["late_series"]) + 1), w["late_series"], color=SCHEME_COLORS[s],
                 lw=1.8 if s in ("F", "SEL-2") else 1.3, ls="--" if s == "SEL-1" else "-",
                 label=f"{s}（斜率 {w['backlog_slope_us']:+.0f} µs/周期）")
    axM.set_xlabel("正式周期序号", fontsize=10)
    axM.set_ylabel("积压 wake_late_ms (ms)", fontsize=10)
    axM.set_title("(b) D = 160 ms，前 200 个周期（短测，四种方案）", fontsize=10)
    axM.grid(True, lw=0.35, alpha=0.6)
    axM.legend(loc="upper left", fontsize=7.6, frameon=True, framealpha=0.92)

    shades = [1.0, 0.72, 0.5]
    for s in EXP_SCHEMES:
        for i, w in enumerate(expanded.get((160, s), [])):
            axR.plot(np.arange(1, len(w["late_series"]) + 1), w["late_series"], color=SCHEME_COLORS[s], alpha=shades[i],
                     lw=1.5 if i else 2.0, label=f"{s} 第 {i + 1} 轮（斜率 {w['backlog_slope_us']:+.0f} µs/周期，窗末 {w['backlog_end']:.0f} ms）")
    axR.set_xlabel("正式周期序号", fontsize=10)
    axR.set_ylabel("积压 wake_late_ms (ms)", fontsize=10)
    axR.set_title("(c) D = 160 ms，2000 个周期（扩样，F 与 SEL-2 各 3 个独立窗口）", fontsize=10)
    axR.grid(True, lw=0.35, alpha=0.6)
    axR.legend(loc="upper left", fontsize=7.8, frameon=True, framealpha=0.92)

    fig.suptitle("图 4  周期预算与违约率曲线及临界预算下的积压行为（AGX Orin，561 布局，k=8，锁频）", fontsize=12.5, y=0.985)
    fig.subplots_adjust(left=0.045, right=0.988, top=0.83, bottom=0.115, wspace=0.21)
    fig.savefig(out_dir / "fig4_budget_miss_curves.png", dpi=200)
    fig.savefig(out_dir / "fig4_budget_miss_curves.pdf")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=pathlib.Path, default=pathlib.Path(__file__).resolve().parents[2])
    ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path(__file__).resolve().parent)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    build_table1_and_fig1(args.root, args.out)
    build_fig2(args.root, args.out)
    build_table2_and_fig3(args.root, args.out)
    build_table3_and_fig4(args.root, args.out)
    print(f"wrote 3 tables (.txt/.csv) and 4 figures (.png/.pdf) to {args.out}")


if __name__ == "__main__":
    main()
