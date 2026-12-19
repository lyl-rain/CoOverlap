#!/usr/bin/env python3
"""Build the unified performance-modeling dataset from existing locked AGX Orin measurements.

Reads ONLY raw measured batch files (561 contract layout, N=10 denoise steps, SM mask, clocks locked:
CPU 2201.6 / GPU 1300.5 / EMC 3199 MHz). Produces five tidy CSV tables + dataset_coverage.txt:
  1. solo_observations.csv       Solo VLM (k=8 SigLIP/PG 2L/3L + k=4 PG 6L) and Expert (1-step & x10) across 1..8 TPCs,
                                 joined with solo DRAM (20261212-dram) and operator census (20261210-tokens-roofs).
  2. pair_k8_grid.csv            All 72 k=8 pairing cells (8 blocks x 9 modes: serial, dual, fixed 1..7) from
                                 20261213-pair-grid, joined with raw p95, solo times, solo DRAM and co-run DRAM
                                 (20261213-m3-dram, all 56 fixed cells), pure slowdowns, and gain decomposition.
  3. pair_granularity_heldout.csv  Non-k=8 layer granularities (L=4, 5 @ 1/7, 2/6, 3/5; L=6, 7 @ 2/6) — held out.
  4. pair_split_return_heldout.csv Two-segment splits & elastic return (2/6 6+1; 1/7 3+1, 1+4, 2+3, 3+2, 4+1) plus
                                   auxiliary whole-VLM 8-block chain fixed/return (q=1..7) — held out.
  5. replay_end2end_heldout.csv  All 62 locked M3 period-replay windows (m3-conditions, m3-quota, m3-select,
                                 budget-sweep, budget-expand) — held out for end-to-end validation.

Every row carries provenance (`source_batch`, `tool`, `expert_launch_mode`, `timing_calibre`, `comparability_tier`,
`foreign_samples`) and a PROPOSED `split_role` (train vs held-out) awaiting user sign-off before any model fitting.
No model is fit by this script. Pure Python 3 standard library.
"""
import csv
import json
import pathlib
import re
import statistics

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = pathlib.Path(__file__).resolve().parent

PEAK_GBPS = 204.8
K8_BLOCKS = [
    ("siglip", "SigLIP", 0, -1),
    ("pg0", "PG_3L", 3, 0),
    ("pg1", "PG_2L", 2, 3),
    ("pg2", "PG_3L", 3, 5),
    ("pg3", "PG_2L", 2, 8),
    ("pg4", "PG_3L", 3, 10),
    ("pg5", "PG_2L", 2, 13),
    ("pg6", "PG_3L", 3, 15),
]
K8_META = {b: (kind, layers, start) for b, kind, layers, start in K8_BLOCKS}

# Static operator census in contract 561 layout (from results/20261210-tokens-roofs/roofs_table.txt §2):
#   contract siglip: 440.4 GFLOP, 1585 MiB weights, 3041 MiB tensors
#   contract pg (6 layers): 756.7 GFLOP (126.12/L), 1260 MiB weights (210.0/L), 3448-3456 MiB tensors (~575.1/L)
#   contract expert (1 step): 35.9 GFLOP, 1046 MiB weights, 1495 MiB tensors (x10 steps: 359.0 GFLOP)
CENSUS_PER_LAYER_PG = (756.7 / 6.0, 1260.0 / 6.0, (3456.0 + 3448.0 + 3448.0) / 18.0)
CENSUS_SIGLIP = (440.4, 1585.0, 3041.0)
CENSUS_EXPERT_1STEP = (35.9, 1046.0, 1495.0)

# Proposed train/held-out split (explicitly tagged as proposal; user approves before fitting)
HELDOUT_K8_BLOCKS = {"pg5", "pg6"}          # one 2L and one 3L block held out inside k=8
HELDOUT_QUOTAS = {3, 5}                     # intermediate quotas (3 and 5 TPCs -> co-run 3/5 and 5/3) held out in BOTH solo & pair (zero cross-table leakage)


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


def foreign_count(folder):
    f = folder.with_name(folder.name + ".foreign")
    return len([x for x in f.read_text().splitlines() if x.strip()]) if f.exists() else 0


def r2(v):
    return "" if v is None else round(v, 2)


def r3(v):
    return "" if v is None else round(v, 3)


def r4(v):
    return "" if v is None else round(v, 4)


def read_solo_dram():
    out = {}
    with open(ROOT / "results/20261212-dram/cells/quota_dram.csv") as f:
        for r in csv.DictReader(f):
            out[r["block"], int(r["tpcs"])] = {
                "ms": float(r["ms"]),
                "gpu_read_pct": float(r["gpu_read_pct"]),
                "gpu_write_pct": float(r["gpu_write_pct"]),
                "gpu_gbps": float(r["gpu_gbps"]),
                "gpu_pct_peak": float(r["gpu_gbps"]) / PEAK_GBPS * 100.0,
                "mb_per_replay": float(r["mb_per_replay"]),
                "dram_gbps": float(r["dram_gbps"]),
            }
    doc = json.load(open(ROOT / "results/20261212-dram/cells/counters.json"))
    for rng in doc["ranges"]:
        m = re.fullmatch(r"cell (\S+) (\d+)", rng["text"])
        if m and (m.group(1), int(m.group(2))) in out:
            out[m.group(1), int(m.group(2))]["read_p95_pct"] = float(rng["2"]["p95"])
            out[m.group(1), int(m.group(2))]["write_p95_pct"] = float(rng["3"]["p95"])
    return out


def read_corun_dram():
    out = {}
    with open(ROOT / "results/20261213-m3-dram/dram/quota_dram.csv") as f:
        for r in csv.DictReader(f):
            b = r["block"][3:] if r["block"].startswith("co-") else r["block"]
            out[b, int(r["tpcs"])] = {
                "ms": float(r["ms"]),
                "gpu_read_pct": float(r["gpu_read_pct"]),
                "gpu_write_pct": float(r["gpu_write_pct"]),
                "gpu_gbps": float(r["gpu_gbps"]),
                "gpu_pct_peak": float(r["gpu_gbps"]) / PEAK_GBPS * 100.0,
                "mb_per_replay": float(r["mb_per_replay"]),
                "dram_gbps": float(r["dram_gbps"]),
            }
    pat = re.compile(r"^cell co-(\S+)\s+(\d+)\s+.*?gpu_r\s+[\d.]+\s+\[\s*[\d.]+,\s*([\d.]+)\]")
    with open(ROOT / "results/20261213-m3-dram/dram/dram_table.txt") as f:
        for line in f:
            m = pat.match(line)
            if m and (m.group(1), int(m.group(2))) in out:
                out[m.group(1), int(m.group(2))]["read_p95_pct"] = float(m.group(3))
    with open(ROOT / "results/20261213-m3-dram/dram/pairs.csv") as f:
        for r in csv.DictReader(f):
            b = r["block"][3:] if r["block"].startswith("co-") else r["block"]
            if (b, int(r["tpcs"])) in out:
                out[b, int(r["tpcs"])]["nsys_expert_ms"] = float(r["expert_median_ms"])
                out[b, int(r["tpcs"])]["nsys_vlm_ms"] = float(r["vlm_median_ms"])
    return out


def build_solo(solo_dram):
    rows = []
    alones_k8 = {}
    # 1) Primary k=8 solo curve + Expert 1-step (20261213-pair-grid/quota-alones)
    with open(ROOT / "results/20261213-pair-grid/quota-alones/quota.csv") as f:
        for r in csv.DictReader(f):
            b = r["block"]
            q = int(r["tpcs"])
            med = float(r["median"])
            alones_k8[b, q] = med
            d = solo_dram.get((b, q), {})
            if b == "expert":
                role_kind, layers, start_l = "Expert_1step", 0, -1
                gflop, w_mib, t_mib = CENSUS_EXPERT_1STEP
                split = "val_unseen_quota" if q in HELDOUT_QUOTAS else "train_core"
            else:
                role_kind, layers, start_l = K8_META[b]
                gflop, w_mib, t_mib = CENSUS_SIGLIP if b == "siglip" else tuple(x * layers for x in CENSUS_PER_LAYER_PG)
                if b in HELDOUT_K8_BLOCKS:
                    split = "val_k8_unseen_block"
                elif q in HELDOUT_QUOTAS:
                    split = "val_unseen_quota"
                else:
                    split = "train_core"
            rows.append({
                "workload_id": b, "component": "expert" if b == "expert" else "vlm",
                "block_kind": role_kind, "layers": layers, "start_layer": start_l,
                "expert_steps": 1 if b == "expert" else 0, "tpcs": q, "sms": int(r["sms"]),
                "n": int(r["n"]), "solo_ms_p50": r3(med), "solo_ms_min": r3(float(r["min"])),
                "solo_ms_max": r3(float(r["max"])),
                "solo_ms_per_layer": r3(med / layers) if layers > 0 else "",
                "gflop_est": r2(gflop), "weights_mib_est": r2(w_mib), "tensors_mib_est": r2(t_mib),
                "dram_gpu_gbps": r2(d.get("gpu_gbps")), "dram_pct_peak": r2(d.get("gpu_pct_peak")),
                "dram_mb_per_replay": r2(d.get("mb_per_replay")),
                "dram_read_p95_pct": r2(d.get("read_p95_pct")), "dram_write_p95_pct": r2(d.get("write_p95_pct")),
                "source_batch": "20261213-pair-grid/quota-alones", "dram_source": "20261212-dram" if d else "",
                "tool": "blocks_run.py", "timing_calibre": "cuda_event", "comparability_tier": "primary_m3",
                "split_role": split,
            })

    # 2) Held-out 6-layer PG solo curve (20261210-tokens-roofs/quota-contract, k=4 split: 6,6,6 layers)
    with open(ROOT / "results/20261210-tokens-roofs/quota-contract/quota.csv") as f:
        for r in csv.DictReader(f):
            b = r["block"]
            if not b.startswith("pg"):
                continue  # siglip & expert cross-check only; keep PG 6L as held-out granularity
            q = int(r["tpcs"])
            med = float(r["median"])
            idx = int(b[2:])
            gflop, w_mib, t_mib = tuple(x * 6 for x in CENSUS_PER_LAYER_PG)
            rows.append({
                "workload_id": f"k4_{b}_6L", "component": "vlm",
                "block_kind": "PG_6L", "layers": 6, "start_layer": idx * 6,
                "expert_steps": 0, "tpcs": q, "sms": int(r["sms"]),
                "n": int(r["n"]), "solo_ms_p50": r3(med), "solo_ms_min": r3(float(r["min"])),
                "solo_ms_max": r3(float(r["max"])), "solo_ms_per_layer": r3(med / 6.0),
                "gflop_est": r2(gflop), "weights_mib_est": r2(w_mib), "tensors_mib_est": r2(t_mib),
                "dram_gpu_gbps": "", "dram_pct_peak": "", "dram_mb_per_replay": "",
                "dram_read_p95_pct": "", "dram_write_p95_pct": "",
                "source_batch": "20261210-tokens-roofs/quota-contract", "dram_source": "",
                "tool": "blocks_run.py", "timing_calibre": "cuda_event", "comparability_tier": "cross_batch_561_locked",
                "split_role": "heldout_unseen_granularity",
            })

    # Self-check: 72 (k=8 + expert) + 24 (k=4 PG 6L) = 96 rows
    assert len(rows) == 96, f"expected 96 solo rows, got {len(rows)}"
    return rows, alones_k8


def build_pair_k8(alones_k8, solo_dram, corun_dram):
    # Read raw iteration-level pairs.csv from pair-a & pair-b for p95 and exact verification
    raw = {}
    for wname in ("pair-a", "pair-b"):
        with open(ROOT / f"results/20261213-pair-grid/{wname}/pairs.csv") as f:
            for r in csv.DictReader(f):
                q = 8 if r["mode"] in ("serial", "dual") else int(r["quota"])
                raw.setdefault((r["vlm_blocks"], r["mode"], q), []).append(r)

    rows = []
    with open(ROOT / "results/20261213-pair-grid/pair_grid.csv") as f:
        grid_rows = list(csv.DictReader(f))
    assert len(grid_rows) == 72, f"expected 72 grid rows, got {len(grid_rows)}"

    serial_joint = {r["block_id"]: float(r["joint_done_ms"]) for r in grid_rows if r["mode"] == "serial"}
    serial_exp = {r["block_id"]: float(r["expert_done_ms"]) for r in grid_rows if r["mode"] == "serial"}

    for r in grid_rows:
        b = r["block_id"]
        mode = r["mode"]
        vq = int(r["vlm_tpcs"])
        eq = 8 if mode in ("serial", "dual") else (8 - vq)
        kind, layers, start_l = K8_META[b]
        iters = raw[b, mode, vq]
        assert len(iters) == int(r["n"]) == 30
        exps = [float(x["expert_done_ms"]) for x in iters]
        vlms = [float(x["vlm_done_ms"]) for x in iters]
        jnts = [float(x["makespan_ms"]) for x in iters]
        # Cross-check median against pair_grid.csv
        e50, e95, e99 = p3(exps)
        v50, v95, v99 = p3(vlms)
        j50, j95, j99 = p3(jnts)
        assert abs(j50 - float(r["joint_done_ms"])) < 0.02, f"mismatch {b} {mode} {vq}: {j50} vs {r['joint_done_ms']}"

        v_solo_8 = alones_k8[b, 8]
        v_solo_q = alones_k8[b, vq]
        e_solo_8 = alones_k8["expert", 8] * 10.0
        e_solo_q = alones_k8["expert", eq] * 10.0
        # For serial, vlm_done_ms in pair_run is timestamp after Expert finishes; own VLM span is vlm_done - expert_done
        v_span_50 = (v50 - e50) if mode == "serial" else v50
        v_pure_slow = v_span_50 / v_solo_q
        e_pure_slow = e50 / e_solo_q
        delta_e_quota = e_solo_q - e_solo_8
        delta_e_interf = e50 - e_solo_q
        ov50 = float(r["overlap_ms"])

        sd_v8 = solo_dram[b, 8]
        sd_vq = solo_dram[b, vq]
        sd_eq = solo_dram["expert", eq]
        cd = corun_dram.get((b, vq), {}) if mode == "fixed" else {}
        alone_mb_sum = sd_vq["mb_per_replay"] + sd_eq["mb_per_replay"] * 10.0
        alone_bw_sum = sd_vq["gpu_gbps"] + sd_eq["gpu_gbps"]
        mb_amp = cd["mb_per_replay"] / alone_mb_sum if cd else None
        bw_ratio = cd["gpu_gbps"] / alone_bw_sum if cd else None

        # Proposed split assignment
        if b in HELDOUT_K8_BLOCKS:
            split = "val_k8_unseen_block"
        elif mode == "fixed" and vq in HELDOUT_QUOTAS:
            split = "val_unseen_quota"
        else:
            split = "train_core"

        rows.append({
            "block_id": b, "block_kind": kind, "layers": layers, "start_layer": start_l,
            "mode": mode, "vlm_tpcs": vq, "expert_tpcs": eq, "n": 30,
            "vlm_solo_8_ms": r2(v_solo_8), "vlm_solo_q_ms": r2(v_solo_q),
            "expert_solo_8_ms": r2(e_solo_8), "expert_solo_q_ms": r2(e_solo_q),
            "expert_done_p50": r2(e50), "expert_done_p95": r2(e95), "expert_done_p99": r2(e99),
            "vlm_span_p50": r2(v_span_50), "vlm_done_p50": r2(v50), "vlm_done_p95": r2(v95), "vlm_done_p99": r2(v99),
            "joint_p50": r2(j50), "joint_p95": r2(j95), "joint_p99": r2(j99),
            "overlap_p50": r2(ov50), "overlap_frac_vlm": r4(ov50 / v_span_50) if v_span_50 > 0 else 0.0,
            "overlap_frac_expert": r4(ov50 / e50) if e50 > 0 else 0.0,
            "vlm_pure_slowdown": r4(v_pure_slow), "expert_pure_slowdown": r4(e_pure_slow),
            "delta_e_quota_ms": r2(delta_e_quota), "delta_e_interf_ms": r2(delta_e_interf),
            "interf_per_overlap": r4(delta_e_interf / ov50) if ov50 > 0 else 0.0,
            "net_gain_ms": r2(serial_joint[b] - j50),
            "vlm_solo8_gbps": r2(sd_v8["gpu_gbps"]), "vlm_soloq_gbps": r2(sd_vq["gpu_gbps"]),
            "vlm_soloq_mb": r1(sd_vq["mb_per_replay"]), "expert_soloq_gbps": r2(sd_eq["gpu_gbps"]),
            "expert_soloq_10step_mb": r1(sd_eq["mb_per_replay"] * 10.0),
            "corun_gpu_gbps": r2(cd.get("gpu_gbps")), "corun_pct_peak": r2(cd.get("gpu_pct_peak")),
            "corun_mb_per_replay": r1(cd.get("mb_per_replay")), "corun_read_p95_pct": r2(cd.get("read_p95_pct")),
            "corun_mb_amp_ratio": r4(mb_amp), "corun_bw_sum_ratio": r4(bw_ratio),
            "window": r["window"], "foreign_samples": 1 if r["window"] == "pair-a" else 0,
            "source_batch": "20261213-pair-grid", "dram_source": "20261212-dram+20261213-m3-dram" if cd else "20261212-dram",
            "tool": "pair_run.py", "expert_launch_mode": "10_step_graphs_startgate",
            "timing_calibre": "cuda_event", "comparability_tier": "strict_within_batch",
            "split_role": split,
        })
    return rows


def r1(v):
    return "" if v is None else round(v, 1)


def build_granularity_heldout(alones_k8):
    rows = []
    # L=4 and L=5 @ 1/7, 2/6, 3/5 (20261214-fixed-cells, pair_run.py directly)
    for tag, layers in (("L4", 4), ("L5", 5)):
        by_q = {}
        with open(ROOT / f"results/20261214-fixed-cells/{tag}/pairs.csv") as f:
            for r in csv.DictReader(f):
                by_q.setdefault(int(r["quota"]), []).append(r)
        for vq in sorted(by_q):
            rs = by_q[vq]
            eq = 8 - vq
            e50, e95, e99 = p3([float(x["expert_done_ms"]) for x in rs])
            v50, v95, v99 = p3([float(x["vlm_done_ms"]) for x in rs])
            j50, j95, j99 = p3([float(x["makespan_ms"]) for x in rs])
            ov50 = quantile([min(float(x["expert_done_ms"]), float(x["vlm_done_ms"])) for x in rs], 0.5)
            e_solo_q = alones_k8["expert", eq] * 10.0
            rows.append({
                "workload_id": f"{tag}_q{vq}", "block_kind": f"PG_{layers}L", "layers": layers, "start_layer": 2,
                "mode": "fixed", "vlm_tpcs": vq, "expert_tpcs": eq, "n": len(rs),
                "expert_solo_q_ms": r2(e_solo_q),
                "expert_done_p50": r2(e50), "expert_done_p95": r2(e95), "expert_done_p99": r2(e99),
                "vlm_done_p50": r2(v50), "vlm_done_p95": r2(v95), "vlm_done_p99": r2(v99),
                "joint_p50": r2(j50), "joint_p95": r2(j95), "joint_p99": r2(j99),
                "overlap_p50": r2(ov50), "expert_pure_slowdown": r4(e50 / e_solo_q),
                "delta_e_interf_ms": r2(e50 - e_solo_q),
                "foreign_samples": 0, "source_batch": f"20261214-fixed-cells/{tag}",
                "tool": "pair_run.py", "expert_launch_mode": "10_step_graphs_startgate",
                "timing_calibre": "cuda_event", "comparability_tier": "strict_L4_vs_L5_cross_batch_vs_grid",
                "split_role": "heldout_unseen_granularity",
            })

    # L=6 (E0) and L=7 (E1) @ 2/6 (20261214-return-pair/measured, return_pair.py wrapping Pair)
    by_cfg = {}
    with open(ROOT / "results/20261214-return-pair/measured/return_pairs.csv") as f:
        for r in csv.DictReader(f):
            by_cfg.setdefault(r["config"], []).append(r)
    for cfg, layers in (("E0", 6), ("E1", 7)):
        rs = by_cfg[cfg]
        vq, eq = 2, 6
        e50, e95, e99 = p3([float(x["expert_done_ms"]) for x in rs])
        v50, v95, v99 = p3([float(x["tail_done_ms"]) for x in rs])
        j50, j95, j99 = p3([float(x["joint_done_ms"]) for x in rs])
        ov50 = quantile([min(float(x["expert_done_ms"]), float(x["tail_done_ms"])) for x in rs], 0.5)
        e_solo_q = alones_k8["expert", eq] * 10.0
        rows.append({
            "workload_id": f"{cfg}_L{layers}_q2", "block_kind": f"PG_{layers}L", "layers": layers, "start_layer": 2,
            "mode": "fixed", "vlm_tpcs": vq, "expert_tpcs": eq, "n": len(rs),
            "expert_solo_q_ms": r2(e_solo_q),
            "expert_done_p50": r2(e50), "expert_done_p95": r2(e95), "expert_done_p99": r2(e99),
            "vlm_done_p50": r2(v50), "vlm_done_p95": r2(v95), "vlm_done_p99": r2(v99),
            "joint_p50": r2(j50), "joint_p95": r2(j95), "joint_p99": r2(j99),
            "overlap_p50": r2(ov50), "expert_pure_slowdown": r4(e50 / e_solo_q),
            "delta_e_interf_ms": r2(e50 - e_solo_q),
            "foreign_samples": 0, "source_batch": "20261214-return-pair/measured",
            "tool": "return_pair.py->pair_run.Pair", "expert_launch_mode": "10_step_graphs_startgate",
            "timing_calibre": "cuda_event", "comparability_tier": "strict_E0_vs_E1_trend_vs_2to5L",
            "split_role": "heldout_unseen_granularity",
        })
    assert len(rows) == 8, f"expected 8 granularity rows, got {len(rows)}"
    return rows


def build_split_return_heldout():
    rows = []
    # Two-segment splits from return-pair and split-pos
    specs = [
        ("20261214-return-pair/measured", "E2", 7, "6+1", 6, 1, 2, "fixed", "pipeline"),
        ("20261214-return-pair/measured", "E3", 7, "6+1", 6, 1, 2, "fixed", "stepwise"),
        ("20261214-return-pair/measured", "E4", 7, "6+1", 6, 1, 2, "return", "stepwise"),
        ("20261214-return-pair/C31", "F", 4, "3+1", 3, 1, 1, "fixed", "stepwise"),
        ("20261214-return-pair/C31", "R", 4, "3+1", 3, 1, 1, "return", "stepwise"),
        ("20261214-split-pos/D14", "F", 5, "1+4", 1, 4, 1, "fixed", "stepwise"),
        ("20261214-split-pos/D14", "R", 5, "1+4", 1, 4, 1, "return", "stepwise"),
        ("20261214-split-pos/D23", "F", 5, "2+3", 2, 3, 1, "fixed", "stepwise"),
        ("20261214-split-pos/D23", "R", 5, "2+3", 2, 3, 1, "return", "stepwise"),
        ("20261214-return-pair/D32", "F", 5, "3+2", 3, 2, 1, "fixed", "stepwise"),
        ("20261214-return-pair/D32", "R", 5, "3+2", 3, 2, 1, "return", "stepwise"),
        ("20261214-split-pos/D41", "F", 5, "4+1", 4, 1, 1, "fixed", "stepwise"),
        ("20261214-split-pos/D41", "R", 5, "4+1", 4, 1, 1, "return", "stepwise"),
    ]
    for rel, cfg, total_l, split_lbl, front_l, tail_l, vq, mode, launch in specs:
        rs = [r for r in csv.DictReader(open(ROOT / "results" / rel / "return_pairs.csv")) if r["config"] == cfg]
        j50, j95, j99 = p3([float(x["joint_done_ms"]) for x in rs])
        e50 = quantile([float(x["expert_done_ms"]) for x in rs], 0.5)
        b1_50 = quantile([float(x["block6_done_ms"]) for x in rs], 0.5)
        t_50 = quantile([float(x["tail_done_ms"]) for x in rs], 0.5)
        dt_50 = quantile([float(x["dt_ms"]) for x in rs], 0.5)
        rets = sum(x["returned"] == "True" for x in rs)
        rows.append({
            "case_id": f"{rel.split('/')[-1]}_{cfg}_{split_lbl}_q{vq}",
            "workload_type": "two_segment_pg", "total_layers": total_l, "split": split_lbl,
            "front_layers": front_l, "tail_layers": tail_l, "start_layer": 2,
            "vlm_tpcs": vq, "expert_tpcs": 8 - vq, "mode": mode, "launch": launch, "n": len(rs),
            "expert_done_p50": r2(e50), "front_done_p50": r2(b1_50), "tail_done_p50": r2(t_50),
            "dt_p50": r2(dt_50), "returned_count": rets, "return_rate": r3(rets / len(rs)),
            "joint_p50": r2(j50), "joint_p95": r2(j95), "joint_p99": r2(j99),
            "source_batch": rel, "tool": "return_pair.py->pair_run.Pair",
            "expert_launch_mode": "10_step_graphs_startgate", "timing_calibre": "cuda_event",
            "split_role": "heldout_split_return",
        })

    # Auxiliary whole-VLM 8-block chain (SigLIP + 18 layers, stepwise) fixed & return across q=1..7 (20261210 batches)
    for rel in ("20261210-pair-k8-contract/a-quota-2-4-6",
                "20261210-pair-k8-contract/b-quota-1-7",
                "20261210-pair-k8-contract-35/a-quota-3-5"):
        by = {}
        with open(ROOT / "results" / rel / "pairs.csv") as f:
            for r in csv.DictReader(f):
                if r["mode"] in ("fixed", "return"):
                    by.setdefault((r["mode"], int(r["quota"])), []).append(r)
        for (mode, vq), rs in sorted(by.items()):
            j50, j95, j99 = p3([float(x["makespan_ms"]) for x in rs])
            e50 = quantile([float(x["expert_done_ms"]) for x in rs], 0.5)
            v50 = quantile([float(x["vlm_done_ms"]) for x in rs], 0.5)
            rets = sum("0" in x["restricted"] for x in rs)
            rows.append({
                "case_id": f"wholeVLM_{mode}_q{vq}",
                "workload_type": "whole_vlm_8block_chain", "total_layers": 18, "split": "siglip+3,2,3,2,3,2,3",
                "front_layers": "", "tail_layers": "", "start_layer": -1,
                "vlm_tpcs": vq, "expert_tpcs": 8 - vq, "mode": mode, "launch": "stepwise", "n": len(rs),
                "expert_done_p50": r2(e50), "front_done_p50": "", "tail_done_p50": r2(v50),
                "dt_p50": "", "returned_count": rets, "return_rate": r3(rets / len(rs)),
                "joint_p50": r2(j50), "joint_p95": r2(j95), "joint_p99": r2(j99),
                "source_batch": rel, "tool": "pair_run.py (warmup=3)",
                "expert_launch_mode": "10_step_graphs_startgate", "timing_calibre": "cuda_event",
                "split_role": "heldout_whole_vlm_chain_aux",
            })
    assert len(rows) == 13 + 14, f"expected 27 split/return rows, got {len(rows)}"
    return rows


def read_replay_window(folder, period_ms, batch, scheme, quota_lbl, calibre):
    p_csv = folder / f"periods_P{period_ms:g}.csv"
    r_csv = folder / f"refreshes_P{period_ms:g}.csv"
    prows = list(csv.DictReader(open(p_csv)))
    rrows = list(csv.DictReader(open(r_csv)))
    wall = [float(r["period_response_wall_ms"]) for r in prows]
    ev_cyc = [float(r["period_response_ms"]) - float(r["wake_late_ms"]) for r in prows]
    exp = [float(r["expert_ms"]) for r in prows]
    late = [float(r["wake_late_ms"]) for r in prows]
    viol = [w > period_ms for w in wall]
    wp50, wp95, wp99 = p3(wall)
    ep50, ep95, ep99 = p3(exp)
    busy = [float(r["busy_ms"]) for r in rrows if r.get("busy_ms") not in ("", None)]
    pubs = [float(r["t_publish_ms"]) for r in rrows if r.get("t_publish_ms") not in ("", None)]
    rdys = [float(r["ready_wall_ms"]) for r in rrows if r.get("ready_wall_ms") not in ("", None)]
    acc_w = {}
    for r in prows:
        rf = int(r["refresh"])
        acc_w[rf] = acc_w.get(rf, 0.0) + float(r["period_response_wall_ms"])
    sw50 = quantile(list(acc_w.values()), 0.5)
    return {
        "window": folder.name, "source_batch": batch, "scheme": scheme, "quota_policy": quota_lbl,
        "period_ms": period_ms, "calibre": calibre, "periods": len(prows), "refreshes": len(rrows),
        "violations": sum(viol), "miss_pct": r2(sum(viol) / len(prows) * 100.0),
        "longest_run": longest_run(viol),
        "wall_p50": r2(wp50), "wall_p95": r2(wp95), "wall_p99": r2(wp99),
        "event_cycle_p50": r2(quantile(ev_cyc, 0.5)),
        "expert_p50": r2(ep50), "expert_p95": r2(ep95), "expert_p99": r2(ep99),
        "refresh_busy_p50": r2(quantile(busy, 0.5)) if busy else "",
        "refresh_sum_wall_p50": r2(sw50),
        "ready_wall_p50": r2(quantile(rdys, 0.5)) if rdys else "",
        "t_publish_p50": r2(quantile(pubs, 0.5)) if pubs else "",
        "t_publish_slope_ms_per_ref": r3(slope(pubs)) if pubs else "",
        "backlog_max_ms": r2(max(late)), "backlog_end_ms": r2(late[-1]),
        "backlog_slope_us_per_period": r2(slope(late) * 1000.0),
        "foreign_samples": foreign_count(folder),
        "tool": "replay_run.py", "expert_launch_mode": "1_whole_graph_no_gate",
        "timing_calibre": "wall_and_cuda_event", "split_role": "heldout_replay_e2e",
    }


def build_replay_heldout():
    rows = []
    # 1) m3-conditions (4 windows, P=180)
    for name, sch, q in (("m3-serial-P180", "S", "serial"), ("m3-dual-P180", "Dual", "8/8_shared"),
                         ("m3-fixed-P180", "F", "2/6"), ("m3-return-P180", "Return", "2/6_return")):
        rows.append(read_replay_window(ROOT / "results/20261213-m3-conditions" / name, 180,
                                       "20261213-m3-conditions", sch, q, "control_2000p"))
    # 2) m3-quota (6 windows, P=180)
    for q in (1, 3, 4, 5, 6, 7):
        name = f"q{q}-fixed-P180"
        cal = "quota_2000p" if q in (1, 3) else "quota_64p_infeasible"
        rows.append(read_replay_window(ROOT / "results/20261213-m3-quota" / name, 180,
                                       "20261213-m3-quota", f"F_q{q}", f"{q}/{8 - q}", cal))
    # 3) m3-select (12 windows, P=180)
    qmap = {"S": "serial", "F": "2/6", "SEL-1": "2/6+serial", "SEL-2": "2/6+1/7"}
    for s in ("S", "F", "SEL-1", "SEL-2"):
        for r in (1, 2, 3):
            rows.append(read_replay_window(ROOT / f"results/20261213-m3-select/plan-{s}-P180-r{r}", 180,
                                           "20261213-m3-select", s, qmap[s], "main_3x2000p"))
    # 4) budget-sweep short test (20 windows, D=158,160,162,167,168)
    for d in (158, 160, 162, 167, 168):
        for s in ("S", "F", "SEL-1", "SEL-2"):
            rows.append(read_replay_window(ROOT / f"results/20261214-budget-sweep/sweep-{s}-D{d}", d,
                                           "20261214-budget-sweep", s, qmap[s], "short_200p"))
    # 5) budget-expand (8 high-budget + 12 expanded)
    for d in (169, 179):
        for s in ("S", "F", "SEL-1", "SEL-2"):
            rows.append(read_replay_window(ROOT / f"results/20261214-budget-expand/hi-{s}-D{d}-x100", d,
                                           "20261214-budget-expand", s, qmap[s], "fill_800p"))
    for d in (160, 162):
        for s in ("F", "SEL-2"):
            for r in (1, 2, 3):
                rows.append(read_replay_window(ROOT / f"results/20261214-budget-expand/exp-{s}-D{d}-x250-r{r}", d,
                                               "20261214-budget-expand", s, qmap[s], "expand_3x2000p"))
    assert len(rows) == 4 + 6 + 12 + 20 + 8 + 12, f"expected 62 replay rows, got {len(rows)}"
    return rows


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    solo_dram = read_solo_dram()
    corun_dram = read_corun_dram()

    solo_rows, alones_k8 = build_solo(solo_dram)
    pair_k8_rows = build_pair_k8(alones_k8, solo_dram, corun_dram)
    gran_rows = build_granularity_heldout(alones_k8)
    split_rows = build_split_return_heldout()
    replay_rows = build_replay_heldout()

    write_csv(OUT / "solo_observations.csv", solo_rows)
    write_csv(OUT / "pair_k8_grid.csv", pair_k8_rows)
    write_csv(OUT / "pair_granularity_heldout.csv", gran_rows)
    write_csv(OUT / "pair_split_return_heldout.csv", split_rows)
    write_csv(OUT / "replay_end2end_heldout.csv", replay_rows)

    # Coverage summary & proposed split counts
    def count_by(rows, key):
        c = {}
        for r in rows:
            c[r[key]] = c.get(r[key], 0) + 1
        return c

    lines = [
        "Unified Performance Modeling Dataset — Data Coverage & Proposed Train/Validation Split (2026-12-14)",
        "Platform: AGX Orin 64GB, 561 contract layout, N=10 denoise steps, SM Mask (libsmctrl), clocks locked (2201.6/1300.5/3199 MHz).",
        "All numbers extracted directly from existing raw batch files; zero new board runs; zero model fitting performed.",
        "",
        "1. File inventory & row counts",
        f"   solo_observations.csv          {len(solo_rows):3d} rows  {count_by(solo_rows, 'split_role')}",
        f"   pair_k8_grid.csv               {len(pair_k8_rows):3d} rows  {count_by(pair_k8_rows, 'split_role')}",
        f"   pair_granularity_heldout.csv   {len(gran_rows):3d} rows  {count_by(gran_rows, 'split_role')}",
        f"   pair_split_return_heldout.csv  {len(split_rows):3d} rows  {count_by(split_rows, 'split_role')}",
        f"   replay_end2end_heldout.csv     {len(replay_rows):3d} rows  {count_by(replay_rows, 'split_role')}",
        "",
        "2. Workload x Quota coverage matrix (Y = measured, . = missing; DRAM: S = solo, C = co-run)",
        "   Workload                 | Solo(1..8) | Pair serial/dual | Pair fixed q=1..7  | Solo DRAM | Co-run DRAM | Replay(k=8)",
        "   -------------------------+------------+------------------+--------------------+-----------+-------------+------------",
        "   Expert (10-step job)     | 1..8 (1s)  | (paired w/ all)  | e=7..1 (w/ k=8)    | 1..8 (1s) | (w/ k=8)    | P=158..180",
        "   SigLIP (k=8)             | 1..8       | Y / Y            | 1,2,3,4,5,6,7      | 1..8      | 1..7        | Y (all)",
        "   PG 2L (pg1,pg3,pg5)      | 1..8       | Y / Y            | 1,2,3,4,5,6,7      | 1..8      | 1..7        | Y (all)",
        "   PG 3L (pg0,pg2,pg4,pg6)  | 1..8       | Y / Y            | 1,2,3,4,5,6,7      | 1..8      | 1..7        | Y (all)",
        "   PG 4L (start=L2)         | .          | . / .            | 1,2,3              | .         | .           | .",
        "   PG 5L (start=L2)         | .          | . / .            | 1,2,3              | .         | .           | .",
        "   PG 6L (k=4 solo / E0)    | 1..8 (k4)  | . / .            | 2 only (E0)        | .         | .           | .",
        "   PG 7L (E1, start=L2)     | .          | . / .            | 2 only (E1)        | .         | .           | .",
        "   PG 1L (tail only)        | .          | . / .            | (via 3+1,4+1,6+1)  | .         | .           | .",
        "   Two-seg splits (a+b)     | .          | . / .            | 2/6:6+1; 1/7:3+1,  | .         | .           | .",
        "                            |            |                  | 1+4,2+3,3+2,4+1    |           |             |  ",
        "   Whole-VLM 8-block chain  | (sum k=8)  | Y / Y (20261210) | 1..7 F&R (20261210)| .         | .           | .",
        "",
        "3. Comparability & calibre tags (carried in every CSV)",
        "   - Local pairings (pair_k8_grid, pair_granularity_heldout, pair_split_return_heldout): ALL use pair_run.Pair (f1cf439a),",
        "     Expert = 10 single-step graphs behind StartGate, CUDA-event timing. Cross-batch / start-layer drift <= 0.5 ms.",
        "   - Solo curves (solo_observations): blocks_run.py, CUDA events; Expert measured as 1 step (10-step solo = 10 x 1-step).",
        "   - DRAM (20261212-dram, 20261213-m3-dram): nsys --soc-metrics (100% = 204.8 GB/s calibrated); co-run DRAM measured on",
        "     10 replays per cell via dram_pair.py (10-step Expert, CUDA event release without StartGate; no dual/serial DRAM).",
        "   - Period replays (replay_end2end_heldout): replay_run.py, Expert = 1 whole 10-step graph without StartGate, wall clock +",
        "     CUDA events, KV double buffer, fixed release clock. Event pieces agree with pair_k8_grid within <= 0.36 ms (Expert)",
        "     and <= 0.46 ms (VLM); wall period exceeds event cycle by ~0.73-0.78 ms (median) plus cross-period backlog when D < demand.",
        "   - Known missing data (not imputed): PG 1L/4L/5L/7L solo curves; DRAM for L=4..7 and dual mode; high quotas (q>=4) for",
        "     L=4..7; full period replays at k != 8 (k=4 exists only in pre-M3 20261210-replay-corun / 20261212-lifecycle);",
        "     injected-interference co-run pairings; Orin NX SM-partitioned measurements.",
        "",
        "4. Proposed train vs independent held-out validation split (AWAITING USER APPROVAL before fitting)",
        "   Aligned across solo & pair so held-out quotas {3, 5} (co-run 3/5 and 5/3) leak into NEITHER solo nor pair training:",
        "   [TRAIN_CORE]",
        "     - solo_observations: Expert (q=1,2,4,6,7,8), SigLIP & PG pg0..pg4 (q=1,2,4,6,7,8) -> 42 rows (6 quotas x 7 workloads)",
        "     - pair_k8_grid:      SigLIP & PG pg0..pg4 x {serial, dual, fixed q=1,2,4,6,7} -> 42 rows (6 blocks x 7 modes)",
        "     - DRAM features:     only for the TRAIN_CORE blocks & quotas above",
        "   [INDEPENDENT HELD-OUT VALIDATION — 5 nested levels, ZERO rows used in fitting]",
        "     V1. Unseen intermediate quotas (q=3, 5 solo; 3/5 and 5/3 co-run) on train blocks + Expert -> 14 solo rows + 12 pair rows",
        "     V2. Unseen k=8 block positions (pg5 2L, pg6 3L) across ALL quotas/modes -> 16 solo rows + 18 pair rows",
        "     V3. Unseen layer granularities (L=4, 5, 6, 7) -> 24 solo PG_6L rows + 8 co-run rows (L4/L5 @ 1/7,2/6,3/5; L6/L7 @ 2/6)",
        "     V4. Unseen split/return & multi-block chains -> 13 two-segment split/return rows + 14 auxiliary whole-VLM chain rows",
        "     V5. Unseen end-to-end board replays -> 62 locked M3 board replay windows (quota sweep q=1..7, plan selection S/F/SEL-1/SEL-2,",
        "         and budget sweep D=158..180 ms including backlog & miss-rate divergence)",
    ]
    (OUT / "dataset_coverage.txt").write_text("\n".join(lines) + "\n")
    print(f"Built unified modeling dataset in {OUT}: "
          f"solo={len(solo_rows)}, pair_k8={len(pair_k8_rows)}, gran={len(gran_rows)}, "
          f"split_ret={len(split_rows)}, replay={len(replay_rows)}")


if __name__ == "__main__":
    main()
