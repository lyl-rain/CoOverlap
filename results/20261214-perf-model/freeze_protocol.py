#!/usr/bin/env python3
"""Pre-register and freeze the complete modeling protocol BEFORE any model fitting.

Writes PROTOCOL_FROZEN.json and PROTOCOL_FROZEN.sha256 in results/20261214-perf-model/:
  - SHA256 hashes of all five curated dataset CSVs in results/20261214-perf-model-dataset/
  - The exact frozen train_core and V1..V5 row manifests (IDs only)
  - The exact V6 prospective blind-validation configuration list (5 unmeasured configs)
  - A strict feature allowlist / forbidden-quantity denylist (the anti-leakage contract)
  - The pre-registered specifications of M0a, M0b, M1a (three variants), M1b, M2, and the train-only
    selection rule that decides which M1a variant carries the name "M1a (selected)"
  - The independent host-overhead calibration source (outside V5: 20261212-lifecycle/lv-fixed-P185)
  - The four evaluation metric categories and the user's non-binding internal reference targets

The decisions frozen here are the user's of 2026-12-14 (five-level hold-out kept, no extra 4/4 hold-out, model
order M0 -> M1a -> M1b -> M2, Dual = baseline only, Regret over bare 8/8 agreement); the concrete functional
forms and the train-only selection rules are the assistant's, written down before any fit was run.
"""
import csv
import hashlib
import json
import pathlib
import statistics

ROOT = pathlib.Path(__file__).resolve().parents[2]
DS = ROOT / "results/20261214-perf-model-dataset"
OUT = pathlib.Path(__file__).resolve().parent

TRAIN_QUOTAS = [1, 2, 4, 6, 7]          # VLM quotas of the train_core co-run cells (Expert: 8 - q)
TRAIN_SOLO_QUOTAS = [1, 2, 4, 6, 7, 8]  # quotas of the train_core solo rows
HELDOUT_QUOTAS = [3, 5]
TRAIN_BLOCKS = ["siglip", "pg0", "pg1", "pg2", "pg3", "pg4"]
HELDOUT_BLOCKS = ["pg5", "pg6"]
BUDGETS = [158, 160, 162, 167, 168, 169, 179, 180]


def sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    csv_files = [
        "solo_observations.csv",
        "pair_k8_grid.csv",
        "pair_granularity_heldout.csv",
        "pair_split_return_heldout.csv",
        "replay_end2end_heldout.csv",
    ]
    dataset_hashes = {name: sha256_file(DS / name) for name in csv_files}

    solo_rows = list(csv.DictReader(open(DS / "solo_observations.csv")))
    pair_rows = list(csv.DictReader(open(DS / "pair_k8_grid.csv")))
    gran_rows = list(csv.DictReader(open(DS / "pair_granularity_heldout.csv")))
    split_rows = list(csv.DictReader(open(DS / "pair_split_return_heldout.csv")))
    replay_rows = list(csv.DictReader(open(DS / "replay_end2end_heldout.csv")))

    def solo_id(r):
        return f"{r['workload_id']}@q{r['tpcs']}"

    def pair_id(r):
        return f"{r['block_id']}:{r['mode']}:v{r['vlm_tpcs']}/e{r['expert_tpcs']}"

    # Independent host-overhead calibration: a replay window OUTSIDE the 62 of V5, no load, no foreign sample
    cal_path = ROOT / "results/20261212-lifecycle/lv-fixed-P185/periods_P185.csv"
    cal_rows = list(csv.DictReader(open(cal_path)))
    cal_diffs = [
        float(r["period_response_wall_ms"]) - (float(r["period_response_ms"]) - float(r["wake_late_ms"]))
        for r in cal_rows
    ]
    host_overhead_ms = round(statistics.median(cal_diffs), 4)

    def rows_where(rows, role, pred=lambda r: True):
        return [r for r in rows if r["split_role"] == role and pred(r)]

    protocol = {
        "protocol_version": "2026-12-14-v1",
        "frozen_before_any_fit": True,
        "platform": {
            "board": "Jetson AGX Orin 64GB (16 SM / 8 TPC)",
            "layout": "contract (561 positions), N = 10 denoise steps",
            "partition": "SM Mask (libsmctrl stream mask, unit = TPC)",
            "clocks_locked": "CPU 2201.6 MHz / GPU 1300.5 MHz / EMC 3199 MHz",
            "roofs_measured": {"bf16_tflops": 31.30, "copy_gbps": 190.8, "dram_peak_gbps": 204.8},
        },
        "disclosure": (
            "Retrospective hold-out. The candidate functional forms below were chosen after exploratory looks at "
            "the full pairing grid, which include held-out cells (q = 3, 5; L = 4..7). V1-V5 therefore test the frozen "
            "models on rows that took no part in their fitting, but they are not blind. V6 is the blind test: the "
            "model predictions are written and hashed before the board measures those five configurations."
        ),
        "dataset_dir": "results/20261214-perf-model-dataset",
        "dataset_sha256": dataset_hashes,
        "independent_host_overhead_calibration": {
            "source_file": "results/20261212-lifecycle/lv-fixed-P185/periods_P185.csv",
            "source_sha256": sha256_file(cal_path),
            "outside_v5": True,
            "n_periods": len(cal_rows),
            "median_wall_minus_event_cycle_ms": host_overhead_ms,
        },
        "split": {
            "train_blocks": TRAIN_BLOCKS,
            "heldout_blocks": HELDOUT_BLOCKS,
            "train_corun_vlm_quotas": TRAIN_QUOTAS,
            "train_solo_quotas": TRAIN_SOLO_QUOTAS,
            "heldout_vlm_quotas": HELDOUT_QUOTAS,
            "train_core_solo": [solo_id(r) for r in rows_where(solo_rows, "train_core")],
            "train_core_pair_fixed": [pair_id(r) for r in rows_where(pair_rows, "train_core", lambda r: r["mode"] == "fixed")],
            "train_core_pair_serial": [pair_id(r) for r in rows_where(pair_rows, "train_core", lambda r: r["mode"] == "serial")],
            "V1_unseen_quota_solo": [solo_id(r) for r in rows_where(solo_rows, "val_unseen_quota")],
            "V1_unseen_quota_pair": [pair_id(r) for r in rows_where(pair_rows, "val_unseen_quota")],
            "V2_unseen_block_solo": [solo_id(r) for r in rows_where(solo_rows, "val_k8_unseen_block")],
            "V2_unseen_block_pair": [pair_id(r) for r in rows_where(pair_rows, "val_k8_unseen_block")],
            "V3_unseen_granularity_solo": [solo_id(r) for r in rows_where(solo_rows, "heldout_unseen_granularity")],
            "V3_unseen_granularity_pair": [r["workload_id"] for r in gran_rows],
            "V4_split_return_two_segment": [r["case_id"] for r in rows_where(split_rows, "heldout_split_return")],
            "V4_whole_vlm_chain_aux": [r["case_id"] for r in rows_where(split_rows, "heldout_whole_vlm_chain_aux")],
            "V5_replay_end2end_windows": [f"{r['source_batch']}/{r['window']}" for r in replay_rows],
            "budgets_for_feasibility_ms": BUDGETS,
        },
        "V6_prospective_blind_configs": [
            {"config_id": "V6_L6_q3", "block_kind": "PG", "layers": 6, "start_layer": 2, "block_layers_arg": "2,6,10", "vlm_tpcs": 3, "expert_tpcs": 5, "mode": "fixed"},
            {"config_id": "V6_L7_q3", "block_kind": "PG", "layers": 7, "start_layer": 2, "block_layers_arg": "2,7,9", "vlm_tpcs": 3, "expert_tpcs": 5, "mode": "fixed"},
            {"config_id": "V6_L8_q2", "block_kind": "PG", "layers": 8, "start_layer": 2, "block_layers_arg": "2,8,8", "vlm_tpcs": 2, "expert_tpcs": 6, "mode": "fixed"},
            {"config_id": "V6_L8_q3", "block_kind": "PG", "layers": 8, "start_layer": 2, "block_layers_arg": "2,8,8", "vlm_tpcs": 3, "expert_tpcs": 5, "mode": "fixed"},
            {"config_id": "V6_L9_q3", "block_kind": "PG", "layers": 9, "start_layer": 2, "block_layers_arg": "2,9,7", "vlm_tpcs": 3, "expert_tpcs": 5, "mode": "fixed"},
        ],
        "anti_leakage_contract": {
            "predictor_inputs_only": ["block_kind (SigLIP | PG)", "layers L", "vlm_tpcs q_V", "expert_tpcs q_E = 8 - q_V", "mode (fixed | return) and the segment list for chains"],
            "train_targets_solo": ["solo_ms_p50"],
            "train_targets_pair": ["expert_done_p50", "vlm_done_p50", "joint_p50"],
            "train_dram_columns_m1b_only": ["dram_gpu_gbps", "dram_mb_per_replay"],
            "forbidden_anywhere_at_predict_time": [
                "the measured solo time of the predicted (workload, quota)",
                "the measured co-run DRAM bandwidth or bytes of any cell (never read by any model)",
                "the measured overlap, pure slowdown, delta_e_interf or interference-per-overlap of the predicted cell",
                "any statistic of a replay window (wall, event cycle, busy, t_publish, backlog) as a model input",
                "any measured row whose split_role is not train_core, for fitting or for selecting a form",
            ],
            "pipeline_rule": "Every model (train and held-out cells alike) consumes the STAGE-A PREDICTED solo times, never the measured ones, so that train and held-out cells go through the same pipeline.",
            "selection_rule": "All parameters, forms and hyperparameters are chosen on train_core only (leave-one-train-quota-out CV over q in {1,2,4,6,7}). V1-V5 are read once. A validation level used to change a model is relabelled a development set from then on.",
        },
        "models": {
            "stage_A_solo": {
                "classes": "three curves: Expert (per step), SigLIP, PG per layer (pooled over the train PG blocks pg0..pg4; L-independence is part of the hypothesis)",
                "A0": "T(q) = T(8) * 8 / q   (the train measurement at q = 8 as the anchor; for the LOQO fold without q = 8 the largest remaining quota anchors it)",
                "A1": "T(q) = a/q + b",
                "A2": "T(q) = a/q + b + c/q^2",
                "A_roof": "T(q) = (8/q) * max(compute roof, memory roof) of the operator census (results/20261210-tokens-roofs/roofs_table.txt): zero fitted parameters",
                "selection": "LOQO over the train quotas {1,2,4,6,7,8}, MAPE; the simplest of A0 < A1 < A2 within 0.5 percentage points of the best is taken. A form whose fit is not positive and monotone non-increasing on q in [1,8] is disqualified.",
            },
            "M0a_roofline": "A_roof solo times and no interference: T_E = W_E, T_V = W_V, joint = max.",
            "M0b_no_interference": "the selected stage-A solo times and no interference.",
            "M1a_family": {
                "coupling (the user's formula)": "s_V = 1 + delta_V, s_E = 1 + delta_E; t_ov = min(W_V s_V, W_E s_E); T_E = t_ov + max(0, W_E - t_ov/s_E); T_V = t_ov + max(0, W_V - t_ov/s_V); joint = max(T_E, T_V). W = the stage-A predicted solo time at the side's own quota.",
                "kinds": "SigLIP and PG (PG pooled over the 2- and 3-layer blocks); delta_V and delta_E depend on (kind, q_V) and on nothing else - not on L. L-invariance of the slowdowns is the hypothesis V3 tests.",
                "M1a-tab": "delta_V(kind, q) and delta_E(kind, q) as a table at the train quotas: each cell of the training grid is inverted to its (s_V, s_E) pair and the kind's cells at a quota are pooled by the median. A quota between two table quotas is linearly interpolated; beyond the table, flat.",
                "M1a-lin": "s_V - 1 = alpha_V[kind] * u_E + gamma_V[kind] * u_V * u_E and s_E - 1 = alpha_E[kind] * u_V + gamma_E[kind] * u_V * u_E, with u_V = T_V^solo(8)/T_V^solo(q_V) and u_E = T_E^solo(8)/T_E^solo(q_E) (normalized resource compression); least squares on the per-(kind, quota) inverted values.",
                "M1a-abs": "the Expert's delay is additive and quota-independent: T_E = W_E + d[kind] * L, with d[kind] the train median of (T_E^co - W_E)/L. The VLM keeps the two-phase form with s_V - 1 = alpha_V[kind] * u_E + gamma_V[kind] * u_V * u_E: if W_V s_V <= T_E the VLM ends at W_V s_V, else at T_E + (W_V - T_E/s_V).",
                "selection": "LOQO over the train quotas {1,2,4,6,7}: refit on four quotas, predict the six train blocks' Expert, VLM and joint times at the fifth. Score = the mean of the three MAPEs. The lowest score carries the name 'M1a (selected)'; among forms within 0.25 percentage points of the lowest the one with fewer free parameters is taken (order M1a-abs < M1a-lin < M1a-tab). All three are reported on the validation levels; none is chosen there.",
            },
            "M1b_dram_features": (
                "The DRAM twin of M1a-abs. The VLM's slowdown is linear in normalized PREDICTED solo bandwidths: "
                "s_V - 1 = a_V[kind] * b_E + g_V[kind] * b_V * b_E with b_X = B_hat_X^solo(q_X) / 204.8 GB/s; the Expert's delay is "
                "c * MB_hat_V, one global coefficient on the VLM's predicted solo traffic. B_hat and MB_hat come only from "
                "train_core solo DRAM rows: B_hat(q) = B_inf * q / (q + k_B) per class (Expert, SigLIP, PG), MB_hat_V = L * m_PG "
                "(the train median bytes per layer) for PG and the train median for SigLIP. Measured co-run DRAM is never read."
            ),
            "M2_ridge": (
                "Separate ridge regressions for T_E and T_V on x = [is_siglip, L, q_V, q_E, 1/q_V, 1/q_E, L/q_V, L/q_E, "
                "is_siglip/q_V, is_siglip/q_E, L*q_V, 1/q_V^2, 1/q_E^2] (L = 0 for SigLIP), standardized on the train_core "
                "fixed cells; "
                "lambda in {1e-4, 1e-3, 1e-2, 1e-1, 1, 10, 100} by the same LOQO over train quotas (score: joint MAPE). "
                "Solo times for serial cells: ridge on [is_siglip, L, 1/q, 1/q^2] over the train_core solo rows."
            ),
        },
        "evaluation": {
            "cat1_timing": "MAE, MAPE, P95 |error| and max underestimation (max of actual - predicted), each for Expert, VLM and joint, per validation level; never pooled across levels.",
            "cat2_decisions": "Per sub-block over {serial} U {co-run q = 1..7} with plan_selector.py's rule and its 1.0 ms margin: best-quota agreement, serial-vs-co-run agreement, SEL-1 and SEL-2 plan reproduction (of 8 blocks), Regret = T_actual(chosen) - min T_actual, and the critical-path call (which side ends last).",
            "cat3_feasibility": "For each budget D of the tested list: predicted feasible = T_joint_hat <= D; actual feasible = measured joint p50 <= D (and, stricter, p99 <= D). Confusion counts, the dangerous-misjudgment rate (predicted feasible, actually late) and the safety margin.",
            "cat4_system_V5": "Per replay window: predicted mean service demand (sum of the plan's 8 predicted joints / 8) against the measured busy_ms/8; the four schemes' demand ranking; the sustainable budget boundary; the D = 160 ms divergence call (F diverging, SEL-2 bounded); t_publish = 7P + the last sub-block's predicted VLM completion + the calibrated host overhead. Miss rates and p99 are NOT predicted by a deterministic model and are reported as such.",
            "V4_mechanism": "Per two-segment case: the return trigger (Expert finished at the boundary), the sign of dt, G_return = F - R, and the joint; chains are simulated with the same two-phase laws.",
        },
        "internal_reference_targets_non_binding": {
            "V1_MAPE_pct": "<= 5", "V2_MAPE_pct": "<= 3", "V3_MAPE_pct": "<= 5",
            "critical_path": "the Expert/VLM completion order predicted correctly",
            "SEL2": "8/8 as the ideal, Regret always reported",
            "V4": "the return trigger of every measured split predicted",
            "V5": "F diverging vs SEL-2 bounded at D = 160 ms",
            "V6": "measured after the predictions are frozen",
        },
    }

    p_json = OUT / "PROTOCOL_FROZEN.json"
    p_json.write_text(json.dumps(protocol, indent=2, ensure_ascii=False) + "\n")
    h = sha256_file(p_json)
    (OUT / "PROTOCOL_FROZEN.sha256").write_text(f"{h}  PROTOCOL_FROZEN.json\n")
    print(f"frozen protocol: {p_json.name}  sha256 {h}")
    for k, v in protocol["split"].items():
        if isinstance(v, list):
            print(f"  {k:30s} {len(v):3d}")
    print(f"  host overhead (outside V5)     {host_overhead_ms} ms")


if __name__ == "__main__":
    main()
