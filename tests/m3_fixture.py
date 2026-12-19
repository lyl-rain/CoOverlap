#!/usr/bin/env python3
"""A window of the M3 batch as files, for tests and dry runs (2026-12-13): the summary pi05/replay_run.py writes,
the three CSVs beside it, the log tools/run_locked.sh writes around a window, and the driver's .clock and .foreign
samples — at the fixed conditions, or with what a test changes. The figures are shaped like measured ones (the
co-run batch's c1 and d1 windows, the lifecycle batch's) and the census like the contract checkpoint's header;
they are not measurements and not a reading of the model.

    write(folder, mode, period_ms=180, periods=2000, lead_in=8, locked=True, foreign=0, change=None, clocks=None,
          vlm_tpcs=2)
        -> the folder. `periods` is a multiple of k = 8. `vlm_tpcs`: the VLM's TPCs under the partition of a fixed
        window — 2, the set's quota, or one of the quota sweep's (SWEEP below).
        change   {dotted key: value} in the summary (a numeric piece indexes a list)
        clocks   (where it is read, which frequency): the frequency is not the fixed one there — where is "log"
                 (where the window locked), "start" or "end" (the tool's own reading) or "sample" (one of the
                 driver's samples); which is a key of m3.CLOCKS, e.g. ("sample", "cpu_khz")
        locked   False: a smoke — no lock in the log, no samples, the board at its own limits
        log      False: write no log (a dry run's run_locked stub writes it, from lock_lines and restore_lines)

    m3_fixture.py lock [a frequency]   what a locked window's log says where it locked (the frequency: off)
    m3_fixture.py restore              what it says where the board's own limits went back
"""
import json
import pathlib
import statistics
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "pi05"))
import m3  # noqa: E402

ACTION_HORIZON = 50  # the contract checkpoint's: 50 action tokens an Expert step
OWN = {"cpu_khz": 1497600, "gpu_hz": 306000000, "emc_hz": 2133000000}  # a board at its own limits
POLICIES = (("policy0", "0123"), ("policy4", "4567"), ("policy8", "891011"))
EXPERT = {"serial": 137.8, "dual": 166.1, "fixed": 161.0, "return": 161.0}
ALONE = {"serial": {0: 39.6, 2: 19.5, 3: 29.2}, "dual": {0: 57.8, 2: 35.0, 3: 52.0},
         "fixed": {0: 114.0, 2: 43.0, 3: 56.0}, "return": {0: 114.0, 2: 43.0, 3: 56.0}}
READY = {"serial": 1427.8, "dual": 1427.3, "fixed": 1421.9, "return": 1421.5}
# A fixed window of the quota sweep (2026-12-13, results/20261213-m3-quota): one sub-block a period beside the
# Expert job at another VLM quota. The pair tool's medians where it measured them (VLM 3-6 TPCs: results/20261210-
# pair-k8-contract and -35, the profile tables of M3 step 2); at 1 and 7 TPCs estimates, as no measurement existed.
# From 4 TPCs on the Expert job is longer than the period: every refresh is late, which is what those windows record.
SWEEP = {
    1: {"expert": {0: 160.0, 3: 158.0, 2: 156.0}, "vlm": {0: 215.0, 3: 160.0, 2: 118.0}},
    3: {"expert": {0: 175.6, 3: 169.0, 2: 165.8}, "vlm": {0: 80.2, 3: 59.2, 2: 39.3}},
    4: {"expert": {0: 191.4, 3: 185.2, 2: 182.1}, "vlm": {0: 66.5, 3: 46.2, 2: 30.6}},
    5: {"expert": {0: 227.3, 3: 219.3, 2: 216.6}, "vlm": {0: 53.6, 3: 37.9, 2: 25.2}},
    6: {"expert": {0: 297.3, 3: 289.0, 2: 286.5}, "vlm": {0: 47.1, 3: 33.8, 2: 22.6}},
    7: {"expert": {0: 540.0, 3: 535.0, 2: 532.0}, "vlm": {0: 40.5, 3: 29.3, 2: 19.6}},
}
# the checkpoint's 812 parameters as the loader leaves them (pi05/m3.py's pins, read on the board): openpi's
# float32 selectors name the norms and the vision embeddings, the Expert's action/time projections stay float32 too
FP32 = m3.PARAMETERS["float32"]
BLOCKS = ["siglip"] + [f"pg{i}" for i in range(len(m3.SPLIT))]
PERIOD_COLUMNS = ["period", "release_ms", "wake_late_ms", "expert_ms", "expert_response_ms", "vlm_start_ms", "vlm_ms",
                  "vlm_span_ms", "period_response_ms", "period_response_wall_ms", "on_time", "on_time_events",
                  "expert_on_time", "expert_step_end_ms", "blocks", "layers", "block", "n_blocks", "returns",
                  "restricted", "refresh", "reader_version", "build_version", "xt_ok"]
REFRESH_COLUMNS = ["refresh", "release_period", "ready_period", "k", "ready_wall_ms", "ready_ms", "busy_ms",
                   "periods_late", "build_version", "input", "t_vlm_done_ms", "t_publish_ms", "publish_obs_ms",
                   "t_consume_ms", "gate_wait_ms", "timeout", "restarted"]


def d(value):
    """a distribution with one value"""
    return {"n": 1, "min": value, "median": value, "p99": value, "p999": value, "max": value}


def reading(at, key):
    """the tool's sysfs reading of one frequency: the three CPU clusters, or one number"""
    return list(at["cpu_khz"]) if key == "cpu_khz" else at[key]


def figures(mode, quota):
    """what a period costs in a window: the Expert job's time and the sub-block's own, by sub-block (0 = SigLIP,
    else its layers), and the ms between the period's last event and the host's notice of it"""
    if mode in ("serial", "dual") or quota == 2:
        # the first fixture's shape: the Expert's job alike beside every sub-block, an 11 ms notice (under P)
        return {layers: EXPERT[mode] for layers in ALONE[mode]}, ALONE[mode], 11.0
    one = SWEEP[quota]
    return one["expert"], one["vlm"], 1.0


def ready_of(mode, quota):
    """one refresh's ready time (release -> the last sub-block's completion noticed): its periods' notices"""
    if mode in ("serial", "dual") or quota == 2:
        return READY[mode]
    expert, vlm, notice = figures(mode, quota)

    def wall(index):  # a period's sub-block: SigLIP, then the split's blocks in turn
        layers = 0 if index == 0 else m3.SPLIT[(index - 1) % len(m3.SPLIT)]
        return max(expert[layers], vlm[layers]) + notice
    return sum(wall(index) for index in range(len(BLOCKS)))


def summary(mode, period_ms, periods, lead_in, start, end, expected, vlm_tpcs=2):
    refreshes = periods // m3.K
    ready = ready_of(mode, vlm_tpcs)
    timeouts = refreshes if ready > m3.K * period_ms else 0   # a refresh done after its k periods is late
    life = {"readers_checked": periods, "version_mismatches": 0, "publishes": refreshes, "refresh_timeouts": timeouts,
            "refresh_restarts": 0, "input_histogram": {"A": refreshes},
            "build_version_histogram": {"0": refreshes // 2, "1": refreshes // 2},
            "refresh_t_publish_ms": d(ready), "refresh_t_vlm_done_ms": d(ready - 0.5),
            "refresh_publish_obs_ms": d(0.5), "refresh_t_consume_ms": d(12.0), "refresh_gate_wait_ms": d(0.02)}
    co = None
    expert_tpcs = None if mode == "dual" else m3.expert_tpcs(vlm_tpcs)
    vlm_sms = [0, 1, 2, 3] if mode == "dual" else list(range(2 * vlm_tpcs))
    expert_sms = list(range(4, 16)) if mode == "dual" else list(range(2 * vlm_tpcs, 16))
    if mode != "serial":
        quota = {"vlm_tpcs": None, "expert_tpcs": None} if mode == "dual" else {"vlm_tpcs": vlm_tpcs, "expert_tpcs": expert_tpcs}
        co = {"mode": mode, "launch": "after r_j one host thread launches the Expert job, then the period's sub-blocks",
              "expert_job": "one graph of the 10 steps, one launch", **quota,
              "proof": {"wrong": {}, "expert_done_ms": EXPERT[mode], "vlm_block_end_ms": [114.0],
                        "sms": {"expert": expert_sms, **{name: vlm_sms for name in BLOCKS}},
                        "vlm_sms": vlm_sms, "expert_sms": expert_sms}}
    rows = list(period_rows(mode, period_ms, periods, lambda index: index // m3.K, vlm_tpcs))
    wall = [row[9] for row in rows]
    work = {mark: d(value) for mark, value in (("layers", 18), ("expert_jobs", 8), ("denoise_steps", 80))}
    work["discarded_layers"] = 0
    return {"blocks": BLOCKS, "runs": {f"P={period_ms:g}": {
        "period_ms": period_ms, "periods": periods, "refreshes": refreshes, "lead_in_periods": lead_in,
        "k": d(m3.K), "k_histogram": {str(m3.K): refreshes}, "layers_completed": 18 * refreshes,
        "blocks_completed": len(BLOCKS) * refreshes, "period_violations": sum(row[10] != "True" for row in rows),
        "period_response_wall_ms": d(statistics.median(wall)), "expert_ms": d(EXPERT[mode]), "ready_wall_ms": d(ready),
        "by_block": {name: {"period_response_wall_ms": d(statistics.median([row[9] for row in rows if row[14] == name]))}
                     for name in BLOCKS},
        "work_per_refresh": work, "lifecycle": life}}, "environment": {
        "host": "jyh-orin", "python": "3.12.3", "torch": "2.12.1+cu132", "device": "Orin",
        "openpi_commit": m3.OPENPI_COMMIT,
        "gpu": {"name": "Orin", "sm_count": 16, "memory_gib": 62.7},
        "checkpoint": f"/home/lyl/CoOverlap/assets/{m3.CHECKPOINT}", "checkpoint_layout": "vlash",
        "token_layout": "contract", "positions_computed": 561, "positions_live": 561,
        "prefix_positions": {"expert": 561, "vlm": 561},
        "frozen_input": [{"object": index, "prefix_positions": 561, "kv_lengths": [561],
                          "expert_mask_width": 561 + ACTION_HORIZON, "expert_mask_query": ACTION_HORIZON,
                          "batch_size": 1} for index in range(2)],
        "action_horizon": ACTION_HORIZON,
        "model_dtypes": {"parameters": {
            "bfloat16": {"tensors": m3.PARAMETERS["bfloat16"][0], "numel": m3.PARAMETERS["bfloat16"][1],
                         "all_named_norm": False, "not_norm": []},
            "float32": {"tensors": FP32[0], "numel": FP32[1], "all_named_norm": False,
                        "not_norm": ["patch_embedding.weight", "patch_embedding.bias", "position_embedding.weight",
                                     "action_in_proj.weight"]}},
            "buffers": {"bfloat16": {"tensors": m3.BUFFERS["bfloat16"][0], "numel": m3.BUFFERS["bfloat16"][1],
                                     "all_named_norm": False, "not_norm": []},
                        "int64": {"tensors": m3.BUFFERS["int64"][0], "numel": m3.BUFFERS["int64"][1],
                                  "all_named_norm": False, "not_norm": []}}},
        "prompt_tokens": 49, "schedule_steps": 10, "expert_steps": 10, "layers_per_block": 6,
        "block_layers": list(m3.SPLIT), "arrive_periods": m3.K, "blocks_per_period": 1, "plan": [1], "k": m3.K,
        "refreshes": refreshes, "lead_in_periods": lead_in, "periods_per_refresh": m3.K, "layers_in_split": 18,
        "expert_job_equal_to_steps": True, "expert_job": m3.JOB,
        "clocks": {"at_start": {key: reading(start, key) for key in m3.CLOCKS},
                   "at_end": {key: reading(end, key) for key in m3.CLOCKS}, "expected": expected},
        "expert_steps_marked": False, "main_mark": "period_response_wall_ms", "interference": None,
        "lifecycle": {"versions": 2, "alternating_inputs": False, "refresh_restart": False,
                      "inputs": {"A": "the run's observation"},
                      "init_proof": {"A": {"versions_bitwise_equal": True, "graphs_bitwise_equal": True,
                                           "max_abs_diff": 0.0, "versions_compared": 2}}},
        "co_run": co}}


def period_rows(mode, period_ms, count, refresh_at, quota=2):
    expert_of, vlm_of, notice = figures(mode, quota)
    late = 0.0  # the period before ended after this one's release: the tool launches when its join returns
    for index in range(count):
        block = BLOCKS[index % len(BLOCKS)]
        layers = 0 if block == "siglip" else m3.SPLIT[int(block[2:])]
        expert, vlm = expert_of[layers] + (0.6 if index % 7 == 0 else 0.0), vlm_of[layers]
        # the period is over when both pieces are (the join's event); the host is told `notice` ms after that
        response, wall = late + max(expert, vlm) + notice - 0.5, late + max(expert, vlm) + notice
        yield [index, index * period_ms, 0.1 + late, expert, 0.1 + late + expert + 0.3,
               "" if mode == "serial" else 0.5, vlm, "", response, wall, str(wall <= period_ms),
               str(response <= period_ms), str(0.1 + late + expert + 0.3 <= period_ms), "", block, layers, block, 1, 0,
               "" if mode == "serial" else ("0" if mode == "dual" else "1"), refresh_at(index),
               (index // m3.K) % 2, (index // m3.K + 1) % 2, "True"]
        late = max(0.0, wall - period_ms)


def refresh_rows(mode, refreshes, quota=2):
    late = ready_of(mode, quota) > m3.K * 180
    for r in range(refreshes):
        ready = ready_of(mode, quota) + (0.4 if r % 5 == 0 else 0.0)
        yield [r, r * m3.K, r * m3.K + m3.K - 1, m3.K, ready + 0.8, ready, ready - 100.0, 0, (r + 1) % 2, "A",
               ready - 0.5, ready, 0.5, 12.0, 0.02, str(late), 0]


def status_lines(cpu, cpu_min, gpu, gpu_min, emc):
    """what env/clocks.sh prints of the frequencies (the lines the check reads)"""
    lines = [f"clocks: {policy} cpus={cpus} cur_khz={value} min_khz={lo} max_khz=2201600 governor=schedutil"
             for (policy, cpus), value, lo in zip(POLICIES, cpu, cpu_min)]
    lines.append(f"clocks: 17000000.gpu cur_hz={gpu} min_hz={gpu_min} max_hz=1300500000 governor=nvhost_podgov")
    lines.append(f"clocks: bwmgr cur_hz={emc} min_hz=3199000000 max_hz=3199000000 governor=bpmp-bwmgr")
    return lines + ["clocks: temps cpu-thermal=61C gpu-thermal=56C",
                    f"clocks: Active GPU TPCs: 8;EMC MinFreq=3199000000 MaxFreq=3199000000 CurrentFreq={emc};"]


TOOL = ["frozen input: (the tool's line)", "clocks at the start: (the tool's line)",
        "serial: the Expert job as one graph of 10 steps, its x_t equal to the step graphs' on the same noise"]


def lock_lines(locked, off=None):
    """a window's log as far as the lock: the board's state, then what env/clocks.sh printed where it locked
    (`off`: a key of m3.CLOCKS that is not at the fixed value there)"""
    head = ["# ===== CoOverlap run: 2026-12-13 10:00:00 CST on jyh-orin =====", "# command: python replay_run.py",
            "model: NVIDIA Jetson AGX Orin Developer Kit"]
    if not locked:  # a smoke: the board's own limits, read where the driver writes its status before the replay
        return head + status_lines([2201600, OWN["cpu_khz"], OWN["cpu_khz"]], [729600] * 3,
                                   OWN["gpu_hz"], OWN["gpu_hz"], m3.CLOCKS["emc_hz"])
    top = [2201600] * 3
    capped = off == "cpu_khz"  # a capped CPU cluster where the window locked
    cpu = [2201600, OWN["cpu_khz"], 2201600] if capped else top
    gpu = OWN["gpu_hz"] if off == "gpu_hz" else m3.CLOCKS["gpu_hz"]
    return head + ["--- clocks: pinning CPU clusters, GPU and memory controller to their top frequency ---",
                   "clocks: power mode MAXN"] \
        + status_lines(cpu, cpu, gpu, gpu, OWN["emc_hz"] if off == "emc_hz" else m3.CLOCKS["emc_hz"])


def restore_lines():
    """a window's log from the restore on"""
    return ["--- clocks: restoring the board's own limits ---", "clocks: power mode MAXN"] \
        + status_lines([2201600, 1344000, 1344000], [729600] * 3, OWN["gpu_hz"], OWN["gpu_hz"], m3.CLOCKS["emc_hz"])


def log_text(locked, off=None):
    """a window's log whole: the lock, the replay's output, the restore"""
    return "\n".join(lock_lines(locked, off) + TOOL + restore_lines() + ["# exit code: 0"]) + "\n"


def clock_text(off=None):
    """the driver's samples through a window, one a line every 30 s; the eighth carries the frequency that is off"""
    lines = []
    for n in range(15):
        odd = n == 7
        cpus = [2201600, OWN["cpu_khz"] if off == "cpu_khz" and odd else 2201600, 2201600]
        gpu = OWN["gpu_hz"] if off == "gpu_hz" and odd else m3.CLOCKS["gpu_hz"]
        emc = OWN["emc_hz"] if off == "emc_hz" and odd else m3.CLOCKS["emc_hz"]
        lines.append(f"10:{n // 2:02d}:{30 * (n % 2):02d} {gpu} cpu 62625 gpu 57062 tj 62968 "
                     f"cpukhz={'/'.join(str(x) for x in cpus)} emc={emc}")
    return "\n".join(lines) + "\n"


def set_path(document, dotted, value):
    """`dotted` in `document` = `value`; a numeric piece indexes a list"""
    at, pieces = document, dotted.split(".")
    for piece in pieces[:-1]:
        at = at[int(piece)] if isinstance(at, list) else at[piece]
    if isinstance(at, list):
        at[int(pieces[-1])] = value
    else:
        at[pieces[-1]] = value
    return document


def write(folder, mode, period_ms=180, periods=2000, lead_in=8, locked=True, foreign=0, change=None, clocks=None,
          log=True, vlm_tpcs=2):
    folder = pathlib.Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    assert periods % m3.K == 0, "the fixture's periods are whole refreshes"
    where, off = clocks or (None, None)
    # the tool's readings at the replay's start and end: the fixed frequencies in a locked window, the board's own
    # limits in a smoke; `off` where `where` says
    base = m3.CLOCKS if locked else OWN
    start = {key: ([base[key]] * 3 if key == "cpu_khz" else base[key]) for key in m3.CLOCKS}
    end = {key: list(value) if isinstance(value, list) else value for key, value in start.items()}
    for name, at in (("start", start), ("end", end)):
        if off and where == name:
            at[off] = [OWN[off]] * 3 if off == "cpu_khz" else OWN[off]
    expected = [m3.CLOCKS["cpu_khz"], m3.CLOCKS["gpu_hz"], m3.CLOCKS["emc_hz"]] if locked else None
    doc = summary(mode, period_ms, periods, lead_in, start, end, expected, vlm_tpcs)
    for dotted, value in (change or {}).items():
        set_path(doc, dotted, value)
    (folder / "summary_replay.json").write_text(json.dumps(doc, indent=1))
    tag, refreshes = f"P{period_ms:g}", periods // m3.K

    def csv(name, columns, rows):
        (folder / name).write_text(",".join(columns) + "\n"
                                   + "".join(",".join(str(x) for x in row) + "\n" for row in rows))
    csv(f"periods_{tag}.csv", PERIOD_COLUMNS, period_rows(mode, period_ms, periods, lambda index: index // m3.K, vlm_tpcs))
    csv(f"leadin_{tag}.csv", PERIOD_COLUMNS, period_rows(mode, period_ms, lead_in, lambda index: "", quota=vlm_tpcs))
    csv(f"refreshes_{tag}.csv", REFRESH_COLUMNS, refresh_rows(mode, refreshes, vlm_tpcs))
    if log:
        (folder.with_name(folder.name + ".log")).write_text(log_text(locked, off if where == "log" else None))
    if locked and log:  # a dry run's stub writes no samples: there the driver's own sampler writes the .clock file
        (folder.with_name(folder.name + ".clock")).write_text(clock_text(off if where == "sample" else None))
    if foreign:
        (folder.with_name(folder.name + ".foreign")).write_text(
            "".join(f"10:0{n}:0{2 * n} wyk 100 python3 -c  import json (a stand-in)\n" for n in range(foreign)))
    return folder


if __name__ == "__main__":  # m3_fixture.py <folder> <mode>            write one window into a scratch folder
    #                      m3_fixture.py lock [a frequency]  the log's lines of the lock (that frequency off)
    #                      m3_fixture.py restore             the log's lines of the restore
    if sys.argv[1] == "lock":
        print("\n".join(lock_lines(True, sys.argv[2] if len(sys.argv) > 2 else None)))
    elif sys.argv[1] == "restore":
        print("\n".join(restore_lines()))
    else:
        print(write(sys.argv[1], sys.argv[2]))
