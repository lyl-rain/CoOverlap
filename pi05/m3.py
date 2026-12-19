#!/usr/bin/env python3
"""The fixed conditions of M3 (the user's "步骤 1：固定实验条件", 2026-12-13) in one place: the constants, the
options that put a replay of pi05/replay_run.py under them, and the check that reads a finished window and says
whether it ran under them. Every later controlled experiment of M3 takes its options from `arguments` and is read
back with `check`, so no window can drift from the set without the check saying so.

Why k = 8 for all of M3 (the user's reason): each mechanism is to be measured for its own gain, and one split and one
k give every scheme the same work. One refresh is 1 SigLIP, 18 PaliGemma layers, 8 Expert jobs and 80 denoise steps.

    conditions()          -> the set as rows: what is fixed, and where a window is read for it
    arguments(mode)       -> the replay_run.py options of an M3 window (the paths, --out, --refreshes, --lead-in and
                             --expect-expert-ms are the driver's)
    check(folder, mode)   -> the rows as read back from a window; `failed` holds the ones that must hold and do not
    Both take vlm_tpcs: the VLM's TPCs under a partition, the initial quota by default. A quota sweep (M3 of
    2026-12-13, results/20261213-m3-quota) names another one; the set itself does not change with it.

Usage:
    m3.py arguments <serial|dual|fixed|return> [--period 180] [--unlocked] [--vlm-tpcs 2]
                                                                    (a smoke runs unlocked: no --expect-clocks)
    m3.py check <window folder> <serial|dual|fixed|return> [--period 180] [--untimed] [--vlm-tpcs 2]
    m3.py arguments select --plan FILE [--period 180] [--unlocked]               (M3 step 5, 2026-12-13: a plan's replay,
    m3.py check <window folder> select --plan FILE [--period 180] [--untimed]     pi05/plan_selector.py's file — each
                                                                    sub-block serial or a co-run at its own quota)
    m3.py table                                                                   (the set, as text)

What `check` reads, per row: the window's summary_replay.json (what the tool wrote about the objects it built and
the command it ran), the window's log (the frequencies where tools/run_locked.sh locked the board) and its .clock
file (the driver's samples through the window). A select window (the plan selector's, `select --plan FILE`) is read
against its plan file as well, and its periods' CSV: three rows more — the plan the tool recorded against the file,
every period run as its sub-block's entry, and the witness of each quota the plan uses.
"""
import argparse
import csv
import json
import pathlib
import re
import sys

BOARD = {"host": "jyh-orin", "device": "Orin", "sm_count": 16, "tpcs": 8, "memory_gib_at_least": 60}
OPENPI_COMMIT = "215abfb217dbac7d5f1273282331b9b1866c0479"  # the model code, unmodified openpi (results/env/pi05-stack.txt)
CHECKPOINT = "vlash_pi05_libero_async5"
# The accepted precision configuration, as the loaded model has it — read on the board on 2026-12-13 (the pre-smoke
# before this batch), per dtype (tensors, elements) of the parameters and, apart from them, of the buffers. The
# contract checkpoint's model.safetensors holds 824 tensors, 3,616,757,594 elements; its 12 normalization statistics
# (74 elements) are not parameters, the other 812 are. openpi's to_bfloat16_for_selected_params (gemma_pytorch.py,
# unmodified) puts the whole model in bf16 and the parameters its six selectors name back in float32 — the vision
# patch embedding and its position embedding, every input_layernorm, post_attention_layernorm and model.norm: the
# Expert's adaRMS norms among them. The Expert's eight action/time projection weights are float32 in the loaded
# model too, so float32 is 122 tensors, not the 114 the selectors name. (The weight verification of 2026-12-09,
# results/20261209-pi05-contract-locked/*/summary_bench.json: 812 file tensors, no mismatch; only the Expert's
# final norm holds bf16-rounded values.)
PARAMETERS = {"bfloat16": (690, 3497036912), "float32": (122, 119720608)}
BUFFERS = {"bfloat16": (2, 256), "int64": (1, 256)}
SHORT = {"bfloat16": "bf16", "float32": "fp32", "int64": "i64"}
PRECISION = "bf16 690 个张量 3,497,036,912 个元素; fp32 122 个张量 119,720,608 个元素（norm 与视觉端嵌入, Expert 的 action/time 投影）"
LAYOUT, POSITIONS = "contract", 561
STEPS, SPLIT, K, VERSIONS = 10, [3, 2, 3, 2, 3, 2, 3], 8, 2
QUOTA = (2, 6)  # VLM TPCs, Expert TPCs
PERIOD = 180
CLOCKS = {"cpu_khz": 2201600, "gpu_hz": 1300500000, "emc_hz": 3199000000}  # 2201.6 MHz, 1300.5 MHz, 3199 MHz
WORK = {"layers": 18, "expert_jobs": 8, "denoise_steps": 80}  # what one refresh runs
MODES = ("serial", "dual", "fixed", "return")
PLAN_MODE = "select"  # a plan's replay (--co-run select): each sub-block serial or a co-run at its own quota; not one
                      # of MODES — it has a plan file where those have one quota for the run, or none
PLAN_COLUMNS = ["block", "execution", "vlm_tpcs", "expert_tpcs"]
CLOCKS_OPTION = ",".join(str(v) for v in (CLOCKS["cpu_khz"], CLOCKS["gpu_hz"], CLOCKS["emc_hz"]))
JOB = "one graph of the Expert job, one launch, in every mode"


def conditions():
    """The set as (what, fixed) rows, in the order of the user's table."""
    return [
        ("板子", "AGX Orin 64GB"), ("GPU", "16 SM, 8 TPC"), ("模型与 checkpoint", f"Pi0.5, {CHECKPOINT}"),
        ("模型代码", f"openpi {OPENPI_COMMIT[:7]}, 未改动"),
        ("模型精度", "验收过的 BF16 配置, norm 保留 FP32"), ("输入布局", f"contract, {POSITIONS} 个位置"),
        ("batch", "1"), ("Expert", f"每周期 {STEPS} 步去噪"), ("k", str(K)),
        ("VLM 切分", "SigLIP + " + ",".join(str(n) for n in SPLIT)),
        ("GPU 频率", f"{CLOCKS['gpu_hz'] / 1e6:g} MHz"), ("CPU 频率", f"{CLOCKS['cpu_khz'] / 1000:g} MHz"),
        ("EMC 频率", f"{CLOCKS['emc_hz'] / 1e6:g} MHz"), ("KV", f"{VERSIONS} 个版本的双缓冲"),
        ("CUDA Graph", "各方案同等优化: Expert 任务在每个模式都是一张整任务图"),
        ("初始配额", f"VLM {QUOTA[0]} TPC / Expert {QUOTA[1]} TPC（分区模式）"), ("初始测量周期", f"{PERIOD} ms"),
        ("外部干扰", "不注入负载"),
        ("一次刷新的工作量", f"1 次 SigLIP, {WORK['layers']} 层 PaliGemma, {WORK['expert_jobs']} 次 Expert 任务, "
                            f"{WORK['denoise_steps']} 步去噪"),
    ]


def table():
    return "\n".join(f"  {what:16s} {fixed}" for what, fixed in conditions())


def expert_tpcs(vlm_tpcs):
    """the Expert's TPCs beside a VLM of `vlm_tpcs` under the partition"""
    return BOARD["tpcs"] - vlm_tpcs


def arguments(mode, period_ms=PERIOD, locked=True, vlm_tpcs=QUOTA[0], plan=None):
    """The replay_run.py options of an M3 window of `mode`. vlm_tpcs: the VLM's TPCs under the partition — a thing
    only fixed and return have (serial has no partition, dual none either). plan: the select scheme's plan file, the
    one thing that scheme has where the others have a mode of the run."""
    if mode not in MODES and mode != PLAN_MODE:
        raise SystemExit(f"mode {mode!r}: one of {', '.join(MODES)} or {PLAN_MODE}")
    if mode == PLAN_MODE and plan is None:
        raise SystemExit(f"the {PLAN_MODE} scheme is a plan file: --plan FILE (pi05/plan_selector.py writes it)")
    if mode != PLAN_MODE and plan is not None:
        raise SystemExit(f"only the {PLAN_MODE} scheme takes a plan: {mode} does not")
    if mode != "serial" and not 1 <= vlm_tpcs < BOARD["tpcs"]:
        raise SystemExit(f"vlm_tpcs {vlm_tpcs!r}: the VLM takes 1 to {BOARD['tpcs'] - 1} TPCs under a partition")
    if mode in ("serial", "dual") and vlm_tpcs != QUOTA[0]:
        raise SystemExit(f"the {mode} scheme has no partition: there is no quota to name for it")
    options = ["--layout", LAYOUT, "--num-steps", str(STEPS), "--steps", str(STEPS),
               "--block-layers", ",".join(str(n) for n in SPLIT), "--period-ms", str(period_ms),
               "--lifecycle", "--versions", str(VERSIONS)]
    if mode == PLAN_MODE:
        plan_of(plan)  # the file is read here too: a window is not started on a plan that does not parse
        return options + ["--co-run", PLAN_MODE, "--select-plan", str(plan)] + (
            ["--expect-clocks", CLOCKS_OPTION] if locked else [])
    if mode != "serial":
        options += ["--co-run", mode]
    if mode in ("fixed", "return"):
        options += ["--vlm-tpcs", str(vlm_tpcs)]
    if locked:  # a locked window stops unless the board is at the fixed frequencies when it starts
        options += ["--expect-clocks", CLOCKS_OPTION]
    return options


def plan_of(path):
    """A plan file as rows (block, execution, vlm_tpcs, expert_tpcs; the figures as ints) — read here, apart from the
    replay tool's own reading: the check compares what the tool recorded with the file the batch names."""
    lines = [line for line in pathlib.Path(path).read_text().splitlines()
             if line.strip() and not line.lstrip().startswith("#")]
    reader = csv.DictReader(lines)
    if reader.fieldnames != PLAN_COLUMNS:
        raise SystemExit(f"{path}: the plan's columns are {reader.fieldnames}, not {PLAN_COLUMNS}")
    rows = []
    for row in reader:
        try:
            entry = {"block": row["block"], "execution": row["execution"], "vlm_tpcs": int(row["vlm_tpcs"]),
                     "expert_tpcs": int(row["expert_tpcs"])}
        except (TypeError, ValueError):
            entry = None
        whole = entry is not None and entry["execution"] == "serial" and entry["vlm_tpcs"] == entry["expert_tpcs"] == BOARD["tpcs"]
        split = entry is not None and entry["execution"] == "co-run" and 1 <= entry["vlm_tpcs"] < BOARD["tpcs"] \
            and entry["expert_tpcs"] == BOARD["tpcs"] - entry["vlm_tpcs"]
        if not (whole or split):
            raise SystemExit(f"{path}: {dict(row)}: not a plan row — serial is the board's TPCs for both sides, a co-run "
                             f"gives the VLM 1..{BOARD['tpcs'] - 1} of them and the Expert job the rest")
        rows.append(entry)
    if not rows:
        raise SystemExit(f"{path}: no plan rows")
    return rows


def plan_label(rows):
    """A plan as text: siglip co-run 2/6, pg1 serial, ..."""
    return ["serial" if e["execution"] == "serial" else f"co-run {e['vlm_tpcs']}/{e['expert_tpcs']}" for e in rows]


def log_clocks(text):
    """The frequencies a window's log records where it locked (env/clocks.sh, before the board's own limits go
    back): per node its (current, min, max); and the TPCs the board reports."""
    text = text.split("clocks: restoring", 1)[0]

    def found(pattern):
        return [tuple(int(m.group(i)) for i in (1, 2, 3)) for m in re.finditer(pattern, text)]
    return {"cpu_khz": found(r"clocks: policy\d+ cpus=\S+ cur_khz=(\d+) min_khz=(\d+) max_khz=(\d+)"),
            "gpu_hz": found(r"clocks: \S*gpu cur_hz=(\d+) min_hz=(\d+) max_hz=(\d+)"),
            "emc_hz": found(r"clocks: bwmgr cur_hz=(\d+) min_hz=(\d+) max_hz=(\d+)"),
            "tpcs": sorted({int(m.group(1)) for m in re.finditer(r"Active GPU TPCs: (\d+)", text)})}


def clock_samples(text):
    """The window's .clock samples, one a row: (GPU Hz, the CPU clusters' kHz, EMC Hz) — None where not sampled."""
    rows = []
    for line in text.splitlines():
        tokens = line.split()
        if len(tokens) < 2 or tokens[0].count(":") != 2:
            continue
        cpu = emc = None
        for token in tokens[2:]:
            if token.startswith("cpukhz="):
                cpu = [int(x) if x.isdigit() else None for x in token[7:].split("/")]
            if token.startswith("emc="):
                emc = int(token[4:]) if token[4:].isdigit() else None
        rows.append((int(tokens[1]) if tokens[1].isdigit() else None, cpu, emc))
    return rows


def as_list(value):
    return value if isinstance(value, list) else [value]


def mhz(hz):
    return f"{hz / 1e6:g}"


def check(folder, mode, period_ms=PERIOD, untimed=False, vlm_tpcs=QUOTA[0], plan=None):
    """Read a window back -> (rows, failed). A row is (number, what is fixed, the fixed value, what the window says,
    whether it holds, whether it must hold); `failed` holds the rows that must and do not. `untimed`: a smoke, run
    without the lock — the frequencies are read and shown, not judged. `plan`: the select scheme's plan file, what
    its three rows are read against."""
    folder = pathlib.Path(folder)
    if mode == PLAN_MODE and plan is None:
        raise SystemExit(f"a {PLAN_MODE} window is read against its plan: --plan FILE")
    rows = []

    def row(what, fixed, read, ok, must=True):
        rows.append((len(rows) + 1, what, fixed, read, bool(ok), must))

    def show(value):
        return json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict)) else str(value)

    summary = json.load(open(folder / "summary_replay.json"))
    env, blocks = summary["environment"], summary["blocks"]
    runs = list(summary["runs"].values())
    run = runs[0] if runs else {}
    log_file, clock_file = folder.with_name(folder.name + ".log"), folder.with_name(folder.name + ".clock")
    log = log_file.read_text(errors="replace") if log_file.exists() else ""
    locked = log_clocks(log)
    samples = clock_samples(clock_file.read_text()) if clock_file.exists() else []
    co = env.get("co_run")
    life_env = env.get("lifecycle") or {}
    life = run.get("lifecycle") or {}
    frozen = env.get("frozen_input") or []
    model = env.get("model_dtypes") or {}
    parameters, buffers = model.get("parameters") or {}, model.get("buffers") or {}
    mode_read = co["mode"] if co else "serial"

    # ---- the board, the model, the input -------------------------------------------------------------------------
    gpu = env.get("gpu") or {}
    row("板子", "AGX Orin 64GB", f"{env.get('host')} / {env.get('device')}, {gpu.get('memory_gib', '—')} GiB",
        env.get("host") == BOARD["host"] and env.get("device") == BOARD["device"]
        and (gpu.get("memory_gib") or 0) >= BOARD["memory_gib_at_least"])
    row("GPU", f"{BOARD['sm_count']} SM, {BOARD['tpcs']} TPC",
        f"{gpu.get('sm_count', '—')} SM, {show(locked['tpcs']) or '—'} TPC",
        gpu.get("sm_count") == BOARD["sm_count"] and locked["tpcs"] == [BOARD["tpcs"]])
    row("模型与 checkpoint", f"Pi0.5, {CHECKPOINT}",
        f"{pathlib.PurePosixPath(env.get('checkpoint', '')).name}, 布局 {env.get('checkpoint_layout')}",
        pathlib.PurePosixPath(env.get("checkpoint", "")).name == CHECKPOINT and env.get("checkpoint_layout") == "vlash")
    row("模型代码", f"openpi {OPENPI_COMMIT[:7]}, 未改动", str(env.get("openpi_commit", "未记录")),
        env.get("openpi_commit") == OPENPI_COMMIT)

    def census(entries):
        return "; ".join(f"{SHORT.get(name, name)} {entry.get('tensors', '–')} 个张量 {entry.get('numel', '–')} 个元素"
                         for name, entry in entries.items()) or "—"

    def counted(entries):
        return {name: (entry.get("tensors"), entry.get("numel")) for name, entry in entries.items()}
    row("模型精度", "验收过的 BF16 配置, 保留原有 FP32 算子: " + PRECISION,
        f"参数 {census(parameters)}；buffer {census(buffers)}",
        counted(parameters) == PARAMETERS and counted(buffers) == BUFFERS)
    row("输入布局", f"contract, {POSITIONS} 个位置",
        f"{env.get('token_layout')}, {env.get('positions_computed')} 个位置被计算, {env.get('positions_live')} 个有效",
        env.get("token_layout") == LAYOUT and env.get("positions_computed") == POSITIONS == env.get("positions_live"))
    row("batch", "1", show([f.get("batch_size") for f in frozen]) or "未记录",
        len(frozen) == VERSIONS and all(f.get("batch_size") == 1 for f in frozen))
    job_equal = env.get("expert_job_equal_to_steps")
    row("Expert", f"每周期 {STEPS} 步去噪", f"每周期 {env.get('expert_steps')} 步, 去噪表 {env.get('schedule_steps')} 步",
        env.get("expert_steps") == STEPS == env.get("schedule_steps"))
    histogram = run.get("k_histogram")
    row("k", str(K), f"计划 {env.get('k')}, 实测 {show(histogram) if histogram is not None else '—'}",
        env.get("k") == K and histogram == {str(K): run.get("refreshes")})
    row("VLM 切分", "SigLIP + " + ",".join(str(n) for n in SPLIT),
        "SigLIP + " + ",".join(str(n) for n in env.get("block_layers", [])) + f"（{len(blocks)} 个子块）",
        env.get("block_layers") == SPLIT and blocks == ["siglip"] + [f"pg{i}" for i in range(len(SPLIT))])
    row("外部干扰", "不注入负载", env.get("interference") or "无", not env.get("interference"))

    # ---- the frequencies: where the window locked, at the replay's start and end, and through the window ---------
    at = env.get("clocks") or {}
    clusters = len(locked["cpu_khz"])

    def tool_reading(state, key, value):  # the tool's own sysfs reading, at the replay's start or at its end
        return (state or {}).get("cpu_khz") == [value] * clusters if key == "cpu_khz" else (state or {}).get(key) == value
    for what, key, value, scale in (("GPU 频率", "gpu_hz", CLOCKS["gpu_hz"], 1e6), ("CPU 频率", "cpu_khz", CLOCKS["cpu_khz"], 1e3),
                                    ("EMC 频率", "emc_hz", CLOCKS["emc_hz"], 1e6)):
        column = {"gpu_hz": 0, "cpu_khz": 1, "emc_hz": 2}[key]
        seen = [x for sample in samples if sample[column] is not None for x in as_list(sample[column])]
        ok = (all(cur == lo == hi == value for cur, lo, hi in locked[key])
              and tool_reading(at.get("at_start"), key, value) and tool_reading(at.get("at_end"), key, value)
              and all(x == value for x in seen) and (key != "gpu_hz" or len(seen) == len(samples)))
        read = (f"锁频时 {sorted({cur for cur, _, _ in locked[key]})}，上下限 {sorted({n for cur, lo, hi in locked[key] for n in (lo, hi)})}；"
                f"回放起 {show((at.get('at_start') or {}).get(key, '—'))} / 止 {show((at.get('at_end') or {}).get(key, '—'))}；"
                f"窗内采样 {len(seen)} 次" + (f"，值 {sorted(set(seen))}" if seen else "（这一项未采样）"))
        row(what, f"{value / scale:g} MHz", read + ("（烟测不锁频，不判）" if untimed else ""), ok if not untimed else True,
            must=not untimed)

    # ---- KV 双缓冲 and the same graph optimization ----------------------------------------------------------------
    row("KV", f"{VERSIONS} 个版本的双缓冲",
        f"{life_env.get('versions', '—')} 个版本" + (f"；{run.get('refreshes', '—')} 次刷新发布 {life.get('publishes', '—')} 次，"
        f"{life.get('readers_checked', '—')} 次读者校验错配 {life.get('version_mismatches', '—')} 次" if life else ""),
        life_env.get("versions") == VERSIONS and bool(life) and life.get("publishes") == run.get("refreshes")
        and life.get("version_mismatches") == 0)
    row("CUDA Graph", "各方案同等优化: 每个模式一张整任务图",
        f"{env.get('expert_job') or '未记录'}；整任务图与逐步图逐位{'相等' if job_equal else '不相等或未记录'}",
        env.get("expert_job") == JOB and job_equal is True and env.get("expert_steps_marked") is False)
    if mode in ("fixed", "return"):
        # the quota this window is read as: the set's own, or the one a sweep names for it
        wanted = f"VLM {vlm_tpcs} TPC / Expert {expert_tpcs(vlm_tpcs)} TPC"
        row("初始配额" if vlm_tpcs == QUOTA[0] else "配额", wanted,
            f"VLM {(co or {}).get('vlm_tpcs')} TPC / Expert {(co or {}).get('expert_tpcs')} TPC",
            bool(co) and co.get("vlm_tpcs") == vlm_tpcs and co.get("expert_tpcs") == expert_tpcs(vlm_tpcs))
    elif mode == PLAN_MODE:
        wanted = plan_of(plan)
        got = [{key: e.get(key) for key in PLAN_COLUMNS} for e in ((co or {}).get("plan") or [])]
        row("计划", f"{pathlib.Path(plan).name}: " + " ".join(f"{b}/{x}" for b, x in zip([e["block"] for e in wanted], plan_label(wanted))),
            "回放记录: " + (" ".join(f"{b}/{x}" for b, x in zip([e["block"] for e in got], plan_label(got))) if got else "未记录"),
            bool(got) and got == wanted)
    else:
        row("初始配额", f"VLM {QUOTA[0]} TPC / Expert {QUOTA[1]} TPC", "这一模式不分区", True, must=False)
    row("执行方式", mode, mode_read, mode_read == mode)
    row("初始测量周期", f"{period_ms:g} ms", show([r.get("period_ms") for r in runs]),
        len(runs) == 1 and runs[0].get("period_ms") == period_ms)
    work = run.get("work_per_refresh") or {}

    def span(mark):
        d = work.get(mark) or {}
        return f"{d['min']:g}–{d['max']:g}" if "min" in d else "—"
    row("一次刷新的工作量", f"{WORK['layers']} 层, {WORK['expert_jobs']} 次 Expert 任务, {WORK['denoise_steps']} 步",
        f"层数 {span('layers')}，Expert 任务 {span('expert_jobs')}，去噪步 {span('denoise_steps')}，"
        f"丢弃的层数 {work.get('discarded_layers', '—')}",
        all(work.get(mark, {}).get("min") == value == work.get(mark, {}).get("max")
            for mark, value in (("layers", WORK["layers"]), ("expert_jobs", WORK["expert_jobs"]),
                                ("denoise_steps", WORK["denoise_steps"])))
        and work.get("discarded_layers") == 0
        and run.get("layers_completed") == WORK["layers"] * run.get("refreshes", 0))

    # ---- the five checks of the startup -------------------------------------------------------------------------
    # every row here needs the tool's record of both versions: an empty one is not a pass
    row("查: VLM 实际 prefix shape", f"两侧都是 {POSITIONS}",
        show(env.get("prefix_positions")) + "；逐对象 " + show([f.get("prefix_positions") for f in frozen]),
        len(frozen) == VERSIONS and env.get("prefix_positions") == {"expert": POSITIONS, "vlm": POSITIONS}
        and all(f.get("prefix_positions") == POSITIONS for f in frozen))
    row("查: Expert 读取的 KV 长度", f"每一层都是 {POSITIONS}",
        show([f.get("kv_lengths") for f in frozen]),
        len(frozen) == VERSIONS and all(f.get("kv_lengths") == [POSITIONS] for f in frozen))
    row("查: Expert 注意力掩码", f"宽 {POSITIONS} + 动作 token 数, 查询长 = 动作 token 数",
        f"宽 {show([f.get('expert_mask_width') for f in frozen])}，查询长 {show([f.get('expert_mask_query') for f in frozen])}，"
        f"动作 token {env.get('action_horizon')}",
        len(frozen) == VERSIONS and all(f.get("expert_mask_width") == POSITIONS + env.get("action_horizon")
                                        and f.get("expert_mask_query") == env.get("action_horizon") for f in frozen))
    row("查: 实际运行的去噪步数", f"每个任务 {STEPS} 步，每个周期一个任务",
        f"每周期读者校验 {life.get('readers_checked', '—')} / {run.get('periods', '—')} 个周期，错配 {life.get('version_mismatches', '—')}；"
        f"每刷新去噪步 {span('denoise_steps')}",
        life.get("readers_checked") == run.get("periods") and life.get("version_mismatches") == 0 and job_equal is True
        and work.get("denoise_steps", {}).get("min") == WORK["denoise_steps"] == work.get("denoise_steps", {}).get("max"))
    if mode == PLAN_MODE:
        # a plan's window: every period as its sub-block's plan entry, and the witness of each quota the plan uses
        wanted = {e["block"]: e for e in plan_of(plan)}
        off, per_block, counted = [], {}, 0
        for name in sorted(folder.glob("periods_P*.csv")) + sorted(folder.glob("leadin_P*.csv")):
            for r in csv.DictReader(open(name)):
                names = r["blocks"].split("+") if r["blocks"] else []
                counted += name.name.startswith("periods_")
                if name.name.startswith("periods_"):
                    for block in names:
                        per_block[block] = per_block.get(block, 0) + 1
                for block in names:
                    e = wanted.get(block)
                    if e is None or (r.get("execution"), r.get("vlm_tpcs"), r.get("expert_tpcs")) != (
                            e["execution"], str(e["vlm_tpcs"]), str(e["expert_tpcs"])):
                        off.append(f"{name.name} #{r['period']}: {block} ran {r.get('execution')} "
                                   f"{r.get('vlm_tpcs')}/{r.get('expert_tpcs')}, the plan says {e}")
                if len({wanted.get(b, {}).get("execution") for b in names}) > 1:
                    off.append(f"{name.name} #{r['period']}: sub-blocks of different plan entries in one period: {names}")
                if names and r["restricted"] != ("0" if r.get("execution") == "serial" else "1") * len(names):
                    off.append(f"{name.name} #{r['period']}: restricted {r['restricted']} for a {r.get('execution')} period of {len(names)} sub-block(s)")
        seen = [min(per_block.values()), max(per_block.values())] if per_block else "—"
        row("查: 各周期按计划执行", "每个周期的执行与配额 = 它的子块在计划里的一行；串行周期 restricted 全 0，共跑周期全 1；每个子块每刷新一个周期",
            f"{counted} 个计费周期, 偏离 {len(off)} 个" + (f": {off[:2]}" if off else "") + f"；各子块的周期数 {seen}，刷新 {run.get('refreshes', '—')}",
            not off and counted > 0 and per_block and seen == [run.get("refreshes")] * 2 and set(per_block) == set(wanted))
        sides = ((co or {}).get("proof") or {}).get("sides") or {}
        bad = []
        for e in wanted.values():
            if e["execution"] != "co-run":
                continue
            q = e["vlm_tpcs"]
            one = sides.get(str(q))
            if not one:
                bad.append(f"q{q}: 无见证")
                continue
            vlm_sms, expert_sms = list(range(2 * q)), list(range(2 * q, 2 * BOARD["tpcs"]))
            for label, part in [("v0", one)] + [(f"v{k}", x) for k, x in (one.get("versions") or {}).items()]:
                if part["wrong"]:
                    bad.append(f"q{q} {label}: {part['wrong']}")
                if part["sms"].get("expert") != expert_sms:
                    bad.append(f"q{q} {label}: Expert 在 SM {part['sms'].get('expert')}")
                outside = [b for b in one["names"] if part["sms"].get(b) != vlm_sms]
                if outside:
                    bad.append(f"q{q} {label}: {outside} 不在 SM {vlm_sms}")
        quotas = sorted({e["vlm_tpcs"] for e in wanted.values() if e["execution"] == "co-run"})
        serial = [e["block"] for e in wanted.values() if e["execution"] == "serial"]
        if serial and "serial" not in sides:
            bad.append("串行子块: 无见证")
        text = []
        for q in quotas:
            one = sides.get(str(q))
            if one:
                expert = one["sms"].get("expert") or []
                text.append(f"q{q}: Expert 在 SM {expert[0] if expert else '–'}–{expert[-1] if expert else '–'}, "
                            f"{'+'.join(one['names'])} 在 SM {one['sms'].get(one['names'][0])}")
        if "serial" in sides:
            text.append(f"串行子块 {'+'.join(sides['serial']['names'])} 的图在 SM {sides['serial']['sms'].get(sides['serial']['names'][0])}")
        row("查: 分区的见证", "计划用到的每个配额 q：Expert 的图在 SM 2q–15，该配额子块的图在 SM 0–2q−1，两个版本都是",
            "；".join(text) or "未记录", not bad and all(str(q) in sides for q in quotas))
    foreign_file = folder.with_name(folder.name + ".foreign")
    foreign = len([x for x in foreign_file.read_text().splitlines() if x.strip()]) if foreign_file.exists() else 0
    row("他人进程的采样点（每 5 秒一个）", "0 最好；3 个及以上作废重跑", str(foreign), foreign == 0, must=False)
    return rows, [r for r in rows if not r[4] and r[5]]


def render(rows, failed, folder, mode, period_ms, vlm_tpcs=QUOTA[0], plan=None):
    quota = f", VLM {vlm_tpcs} TPC" if mode in ("fixed", "return") and vlm_tpcs != QUOTA[0] else ""
    quota = f", the plan {pathlib.Path(plan).name}" if mode == PLAN_MODE and plan else quota
    lines = [f"M3 fixed conditions — {folder.name} ({mode}, P = {period_ms:g} ms{quota}): "
             + ("PASS" if not failed else f"FAIL, {len(failed)} condition(s) not met")]
    for number, what, fixed, read, ok, must in rows:
        lines.append(f"  {'ok  ' if ok else ('FAIL' if must else 'note')} {number:02d} {what:26s} 固定: {fixed}  |  实测: {read}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    one = sub.add_parser("arguments")
    one.add_argument("mode", choices=(*MODES, PLAN_MODE))
    one.add_argument("--period", type=float, default=PERIOD)
    one.add_argument("--unlocked", action="store_true", help="a smoke: no --expect-clocks")
    one.add_argument("--plan", type=pathlib.Path, help="the select scheme's plan file (pi05/plan_selector.py's)")
    one.add_argument("--vlm-tpcs", type=int, default=QUOTA[0],
                     help="the VLM's TPCs under the partition (fixed, return): the initial quota by default")
    two = sub.add_parser("check")
    two.add_argument("folder", type=pathlib.Path)
    two.add_argument("mode", choices=(*MODES, PLAN_MODE))
    two.add_argument("--period", type=float, default=PERIOD)
    two.add_argument("--untimed", action="store_true", help="a smoke, run without the lock: frequencies shown, not judged")
    two.add_argument("--plan", type=pathlib.Path, help="the plan file the window is read against (select)")
    two.add_argument("--vlm-tpcs", type=int, default=QUOTA[0],
                     help="the quota the window is read as (fixed, return): the initial one by default")
    sub.add_parser("table")
    args = parser.parse_args()
    if args.command == "arguments":
        print(" ".join(arguments(args.mode, args.period, locked=not args.unlocked, vlm_tpcs=args.vlm_tpcs, plan=args.plan)))
    elif args.command == "table":
        print(table())
    else:
        rows, failed = check(args.folder, args.mode, args.period, untimed=args.untimed, vlm_tpcs=args.vlm_tpcs, plan=args.plan)
        print(render(rows, failed, args.folder, args.mode, args.period, args.vlm_tpcs, plan=args.plan))
        sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
