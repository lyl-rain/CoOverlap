#!/usr/bin/env python3
"""pi05/m3.py on fixture windows (tests/m3_fixture.py), without torch or a board: the options of each mode against
the replay tool's own parser; `check` on a window at the fixed conditions, on a smoke, and with every condition
broken one at a time — each break must fail its own row and no other; the command line's exit codes; and the batch's
replay_check.py on the same windows with the arguments the driver gives it.
Usage: test_m3.py [path to the M3 batch's replay_check.py] [path to the quota sweep's]
                                             (default results/20261213-m3-conditions/replay_check.py, results/20261213-m3-quota/replay_check.py)"""
import argparse
import hashlib
import ast
import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
import m3_fixture  # noqa: E402
m3 = m3_fixture.m3
CHECK = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "20261213-m3-conditions" / "replay_check.py"
# (sys.argv is replaced below by the tool's own command lines: both paths are read here, first)
QUOTA_CHECK_PATH = sys.argv[2] if len(sys.argv) > 2 else ROOT / "results" / "20261213-m3-quota" / "replay_check.py"
failures = []


def want(condition, message):
    print(("  ok   " if condition else "  FAIL ") + message)
    if not condition:
        failures.append(message)


def real_parser():
    """pi05/replay_run.py's parse_args, read out of its source (the module imports torch): with the constants it
    reads and blocks_run.py's add_split_options, which it calls"""
    def parts_of(path, keep):
        source = pathlib.Path(path).read_text()
        return source, [ast.get_source_segment(source, n) for n in ast.parse(source).body if keep(n)]
    source, parts = parts_of(ROOT / "pi05" / "replay_run.py", lambda n: (
        isinstance(n, ast.FunctionDef) and n.name in ("parse_args", "tick_losses", "loss_sequence")   # since Step 6.2
        or isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "CO_RUN" for t in n.targets)))
    _, layout = parts_of(ROOT / "pi05" / "layout.py", lambda n: (
        isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "LAYOUTS" for t in n.targets)))
    _, helpers = parts_of(ROOT / "pi05" / "blocks_run.py", lambda n: (
        isinstance(n, ast.FunctionDef) and n.name == "add_split_options"))
    sys.path.insert(0, str(ROOT / "pi05"))
    import online_policy                                 # the names --policy and --append read (Step 6.2 / 6.3)
    ns = {"argparse": argparse, "pathlib": pathlib, "hashlib": hashlib, "__doc__": ast.get_docstring(ast.parse(source)),
          "HERE": ROOT / "pi05", "POLICIES": online_policy.POLICIES, "APPENDABLE": online_policy.APPENDABLE,
          "PAUSES": online_policy.PAUSES}
    exec("\n\n".join(parts + layout + helpers), ns)
    return ns["parse_args"]


print("1. the options of each mode, through the replay tool's own parser")
parse = real_parser()
for mode in m3.MODES:
    for locked in (True, False):
        sys.argv = ["replay_run.py", "--checkpoint", "c", "--tokenizer", "t", "--openpi-src", "o", "--out", "x"] \
            + m3.arguments(mode, locked=locked)
        args = parse()
        want(args.co_run == mode and args.layout == "contract" and args.steps == 10 == args.num_steps
             and args.block_layers == ",".join(str(n) for n in m3.SPLIT) and args.period_ms == [180.0]
             and args.lifecycle and args.versions == 2
             and (args.vlm_tpcs == 2 if mode != "serial" else True)
             and args.expect_clocks == ([2201600, 1300500000, 3199000000] if locked else None),
             f"{mode}{' locked' if locked else ' unlocked'}: the parser takes the options and reads the fixed values")
sys.argv = ["replay_run.py", "--checkpoint", "c", "--tokenizer", "t", "--openpi-src", "o", "--out", "x"] \
    + m3.arguments("fixed")
want(parse().plan == [] and parse().mark_steps is False, "fixed: no plan (one sub-block a period, k = 8), no step marks")

print("2. a window at the fixed conditions, each mode")
with tempfile.TemporaryDirectory() as scratch:
    scratch = pathlib.Path(scratch)
    for mode in m3.MODES:
        folder = m3_fixture.write(scratch / f"m3-{mode}-P180", mode)
        rows, failed = m3.check(folder, mode)
        names = [r[1] for r in rows]
        want(not failed, f"{mode}: every condition holds ({len(rows)} rows)"
             + ("" if not failed else " — failed: " + ", ".join(f"{r[1]}: {r[3]}" for r in failed)))
        want(len(names) == len(set(names)), f"{mode}: the rows are named once each")
    print(m3.render(rows, failed, folder, "return", 180))
    rows, failed = m3.check(scratch / "m3-fixed-P180", "dual")
    want([r[1] for r in failed] == ["执行方式"], "a fixed window read as a dual one: the mode fails")
    smoke = m3_fixture.write(scratch / "smoke-f", "fixed", periods=16, lead_in=2, locked=False)
    _, failed = m3.check(smoke, "fixed", untimed=True)
    want(not failed, "a smoke (unlocked) passes with --untimed")
    _, failed = m3.check(smoke, "fixed")
    want([r[1] for r in failed] == ["GPU 频率", "CPU 频率", "EMC 频率"], "the same smoke read as a timed window: the three frequencies fail")

print("3. every condition broken, one at a time")
BROKEN = [
    ("another board", {"environment.host": "another-board"}, "板子"),
    ("8 SMs", {"environment.gpu.sm_count": 8}, "GPU"),
    ("another checkpoint", {"environment.checkpoint": "/x/another_checkpoint"}, "模型与 checkpoint"),
    ("another openpi", {"environment.openpi_commit": "0000000000000000000000000000000000000000"}, "模型代码"),
    ("a parameter more", {"environment.model_dtypes.parameters.float32.numel": m3_fixture.FP32[1] + 1}, "模型精度"),
    ("a tensor more in bf16", {"environment.model_dtypes.parameters.bfloat16.tensors": 691}, "模型精度"),
    ("a float16 parameter", {"environment.model_dtypes.parameters.float16": {"tensors": 1, "numel": 32}}, "模型精度"),
    ("a buffer of another size", {"environment.model_dtypes.buffers.int64.numel": 512}, "模型精度"),
    ("no census", {"environment.model_dtypes": {}}, "模型精度"),
    ("the openpi layout", {"environment.token_layout": "openpi", "environment.positions_computed": 968}, "输入布局"),
    ("a batch of two", {"environment.frozen_input.0.batch_size": 2}, "batch"),
    ("8 denoise steps a period", {"environment.expert_steps": 8}, "Expert"),
    ("k = 4", {"environment.k": 4}, "k"),
    ("another split", {"environment.block_layers": [4, 4, 4, 4, 2]}, "VLM 切分"),
    ("a load", {"environment.interference": "mem: 1 process copying"}, "外部干扰"),
    ("P = 185", {"runs.P=180.period_ms": 185.0}, "初始测量周期"),
    ("one version", {"environment.lifecycle.versions": 1}, "KV"),
    ("no publish", {"runs.P=180.lifecycle.publishes": 7}, "KV"),
    ("a reader mismatch", {"runs.P=180.lifecycle.version_mismatches": 1}, ["KV", "查: 实际运行的去噪步数"]),
    ("the step graphs", {"environment.expert_job": "the serial mode's step graphs, an event behind each (--mark-steps: "
                                                   "untimed smokes only)"}, "CUDA Graph"),
    ("the job graph not checked", {"environment.expert_job_equal_to_steps": False}, ["CUDA Graph", "查: 实际运行的去噪步数"]),
    ("step marks in a timed window", {"environment.expert_steps_marked": True}, "CUDA Graph"),
    ("VLM 4 TPCs", {"environment.co_run.vlm_tpcs": 4, "environment.co_run.expert_tpcs": 4}, "初始配额"),
    ("16 layers a refresh", {"runs.P=180.work_per_refresh.layers": m3_fixture.d(16), "runs.P=180.layers_completed": 16 * 250},
     "一次刷新的工作量"),
    ("a discarded pass", {"runs.P=180.work_per_refresh.discarded_layers": 36}, "一次刷新的工作量"),
    ("70 denoise steps a refresh", {"runs.P=180.work_per_refresh.denoise_steps.min": 70},
     ["一次刷新的工作量", "查: 实际运行的去噪步数"]),
    ("a reader not checked", {"runs.P=180.lifecycle.readers_checked": 100}, "查: 实际运行的去噪步数"),
    ("the VLM's prefix is 968", {"environment.prefix_positions.vlm": 968, "environment.frozen_input.1.prefix_positions": 968},
     "查: VLM 实际 prefix shape"),
    ("a KV layer of 560", {"environment.frozen_input.1.kv_lengths": [560, 561]}, "查: Expert 读取的 KV 长度"),
    ("a mask of another width", {"environment.frozen_input.1.expert_mask_width": 600}, "查: Expert 注意力掩码"),
    ("a query of another length", {"environment.frozen_input.0.expert_mask_query": 10}, "查: Expert 注意力掩码"),
    ("a summary without the startup checks' record", {"environment.gpu": None, "environment.frozen_input": None,
                                                       "environment.model_dtypes": None},
     ["板子", "GPU", "模型精度", "batch", "查: VLM 实际 prefix shape", "查: Expert 读取的 KV 长度", "查: Expert 注意力掩码"]),
]
CLOCK_ROWS = {"gpu_hz": "GPU 频率", "cpu_khz": "CPU 频率", "emc_hz": "EMC 频率"}
with tempfile.TemporaryDirectory() as scratch:
    scratch = pathlib.Path(scratch)
    for name, change, expected in BROKEN:
        folder = m3_fixture.write(scratch / "broken", "fixed", periods=64, change=change)
        _, failed = m3.check(folder, "fixed")
        got = [r[1] for r in failed]
        expected = [expected] if isinstance(expected, str) else expected
        want(got == expected, f"{name}: fails {got}" + ("" if got == expected else f", not {expected}"))
    for where, off in (("log", "cpu_khz"), ("log", "gpu_hz"), ("log", "emc_hz"), ("start", "gpu_hz"), ("end", "cpu_khz"),
                       ("sample", "emc_hz"), ("sample", "cpu_khz"), ("sample", "gpu_hz")):
        folder = m3_fixture.write(scratch / "clock", "serial", periods=64, clocks=(where, off))
        _, failed = m3.check(folder, "serial")
        want([r[1] for r in failed] == [CLOCK_ROWS[off]], f"{off} off in the {where}: fails {[r[1] for r in failed]}, "
             f"reads: {failed[0][3] if failed else '—'}")
    folder = m3_fixture.write(scratch / "foreign", "fixed", periods=64, foreign=2)
    rows, failed = m3.check(folder, "fixed")
    want(not failed and [r for r in rows if r[1].startswith("他人进程")][0][3] == "2", "two foreign samples: noted, the window passes")
    rows, failed = m3.check(folder, "fixed", period_ms=185)
    want([r[1] for r in failed] == ["初始测量周期"], "read as a P = 185 window: the period fails")

print("4. the command line")
with tempfile.TemporaryDirectory() as scratch:
    scratch = pathlib.Path(scratch)
    good = m3_fixture.write(scratch / "m3-fixed-P180", "fixed", periods=64)
    bad = m3_fixture.write(scratch / "m3-dual-P180", "dual", periods=64, change={"environment.expert_steps": 8})
    tool = [sys.executable, str(ROOT / "pi05" / "m3.py")]
    run = subprocess.run(tool + ["check", str(good), "fixed"], capture_output=True, text=True)
    want(run.returncode == 0 and "PASS" in run.stdout, "check of a window at the conditions: exit 0, PASS")
    run = subprocess.run(tool + ["check", str(bad), "dual"], capture_output=True, text=True)
    want(run.returncode == 1 and "FAIL, 1 condition(s) not met" in run.stdout
         and re.search(r"(?m)^  FAIL \d+ Expert ", run.stdout),
         "check of a window with 8 denoise steps: exit 1, the row named")
    run = subprocess.run(tool + ["arguments", "return"], capture_output=True, text=True)
    want(run.stdout.split() == m3.arguments("return"), "arguments return: the options, one line")
    run = subprocess.run(tool + ["table"], capture_output=True, text=True)
    want(run.stdout.count("\n") == len(m3.conditions()) and "1300.5 MHz" in run.stdout, "table: the set as text")

print("5. a real log and a real .clock of an earlier batch (the lifecycle batch's fixed window)")
old = ROOT / "results" / "20261212-lifecycle" / "lv-fixed-P180"
if (old.with_name(old.name + ".log")).exists():
    locked = m3.log_clocks(old.with_name(old.name + ".log").read_text(errors="replace"))
    want(locked == {"cpu_khz": [(2201600, 2201600, 2201600)] * 3, "gpu_hz": [(1300500000,) * 3],
                    "emc_hz": [(3199000000,) * 3], "tpcs": [8]},
         f"the lock's lines as pinned, the restore's apart: {locked}")
    samples = m3.clock_samples(old.with_name(old.name + ".clock").read_text())
    want(len(samples) > 10 and {s[0] for s in samples} == {1300500000} and {s[1] for s in samples} == {None},
         f"{len(samples)} samples of the old sampler (GPU only) parse: CPU and EMC read as not sampled")
    try:
        _, failed = m3.check(old, "fixed")
        got = [r[1] for r in failed]
        want("模型精度" in got and "batch" in got, "a window of the tool before the startup checks: read without an "
             f"exception, the rows that need them fail ({len(got)})")
    except Exception as error:  # noqa: BLE001
        want(False, f"a window of an older tool makes check raise: {error!r}")

print(f"6. the batch's replay_check.py on the same windows ({CHECK})")
EXPERT = {"serial": "125,150", "dual": "120,200", "fixed": "155,195", "return": "155,195"}
READY = {"serial": "", "dual": "1418,1437", "fixed": "1413,1431", "return": ""}
if CHECK.exists():
    with tempfile.TemporaryDirectory() as scratch:
        scratch = pathlib.Path(scratch)
        for mode in m3.MODES:
            folder = m3_fixture.write(scratch / f"m3-{mode}-P180", mode)
            run = subprocess.run([sys.executable, str(CHECK), str(folder), "250", "no", mode, "1", "clean", EXPERT[mode],
                                  READY[mode], ""], capture_output=True, text=True)
            want(run.returncode == 0, f"{mode}: accepted with the driver's arguments"
                 + ("" if run.returncode == 0 else " — " + run.stdout.strip()[-400:]))
        run = subprocess.run([sys.executable, str(CHECK), str(scratch / "m3-fixed-P180"), "250", "no", "dual", "1", "clean",
                              "120,200", "", ""], capture_output=True, text=True)
        want(run.returncode == 1 and "co-run" in run.stdout, "a fixed window read as a dual one: refused")
        folder = m3_fixture.write(scratch / "off", "fixed", change={"runs.P=180.ready_wall_ms": m3_fixture.d(1440.0)})
        run = subprocess.run([sys.executable, str(CHECK), str(folder), "250", "no", "fixed", "1", "clean", "155,195",
                              READY["fixed"], ""], capture_output=True, text=True)
        want(run.returncode == 1 and "outside" in run.stdout, "a ready median outside the batch's range: refused")
else:
    print(f"  (not there: {CHECK}; this part runs from the tree that holds the batch)")

print("7. a window of the quota sweep at another VLM quota (results/20261213-m3-quota): the same set, the quota named")
SWEEP = {1: (2000, "", "140,180"), 3: (2000, "", "160,184"), 4: (64, "late", "177,199"),
         5: (64, "late", "210,236"), 6: (64, "late", "280,306"), 7: (64, "late", "470,760")}
for quota in (1, 3, 7):
    sys.argv = ["replay_run.py", "--checkpoint", "c", "--tokenizer", "t", "--openpi-src", "o", "--out", "x"] \
        + m3.arguments("fixed", vlm_tpcs=quota)
    want(parse().vlm_tpcs == quota and parse().co_run == "fixed", f"fixed at VLM {quota} TPCs: the parser reads the quota")
for mode, quota in (("fixed", 0), ("fixed", 8), ("dual", 3), ("serial", 3)):
    try:
        m3.arguments(mode, vlm_tpcs=quota)
        want(False, f"{mode} with vlm_tpcs {quota}: refused")
    except SystemExit:
        want(True, f"{mode} with vlm_tpcs {quota}: refused")
want("--vlm-tpcs" not in m3.arguments("dual") and m3.arguments("fixed").count("--vlm-tpcs") == 1,
     "only the partitioned schemes name a quota")
with tempfile.TemporaryDirectory() as scratch:
    scratch = pathlib.Path(scratch)
    other = m3_fixture.write(scratch / "q3-fixed-P180", "fixed", vlm_tpcs=3)
    rows, failed = m3.check(other, "fixed", vlm_tpcs=3)
    want(not failed and len(rows) == 25 and [r for r in rows if r[1] == "配额"][0][2] == "VLM 3 TPC / Expert 5 TPC",
         f"a VLM 3 TPC window read as such: every condition holds ({len(rows)} rows)"
         + ("" if not failed else " — failed: " + ", ".join(f"{r[1]}: {r[3]}" for r in failed)))
    _, failed = m3.check(other, "fixed")
    want([r[1] for r in failed] == ["初始配额"], "the same window read as the initial quota: the quota fails")
    initial = m3_fixture.write(scratch / "m3-fixed-P180", "fixed", periods=64)
    _, failed = m3.check(initial, "fixed", vlm_tpcs=3)
    want([r[1] for r in failed] == ["配额"], "the initial quota's window read as VLM 3 TPCs: the quota fails")
    tool = [sys.executable, str(ROOT / "pi05" / "m3.py")]
    run = subprocess.run(tool + ["check", str(other), "fixed", "--vlm-tpcs", "3"], capture_output=True, text=True)
    want(run.returncode == 0 and "VLM 3 TPC): PASS" in run.stdout, "the command line names the quota: exit 0, PASS")
    run = subprocess.run(tool + ["arguments", "fixed", "--vlm-tpcs", "7"], capture_output=True, text=True)
    want(run.stdout.split() == m3.arguments("fixed", vlm_tpcs=7), "arguments fixed --vlm-tpcs 7: the options, one line")
QUOTA_CHECK = pathlib.Path(QUOTA_CHECK_PATH)
if QUOTA_CHECK.exists():
    with tempfile.TemporaryDirectory() as scratch:
        scratch = pathlib.Path(scratch)
        for quota, (periods, flag, expert) in SWEEP.items():
            folder = m3_fixture.write(scratch / f"q{quota}-fixed-P180", "fixed", periods=periods, vlm_tpcs=quota)
            command = [sys.executable, str(QUOTA_CHECK), str(folder), str(periods // m3.K), "no", "fixed", "1", "clean", expert, ""]
            run = subprocess.run(command + [flag, str(quota)], capture_output=True, text=True)
            want(run.returncode == 0, f"VLM {quota} TPCs: the sweep's check accepts the window with its quota"
                 + ("" if run.returncode == 0 else " — " + run.stdout.strip()[-300:]))
            run = subprocess.run(command + [flag, ""], capture_output=True, text=True)
            want(run.returncode == 1 and "the window is read as VLM 2" in run.stdout,
                 f"VLM {quota} TPCs: read as the initial quota, refused")
            run = subprocess.run(command + ["", str(quota)], capture_output=True, text=True)
            want(run.returncode == (1 if flag else 0) and ("refresh timeout" in run.stdout if flag else True),
                 f"VLM {quota} TPCs: without `late` " + ("the timeouts are a fault" if flag else "nothing changes"))
else:
    print(f"  (not there: {QUOTA_CHECK}; this part runs from the tree that holds the batch)")

print("all checks passed" if not failures else f"{len(failures)} FAILED:\n  " + "\n  ".join(failures))
sys.exit(1 if failures else 0)
