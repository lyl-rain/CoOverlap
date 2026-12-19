#!/usr/bin/env python3
"""The closing table of the M3 batch (2026-12-13): the fixed conditions, the five checks of the startup as each
control window read back, and the figures of the windows. Every window is read again here through pi05/m3.py's
check; a window that is missing or does not pass makes the exit code 1.

Usage: m3_table.py <batch folder>        (frozen with the batch: code/m3_table.py beside code/pi05/m3.py)"""
import json
import pathlib
import sys
import unicodedata

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "pi05" if (HERE / "pi05" / "m3.py").exists() else HERE.parents[1] / "pi05"))
import m3  # noqa: E402

MODES = ("serial", "dual", "fixed", "return")
CHECKS = ("VLM 实际 prefix shape", "Expert 读取的 KV 长度", "实际运行的去噪步数", "每次刷新完成的层数", "实际 GPU / CPU / EMC 频率")
# where the batches before put the refresh ready's median at 180 ms on this split and plan, without the life
# cycle (results/20261210-replay-2budget and 20261210-replay-corun); None: not measured before
BEFORE = {"serial": 1427.8, "dual": 1427.3, "fixed": 1421.9, "return": None}
NOTE = {"serial": "十张逐步图时的数；本批串行是一张整任务图", "dual": "d1-P180", "fixed": "c1-P180", "return": "k = 8 上没测过"}
WIDTH = 54


def mhz(hz):
    return f"{hz / 1e6:g}"


def shown(text):
    """a terminal's columns: a wide (East Asian) character takes two"""
    return sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in text)


def pad(text, width):
    return text + " " * max(0, width - shown(text))


def rpad(text, width):
    return " " * max(0, width - shown(text)) + text


def five(path, env, run):
    """the five checks of the startup, one short value each, as the window recorded them"""
    frozen = env.get("frozen_input") or []
    work = run.get("work_per_refresh") or {}
    clock_file = path.with_name(path.name + ".clock")
    samples = m3.clock_samples(clock_file.read_text()) if clock_file.exists() else []
    seen = [sorted({tuple(s[column]) if isinstance(s[column], list) else s[column]
                    for s in samples if s[column] is not None}) for column in (0, 1, 2)]
    at = (env.get("clocks") or {}).get("at_start") or {}
    both = len(frozen) == m3.VERSIONS
    same = lambda mark, value: both and all(f.get(mark) == value for f in frozen)  # noqa: E731
    cpus = at.get("cpu_khz") or []
    cpu = f"{cpus[0] / 1000:g}" if cpus and len(set(cpus)) == 1 else "/".join(f"{x / 1000:g}" for x in cpus)
    return [
        f"{env.get('prefix_positions', {}).get('vlm')} / {env.get('prefix_positions', {}).get('expert')}"
        f"（VLM / Expert{'，两版本一致' if same('prefix_positions', m3.POSITIONS) else '，两版本不一致'}）",
        f"{frozen[0].get('kv_lengths', ['–'])[0]}（每层，两版本一致）" if same("kv_lengths", [m3.POSITIONS]) else "—",
        f"{env.get('expert_steps')} 步 / 周期 = {work.get('denoise_steps', {}).get('min', '–')}–"
        f"{work.get('denoise_steps', {}).get('max', '–')} 步 / 刷新",
        f"{work.get('layers', {}).get('min', '–')}–{work.get('layers', {}).get('max', '–')} 层 / 刷新 × {run.get('refreshes')}，"
        f"丢弃 {work.get('discarded_layers', '–')}",
        f"{mhz(at.get('gpu_hz') or 0)} / {cpu} / {mhz(at.get('emc_hz') or 0)} MHz，窗内 {len(samples)} 次采样"
        + ("一致" if samples and all(len(x) == 1 for x in seen) else "不一致"),
    ]


def main(folder):
    folder = pathlib.Path(folder)
    problems, reads = [], {}
    for mode in MODES:
        path = folder / f"m3-{mode}-P180"
        if not (path / "summary_replay.json").exists():
            problems.append(f"m3-{mode}-P180: not measured")
            continue
        rows, failed = m3.check(path, mode)
        reads[mode] = (failed, json.load(open(path / "summary_replay.json")))
        problems += [f"m3-{mode}-P180: {r[1]} — {r[3]}" for r in failed]
        foreign = path.with_name(path.name + ".foreign")
        if foreign.exists() and len([x for x in foreign.read_text().splitlines() if x.strip()]) >= 3:
            problems.append(f"m3-{mode}-P180: another account's process in three or more samples")
    lines = ["M3 step 1 — the fixed conditions, and one control window per scheme under them (2026-12-13)"]
    if reads:
        env = next(iter(reads.values()))[1]["environment"]
        lines.append(f"board {env.get('host')} / {env.get('device')} ({env.get('gpu', {}).get('memory_gib')} GiB, "
                     f"{env.get('gpu', {}).get('sm_count')} SM); checkpoint "
                     f"{pathlib.PurePosixPath(env.get('checkpoint', '')).name} (layout {env.get('checkpoint_layout')}); "
                     f"openpi {env.get('openpi_commit', '')[:7]}; torch {env.get('torch')}; python {env.get('python')}")
    lines += ["", "固定条件 (pi05/m3.py)", m3.table()]
    head = 36
    lines += ["", pad("每个窗口读回来的五项特别检查", head) + "".join(rpad(mode, WIDTH) for mode in MODES)]
    for index, check in enumerate(CHECKS):
        cells = []
        for mode in MODES:
            if mode not in reads:
                cells.append(rpad("—", WIDTH))
                continue
            summary = reads[mode][1]
            run = list(summary["runs"].values())[0]
            cells.append(rpad(five(folder / f"m3-{mode}-P180", summary["environment"], run)[index], WIDTH))
        lines.append(pad("  " + check, head) + "".join(cells))
    lines.append(pad("  m3.py check（25 行）", head) + "".join(
        rpad("PASS" if not reads[mode][0] else "FAIL", WIDTH) if mode in reads else rpad("—", WIDTH) for mode in MODES))
    lines += ["", "对照窗口的数字 (P = 180 ms, 2000 个计数周期，8 个周期的引入段)",
              "  scheme    ready median   t_publish median   Expert job   violations   publishes / mismatches   ready，此前的窗口"]
    for mode in MODES:
        if mode not in reads:
            lines.append(f"  {mode:8s}  —")
            continue
        run = list(reads[mode][1]["runs"].values())[0]
        life = run.get("lifecycle") or {}
        publish = life.get("refresh_t_publish_ms", {}).get("median")
        ready = run["ready_wall_ms"]["median"]
        before = BEFORE[mode]
        lines.append(f"  {mode:8s}  {ready:>12.1f}   {publish:>16.2f}   {run['expert_ms']['median']:>10.1f}   "
                     f"{run['period_violations']:>10d}   {life.get('publishes', '–')} / {life.get('version_mismatches', '–')}   "
                     + (f"{before:.1f}（{NOTE[mode]}）{ready - before:+.1f}" if before else NOTE[mode]))
    lines += ["", "ready median: release → 主机收到该刷新最后一个子块完成通知（工具的主标记口径 period_response_wall_ms）；"
              "t_publish median: release → 新版本发布（§7.2 的读法，VLM 的结束被观察到）；都在主机时钟上。"]
    print("\n".join(lines))
    if problems:
        print("\nNOT AS THE BATCH MEASURES:\n" + "\n".join(problems), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
