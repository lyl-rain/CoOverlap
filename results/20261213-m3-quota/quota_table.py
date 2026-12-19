#!/usr/bin/env python3
"""The closing table of the quota sweep (2026-12-13, results/20261213-m3-quota): the fixed scheme with one sub-block
a period at every VLM quota but the initial one, P = 180 ms. Every window is read again here through pi05/m3.py's
check with its quota; a window that is missing or does not pass makes the exit code 1. The serial control and the
initial quota's fixed window are the M3 batch's (results/20261213-m3-conditions) when they are beside this batch.

Usage: quota_table.py <batch folder>        (frozen with the batch: code/quota_table.py beside code/pi05/m3.py)"""
import csv
import json
import pathlib
import statistics
import sys
import unicodedata

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "pi05" if (HERE / "pi05" / "m3.py").exists() else HERE.parents[1] / "pi05"))
import m3  # noqa: E402

QUOTAS = (1, 3, 4, 5, 6, 7)
KINDS = (("SigLIP", ("siglip",)), ("3 层", ("pg0", "pg2", "pg4", "pg6")), ("2 层", ("pg1", "pg3", "pg5")))


def shown(text):
    """a terminal's columns: a wide (East Asian) character takes two"""
    return sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in text)


def pad(text, width):
    return text + " " * max(0, width - shown(text))


def rpad(text, width):
    return " " * max(0, width - shown(text)) + text


def window(path):
    """a window's figures: per kind of period the Expert job and the sub-block by CUDA events, the period's response
    by the host's clock (the tool's main mark) and its violations; the refresh's ready two ways"""
    summary = json.load(open(path / "summary_replay.json"))
    run = list(summary["runs"].values())[0]
    rows = list(csv.DictReader(open(next(path.glob("periods_P*.csv")))))
    out = {"periods": len(rows), "violations": sum(r["on_time"] != "True" for r in rows),
           "refreshes": run["refreshes"], "ready": run["ready_wall_ms"]["median"], "kinds": {}}
    life = run.get("lifecycle") or {}
    out["publish"], out["timeouts"] = life.get("refresh_t_publish_ms", {}).get("median"), life.get("refresh_timeouts")
    out["quota"] = (summary["environment"].get("co_run") or {}).get("vlm_tpcs")
    for kind, blocks in KINDS:
        part = [r for r in rows if r["block"] in blocks]
        median = lambda mark: statistics.median(float(r[mark]) for r in part)  # noqa: E731
        out["kinds"][kind] = {"expert": median("expert_ms"), "expert_max": max(float(r["expert_ms"]) for r in part),
                              "vlm": median("vlm_ms"), "response": median("period_response_wall_ms"),
                              "violations": sum(r["on_time"] != "True" for r in part)}
    return out


def triple(one, key, digits=1, sign=False):
    """a figure per kind of period on one line: SigLIP / 3 层 / 2 层"""
    style = f"{{:+.{digits}f}}" if sign else f"{{:.{digits}f}}"
    return " / ".join(style.format(one["kinds"][kind][key]) for kind, _ in KINDS)


def main(folder):
    folder = pathlib.Path(folder)
    problems, reads = [], {}
    for quota in QUOTAS:
        path = folder / f"q{quota}-fixed-P180"
        if not (path / "summary_replay.json").exists():
            problems.append(f"q{quota}-fixed-P180: not measured")
            continue
        _, failed = m3.check(path, "fixed", vlm_tpcs=quota)
        problems += [f"q{quota}-fixed-P180: {r[1]} — {r[3]}" for r in failed]
        foreign = path.with_name(path.name + ".foreign")
        if foreign.exists() and len([x for x in foreign.read_text().splitlines() if x.strip()]) >= 3:
            problems.append(f"q{quota}-fixed-P180: another account's process in three or more samples")
        reads[quota] = window(path)
        if reads[quota]["quota"] != quota:
            problems.append(f"q{quota}-fixed-P180: the summary says VLM {reads[quota]['quota']} TPCs")
    control = folder.parent / "20261213-m3-conditions"
    serial = window(control / "m3-serial-P180") if (control / "m3-serial-P180" / "summary_replay.json").exists() else None
    initial = window(control / "m3-fixed-P180") if (control / "m3-fixed-P180" / "summary_replay.json").exists() else None
    lines = ["M3 — the quota sweep: the fixed scheme with one sub-block a period at every VLM quota but the initial one "
             "(2026-12-13, P = 180 ms)"]
    if reads:
        env = json.load(open(folder / f"q{next(iter(reads))}-fixed-P180" / "summary_replay.json"))["environment"]
        lines.append(f"board {env.get('host')} / {env.get('device')} ({env.get('gpu', {}).get('memory_gib')} GiB, "
                     f"{env.get('gpu', {}).get('sm_count')} SM); checkpoint "
                     f"{pathlib.PurePosixPath(env.get('checkpoint', '')).name} (layout {env.get('checkpoint_layout')}); "
                     f"openpi {env.get('openpi_commit', '')[:7]}; torch {env.get('torch')}; python {env.get('python')}")
    lines += ["", "每个周期：Expert 任务（10 步，一张图）与一个子块在两条流上并行；k = 8，SigLIP + 3,2,3,2,3,2,3 层；"
              "KV 双缓冲；时钟锁定；不注入负载。每类的数字是该类周期的中位数。",
              "", pad("周期", 34) + "".join(rpad(h, 36) for h in ("VLM 1 TPC", "VLM 3 TPC", "VLM 4 TPC", "VLM 5 TPC", "VLM 6 TPC", "VLM 7 TPC"))]

    def row(label, cell, width=36):
        lines.append(pad(label, 34) + "".join(rpad(cell(q), width) if q in reads else rpad("—", width) for q in QUOTAS))

    row("Expert 的 TPC", lambda q: str(8 - q))
    row("计数周期", lambda q: f"{reads[q]['periods']}（{reads[q]['refreshes']} 次刷新）")
    row("Expert 任务, ms（事件）", lambda q: triple(reads[q], "expert"))
    row("  其中最大", lambda q: " / ".join(f"{reads[q]['kinds'][k]['expert_max']:.1f}" for k, _ in KINDS))
    row("子块自身, ms（事件）", lambda q: triple(reads[q], "vlm"))
    row("周期响应, ms（壁钟，主标记）", lambda q: triple(reads[q], "response"))
    row("超期的周期", lambda q: triple(reads[q], "violations", digits=0) + f"（共 {reads[q]['violations']}）")
    lines += ["", pad("刷新", 34) + "".join(rpad(h, 36) for h in ("VLM 1 TPC", "VLM 3 TPC", "VLM 4 TPC", "VLM 5 TPC", "VLM 6 TPC", "VLM 7 TPC"))]
    row("ready, ms（周期结束，壁钟）", lambda q: f"{reads[q]['ready']:.2f}")
    row("§7.2 ready, ms（t_publish）", lambda q: f"{reads[q]['publish']:.2f}")
    row("迟到的刷新", lambda q: f"{reads[q]['timeouts']} / {reads[q]['refreshes']}")
    if serial:
        lines += ["", f"串行对照 = M3 步骤 1 的 m3-serial-P180（ready {serial['ready']:.2f} ms，§7.2 {serial['publish']:.2f} ms；"
                  f"周期响应 {triple(serial, 'response', digits=2)} ms）"]
        row("ready 相对串行", lambda q: f"{100 * (reads[q]['ready'] / serial['ready'] - 1):+.2f} %")
        row("§7.2 ready 相对串行", lambda q: f"{100 * (reads[q]['publish'] / serial['publish'] - 1):+.2f} %")
        row("G = 串行 − 共执行, ms（壁钟）", lambda q: triple(
            {**reads[q], "kinds": {k: {**v, "g": serial["kinds"][k]["response"] - v["response"]} for k, v in reads[q]["kinds"].items()}},
            "g", digits=2, sign=True))
    if initial:
        lines += ["", f"初始配额的对照 = m3-fixed-P180（VLM 2 / Expert 6 TPC：ready {initial['ready']:.2f} ms，§7.2 "
                  f"{initial['publish']:.2f} ms；Expert 任务 {triple(initial, 'expert')} ms，子块 {triple(initial, 'vlm')} ms，"
                  f"周期响应 {triple(initial, 'response')} ms，超期 {initial['violations']}）"]
    lines += ["", "Expert 任务 / 子块自身：CUDA event，周期内两块各自的时间；周期响应：主机的单调时钟，计划释放 → 两块都完成的通知；"
              "ready：一次刷新从释放到最后一个子块所在周期结束的通知；§7.2 ready：释放 → 新版本发布（最后一个子块的完成被观察到）。"
              "VLM 4–7 TPC 的窗口是短窗：Expert 任务比周期长，每次刷新都迟到，这是它们的结论。"]
    print("\n".join(lines))
    if problems:
        print("\nNOT AS THE BATCH MEASURES:\n" + "\n".join(problems), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
