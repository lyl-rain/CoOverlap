#!/usr/bin/env python3
"""Step 6.5's tables under amendment A1 (results/20261217-step65-random): on_table.py's tables and differences, with the
two windows the frozen check refused on row 23 alone read from their kept attempts — and every kept attempt of the
batch on record.

    python3 -B on_table_a1.py [the batch folder]      (default: this script's folder)
        -> on_table_a1.txt, on_results_a1.csv, attempts_a1.csv

A1 (on_a1.py): row 23's third clause — the summary's layers_completed == 18 × the completed refreshes + the layers the
unfinished refreshes advanced. The frozen check, PINS.md5 and code/ are not touched. A window the frozen check passed
is read as on_table.py reads it. A window it did not pass is read from its first kept attempt that (a) passes the
frozen check with A1 and (b) was not voided by the driver's rule on other accounts' processes (three samples of 5 s):
the driver's own order — the first attempt that holds. The later attempts that also hold are listed as replicates, with
their figures, so the spread between two runs of one window can be seen; the attempts that do not hold are listed with
the rows that refuse them. The two readings are both reported: as frozen, and under A1.

The check reads a window's side files by name (<name>.log, .clock, .foreign — m3.py): a kept attempt's are named
<name>.log.attemptN …, so each attempt is read through a symlink farm in a temporary directory; nothing in the batch
folder is written but the three files above.
"""
import csv
import os
import pathlib
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import on                   # noqa: E402
import on_a1                # noqa: E402
import on_table             # noqa: E402

FOREIGN_VOID = 3            # the driver's rule: three or more samples of another account's process void a window
SIDE = ("log", "clock", "foreign")


def farm(target, folder, name, side):
    """<name> -> folder, and <name>.<kind> -> the window's side files, in `target` (made)."""
    target.mkdir(parents=True, exist_ok=True)
    os.symlink(folder, target / name)
    for kind, path in zip(SIDE, side):
        if path is not None and path.exists():
            os.symlink(path, target / f"{name}.{kind}")


def side_of(base, name, attempt=None):
    """The window's log, clock and foreign-sample files: its own, or a kept attempt's."""
    return tuple(base / (f"{name}.{kind}.attempt{attempt}" if attempt is not None else f"{name}.{kind}") for kind in SIDE)


def attempts_of(base, name):
    """The kept attempts of a window, in order: [(n, folder)]."""
    out, n = [], 1
    while (base / f"{name}.attempt{n}").is_dir():
        out.append((n, base / f"{name}.attempt{n}"))
        n += 1
    return out


def samples(path):
    return len([line for line in path.read_text(errors="replace").splitlines() if line.strip()]) if path is not None and path.exists() else 0


def ledger_of(base, tmp):
    """Every window and every kept attempt read back -> (own, replicates, ledger rows).
    own: {name: (folder, side files, how, attempt)}; replicates: {name: [(folder, side files, attempt)]}."""
    own, replicates, ledger = {}, {}, []
    for w in on.windows():
        name = w["window"]
        kept = attempts_of(base, name)
        passed = (base / name).is_dir()
        if passed:
            own[name] = (base / name, side_of(base, name), "passed", 1 + len(kept))
        for n, folder in kept:
            side = side_of(base, name, n)
            voided = samples(side[2]) >= FOREIGN_VOID
            box = tmp / f"attempt-{name}-{n}"
            farm(box, folder, name, side)
            _, frozen_failed, _ = on.check(box / name, name)
            _, a1_failed, _, _ = on_a1.check_a1(box / name, name)
            holds = not a1_failed and not voided
            ledger.append({"window": name, "attempt": n, "foreign_samples": samples(side[2]), "voided_by_the_driver_rule": voided,
                           "frozen_check": "PASS" if not frozen_failed else "FAIL", "frozen_failed_rows": "；".join(r[1] for r in frozen_failed),
                           "a1_check": "PASS" if not a1_failed else "FAIL", "a1_failed_rows": "；".join(r[1] for r in a1_failed),
                           "role": ""})
            if holds and not passed:
                if name in own:
                    replicates.setdefault(name, []).append((folder, side, n))
                else:
                    own[name] = (folder, side, "A1", n)
    for row in ledger:
        here = own.get(row["window"])
        if here and here[2] == "A1" and here[3] == row["attempt"]:
            row["role"] = "the window's result (A1)"
        elif any(n == row["attempt"] for _f, _s, n in replicates.get(row["window"], [])):
            row["role"] = "replicate (holds under A1)"
        elif row["voided_by_the_driver_rule"]:
            row["role"] = "refused: voided by the driver's rule on other accounts' processes"
        elif row["frozen_check"] == "PASS" and not (base / row["window"]).is_dir():
            row["role"] = "refused: the frozen check passed but the driver did not keep it (see driver.log)"
        else:
            row["role"] = "refused by the frozen check" + ("" if row["a1_check"] == "FAIL" else " (holds under A1)")
    return own, replicates, ledger


def text_a1(text, rows, own, replicates, ledger, base):
    """on_table.py's text with its count line under A1, the source of each window, and a section on the amendment."""
    lines = text.splitlines()
    at = next(i for i, line in enumerate(lines) if line.startswith("已测得 "))
    a1 = sorted(name for name, value in own.items() if value[2] == "A1")
    retried = sorted(name for name, value in own.items() if value[2] == "passed" and value[3] > 1)
    lines[at] = (f"已测得 {len(rows)} / 24 窗：按冻结的检查通过 {sum(r['check'] == 'PASS' for r in rows)} 窗"
                 + (f"；另 {len(a1)} 窗（{'、'.join(a1)}）按修正 A1 读取（第 5 节）" if a1 else "")
                 + (f"；{'、'.join(retried)} 在重跑后通过" if retried else "")
                 + "。括号里 = 同一序列在冻结时间上的结果（on.expect，待检验的预期）。")
    text = "\n".join(lines)
    closing = "  （本文件由 on_table.py 生成。）"
    assert closing in text, "on_table.py's closing line moved: the amendment's section is not appended blind"
    L = ["5. 修正 A1（2026-12-17，批次运行中从 driver.log 读出，批次结束后写成文字；冻结的 on.py、PINS.md5、code/ 未动）",
         "  - 冻结检查的第 23 行「每次刷新的工作量」要求 摘要的 layers_completed = 18 × 完成的刷新数。刷新被放弃（超过 14 拍仍没做完，判为 stuck）时，",
         "    它放弃前推进的层也计入 layers_completed，这一行于是必然不成立 — 而放弃是本批允许的结局（第 35 行「未完成的刷新」只对照不判定），冻结的跑前预期里",
         "    " + "、".join(f"{n}「未完成 {next(w['unfinished'] for w in on.windows() if w['window'] == n)}」" for n in a1)
         + "（on_expectations.txt 第 3 节；实测 " + "、".join(f"{n.replace('s65-L2-', '').replace('-r1', '')} {next(r['unfinished'] for r in rows if r['window'] == n)}" for n in a1) + "）。"
         "这一行是从 Step 6.4 沿用的，那里没有刷新被放弃过；本批的桩窗与测试里也没有带放弃刷新的窗，",
         "    所以冻结前没被发现。",
         "  - A1 只改这一行的第三个子句：layers_completed = 18 × 完成的刷新数 + 被放弃的刷新推进的层数（incomplete_P180.csv 的 layers 列）。其余两个子句与另外 35 行不变。",
         "  - 取哪一个尝试：驱动自己的顺序 — 冻结检查（含 A1）成立、且没被「他人进程 ≥ 3 个采样点」作废的第一个尝试作为该窗的结果；其后成立的尝试是重复窗。",
         "  - 两种读数并排：按冻结的检查 " + str(sum(r['check'] == 'PASS' for r in rows)) + " / 24；按 A1 " + str(len(rows)) + " / 24。", ""]
    if replicates:
        L.append("  同一窗的重复尝试（都成立；看两次独立运行之间的差 = 板上漂移的尺度）：")
        for name, ones in sorted(replicates.items()):
            first = next(r for r in rows if r["window"] == name)
            L.append(f"    {name}: 结果（attempt {own[name][3]}）k 中位 {first['k_median']}，按时五拍 {first['within_five_pct']} %，联合违约 {first['joint_late_pct']} %，"
                     f"KV 就绪 {first['kv_p50_ms']}，首个动作 {first['action_p50_ms']}，未完成 {first['unfinished'] if 'unfinished' in first else ''}")
            for folder, side, n in ones:
                row = row_from(folder, side, name, tmp_a1[0])
                L.append(f"      attempt {n}: k 中位 {row['k_median']}，按时五拍 {row['within_five_pct']} %，联合违约 {row['joint_late_pct']} %，"
                         f"KV 就绪 {row['kv_p50_ms']}，首个动作 {row['action_p50_ms']}，暂停 {row['pauses']}，追加 {row['appended_layers']}")
        L.append("")
    L.append("  每一个保留下来的尝试（.attemptN）：")
    for row in ledger:
        L.append(f"    {row['window']:20s} attempt {row['attempt']}: 冻结的检查 {row['frozen_check']}{('（' + row['frozen_failed_rows'] + '）') if row['frozen_failed_rows'] else ''}；"
                 f"A1 {row['a1_check']}{('（' + row['a1_failed_rows'] + '）') if row['a1_failed_rows'] else ''}；他人进程采样 {row['foreign_samples']} 个；{row['role']}")
    return text.replace(closing, "\n".join(L) + "\n" + closing.replace("on_table.py", "on_table_a1.py"))


tmp_a1 = [None]


def row_from(folder, side, name, tmp):
    """on_table.row_of on an attempt folder, read through a farm."""
    box = pathlib.Path(tmp) / f"row-{name}-{folder.name.split('.')[-1]}"
    farm(box, folder, name, side)
    rows, failed, figures, _how = on_a1.check_a1(box / name, name)      # this attempt's own reading: on_table's cache is by window name alone
    saved = on_table.READ.get(name)
    on_table.READ[name] = (rows, failed, figures)
    try:
        row = on_table.row_of(name, box)
    finally:
        if saved is None:
            on_table.READ.pop(name, None)
        else:
            on_table.READ[name] = saved
    row["unfinished"] = figures["unfinished"]
    return row


def main():
    base = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else HERE
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        tmp_a1[0] = tmp
        own, replicates, ledger = ledger_of(base, tmp)
        view = tmp / "view"
        for name, (folder, side, _how, _n) in own.items():
            farm(view, folder, name, side)
        on_table.READ.clear()
        for name in own:
            rows, failed, figures, _how = on_a1.check_a1(view / name, name)
            assert not failed, f"{name}: does not hold under A1 ({[r[1] for r in failed]})"
            on_table.READ[name] = (rows, failed, figures)
        text, rows = on_table.table(view)
    for r in rows:
        folder, side, how, n = own[r["window"]]
        r["check"] = "PASS" if how == "passed" else "PASS(A1)"
        r["source"] = f"passed, attempt {n}" if how == "passed" else f"A1, attempt {n}"
        r["unfinished"] = on_table.READ[r["window"]][2]["unfinished"]
    text = text_a1(text, rows, own, replicates, ledger, base)
    text = text.replace("Step 6.5 — 随机扰动下的调度性能（板上实测）", "Step 6.5 — 随机扰动下的调度性能（板上实测；修正 A1）", 1)
    (HERE / "on_table_a1.txt").write_text(text)
    with open(HERE / "on_results_a1.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with open(HERE / "attempts_a1.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(ledger[0]))
        writer.writeheader()
        writer.writerows(ledger)
    print(text)
    print(f"wrote on_table_a1.txt, on_results_a1.csv ({len(rows)} windows: {sum(r['check'] == 'PASS' for r in rows)} as frozen, "
          f"{sum(r['check'] == 'PASS(A1)' for r in rows)} under A1), attempts_a1.csv ({len(ledger)} kept attempts)")


if __name__ == "__main__":
    main()
