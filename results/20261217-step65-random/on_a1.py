#!/usr/bin/env python3
"""Amendment A1 to Step 6.5's check — one clause of one row, read after the frozen check and never in its place.

    python3 -B on_a1.py DIR --window NAME [--window NAME ...]      a kept attempt read back: the frozen check, then A1

What happened (2026-12-17, the formal stage): the frozen on.py's row 23 (每次刷新的工作量) requires the summary's
layers_completed to be 18 × the completed refreshes. A refresh the loop gives up as stuck (more than 3 × the plan's
periods + 2 without completing) has advanced layers before it was abandoned, and those count in layers_completed — so
row 23 cannot hold in a window with an abandoned refresh. Abandoning is an allowed outcome of this batch (row 35,
未完成的刷新, is shown and not judged), and the frozen expectations themselves say "unfinished 2" for s65-L2-FullQ2-r1
and s65-L2-Full-r1 (on_expectations.txt, section 3): the frozen check and the frozen expectations contradicted each
other. The row was carried over from Step 6.4, where no refresh was ever abandoned, and no stub window or test of this
batch had one, so it was not seen before the freeze.

A1: row 23's third clause reads  layers_completed == 18 × the completed refreshes + the layers the unfinished refreshes
advanced (incomplete_P*.csv, column layers).  Its other two clauses (every completed refresh 18 layers, its Expert
jobs and denoise steps its own period count, nothing discarded) and every other row are the frozen check's, unchanged.
The frozen on.py, PINS.md5 and code/ are not touched: this file runs the frozen check and re-reads that one row.

    python3 -B on_a1.py <folder> --window NAME      -> "frozen PASS" | "A1 PASS" | "FAIL <rows>"
"""
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import on  # noqa: E402  (the batch's, as frozen)

ROW = "每次刷新的工作量"


def check_a1(folder, name):
    """The frozen on.check, then row 23 re-read under A1 -> (rows, failed, figures, how): `how` is "frozen" when the
    frozen check passed or refused on other rows too, "A1" when the frozen refusal was that clause alone."""
    folder = pathlib.Path(folder)
    rows, failed, figures = on.check(folder, name)
    at = next(i for i, r in enumerate(rows) if r[1] == ROW)
    number, what, fixed, read, ok, must = rows[at]
    how = "frozen"
    if not ok:
        period_ms = float(on.window(name)["budget_ms"])
        refresh, unfinished = on.rows_of(folder, "refreshes", period_ms), on.rows_of(folder, "incomplete", period_ms)
        run = list(json.load(open(folder / "summary_replay.json"))["runs"].values())[0]
        off = [f"刷新 {r['refresh']}" for r in refresh if int(r["layers"]) != on.LAYERS or int(r["expert_jobs"]) != int(r["k"])
               or int(r["denoise_steps"]) != on.m3.STEPS * int(r["k"]) or int(r["discarded_layers"]) != 0]
        advanced = sum(int(r["layers"]) for r in unfinished)
        if (not off) and bool(refresh) and unfinished and run.get("layers_completed") == on.LAYERS * len(refresh) + advanced:
            rows[at] = (number, what, fixed + "；A1：被放弃的刷新放弃前推进的层也计入",
                        read + f"；A1：未完成的刷新 {len(unfinished)} 个共推进 {advanced} 层，layers_completed {run.get('layers_completed')} = "
                               f"{on.LAYERS} × {len(refresh)} + {advanced}", True, must)
            failed = [r for r in failed if r[1] != ROW]
            how = "A1"
    return rows, failed, figures, how


def main():
    args = sys.argv[1:]
    if len(args) < 3 or args[1] != "--window":
        raise SystemExit(__doc__)
    folder, names, status = pathlib.Path(args[0]), args[2:], 0
    for name in names:
        rows, failed, figures, how = check_a1(folder, name)
        unfinished = on.rows_of(folder, "incomplete", float(on.window(name)["budget_ms"]))
        verdict = "frozen PASS" if not failed and how == "frozen" else "A1 PASS" if not failed else "FAIL " + str([r[1] for r in failed])
        status |= verdict.startswith("FAIL")
        print(f"{folder.name} ({name}): {verdict}; {len(unfinished)} unfinished refreshes ({dict(on.Counter(r['status'] for r in unfinished))})")
        for number, what, fixed, read, ok, must in rows:
            if what == ROW:
                print(f"   {'ok  ' if ok else 'FAIL'} {number} {what}: {read[:400]}")
    sys.exit(1 if status else 0)


if __name__ == "__main__":
    main()
