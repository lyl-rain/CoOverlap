#!/usr/bin/env python3
"""One return-pair run's invariants (results/20261214-return-pair): what must hold of return_pairs.csv for the run
to be a measurement of E0–E4 — before any figure is read from it.

  150 rows (30 a configuration), the five configurations all present, the right blocks and mode per configuration;
  the witness's SMs: the 6-layer block and (in E0/E1) the 7-layer block on the VLM's two TPCs' SMs in every run,
  the Expert on the other six TPCs' SMs in every run, and in E4 the tail on all 16 SMs exactly in the returned
  runs and on the two TPCs' SMs exactly in the others;
  Δt (block6_done − expert_done) within −60…+60 ms (negative is the common case: the block ends after the
  Expert — the user's own numbers, 168 against 170) and the joint within 130–260 ms — the board's scale, so a broken
  capture or a mixed-up stream shows as an absurd number;
  in E4, a returned run's return_latency_ms within 0–40 ms.
Prints the counts and the verdict. Usage: check_run.py <run folder> [--expect-rows 150]"""
import argparse
import csv
import pathlib
import statistics

FULL_SMS = set(range(16))


def vlm_sms(quota):
    """the VLM's lowest-quota TPCs' SMs (TPC i is the SM pair {2i, 2i + 1}); the Expert gets the rest"""
    return set(range(2 * int(quota)))


def expert_sms(quota):
    return set(range(2 * int(quota), 16))


def sms(text):
    return set(int(x) for x in text.split()) if text else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=pathlib.Path)
    ap.add_argument("--expect-rows", type=int, default=150)
    ap.add_argument("--phase2", action="store_true",
                    help="the second round's folder: the configurations are F and R (60 rows), not E0–E4")
    args = ap.parse_args()
    rows = list(csv.DictReader(open(args.folder / "return_pairs.csv")))
    bad = []
    if len(rows) != args.expect_rows:
        bad.append(f"{len(rows)} rows, wanted {args.expect_rows}")
    by = {}
    for r in rows:
        by.setdefault(r["config"], []).append(r)
    want = {"E0": (["pg1"], "fixed", "pipeline"), "E1": (["pg1"], "fixed", "pipeline"),
            "E2": (["pg1", "pg2"], "fixed", "pipeline"), "E3": (["pg1", "pg2"], "fixed", "stepwise"),
            "E4": (["pg1", "pg2"], "return", "stepwise")}
    if args.phase2:
        want = {"F": (["pg1", "pg2"], "fixed", "stepwise"), "R": (["pg1", "pg2"], "return", "stepwise")}
    for config, (blocks, mode, launch) in want.items():
        rs = by.get(config, [])
        if len(rs) != args.expect_rows // len(want):
            bad.append(f"{config}: {len(rs)} rows, wanted {args.expect_rows // len(want)}")
            continue
        if any(r["blocks"] != "+".join(blocks) or r["mode"] != mode or r["launch"] != launch for r in rs):
            bad.append(f"{config}: a row's blocks/mode/launch is not {'+'.join(blocks)} {mode}/{launch}")
        for r in rs:
            if sms(r["block_sms"]) != vlm_sms(r["quota"]):
                bad.append(f"{config} it {r['iteration']}: the block ran on SMs {r['block_sms'] or '—'}, wanted the VLM's {sorted(vlm_sms(r['quota']))}")
                break
            if sms(r["expert_sms"]) != expert_sms(r["quota"]):
                bad.append(f"{config} it {r['iteration']}: the Expert ran on SMs {r['expert_sms'] or '—'}")
                break
        dt = [float(r["dt_ms"]) for r in rs]
        joint = [float(r["joint_done_ms"]) for r in rs]
        if not all(-60 <= x <= 60 for x in dt) or not all(130 <= x <= 260 for x in joint):
            bad.append(f"{config}: dt or joint out of the board's scale (dt {statistics.median(dt):+.1f}, joint {statistics.median(joint):.1f})")
    for r in (r for r in rows if r["config"] in (["E4"] if not args.phase2 else ["R"])):
        got, want_sms = sms(r["tail_sms"]), (FULL_SMS if r["returned"] == "True" else vlm_sms(r["quota"]))
        if got != want_sms:
            bad.append(f"{r['config']} it {r['iteration']}: returned {r['returned']} but the tail ran on SMs {r['tail_sms'] or '—'}")
        if r["returned"] == "True" and r["return_latency_ms"] not in ("", None) and not 0 <= float(r["return_latency_ms"]) <= 40:
            bad.append(f"{config} it {r['iteration']}: return latency {r['return_latency_ms']} ms out of scale")
    print(f"return_pairs.csv: {len(rows)} rows; " + ", ".join(f"{name} {len(by.get(name, []))}" for name in want))
    for config in (["E4"] if not args.phase2 else ["R"]):
        rs = by.get(config, [])
        print(f"{config}: returned {sum(r['returned'] == 'True' for r in rs)}, not returned {sum(r['returned'] == 'False' for r in rs)}")
    if bad:
        print(f"check FAILED: {len(bad)}")
        for one in bad[:12]:
            print(f"  {one}")
        raise SystemExit(1)
    print("check passed: the configurations, the witness SMs and the scales are all as the experiment fixed them")


if __name__ == "__main__":
    main()
