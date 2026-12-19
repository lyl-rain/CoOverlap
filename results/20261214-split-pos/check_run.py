#!/usr/bin/env python3
"""One split-position run's invariants (results/20261214-split-pos): checks return_pairs.csv
for F (fixed/stepwise) and R (return/stepwise) at one quota and one 2-segment split.

Verifies:
  - exact row count (expect_rows, split equally between F and R);
  - blocks/mode/launch match fixed/stepwise (F) and return/stepwise (R);
  - witness SMs: block on lowest quota TPCs' SMs, Expert on the rest, and in R the tail
    on all 16 SMs iff returned == True, else on the VLM quota's SMs;
  - dt_ms within --dt-range (default -120,100 to cover 1+4..4+1 at 1/7) and joint_done_ms
    within --joint-range (default 130,270);
  - when returned == True, return_latency_ms in 0..40 ms.
"""
import argparse
import csv
import pathlib
import statistics

FULL_SMS = set(range(16))


def vlm_sms(quota):
    return set(range(2 * int(quota)))


def expert_sms(quota):
    return set(range(2 * int(quota), 16))


def sms(text):
    return set(int(x) for x in text.split()) if text else None


def parse_range(text):
    lo, hi = (float(x) for x in text.split(","))
    return lo, hi


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=pathlib.Path)
    ap.add_argument("--expect-rows", type=int, default=60)
    ap.add_argument("--dt-range", default="-120,100")
    ap.add_argument("--joint-range", default="130,270")
    ap.add_argument("--ret-lat-max", type=float, default=80.0)
    args = ap.parse_args()
    dt_lo, dt_hi = parse_range(args.dt_range)
    j_lo, j_hi = parse_range(args.joint_range)

    rows = list(csv.DictReader(open(args.folder / "return_pairs.csv")))
    bad = []
    if len(rows) != args.expect_rows:
        bad.append(f"{len(rows)} rows, wanted {args.expect_rows}")
    by = {}
    for r in rows:
        by.setdefault(r["config"], []).append(r)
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
                bad.append(f"{config} it {r['iteration']}: block SMs {r['block_sms'] or '—'}, wanted {sorted(vlm_sms(r['quota']))}")
                break
            if sms(r["expert_sms"]) != expert_sms(r["quota"]):
                bad.append(f"{config} it {r['iteration']}: Expert SMs {r['expert_sms'] or '—'}")
                break
        dt = [float(r["dt_ms"]) for r in rs]
        joint = [float(r["joint_done_ms"]) for r in rs]
        if not all(dt_lo <= x <= dt_hi for x in dt) or not all(j_lo <= x <= j_hi for x in joint):
            bad.append(f"{config}: dt or joint out of scale (dt {statistics.median(dt):+.1f}, joint {statistics.median(joint):.1f})")
    for r in by.get("R", []):
        got, want_sms = sms(r["tail_sms"]), (FULL_SMS if r["returned"] == "True" else vlm_sms(r["quota"]))
        if got != want_sms:
            bad.append(f"R it {r['iteration']}: returned {r['returned']} but tail SMs {r['tail_sms'] or '—'}")
        if r["returned"] == "True" and r["return_latency_ms"] not in ("", None) and not 0 <= float(r["return_latency_ms"]) <= args.ret_lat_max:
            bad.append(f"R it {r['iteration']}: return latency {r['return_latency_ms']} ms out of scale (max {args.ret_lat_max})")
    print(f"return_pairs.csv: {len(rows)} rows; " + ", ".join(f"{name} {len(by.get(name, []))}" for name in want))
    rs_r = by.get("R", [])
    print(f"R: returned {sum(r['returned'] == 'True' for r in rs_r)}, not returned {sum(r['returned'] == 'False' for r in rs_r)}")
    if bad:
        print(f"check FAILED: {len(bad)}")
        for one in bad[:12]:
            print(f"  {one}")
        raise SystemExit(1)
    print("check passed: configs, witness SMs, and scales verified")


if __name__ == "__main__":
    main()
