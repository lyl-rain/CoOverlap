#!/usr/bin/env python3
"""Tables for the record of the k = 8 serial cycle on the Orin NX (2026-12-10), printed as pi05-stack.txt lays them
out: the NX's own cycle tables in both token layouts, the two boards side by side, and the task book's NX line.

    nx_tables.py <NX openpi folder> <NX contract folder> <AGX openpi folder> <AGX contract folder>
"""
import json
import pathlib
import sys

NAMES = {10: "b-serial-n10", 2: "c-serial-n2"}
TASK_BOOK = "VLM block ≈ 36, Expert ≈ 17, other ≈ 3, serial cycle ≈ 56, p99 ≈ 60 ms"


def load(folder):
    return {steps: json.loads((pathlib.Path(folder) / name / "summary_k8.json").read_text()) for steps, name in NAMES.items()}


def layout_of(run):
    env = run[2]["environment"]
    return env.get("token_layout", "openpi")


def cycle_table(nx, layout):
    for steps in (10, 2):
        run = nx[steps]["runs"][f"N={steps}/stepwise"]
        job = run["expert_job_ms"]
        print(f"  Expert job = {steps} denoise steps{' (the fixed workload)' if steps == 10 else ' (the NX scheme'"'"'s N; timing only)'}"
              f"       {run['refreshes']} refreshes of 8 cycles")
        print(f"  cycle  block    Expert   VLM block   p99    gap  turnaround     cycle median     p99      max    period   p99")
        for index, block in enumerate(nx[steps]["blocks"]["names"]):
            cell_ = run["blocks"][block]
            turn = cell_["turnaround_ms"]
            tail = (f"{turn['median']:11.3f} {cell_['period_ms']['median']:10.2f} {cell_['period_ms']['p99']:9.2f}" if turn
                    else "           (the first cycle of a refresh: none)")
            print(f"  {index:<5d} {block:7s} {cell_['expert_ms']['median']:7.2f} {cell_['block_ms']['median']:12.2f} "
                  f"{cell_['block_ms']['p99']:6.2f} {cell_['gap_ms']['median']:6.3f} {cell_['cycle_ms']['median']:10.2f} "
                  f"{cell_['cycle_ms']['p99']:9.2f} {cell_['cycle_ms']['max']:8.2f}{tail}")
        refresh = run["refresh_ms"]
        print(f"  Expert job over all {job['n']} cycles: median {job['median']:.2f}, p99 {job['p99']:.2f}, max {job['max']:.2f}. "
              f"One refresh (first cycle started -> last sub-block done): median {refresh['median']:.2f}, p99 {refresh['p99']:.2f}, "
              f"max {refresh['max']:.2f}.")
        pipe = nx[steps]["runs"][f"N={steps}/pipeline"]
        cycles = [pipe["blocks"][b] for b in nx[steps]["blocks"]["names"]]
        siglip = cycles[0]["cycle_ms"]["median"]
        three = [c["cycle_ms"]["median"] for c in cycles[1::2]]
        two = [c["cycle_ms"]["median"] for c in cycles[2::2]]
        print(f"  Launch pipeline, {pipe['refreshes']} refreshes: Expert job {pipe['expert_job_ms']['median']:.2f}; cycles "
              f"{siglip:.1f} / {min(three):.1f}-{max(three):.1f} / {min(two):.1f}-{max(two):.1f}; one refresh "
              f"{pipe['refresh_ms']['median']:.2f}.\n")


def boards(agx, nx):
    for steps in (10, 2):
        a = {key: agx[key][steps]["runs"][f"N={steps}/stepwise"] for key in agx}
        n = {key: nx[key][steps]["runs"][f"N={steps}/stepwise"] for key in nx}
        print(f"N = {steps}, launch stepwise, medians in ms: AGX / NX, and NX over AGX")
        print(f"  {'':8s} | {'openpi layout, 968 positions':^55s} | {'contract layout, 561 positions':^55s}")
        print(f"  {'sub-block':8s} | {'VLM block AGX/NX':^19s} {'ratio':^6s} | {'cycle AGX/NX':^19s} {'ratio':^6s} | "
              f"{'VLM block AGX/NX':^19s} {'ratio':^6s} | {'cycle AGX/NX':^19s} {'ratio':^6s}")
        for index, block in enumerate(nx["openpi"][steps]["blocks"]["names"]):
            parts = []
            for key in ("openpi", "contract"):
                ab, nb = a[key]["blocks"][block], n[key]["blocks"][block]
                parts.append(f"{ab['block_ms']['median']:9.2f} {nb['block_ms']['median']:9.2f} {nb['block_ms']['median'] / ab['block_ms']['median']:6.2f} | "
                             f"{ab['cycle_ms']['median']:9.2f} {nb['cycle_ms']['median']:9.2f} {nb['cycle_ms']['median'] / ab['cycle_ms']['median']:6.2f}")
            print(f"  {index:<2d}{block:6s} | " + " | ".join(parts))
        jobs = ", ".join(f"{key}: {a[key]['expert_job_ms']['median']:.2f} / {n[key]['expert_job_ms']['median']:.2f}"
                         for key in a)
        print(f"  Expert job over all cycles, AGX / NX — {jobs}\n")


def p99s(agx, nx):
    for steps in (10, 2):
        for key in ("openpi", "contract"):
            n = nx[key][steps]["runs"][f"N={steps}/stepwise"]
            a = agx[key][steps]["runs"][f"N={steps}/stepwise"]
            names = nx[key][steps]["blocks"]["names"]
            ncyc = [n["blocks"][b]["cycle_ms"] for b in names]
            acyc = [a["blocks"][b]["cycle_ms"] for b in names]
            print(f"  N = {steps}, {key} layout: cycle p99 AGX {acyc[0]['p99']:.1f} / {min(c['p99'] for c in acyc[1::2]):.1f}-{max(c['p99'] for c in acyc[1::2]):.1f} / "
                  f"{min(c['p99'] for c in acyc[2::2]):.1f}-{max(c['p99'] for c in acyc[2::2]):.1f}; NX {ncyc[0]['p99']:.1f} / "
                  f"{min(c['p99'] for c in ncyc[1::2]):.1f}-{max(c['p99'] for c in ncyc[1::2]):.1f} / "
                  f"{min(c['p99'] for c in ncyc[2::2]):.1f}-{max(c['p99'] for c in ncyc[2::2]):.1f}")
            nper = [n["blocks"][b]["period_ms"] for b in names[1:]]
            print(f"      NX period (done -> done): {n['blocks'][names[0]]['cycle_ms']['p99']:.1f} / "
                  f"{min(c['p99'] for c in nper[0::2]):.1f}-{max(c['p99'] for c in nper[0::2]):.1f} / "
                  f"{min(c['p99'] for c in nper[1::2]):.1f}-{max(c['p99'] for c in nper[1::2]):.1f}")  # 2 spaces: beside the cycle line


def task_book(nx):
    run = nx["contract"][2]["runs"]["N=2/stepwise"]
    print(f"NX, contract layout, N = 2, beside the task book's line ({TASK_BOOK}):")
    for block in nx["contract"][2]["blocks"]["names"]:
        cell_ = run["blocks"][block]
        other = cell_["gap_ms"]["median"] + (cell_["turnaround_ms"]["median"] if cell_["turnaround_ms"] else 0.0)
        period = (f"period {cell_['period_ms']['median']:6.1f}, p99 {cell_['period_ms']['p99']:6.1f}"
                  if cell_["period_ms"] else "period    (the first cycle of a refresh: none)")
        print(f"  {block:7s} VLM block {cell_['block_ms']['median']:6.1f} (p99 {cell_['block_ms']['p99']:6.1f}), "
              f"Expert {cell_['expert_ms']['median']:5.1f}, other {other:5.2f}; cycle {cell_['cycle_ms']['median']:6.1f} "
              f"(p99 {cell_['cycle_ms']['p99']:6.1f}); {period}")
    for steps in (10, 2):
        for key in ("openpi", "contract"):
            r = nx[key][steps]["runs"][f"N={steps}/stepwise"]
            names = nx[key][steps]["blocks"]["names"]
            job, blocks = r["expert_job_ms"]["median"], [r["blocks"][b]["block_ms"]["median"] for b in names]
            views = 3 if key == "openpi" else 2  # SigLIP passes over three images in openpi's layout, over the two live ones in the contract's
            print(f"per unit, NX, {key} layout, N = {steps}: Expert step {job / steps:.2f}; SigLIP view {blocks[0] / views:.1f}; "
                  f"PaliGemma layer {sum(blocks[1:]) / 18:.2f}; a 3-layer block {sum(blocks[1::2]) / 4:.2f}, a 2-layer "
                  f"{sum(blocks[2::2]) / 3:.2f}; refresh {r['refresh_ms']['median']:.1f} = Expert jobs {8 * job:.1f} + sub-blocks {sum(blocks):.1f} + other")


def main():
    folders = sys.argv[1:5]
    if len(folders) != 4:
        raise SystemExit(__doc__)
    nx = {"openpi": load(folders[0]), "contract": load(folders[1])}
    agx = {"openpi": load(folders[2]), "contract": load(folders[3])}
    for group in (nx, agx):
        for key, run in group.items():
            if layout_of(run) != key:
                raise SystemExit(f"a folder does not hold the {key} layout")
    for key in ("openpi", "contract"):
        print(f"\n===== NX, {key} layout =====")
        cycle_table(nx[key], key)
    print("\n===== the two boards =====")
    boards(agx, nx)
    p99s(agx, nx)
    print("\n===== beside the task book =====")
    task_book(nx)


if __name__ == "__main__":
    main()
