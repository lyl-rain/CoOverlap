#!/usr/bin/env python3
"""The k = 8 serial-cycle measurement of 2026-12-10 on the two boards, in both token layouts (plain python3, reads
the summary_k8.json files of pi05/k8_serial.py).

    compare_all.py <AGX, openpi layout> <AGX, contract layout> <NX, openpi layout> <NX, contract layout>
    e.g. compare_all.py ../20261210-k8-locked ../20261210-k8-contract ../20261210-nx-k8-locked .

Every run: SigLIP + seven PaliGemma blocks of 3,2,3,2,3,2,3 layers, one block per control cycle, the contract
checkpoint, clocks locked on the board, launch stepwise; medians in ms over the run's cycles (250 per sub-block at
N = 10, 600 at N = 2). openpi = 968 positions computed (561 live); contract = 561, what FlashRT runs.
"""
import json
import pathlib
import sys

LAYOUTS = ("openpi", "contract")


def load(folder):
    return {steps: json.loads((pathlib.Path(folder) / name / "summary_k8.json").read_text())
            for steps, name in ((10, "b-serial-n10"), (2, "c-serial-n2"))}


def table(runs, steps):
    """runs: {(board, layout): summary}. One row per sub-block: its median ms; the last columns NX / AGX."""
    stepwise = {key: run[steps]["runs"][f"N={steps}/stepwise"] for key, run in runs.items()}
    print(f"\nN = {steps} denoise steps per Expert job, launch stepwise; medians in ms")
    marks = (("VLM block", "block_ms"), ("serial cycle", "cycle_ms"))
    for label, mark in marks:
        print(f"  {label}")
        print(f"  {'sub-block':9s} | {'AGX openpi':>10s} {'AGX contr.':>10s} | {'NX openpi':>10s} {'NX contr.':>10s} | "
              f"{'NX/AGX op.':>10s} {'NX/AGX c.':>10s}")
        for index, block in enumerate(runs[("AGX", "openpi")][steps]["blocks"]["names"]):
            cells = {key: stepwise[key]["blocks"][block][mark]["median"] for key in stepwise}
            print(f"  {index:<3d}{block:6s} | {cells[('AGX', 'openpi')]:10.2f} {cells[('AGX', 'contract')]:10.2f} | "
                  f"{cells[('NX', 'openpi')]:10.2f} {cells[('NX', 'contract')]:10.2f} | "
                  f"{cells[('NX', 'openpi')] / cells[('AGX', 'openpi')]:10.2f} "
                  f"{cells[('NX', 'contract')] / cells[('AGX', 'contract')]:10.2f}")
    expert = {key: stepwise[key]["expert_job_ms"]["median"] for key in stepwise}
    print(f"  Expert job over all cycles: AGX {expert[('AGX', 'openpi')]:.2f} (openpi) / {expert[('AGX', 'contract')]:.2f} "
          f"(contract); NX {expert[('NX', 'openpi')]:.2f} / {expert[('NX', 'contract')]:.2f}; "
          f"NX/AGX {expert[('NX', 'contract')] / expert[('AGX', 'contract')]:.2f}")
    for key in stepwise:
        refresh = stepwise[key]["refresh_ms"]
        others = [stepwise[key]["blocks"][b]["gap_ms"]["median"] + (stepwise[key]["blocks"][b]["turnaround_ms"]["median"]
                   if stepwise[key]["blocks"][b]["turnaround_ms"] else 0.0) for b in stepwise[key]["blocks"]]
        print(f"  {key[0]} {key[1]:8s}: one refresh median {refresh['median']:.1f} ms, p99 {refresh['p99']:.1f}, max "
              f"{refresh['max']:.1f}; gap + turnaround per cycle {min(others):.3f}-{max(others):.3f} ms")
    worst = {key: max(stepwise[key]["blocks"][b]["cycle_ms"]["median"] for b in stepwise[key]["blocks"]) for key in stepwise}
    print(f"  largest cycle median: AGX {worst[('AGX', 'openpi')]:.1f} / {worst[('AGX', 'contract')]:.1f}; "
          f"NX {worst[('NX', 'openpi')]:.1f} / {worst[('NX', 'contract')]:.1f} (openpi / contract)")
    for key, run in runs.items():
        pipeline = run[steps]["runs"].get(f"N={steps}/pipeline")
        if pipeline:
            big = max(pipeline["blocks"][b]["cycle_ms"]["median"] for b in pipeline["blocks"])
            print(f"  launch pipeline, {key[0]} {key[1]:8s} ({pipeline['refreshes']} refreshes): Expert job "
                  f"{pipeline['expert_job_ms']['median']:.2f}, largest cycle median {big:.1f}, one refresh "
                  f"{pipeline['refresh_ms']['median']:.1f} ms")


def task_book(nx_contract):
    print("\nThe task book's NX line, k = 8 and N = 2 (FlashRT, contract layout): VLM block ~36, Expert ~17, other ~3 ms; "
          "period ~56, p99 ~60 ms — and this stack's NX numbers in the contract layout, N = 2:")
    run = nx_contract[2]["runs"]["N=2/stepwise"]
    for block in nx_contract[2]["blocks"]["names"]:
        cell_ = run["blocks"][block]
        other = cell_["gap_ms"]["median"] + (cell_["turnaround_ms"]["median"] if cell_["turnaround_ms"] else 0.0)
        period = (f"period {cell_['period_ms']['median']:6.1f}, p99 {cell_['period_ms']['p99']:6.1f}"
                  if cell_["period_ms"] else "period    (the first cycle of a refresh: none)")
        print(f"  {block:7s} VLM block {cell_['block_ms']['median']:6.1f} (p99 {cell_['block_ms']['p99']:6.1f}), "
              f"Expert {cell_['expert_ms']['median']:5.1f}, other {other:5.2f}; {period} ms")


def main():
    folders = sys.argv[1:5]
    if len(folders) != 4:
        raise SystemExit(__doc__)
    runs = {}
    for (board, layout), folder in zip((("AGX", "openpi"), ("AGX", "contract"), ("NX", "openpi"), ("NX", "contract")),
                                       folders):
        runs[(board, layout)] = load(folder)
        env = runs[(board, layout)][2]["environment"]
        named = env.get("token_layout", "openpi")
        if named != layout:
            raise SystemExit(f"{folder}: its summary names the {named} layout, not {layout}")
        print(f"{board}, {layout} layout ({env['positions_computed'] if 'positions_computed' in env else 968} positions): "
              f"{env['host']}, {env['device']}, torch {env['torch']}, load {env.get('model_load', 'standard')}")
    for steps in (10, 2):
        table(runs, steps)
    task_book(runs[("NX", "contract")])


if __name__ == "__main__":
    main()
