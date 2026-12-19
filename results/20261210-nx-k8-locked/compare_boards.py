#!/usr/bin/env python3
"""The k = 8 serial-cycle re-measurement of 2026-12-10 on the two boards side by side (plain python3, reads the
summary_k8.json files of tools/pi05_k8.sh / pi05/k8_serial.py).

    compare_boards.py <AGX run folder> <NX run folder>

Both runs: SigLIP + seven PaliGemma blocks of 3,2,3,2,3,2,3 layers, one block per control cycle, the contract
checkpoint, locked clocks, launch stepwise (medians and p99 in ms), in the token layout each summary_k8.json names
(a summary without the field was taken before --layout existed: openpi, 968 positions). The last table puts the
NX's N = 2 row next to the task book's: VLM block about 36, Expert about 17, other about 3, period about 56, p99
about 60 ms — measured on FlashRT, in the contract layout (561 positions).
"""
import json
import pathlib
import sys

TASK_BOOK = "NX, k = 8, N = 2 (task book): VLM block ~36, Expert ~17, other ~3 ms; period ~56, p99 ~60 ms"


def load(folder):
    return {steps: json.loads((pathlib.Path(folder) / name / "summary_k8.json").read_text())
            for steps, name in ((10, "b-serial-n10"), (2, "c-serial-n2"))}


def layout_of(env):
    if "token_layout" in env:
        return f"{env['token_layout']} layout, {env['positions_computed']} positions ({env['positions_live']} live)"
    return "openpi layout, 968 positions (before --layout existed)"


def cell(values, key, width=6):
    return f"{values[key]:{width}.1f}"


def table(agx, nx, steps):
    key = f"N={steps}/stepwise"
    a, n = agx[steps]["runs"][key], nx[steps]["runs"][key]
    print(f"\nN = {steps}, launch stepwise ({a['refreshes']} refreshes on the AGX, {n['refreshes']} on the NX)")
    print(f"  {'cycle':5s} {'block':7s} | {'VLM block med':>22s} | {'p99':>15s} | {'Expert med':>19s} | "
          f"{'gap':>13s} | {'turn':>13s} | {'period med':>19s} | {'p99':>15s}")
    for index, block in enumerate(nx[steps]["blocks"]["names"]):
        ab, nb = a["blocks"][block], n["blocks"][block]
        turn = "   (first)"
        if ab["turnaround_ms"]:
            turn = f"{ab['turnaround_ms']['median']:6.2f} {nb['turnaround_ms']['median']:6.2f}"
        period = "       (first cycle of a refresh: none)"
        if ab["period_ms"]:
            period = (f"{ab['period_ms']['median']:9.2f} {nb['period_ms']['median']:9.2f}   "
                      f"{ab['period_ms']['p99']:6.2f} {nb['period_ms']['p99']:6.2f}")
        print(f"  {index:<5d} {block:7s} | {cell(ab['block_ms'], 'median', 10)} {cell(nb['block_ms'], 'median', 10)} | "
              f"{cell(ab['block_ms'], 'p99', 6)} {cell(nb['block_ms'], 'p99', 6)} | "
              f"{cell(ab['expert_ms'], 'median', 9)} {cell(nb['expert_ms'], 'median', 9)} | "
              f"{cell(ab['gap_ms'], 'median', 6)} {cell(nb['gap_ms'], 'median', 6)} | {turn} | {period}")
    print(f"  each pair: AGX then NX, ms. Expert job over all cycles: {a['expert_job_ms']['median']:.2f} / "
          f"{n['expert_job_ms']['median']:.2f} ms; one refresh (8 cycles): "
          f"{a['refresh_ms']['median']:.1f} / {n['refresh_ms']['median']:.1f} ms")


def task_book_row(nx):
    run = nx[2]["runs"]["N=2/stepwise"]
    print("\n" + TASK_BOOK + " — beside these only if the NX run above is in the contract layout")
    for block in nx[2]["blocks"]["names"]:
        cell_ = run["blocks"][block]
        other = cell_["gap_ms"]["median"] + (cell_["turnaround_ms"]["median"] if cell_["turnaround_ms"] else 0)
        period = (f"period {cell_['period_ms']['median']:6.1f}, p99 {cell_['period_ms']['p99']:6.1f}"
                  if cell_["period_ms"] else "period    (first cycle of a refresh)")
        print(f"  NX, N = 2, {block:7s}: VLM block {cell_['block_ms']['median']:6.1f} (p99 {cell_['block_ms']['p99']:6.1f}), "
              f"Expert {cell_['expert_ms']['median']:5.1f}, other {other:5.2f}; {period} ms")


def main():
    agx, nx = load(sys.argv[1]), load(sys.argv[2])
    for board, run in (("AGX", agx), ("NX", nx)):
        env = run[2]["environment"]
        print(f"{board}: {env['host']}, {env['device']}, torch {env['torch']}, {env['checkpoint_layout']} checkpoint "
              f"({env['prompt_tokens']} prompt tokens), {layout_of(env)}, blocks {env['block_layers']}, "
              f"load {env.get('model_load', 'standard')}")
    print("k = 8: SigLIP + seven PaliGemma blocks of " + ",".join(map(str, nx[2]["blocks"]["layers"]))
          + " layers; contract checkpoint; locked clocks")
    for steps in (10, 2):
        table(agx, nx, steps)
    for steps in (10, 2):
        for board, run in (("AGX", agx), ("NX", nx)):
            key = f"N={steps}/pipeline"
            r = run[steps]["runs"][key]
            worst = max(r["blocks"][b]["cycle_ms"]["median"] for b in nx[2]["blocks"]["names"])
            print(f"\nN = {steps}, launch pipeline, {board} ({r['refreshes']} refreshes): largest cycle median "
                  f"{worst:.1f} ms; one refresh median {r['refresh_ms']['median']:.1f}, p99 {r['refresh_ms']['p99']:.1f}")
    task_book_row(nx)


if __name__ == "__main__":
    main()
