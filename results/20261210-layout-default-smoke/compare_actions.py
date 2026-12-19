#!/usr/bin/env python3
"""The actions of the smoke runs of 2026-12-10 against the action chunks that exist already (ad hoc; numpy only).

  the original runner in the contract layout (new) against the contract-layout blocks of that morning, which ran
    through the model wrapper: the same function or not, bitwise
  the original runner in the openpi layout (the path that was not changed) against the cross-check output of
    2026-12-09 and against that morning's openpi-layout upstream: a regression check of the unchanged path

Run on the board: ~/jetson-torch-env/bin/python results/20261210-layout-default-smoke/compare_actions.py
"""
import pathlib

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def compare(a, b):
    a, b = np.load(a), np.load(b)
    if a.shape != b.shape:
        return f"shapes {a.shape} against {b.shape}: not compared"
    return f"bitwise {np.array_equal(a, b)}, max |diff| {np.abs(a - b).max():.6g}, mean |diff| {np.abs(a - b).mean():.6g}"


def main():
    pairs = [
        ("original runner, contract layout — against the contract-layout blocks of the morning (wrapper path)",
         HERE / "ref-check-contract/actions_norm.npy",
         ROOT / "results/20261210-tokens/check-contract/actions_contract_561.npy"),
        ("original runner, contract layout — against openpi's 968 actions of the morning",
         HERE / "ref-check-contract/actions_norm.npy",
         ROOT / "results/20261210-tokens/check-contract/actions_upstream_968.npy"),
        ("original runner, openpi layout — against the cross-check output of 2026-12-09",
         HERE / "ref-check-openpi/actions_norm.npy",
         ROOT / "results/pi05-runs/contract-xcheck/actions_norm.npy"),
        ("original runner, openpi layout — against openpi's 968 actions of the morning",
         HERE / "ref-check-openpi/actions_norm.npy",
         ROOT / "results/20261210-tokens/check-contract/actions_upstream_968.npy"),
    ]
    for name, a, b in pairs:
        print(f"{name}: {compare(a, b) if a.exists() and b.exists() else 'missing: ' + str(a if not a.exists() else b)}",
              flush=True)


if __name__ == "__main__":
    main()
