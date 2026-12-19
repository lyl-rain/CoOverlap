#!/usr/bin/env python3
"""Is the contract token layout one function, however it is reached? Three ways to the same 561 positions, on the
fixed input and noise of every run of this project (ad hoc, 2026-12-10; clocks not locked — nothing is timed):

  A. the model wrapper layout.CompactModel over the openpi-layout observation — the way every contract-layout
     number of that day was taken in Blocks (pi05/layout_run.py, k8_serial.py, replay_run.py);
  B. the compact observation, pi05_ref.build_observation(layout="contract") — the way blocks_run.py and pair_run.py
     run in that layout since they got --layout;
  C. openpi's own sample_actions on B's observation — what the block graphs have to reproduce.

Run on the board: ~/jetson-torch-env/bin/python results/20261210-layout-default-smoke/bridge.py
"""
import pathlib
import sys

import torch

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "pi05"))
import blocks_run  # noqa: E402
from blocks import Blocks  # noqa: E402
from layout import handed_model, positions  # noqa: E402


def same(a, b):
    a, b = a.detach().float().cpu(), b.detach().float().cpu()
    return {"bitwise_equal": bool(torch.equal(a, b)), "max_abs_diff": round(float((a - b).abs().max()), 6)}


def main():
    home = pathlib.Path.home()
    sys.argv = ["blocks_run.py", "check",
                "--checkpoint", str(ROOT / "assets/vlash_pi05_libero_async5"),
                "--tokenizer", str(home / "assets/paligemma-3b-pt-224/tokenizer.model"),
                "--openpi-src", str(ROOT / "third_party/openpi/src"),
                "--smctrl", str(ROOT / "third_party/libsmctrl/libsmctrl.so"),
                "--witness", str(ROOT / "build/libsmid_witness.so"),
                "--out", str(HERE / "bridge-unused"), "--layout", "contract"]
    args = blocks_run.parse_args()
    args.tpcs = [1]
    result = {}
    with torch.no_grad():
        ctx = blocks_run.setup(args)  # the openpi-layout observation, the model as it is
        model, cfg, obs, noise = ctx["model"], ctx["cfg"], ctx["observation"], ctx["noise"]
        result["positions of the openpi-layout observation"] = positions(model, obs, "openpi")
        upstream = model.sample_actions("cuda", obs, noise=noise, num_steps=args.num_steps)[0]
        wrapped = handed_model(model, obs, "contract")
        via_wrapper = wrapped.sample_actions("cuda", obs, noise=noise, num_steps=args.num_steps)[0]
        a = Blocks(wrapped, cfg, obs, args.num_steps, args.layers_per_block, blocks_run.split_of(args)).run_direct(noise)[0]
        result["the wrapper's sample_actions against the raw model's, same (968) observation"] = same(via_wrapper, upstream)
        result["positions the Blocks of way A compute"] = positions(model, obs, "contract")
        del model, wrapped, ctx
        torch.cuda.empty_cache()

        ctx = blocks_run.setup(args, layout="contract")  # the compact observation, the model as it is
        model, cfg, obs = ctx["model"], ctx["cfg"], ctx["observation"]
        assert torch.equal(noise, ctx["noise"]), "the two loads did not draw the same noise"
        result["positions of the compact observation"] = positions(model, obs, "contract")
        c = model.sample_actions("cuda", obs, noise=noise, num_steps=args.num_steps)[0]
        blocks = Blocks(model, cfg, obs, args.num_steps, args.layers_per_block, blocks_run.split_of(args))
        b = blocks.run_direct(noise)[0]
        blocks.capture()
        graphed = blocks.replay(noise)[0]
    result["B against C: blocks on the compact observation against openpi's sample_actions on it"] = same(b, c)
    result["A against C: blocks through the wrapper against the same"] = same(a, c)
    result["B against A: the two ways to the contract layout"] = same(b, a)
    result["the block graphs against the direct blocks, compact observation"] = same(graphed, b)
    result["C against openpi's sample_actions in the openpi layout (968)"] = same(c, upstream)
    for name, value in result.items():
        print(f"{name}: {value}", flush=True)


if __name__ == "__main__":
    main()
