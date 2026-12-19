#!/usr/bin/env python3
"""Is the contract token layout one function, however it is reached — and are its blocks accepted like with
like? One load of the model, on the fixed input and the noise file of every check of this project (ad hoc,
2026-12-10; clocks not locked — nothing is timed).

  A. layout.CompactModel, the wrapper: the way every contract-layout number taken with Blocks before that
     afternoon was reached (layout_run.py, tokens_run.py, k8_serial.py, replay_run.py);
  B. layout.contract_model: the model's own _preprocess_observation; the way blocks_run.py, pair_run.py and
     pi05_ref.py run in that layout since;
  C. openpi's own sample_actions on B: what the block graphs have to reproduce, in the layout they compute.

Printed, each with bitwise and the largest absolute difference:
  the positions each way computes;
  the wrapper's sample_actions against the raw model's — the wrapper's __getattr__ hands over the inner
    model's method, so both are the 968-position computation (bitwise, and thereby shown not to be the layout);
  A's direct blocks, B's direct blocks and B's block graphs against C, and A, B and C against that morning's
    saved contract-layout actions (results/20261210-tokens/check-contract/actions_contract_561.npy) — bitwise
    required;
  C against the raw model's 968 actions (not required: two layouts of one function).
Exit status 1 when a required comparison is not bitwise.

Run on the board: ~/jetson-torch-env/bin/python results/20261210-layout-default-smoke-v3/bridge.py
"""
import pathlib
import sys

import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "pi05"))
import blocks_run  # noqa: E402
from blocks import Blocks  # noqa: E402
from layout import CompactModel, contract_model, positions  # noqa: E402

SAVED = ROOT / "results/20261210-tokens/check-contract/actions_contract_561.npy"


def flat(x):
    if isinstance(x, np.ndarray):
        return torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).reshape(-1)
    return x.detach().float().cpu().reshape(-1)


def main():
    home = pathlib.Path.home()
    sys.argv = ["blocks_run.py", "check",
                "--checkpoint", str(ROOT / "assets/vlash_pi05_libero_async5"),
                "--tokenizer", str(home / "assets/paligemma-3b-pt-224/tokenizer.model"),
                "--openpi-src", str(ROOT / "third_party/openpi/src"),
                "--smctrl", str(ROOT / "third_party/libsmctrl/libsmctrl.so"),
                "--witness", str(ROOT / "build/libsmid_witness.so"),
                "--noise-from", str(ROOT / "results/flashrt/smoke-check2/noise.npy"),
                "--out", str(HERE / "bridge-unused"), "--layout", "openpi"]
    args = blocks_run.parse_args()
    args.tpcs = [1]
    state = {"ok": True}

    def note(name, got, reference, required=True):
        got, reference = flat(got), flat(reference)
        equal, diff = bool(torch.equal(got, reference)), float((got - reference).abs().max())
        state["ok"] &= equal or not required
        mark = "        bitwise" if equal else "NOT     bitwise" if required else "        differs"
        print(f"{mark}  {name}: {equal}, max |diff| {diff:.6g}", flush=True)

    saved = np.load(SAVED)
    with torch.no_grad():
        ctx = blocks_run.setup(args)  # the observation as every runner builds it; the model as it is
        model, cfg, obs, noise = ctx["model"], ctx["cfg"], ctx["observation"], ctx["noise"]
        split = (cfg, obs, args.num_steps, args.layers_per_block, blocks_run.split_of(args))
        print(f"as loaded: sample_actions and the Blocks compute {positions(model, obs, 'openpi')[0]} positions", flush=True)
        upstream = model.sample_actions("cuda", obs, noise=noise, num_steps=args.num_steps)[0]

        wrapped = CompactModel(model, obs)  # A
        print(f"A, the wrapper: its Blocks compute {positions(model, obs, 'contract')[0]} positions", flush=True)
        a = Blocks(wrapped, *split).run_direct(noise)[0]
        note("the wrapper's sample_actions against the raw model's (the inner model's method, 968 positions)",
             wrapped.sample_actions("cuda", obs, noise=noise, num_steps=args.num_steps)[0], upstream)
        del wrapped

        assert contract_model(model) is model  # B
        c = model.sample_actions("cuda", obs, noise=noise, num_steps=args.num_steps)[0]  # C
        blocks = Blocks(model, *split)
        print(f"B, contract_model: sample_actions and the Blocks compute {positions(model, obs, 'contract')[0]} positions "
              f"(the Blocks freeze {blocks.reference_prefix.shape[1]})", flush=True)
        b = blocks.run_direct(noise)[0]
        blocks.capture()
        graphed = blocks.replay(noise)[0]

    note("A's direct blocks against C", a, c)
    note("B's direct blocks against C", b, c)
    note("B's block graphs against B's direct blocks", graphed, b)
    note("A against the saved contract-layout actions of the morning", a, saved)
    note("B against the same", b, saved)
    note("C against the same", c, saved)
    note("C against the raw model's 968 actions (two layouts of one function)", c, upstream, required=False)
    print("bridge: " + ("every required comparison is bitwise" if state["ok"] else "NOT every required comparison is bitwise"),
          flush=True)
    raise SystemExit(0 if state["ok"] else 1)


if __name__ == "__main__":
    main()
