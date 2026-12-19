#!/usr/bin/env python3
"""Diagnose the smoke's init-proof failure: two Blocks instances (the life cycle's two versions) on the same
weights, the same input and the same noise must run bitwise-equal direct inferences — the smoke says they do not
(max |diff| 9.9e-2). This script runs both versions block by block on the board and prints the FIRST buffers that
diverge, so the cause is one read away (construction asymmetry, shared-module state, or kernel nondeterminism).

Usage (on the board, through tools/hold_board.sh): diag_versions.py <replay_run.py's usual paths...>
It takes the same arguments as replay_run.py (paths, --layout, split, seed) plus --steps."""
import sys
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import torch  # noqa: E402
from blocks_run import setup, split_of  # noqa: E402
from layout import handed_model  # noqa: E402
from replay_run import Replay  # noqa: E402


def diff(a, b):
    d = (a.float() - b.float()).abs().max().item()
    return d


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True, type=pathlib.Path)
    p.add_argument("--tokenizer", required=True, type=pathlib.Path)
    p.add_argument("--openpi-src", required=True, type=pathlib.Path)
    p.add_argument("--smctrl", type=pathlib.Path, default=None)
    p.add_argument("--witness", type=pathlib.Path, default=None)
    p.add_argument("--num-steps", type=int, default=10)
    p.add_argument("--layers-per-block", type=int, default=6)
    p.add_argument("--block-layers", default="3,2,3,2,3,2,3")
    p.add_argument("--layout", default="contract")
    p.add_argument("--seed", type=int, default=41)
    p.add_argument("--observation", type=pathlib.Path, default=None)
    p.add_argument("--state-normalized", action="store_true")
    p.add_argument("--noise-from", type=pathlib.Path, default=None)
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--lifecycle", action="store_true")
    p.add_argument("--versions", type=int, default=2)
    p.add_argument("--alternating-inputs", action="store_true")
    p.add_argument("--refresh-restart", action="store_true")
    args = p.parse_args()
    args.co_run = "serial"
    args.mark_steps = False
    args.interference = ""
    ctx = setup(args)
    ctx["raw_model"], ctx["model"] = ctx["model"], handed_model(ctx["model"], ctx["observation"], args.layout)
    replay = Replay(ctx, args, None, None)
    lc = replay.lifecycle
    v0, v1 = replay.versions
    print(f"versions built; blocks {replay.blocks}", flush=True)

    # 1. the construction-time buffers, instance against instance
    for label, a, b in (("images[0]", v0.images[0], v1.images[0]),
                        ("lang_tokens", v0.lang_tokens, v1.lang_tokens),
                        ("prefix_mask", v0.prefix_mask, v1.prefix_mask),
                        ("step_mask", v0.step_mask, v1.step_mask),
                        ("cos", v0.cos, v1.cos), ("sin", v0.sin, v1.sin),
                        ("hidden0", v0.hidden[0], v1.hidden[0]),
                        ("prefix emb (reference)", v0.reference_prefix, v1.reference_prefix)):
        d = diff(a, b)
        print(f"  construction {label:24s} max|diff| {d:.3e}", flush=True)

    # 2. the run, block by block, on both versions in lock step; report the first divergence of each block
    def state_of(block):
        return {name: t.clone() for name, t in block.state().items()}

    def cmp_states(sa, sb, label):
        bad = []
        for name in sa:
            d = diff(sa[name], sb[name])
            if d != 0.0:
                bad.append((name, d))
        print(f"  after {label:8s}: {'all ' + str(len(sa)) + ' buffers bitwise equal' if not bad else bad[:6]}", flush=True)
        return bad

    noise = replay.noise
    for block in v0.prefix:
        with torch.no_grad():
            for v in (v0, v1):
                if block == "siglip":
                    v.x_t.copy_(noise)
                v.body(block)()
        cmp_states(state_of(v0), state_of(v1), block)
    with torch.no_grad():
        for v in (v0, v1):
            v.x_t.copy_(noise)
            for k in range(args.steps):
                v.timestep.copy_(v.times[k])
                v.expert()
    cmp_states(state_of(v0), state_of(v1), "expert")

    # 3. the init-proof's exact sequence: openpi's own call on the shared model first, then each version's
    #    run_direct — the smoke's failing order. Watch the shared attention-implementation flag as it goes.
    pair_cfg = replay.vlm.pair.paligemma.language_model.config
    print(f"  flag before sample_actions: {pair_cfg._attn_implementation}", flush=True)
    with torch.no_grad():
        upstream = ctx["model"].sample_actions("cuda", ctx["observation"], noise=noise, num_steps=args.steps)[0]
    print(f"  flag after  sample_actions: {pair_cfg._attn_implementation}", flush=True)
    d0 = v0.run_direct(noise)
    print(f"  flag after  v0 run_direct: {pair_cfg._attn_implementation}", flush=True)
    d1 = v1.run_direct(noise)
    print(f"  flag after  v1 run_direct: {pair_cfg._attn_implementation}", flush=True)
    print(f"  run_direct v0 vs v1: max|diff| {diff(d0, d1):.3e}", flush=True)
    print(f"  v0 vs openpi: {diff(upstream, d0[0]):.3e}   v1 vs openpi: {diff(upstream, d1[0]):.3e}", flush=True)
    pair_cfg._attn_implementation = "eager"  # noqa: SLF001
    d0 = v0.run_direct(noise)
    d1 = v1.run_direct(noise)
    print(f"  flag pinned eager: v0 vs v1 max|diff| {diff(d0, d1):.3e}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
