#!/usr/bin/env python3
"""The block runners of this project in one of the two token layouts (layout.py), without modifying them.

    layout_run.py check --layout contract --out DIR   is the contract layout the same computation? (not locked)
    layout_run.py quota --layout contract --out DIR   blocks_run.py's quota response in that layout (run locked)
    layout_run.py pair  --layout contract --out DIR   pair_run.py's own main(), which has --layout itself (run locked)

The runners get the model through layout.CompactModel, which changes only what _preprocess_observation hands back.

check, beyond what blocks_run.py check tests inside the layout (the direct blocks against the graphs, each
block under TPC masks), answers whether the layout is the same computation:
  1. dead positions are dead — upstream's whole inference, once as the runner builds the input and once with
     other contents in the masked view and in the padded prompt positions, is the same bits;
  2. the layout against upstream — the prefix embeddings, every layer's key/value cache and the action chunk,
     live positions against live positions; and the same figures for a change of length that involves no layout
     (openpi's own with 50 more padded prompt positions), which shows what another shape costs in kernel
     numerics on its own;
  3. (--reference) the three against the actions another implementation gives for the same observation and
     noise, e.g. FlashRT's results/flashrt/smoke-check2/actions_norm.npy. The three action chunks are saved.

Usage (tools/pi05_layout.sh fills in the paths); the other options are those of blocks_run.py and pair_run.py.
"""
import argparse
import copy
import json
import pathlib
import platform
import socket
import sys

import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import blocks_run  # noqa: E402
from blocks import Blocks  # noqa: E402
from layout import LAYOUTS, handed_model, positions, split_of, split_options  # noqa: E402


def parse_own():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["check", "quota"])
    p.add_argument("--layout", choices=LAYOUTS, default="contract")
    p.add_argument("--checkpoint", required=True, type=pathlib.Path)
    p.add_argument("--tokenizer", required=True, type=pathlib.Path)
    p.add_argument("--openpi-src", required=True, type=pathlib.Path)
    p.add_argument("--smctrl", required=True, type=pathlib.Path)
    p.add_argument("--witness", required=True, type=pathlib.Path)
    p.add_argument("--out", required=True, type=pathlib.Path)
    p.add_argument("--num-steps", type=int, default=10)
    split_options(p)
    p.add_argument("--seed", type=int, default=41)
    p.add_argument("--observation", type=pathlib.Path)
    p.add_argument("--state-normalized", action="store_true")
    p.add_argument("--noise-from", type=pathlib.Path)
    p.add_argument("--tpcs", default=None, help="quota: TPC quotas to test, as e.g. 1,2,4 (default 1 through 7)")
    p.add_argument("--iters", type=int, default=20, help="quota: timed replays per block and quota")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--reference", type=pathlib.Path,
                   help="check: .npy [action_horizon, action_dim] of the same observation and noise from elsewhere")
    return p.parse_args()


def setup_in_layout(args):
    """blocks_run.setup, with the model the runners see handed its input in the layout."""
    ctx = blocks_run.setup(args)
    ctx["raw_model"] = ctx["model"]
    ctx["model"] = handed_model(ctx["raw_model"], ctx["observation"], args.layout)
    return ctx


def environment(args, ctx):
    computed, live = positions(ctx["raw_model"], ctx["observation"], args.layout)
    return {
        "host": socket.gethostname(), "python": platform.python_version(), "torch": torch.__version__,
        "device": torch.cuda.get_device_name(0), "openpi_commit": ctx["commit"],
        "checkpoint": str(args.checkpoint), "checkpoint_layout": ctx["cfg"].layout,
        "token_layout": args.layout, "positions_computed": computed, "positions_live": live,
        "prompt_tokens": ctx["n_tokens"],
        "config": {k: getattr(ctx["cfg"], k) for k in ("action_horizon", "action_dim", "max_token_len")},
        "norm_stats": ctx["norm_stats_source"], "num_steps": args.num_steps,
        "layers_per_block": args.layers_per_block, "block_layers": split_of(args),
        "smctrl": str(args.smctrl), "witness": str(args.witness),
        "kernels": "openpi eager kernels, each block one CUDA graph over fixed buffers",
        "load_seconds": {k: round(v, 1) for k, v in ctx["load_seconds"].items()},
    }


def same_bits(a, b):
    """-> whether two tensors are bitwise equal, and their largest absolute difference"""
    a, b = a.detach().float().clone(), b.detach().float().clone()
    return {"bitwise_equal": bool(torch.equal(a, b)), "max_abs_diff": float((a - b).abs().max())}


def perturbed(model, observation):
    """The same observation with other contents where the model does not read: random pixels in the masked
    view, random token ids in the padded prompt positions. The masks are not touched."""
    other = copy.copy(observation)
    other.images = dict(observation.images)
    generator = torch.Generator(device=observation.state.device).manual_seed(1234)
    changed = []
    for name, mask in observation.image_masks.items():
        if not bool(mask.all()):
            image = observation.images[name]
            other.images[name] = torch.rand(image.shape, generator=generator, device=image.device,
                                            dtype=image.dtype) * 2.0 - 1.0
            changed.append(f"pixels of view {name}")
    dead = ~observation.tokenized_prompt_mask[0].bool()
    tokens = observation.tokenized_prompt.clone()
    if bool(dead.any()):
        vocabulary = model.paligemma_with_expert.paligemma.language_model.config.vocab_size
        tokens[:, dead] = torch.randint(0, vocabulary, (int(dead.sum()),), generator=generator, device=tokens.device)
        changed.append(f"{int(dead.sum())} padded prompt token positions")
    return other, changed


def longer_prompt(observation, extra=50):
    """The same observation with `extra` more padded prompt positions: openpi's layout at another length. Like
    the padded positions it already has, no live position reads them."""
    other = copy.copy(observation)
    b = observation.tokenized_prompt.shape[0]
    other.tokenized_prompt = torch.cat(
        [observation.tokenized_prompt, observation.tokenized_prompt.new_zeros((b, extra))], dim=1)
    other.tokenized_prompt_mask = torch.cat(
        [observation.tokenized_prompt_mask, observation.tokenized_prompt_mask.new_zeros((b, extra))], dim=1)
    return other


def kv_difference(keys, values, own_keys, own_values):
    """Per layer, the largest |difference| over the live positions of a key or of a value -> the three figures."""
    layers = [max(float((k.float() - own_k.float()).abs().max()), float((v.float() - own_v.float()).abs().max()))
              for k, v, own_k, own_v in zip(keys, values, own_keys, own_values)]
    return {"kv_max_abs_diff_by_layer": [round(x, 5) for x in layers], "kv_max_abs_diff": max(layers),
            "kv_layers_bitwise_equal": sum(x == 0.0 for x in layers), "kv_layers": len(layers)}


def against(got, reference):
    """An action chunk against another implementation's, over the LIBERO dimensions (0-5), the gripper (6) and
    the padding (7-31): the figures of the FlashRT cross-check (results/pi05-runs/contract-xcheck)."""
    got, reference = np.asarray(got, dtype=np.float64), np.asarray(reference, dtype=np.float64)
    if got.shape != reference.shape:
        return {"shapes": [list(got.shape), list(reference.shape)], "note": "shapes differ; not compared"}
    out = {"mean_abs_diff": round(float(np.abs(got - reference).mean()), 4),
           "max_abs_diff": round(float(np.abs(got - reference).max()), 4),
           "bitwise_equal": bool(np.array_equal(got, reference))}
    for label, dims in (("dims_0_5", range(0, 6)), ("dim_6_gripper", range(6, 7)), ("dims_7_31", range(7, got.shape[1]))):
        correlations = [float(np.corrcoef(got[:, d], reference[:, d])[0, 1]) for d in dims
                        if got[:, d].std() > 0 and reference[:, d].std() > 0]
        diff = np.abs(got[:, list(dims)] - reference[:, list(dims)])
        out[label] = {"corr_min": round(min(correlations), 4) if correlations else None,
                      "mean_abs_diff": round(float(diff.mean()), 4), "max_abs_diff": round(float(diff.max()), 4)}
    return out


def cmd_check(args, ctx, summary):
    model, raw, cfg, observation, noise = ctx["model"], ctx["raw_model"], ctx["cfg"], ctx["observation"], ctx["noise"]
    if args.tpcs is None:
        args.tpcs = [1, 2, 4]  # blocks_run.py check's own default
    else:
        args.tpcs = [int(x) for x in args.tpcs.split(",")]
    blocks_run.cmd_check(args, ctx, summary)  # inside the layout: direct blocks, graphs, each block under masks
    if args.layout != "openpi":
        # Not "the same bits as openpi's whole inference" here: ctx["model"].sample_actions is what the
        # wrapper's __getattr__ hands over — the inner model's method, which computes the runner-built input
        # in 968 positions — so blocks_run.py compared two layouts of one function. The blocks against a
        # sample_actions of the same layout is tools/pi05_blocks.sh check (the default).
        summary["layout_vs_upstream_actions"] = summary.pop("direct_vs_openpi")

    with torch.no_grad():
        upstream = raw.sample_actions("cuda", observation, noise=noise, num_steps=args.num_steps)[0]
        other, changed = perturbed(raw, observation)
        again = raw.sample_actions("cuda", other, noise=noise, num_steps=args.num_steps)[0]
        summary["dead_positions"] = {"changed": changed, **same_bits(upstream, again)}

        blocks = Blocks(model, cfg, observation, args.num_steps, args.layers_per_block, split_of(args))
        full = Blocks(raw, cfg, observation, args.num_steps, args.layers_per_block, split_of(args))
        embs, pad_masks, _ = raw.embed_prefix(*raw._preprocess_observation(observation, train=False)[:4])
        live = pad_masks[0].bool()
        live_rows = torch.nonzero(live).flatten()  # the live positions, usable on a longer sequence too
        blocks.siglip()
        for block_index in range(len(blocks.layer_blocks)):
            blocks.paligemma(block_index)
        reference_kv = torch.cat([k[0, 0][live].float().flatten() for k in full.reference_cache.key_cache])
        upstream_keys = [k[0, 0][live] for k in full.reference_cache.key_cache]
        upstream_values = [v[0, 0][live] for v in full.reference_cache.value_cache]
        summary["layout_vs_upstream_prefix"] = {
            "live_positions": int(live.sum()), "layout_positions": int(blocks.reference_prefix.shape[1]),
            "upstream_positions": int(embs.shape[1]),
            "embeddings_of_live_positions": same_bits(embs[0][live], blocks.hidden[0][0]),
            # In the contract layout the cache holds exactly the live rows, in upstream's order; in upstream's
            # own layout they are the rows `live_rows` names.
            **kv_difference(upstream_keys, upstream_values,
                            [k[0, 0] if args.layout == "contract" else k[0, 0][live_rows] for k in blocks.cache.key],
                            [v[0, 0] if args.layout == "contract" else v[0, 0][live_rows] for v in blocks.cache.value]),
            "upstream_kv_max_abs": float(reference_kv.abs().max())}
        direct = blocks.run_direct(noise)[0]
        # The same figures for a change of length that involves no layout: openpi's own with 50 more padded
        # prompt positions. What another shape costs in kernel numerics, on its own.
        longer = longer_prompt(observation)
        padded = raw.sample_actions("cuda", longer, noise=noise, num_steps=args.num_steps)[0]
        longer_blocks = Blocks(raw, cfg, longer, args.num_steps, args.layers_per_block, split_of(args))
        summary["padding_length_noise"] = {
            "positions": int(longer_blocks.reference_prefix.shape[1]),
            **kv_difference(upstream_keys, upstream_values,
                            [k[0, 0][live_rows] for k in longer_blocks.reference_cache.key_cache],
                            [v[0, 0][live_rows] for v in longer_blocks.reference_cache.value_cache])}
        outputs = {f"upstream_{embs.shape[1]}": upstream,
                   f"{args.layout}_{blocks.reference_prefix.shape[1]}": direct,
                   f"padded_{longer_blocks.reference_prefix.shape[1]}": padded}
        names = list(outputs)
        summary["actions_between"] = {
            f"{a} vs {b}": against(outputs[a].float().cpu().numpy(), outputs[b].float().cpu().numpy())
            for i, a in enumerate(names) for b in names[i + 1:]}
        for name, tensor in outputs.items():
            np.save(args.out / f"actions_{name}.npy", tensor.float().cpu().numpy())
        if args.reference:
            reference = np.load(args.reference)
            summary["against_reference"] = {"file": str(args.reference), **{
                name: against(tensor.float().cpu().numpy(), reference) for name, tensor in outputs.items()}}

    d = summary["dead_positions"]
    print(f"  1. dead positions are dead: upstream's inference with other contents in {d['changed']} is bitwise "
          f"{d['bitwise_equal']}, max |diff| {d['max_abs_diff']}", flush=True)
    p, n = summary["layout_vs_upstream_prefix"], summary["padding_length_noise"]
    print(f"  2. the {args.layout} layout ({p['layout_positions']} positions) against upstream's ({p['upstream_positions']}): "
          f"embeddings of the {p['live_positions']} live positions bitwise {p['embeddings_of_live_positions']['bitwise_equal']}; "
          f"key/value cache per layer, max |diff| {p['kv_max_abs_diff_by_layer']}", flush=True)
    print(f"     the same figures for a change of length that involves no layout — {n['positions']} positions, 50 more padded "
          f"prompt tokens — per layer, max |diff| {n['kv_max_abs_diff_by_layer']}", flush=True)
    for pair, entry in summary["actions_between"].items():
        print(f"     actions, {pair}: dims 0-5 mean |diff| {entry['dims_0_5']['mean_abs_diff']}, max |diff| "
              f"{entry['dims_0_5']['max_abs_diff']}, corr min {entry['dims_0_5']['corr_min']}; gripper (dim 6) max |diff| "
              f"{entry['dim_6_gripper']['max_abs_diff']}", flush=True)
    if "against_reference" in summary:
        r = summary["against_reference"]
        for name, entry in r.items():
            if isinstance(entry, dict) and "mean_abs_diff" in entry:
                print(f"  3. {name} against {r['file']}: dims 0-5 corr min {entry['dims_0_5']['corr_min']}, mean |diff| "
                      f"{entry['dims_0_5']['mean_abs_diff']}, max |diff| {entry['dims_0_5']['max_abs_diff']}; gripper (dim 6) max "
                      f"|diff| {entry['dim_6_gripper']['max_abs_diff']}", flush=True)


def cmd_quota(args, ctx, summary):
    if args.tpcs is None:
        args.tpcs = [1, 2, 3, 4, 5, 6, 7]
    else:
        args.tpcs = [int(x) for x in args.tpcs.split(",")]
    blocks_run.cmd_quota(args, ctx, summary)


def run_blocks(args):
    args.out.mkdir(parents=True, exist_ok=True)
    ctx = setup_in_layout(args)
    summary = {"environment": environment(args, ctx)}
    e = summary["environment"]
    print(f"loaded; token layout {args.layout}: {e['positions_computed']} positions computed, {e['positions_live']} live; "
          f"prompt {ctx['n_tokens']} tokens; noise {tuple(ctx['noise'].shape)}", flush=True)
    if args.mode == "check":
        cmd_check(args, ctx, summary)
    else:
        cmd_quota(args, ctx, summary)
    (args.out / f"summary_{args.mode}.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"wrote {args.out / f'summary_{args.mode}.json'}", flush=True)
    failed = blocks_run.failed_checks(summary)
    if failed:
        raise SystemExit(f"not as it should be: {failed}")


def run_pair(rest):
    """pair_run.py's own main(): it has --layout itself, contract by default, and gives the model that layout by
    itself (layout.contract_model). `rest` is its options, passed on as they are."""
    import pair_run

    sys.argv = ["pair_run.py", *rest]
    pair_run.main()


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "pair":
        run_pair(sys.argv[2:])
        return
    run_blocks(parse_own())


if __name__ == "__main__":
    main()
