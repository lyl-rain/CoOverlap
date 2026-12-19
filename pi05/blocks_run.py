#!/usr/bin/env python3
"""The block graphs of one π0.5 inference on the PyTorch stack: correctness, SM witness, and each block's cost.

Usage (tools/pi05_blocks.sh fills in the paths):
    blocks_run.py check --out DIR    direct blocks vs openpi; graph replay vs direct; each block captured under
                                     TPC masks: the same state after it as its base graph, and which SMs it
                                     really ran on; the whole chain under a mask. Without --smctrl only the
                                     unmasked part runs.
    blocks_run.py quota --out DIR    every block alone, on the full GPU and under TPC masks (run it locked;
                                     needs --smctrl and --witness)

The model and its input come through pi05_ref's loader, so it is the same verified checkpoint and the same
observation as every other number of this project.

--layout is the token layout the model computes (pi05/layout.py): contract by default — the layout the
experiments run in since 2026-12-10 — or openpi, 968 positions of which 561 are live, what every number
before that day was taken in. In the contract one the model's own _preprocess_observation hands every
caller — sample_actions, the blocks, the graphs — the same input: the views whose mask is true and the
prompt's own tokens. So the blocks are compared with sample_actions like with like, and a run is not
written whose blocks freeze other positions than its summary names.
"""
import argparse
import csv
import json
import pathlib
import platform
import socket
import sys
import time

import sentencepiece
import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pi05_ref as ref  # noqa: E402
from blocks import Blocks, stats, timed_ms  # noqa: E402
from partition import SmidWitness, StreamMasks  # noqa: E402
from layout import LAYOUTS, contract_model, positions  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["check", "quota"])
    p.add_argument("--checkpoint", required=True, type=pathlib.Path)
    p.add_argument("--tokenizer", required=True, type=pathlib.Path)
    p.add_argument("--openpi-src", required=True, type=pathlib.Path)
    p.add_argument("--smctrl", default=None, type=pathlib.Path,
                   help="libsmctrl.so built with this board's stream-mask offset (tools/build.sh). Without it, check "
                        "leaves out the masked graphs (a board with no libsmctrl validated for its CUDA and "
                        "driver, such as the Orin NX) and quota does not run")
    p.add_argument("--witness", default=None, type=pathlib.Path, help="libsmid_witness.so (tools/build.sh)")
    p.add_argument("--out", required=True, type=pathlib.Path)
    p.add_argument("--num-steps", type=int, default=10)
    add_split_options(p)
    p.add_argument("--seed", type=int, default=41)
    p.add_argument("--observation", type=pathlib.Path)
    p.add_argument("--state-normalized", action="store_true")
    p.add_argument("--noise-from", type=pathlib.Path)
    p.add_argument("--tpcs", default=None,
                   help="TPC quotas to test, as e.g. 1,2,4 (default: check 1,2,4; quota 1 through 7)")
    p.add_argument("--iters", type=int, default=20, help="quota: timed replays per block and quota")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--layout", choices=LAYOUTS, default="contract",
                   help="token layout the model computes: contract = only the views whose mask is true and the "
                        "prompt's own tokens (the default — the layout the experiments run in since 2026-12-10: "
                        "561 positions for the contract checkpoint's fixed input); openpi = the LIBERO inference "
                        "transforms as they are (968 positions, 561 live)")
    return p.parse_args()


def add_split_options(p):
    """How the PaliGemma language model is cut: equal blocks, or a list of layer counts per block."""
    p.add_argument("--layers-per-block", type=int, default=6, help="PaliGemma layers per block")
    p.add_argument("--block-layers", default=None,
                   help="layer counts of the PaliGemma blocks, e.g. 3,2,3,2,3,2,3 (overrides --layers-per-block)")


def split_of(args):
    """-> the layer counts per block the options name: --block-layers, else None for equal blocks."""
    return [int(x) for x in args.block_layers.split(",")] if args.block_layers else None


def make_blocks(args, ctx):
    """The Blocks object the options describe, on the model and observation every runner of this project loads.
    A caller that has put the positions its summary will name into ctx["positions_computed"] gets blocks that
    freeze exactly that many: no run is written under a layout it does not compute."""
    blocks = Blocks(ctx["model"], ctx["cfg"], ctx["observation"], args.num_steps, args.layers_per_block, split_of(args))
    if "positions_computed" in ctx and blocks.reference_prefix.shape[1] != ctx["positions_computed"]:
        raise SystemExit(f"the blocks freeze {blocks.reference_prefix.shape[1]} positions, the summary would name "
                         f"{ctx['positions_computed']} (token layout {getattr(args, 'layout', '?')})")
    return blocks


def setup(args):
    """pi05_ref's way to the model and its input: the pinned openpi, the verified checkpoint, the observation."""
    commit = ref.openpi_commit(args.openpi_src)
    ref.openpi_jax_free.install(args.openpi_src)
    torch.cuda.init()
    layout = ref.checkpoint_layout(args.checkpoint / "model.safetensors")
    cfg = ref.Pi05Config.from_checkpoint(args.checkpoint, layout)
    if layout == "vlash":  # a fixed boundary of the contract workload: the checkpoint's own denoise step count
        steps = json.loads((args.checkpoint / "config.json").read_text())["num_inference_steps"]
        if args.num_steps != steps:
            raise SystemExit(f"--num-steps {args.num_steps} is not the checkpoint's num_inference_steps {steps}")
    seconds = {}
    model, verification = ref.load_model(cfg, args.checkpoint, "cuda", seconds)
    if verification["mismatches"]:
        raise SystemExit(f"the checkpoint does not match the model: {verification['mismatches']}")
    norm_stats, norm_stats_source = ref.load_norm_stats(args.checkpoint, layout)
    sp = sentencepiece.SentencePieceProcessor(model_proto=args.tokenizer.read_bytes())
    data = (ref.load_observation(args.observation) if args.observation
            else ref.synthetic_observation(norm_stats, args.seed, contract=cfg.state_in_prompt))
    state_is_normalized = (args.state_normalized or data.get("state_is_normalized", False)
                           or (args.observation is None and cfg.state_in_prompt))
    observation, n_tokens = ref.build_observation(data, norm_stats, sp, cfg, "cuda",
                                                  state_is_normalized=state_is_normalized)
    return {"model": model, "cfg": cfg, "observation": observation, "noise": ref.inference_noise(args, cfg, "cuda"),
            "n_tokens": n_tokens, "norm_stats_source": norm_stats_source, "commit": commit,
            "load_seconds": seconds}


def compare(reference, got):
    """-> whether two tensors are bitwise equal, and their largest absolute difference"""
    reference, got = reference.detach().float().clone(), got.detach().float().clone()
    return {"bitwise_equal": bool(torch.equal(reference, got)), "max_abs_diff": float((reference - got).abs().max())}


def compare_states(reference, got):
    """The same for every buffer of a state -> bitwise_equal, max_abs_diff, and which buffers differ"""
    checks = {name: compare(reference[name], got[name]) for name in reference}
    return {"bitwise_equal": all(c["bitwise_equal"] for c in checks.values()),
            "max_abs_diff": max(c["max_abs_diff"] for c in checks.values()), "tensors_compared": len(checks),
            "differing": [name for name, c in checks.items() if not c["bitwise_equal"]]}


def same_output(blocks, name, key):
    """Block `name`'s base graph and its graph in set `key`, each run from the same state: is the state after
    both bitwise the same?"""
    before = blocks.snapshot()
    blocks.replay_block(name)
    base = blocks.snapshot()
    blocks.restore(before)
    blocks.replay_block(name, key)
    return compare_states(base, blocks.state())


def cmd_check(args, ctx, summary):
    blocks = make_blocks(args, ctx)
    noise = ctx["noise"]
    summary["blocks"] = {"names": blocks.names, "layer_blocks": blocks.layer_blocks, "num_steps": args.num_steps,
                         "block_layers": split_of(args)}
    with torch.no_grad():
        upstream = ctx["model"].sample_actions("cuda", ctx["observation"], noise=noise, num_steps=args.num_steps)[0]
        # The pieces on their own, before the whole: each against what upstream's own call produces.
        blocks.siglip()
        parts = {"siglip_embeddings": compare(blocks.reference_prefix, blocks.hidden[0])}
        action_emb, adarms_cond = blocks.suffix_parts(torch.zeros_like(blocks.x_t), torch.ones_like(blocks.timestep))
        parts["action_tokens"] = compare(blocks.reference_suffix[0], action_emb)
        parts["time_condition"] = compare(blocks.reference_suffix[3], adarms_cond)
        # The whole inference from the block functions, without graphs.
        direct = blocks.run_direct(noise)[0]
        cache_checks = [compare(reference, own) for reference, own in zip(
            blocks.reference_cache.key_cache + blocks.reference_cache.value_cache,
            blocks.cache.key + blocks.cache.value)]
        parts["prefix_cache"] = {"bitwise_equal": all(c["bitwise_equal"] for c in cache_checks),
                                 "max_abs_diff": max(c["max_abs_diff"] for c in cache_checks)}
        summary["direct_vs_openpi"] = compare(upstream, direct)
        summary["direct_pieces"] = parts

        # The same inference from the graphs.
        t0 = time.perf_counter()
        blocks.capture()
        summary["capture_seconds"] = round(time.perf_counter() - t0, 1)
        graphed = blocks.replay(noise)[0]
        summary["graph_vs_direct"] = compare(direct, graphed)
        summary["graph_repeat"] = compare(graphed, blocks.replay(noise)[0])
        summary["block_ms_unlocked"] = {
            name: stats(timed_ms(lambda n=name: blocks.replay_block(n), 10)) for name in blocks.names}
        summary["inference_ms_unlocked_graphs"] = stats(timed_ms(lambda: blocks.replay(), 10))

        # Each block captured under TPC masks: the same state after it as its base graph, and which SMs it
        # really ran on.
        records = []
        if args.smctrl:
            masks, witness = StreamMasks(args.smctrl), SmidWitness(args.witness)
            for tpcs in args.tpcs:
                stream = masks.masked_stream(masks.lowest(tpcs))
                for name in blocks.names:
                    variant = blocks.capture_block(name, (name, tpcs), stream, witness=witness)
                    variant["seen"].zero_()
                    torch.cuda.synchronize()
                    record = same_output(blocks, name, (name, tpcs))  # replays the variant; only then read `seen`
                    records.append({"block": name, "tpcs": tpcs, "expected_sms": list(range(2 * tpcs)),
                                    "seen_sms": witness.seen_sms(variant["seen"]), **record})
                masks.clear(stream)

            # The whole chain with every graph captured under a mask, against the unmasked chain.
            masked_stream = masks.masked_stream(masks.lowest(args.tpcs[0]))
            blocks.capture(key="masked", stream=masked_stream)
            summary["masked_chain"] = {"tpcs": args.tpcs[0], **compare(graphed, blocks.replay(noise, key="masked")[0])}
            masks.clear(masked_stream)
        summary["masked_blocks"] = records

    print(f"blocks {blocks.names}; prompt {ctx['n_tokens']} tokens; capture {summary['capture_seconds']} s", flush=True)
    for label, check in (("direct blocks vs openpi", summary["direct_vs_openpi"]),
                         ("graph replay vs direct", summary["graph_vs_direct"]),
                         ("graph repeat", summary["graph_repeat"])):
        print(f"  {label}: bitwise {check['bitwise_equal']}, max |diff| {check['max_abs_diff']}", flush=True)
    print("  pieces (bitwise): " + ", ".join(f"{k} {v['bitwise_equal']}" for k, v in parts.items()), flush=True)
    print("  unlocked, one replay in ms: " + ", ".join(f"{k} {v['median']:.1f}" for k, v in summary["block_ms_unlocked"].items())
          + f"; whole inference {summary['inference_ms_unlocked_graphs']['median']:.1f}", flush=True)
    for record in records:
        print(f"  {record['block']:7s} under {record['tpcs']} TPC(s): SMs seen {record['seen_sms']}, "
              f"state bitwise {record['bitwise_equal']} ({record['tensors_compared']} buffers"
              + (f", differing {record['differing']}" if record["differing"] else "") + ")", flush=True)
    chain = summary.get("masked_chain")
    if chain:
        print(f"  whole chain under {chain['tpcs']} TPC(s): bitwise "
              f"{chain['bitwise_equal']}, max |diff| {chain['max_abs_diff']}", flush=True)
    else:
        print("  masked graphs: none (no --smctrl was given for this board)", flush=True)


def cmd_quota(args, ctx, summary):
    if not (args.smctrl and args.witness):
        raise SystemExit("quota needs --smctrl and --witness: it times each block under TPC masks")
    blocks = make_blocks(args, ctx)
    blocks.capture()
    blocks.replay(ctx["noise"])  # every buffer now holds a real inference's values
    masks, witness = StreamMasks(args.smctrl), SmidWitness(args.witness)
    summary["blocks"] = {"names": blocks.names, "layer_blocks": blocks.layer_blocks, "num_steps": args.num_steps,
                         "block_layers": split_of(args)}
    # Every row replays a graph that also holds the witness node, so the full-GPU row and the masked rows differ
    # in nothing but the mask.
    plain = torch.cuda.Stream()
    for name in blocks.names:
        blocks.capture_block(name, (name, 8), plain, witness=witness)
    for tpcs in args.tpcs:
        stream = masks.masked_stream(masks.lowest(tpcs))
        for name in blocks.names:
            blocks.capture_block(name, (name, tpcs), stream, witness=witness)
        masks.clear(stream)

    rows = []
    for quota in [8, *args.tpcs]:
        for name in blocks.names:
            key = (name, quota)
            seen = blocks.sets[key][name]["seen"]
            seen.zero_()
            blocks.replay_block(name, key)
            torch.cuda.synchronize()
            rows.append({"block": name, "tpcs": quota, "sms": 2 * quota, "seen_sms": witness.seen_sms(seen),
                         **stats(timed_ms(lambda: blocks.replay_block(name, key), args.iters, args.warmup))})
    summary["quota"] = rows
    with open(args.out / "quota.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[n for n in rows[0] if n != "seen_sms"] + ["seen_sms"])
        writer.writeheader()
        writer.writerows({**row, "seen_sms": " ".join(map(str, row["seen_sms"]))} for row in rows)
    quota = {}
    for row in rows:
        quota.setdefault(row["block"], {})[row["tpcs"]] = row["median"]
    summary["quota_median_ms"] = quota
    print(f"prompt {ctx['n_tokens']} tokens; {args.iters} replays per cell, median ms", flush=True)
    for name, values in quota.items():
        print(f"  {name:7s}: " + "  ".join(f"{tpcs} TPC {ms:7.2f}" for tpcs, ms in values.items()), flush=True)
    for row in rows:
        if row["seen_sms"] != list(range(row["sms"])):
            print(f"  NOTE {row['block']} under {row['tpcs']} TPC(s): ran on SMs {row['seen_sms']}, "
                  f"expected {list(range(row['sms']))}", flush=True)


def main():
    args = parse_args()
    if args.tpcs is None:
        args.tpcs = [1, 2, 4] if args.mode == "check" else [1, 2, 3, 4, 5, 6, 7]
    else:
        args.tpcs = [int(x) for x in args.tpcs.split(",")]
    args.out.mkdir(parents=True, exist_ok=True)
    ctx = setup(args)
    if args.layout == "contract":  # the model itself hands every caller the input of the contract layout
        contract_model(ctx["model"])
    computed, live = positions(ctx["model"], ctx["observation"], args.layout)
    ctx["positions_computed"] = computed
    summary = {
        "environment": {
            "host": socket.gethostname(), "python": platform.python_version(), "torch": torch.__version__,
            "device": torch.cuda.get_device_name(0), "openpi_commit": ctx["commit"],
            "checkpoint": str(args.checkpoint), "checkpoint_layout": ctx["cfg"].layout,
            "config": {k: getattr(ctx["cfg"], k) for k in ("action_horizon", "action_dim", "max_token_len")},
            "norm_stats": ctx["norm_stats_source"], "prompt_tokens": ctx["n_tokens"],
            "token_layout": args.layout, "positions_computed": computed, "positions_live": live,
            "num_steps": args.num_steps, "layers_per_block": args.layers_per_block, "block_layers": split_of(args),
            "smctrl": str(args.smctrl), "witness": str(args.witness),
            "kernels": "openpi eager kernels, each block one CUDA graph over fixed buffers",
            "load_seconds": {k: round(v, 1) for k, v in ctx["load_seconds"].items()},
        },
    }
    print(f"loaded; token layout {args.layout}: {computed} positions computed, {live} live; "
          f"prompt {ctx['n_tokens']} tokens; noise {tuple(ctx['noise'].shape)}", flush=True)
    if args.mode == "check":
        cmd_check(args, ctx, summary)
    else:
        cmd_quota(args, ctx, summary)
    (args.out / f"summary_{args.mode}.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"wrote {args.out / f'summary_{args.mode}.json'}", flush=True)
    failed = failed_checks(summary)
    if failed:
        raise SystemExit(f"not as it should be: {failed}")


def failed_checks(summary):
    """-> the checks that did not pass: a comparison that is not bitwise equal, or a masked graph that did not
    run on the SMs its quota names"""
    failed = [name for name in ("direct_vs_openpi", "graph_vs_direct", "graph_repeat", "masked_chain")
              if summary.get(name, {}).get("bitwise_equal") is False]
    failed += [f"piece {name}" for name, check in summary.get("direct_pieces", {}).items()
               if check["bitwise_equal"] is False]
    for record in summary.get("masked_blocks", []):
        if not record["bitwise_equal"]:
            failed.append(f"masked {record['block']} under {record['tpcs']} TPC(s): differs in {record['differing']}")
        if record["seen_sms"] != record["expected_sms"]:
            failed.append(f"{record['block']} under {record['tpcs']} TPC(s) ran on SMs {record['seen_sms']}")
    failed += [f"{r['block']} under {r['tpcs']} TPC(s) ran on SMs {r['seen_sms']}, expected {list(range(r['sms']))}"
               for r in summary.get("quota", []) if r["seen_sms"] != list(range(r["sms"]))]
    return failed


if __name__ == "__main__":
    main()
