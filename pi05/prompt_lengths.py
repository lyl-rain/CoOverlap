#!/usr/bin/env python3
"""How long the prompt of the fixed workload is. Task book §1.1 asks for the token count to be queried from
the model and the input — with the contract checkpoint it is not a constant.

The runner writes the normalized robot state into the prompt as 8 bin numbers (pi05_ref.tokenize_prompt), and
SentencePiece cuts those numbers into two to four pieces each. The prompt's token count therefore moves with
the state, and with it the contract layout's length (2 × 256 + prompt tokens). The fixed workload's input is
one draw of that fixture (pi05_ref.synthetic_observation: uniform in [-1, 1], 8 values, seed 41).

    prompt_lengths.py --tokenizer FILE [--samples N] [--seed S] [--out FILE]

  that input's state and token count, then the count over N states drawn the way the fixture draws its one.
CPU only: the tokenizer and nothing of the model. tools/pi05_prompt_lengths.sh fills in the paths.
"""
import argparse
import collections
import json
import os
import pathlib
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # nothing here needs the GPU, nor its context
import numpy as np  # noqa: E402
import sentencepiece  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from pi05_ref import CONTRACT_PROMPT, synthetic_observation, tokenize_prompt  # noqa: E402

FIXED_SEED = 41  # the seed of the synthetic observation every run of this record loads
MAX_LEN = 200  # tokenizer_max_length of the contract checkpoint's config
VIEWS, TOKENS_PER_VIEW = 2, 256


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tokenizer", required=True, type=pathlib.Path)
    p.add_argument("--samples", type=int, default=4000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=pathlib.Path)
    return p.parse_args()


def count(sp, state):
    """The prompt's token count for one normalized state — the runner's own tokenize_prompt."""
    tokens, mask = tokenize_prompt(CONTRACT_PROMPT, sp, MAX_LEN, state=state)
    live = int(sum(mask))
    return live, [sp.IdToPiece(i) for i in tokens[:live]]


def main():
    args = parse_args()
    sp = sentencepiece.SentencePieceProcessor(model_proto=args.tokenizer.read_bytes())
    # the fixture draws its two images before its state: take the state from the fixture itself
    fixed_state = synthetic_observation(None, FIXED_SEED, contract=True)["observation/state"]
    fixed, fixed_pieces = count(sp, fixed_state)
    rng = np.random.RandomState(args.seed)
    lengths = [count(sp, rng.uniform(-1.0, 1.0, 8).astype(np.float32))[0] for _ in range(args.samples)]
    histogram = collections.Counter(lengths)
    most = sorted(histogram.items(), key=lambda kv: (-kv[1], kv[0]))
    bins = np.digitize(fixed_state, bins=np.linspace(-1, 1, 256 + 1)[:-1]) - 1
    summary = {
        "prompt": CONTRACT_PROMPT,
        "tokenizer": str(args.tokenizer),
        "fixed_input": {"seed": FIXED_SEED, "state": [float(x) for x in fixed_state], "bins": [int(b) for b in bins],
                        "tokens": fixed, "pieces": fixed_pieces},
        "over_states": {"samples": args.samples, "seed": args.seed,
                        "drawn_like": "as pi05_ref.synthetic_observation(contract=True) draws the fixture's state: "
                                 "uniform(-1, 1) over 8 values (there after two image arrays)",
                        "min": min(lengths), "max": max(lengths),
                        "median": float(np.median(lengths)), "mean": float(np.mean(lengths)),
                        "histogram": {str(k): histogram[k] for k in sorted(histogram)},
                        "most_frequent": [{"tokens": k, "share": n / args.samples} for k, n in most[:3]],
                        "share_equal_to_the_fixed_input": histogram[fixed] / args.samples},
        "contract_layout_length": {"fixed_input": VIEWS * TOKENS_PER_VIEW + fixed,
                                   "min": VIEWS * TOKENS_PER_VIEW + min(lengths),
                                   "max": VIEWS * TOKENS_PER_VIEW + max(lengths),
                                   "note": "2 views × 256 + prompt tokens; the openpi layout stays at "
                                           f"{MAX_LEN} + 3 × {TOKENS_PER_VIEW} for every state (padded, third view masked)"},
    }
    print(f"prompt: {CONTRACT_PROMPT!r}")
    print(f"the fixed input (seed {FIXED_SEED}): state bins {summary['fixed_input']['bins']} -> {fixed} tokens; "
          f"pieces of its state: {' '.join(fixed_pieces[fixed_pieces.index('▁State') + 2:-5])}", flush=True)
    print(f"over {args.samples} states drawn like that fixture draws its one: {min(lengths)} to {max(lengths)} tokens, "
          f"median {summary['over_states']['median']:.0f}; most frequent "
          + ", ".join(f"{m['tokens']} ({m['share']:.0%})" for m in summary['over_states']['most_frequent'])
          + f"; {summary['over_states']['share_equal_to_the_fixed_input']:.1%} give the fixed input's {fixed}", flush=True)
    print(f"contract layout (2 × 256 + prompt): {summary['contract_layout_length']['fixed_input']} positions for the fixed "
          f"input, {summary['contract_layout_length']['min']} to {summary['contract_layout_length']['max']} over these states",
          flush=True)
    if args.out:
        args.out.write_text(json.dumps(summary, indent=2) + "\n")
        print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
