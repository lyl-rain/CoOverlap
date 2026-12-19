#!/usr/bin/env python3
"""The buffers and the dtypes of the model's tensors, as the loaded model has them, for a record that can be
compared between boards: every buffer (rotary frequencies, position ids) with name, dtype, shape and a hash
of its bytes, and the dtype of every parameter. No checkpoint tensor is read and the GPU is not used:
buffers do not depend on the weights.

    buffer_reference.py --openpi-src DIR --checkpoint DIR --out FILE

With COOVERLAP_LEAN_LOAD unset it shows the standard construction, with COOVERLAP_LEAN_LOAD=1 the lean one
(pi05_ref.build_model), so a board that can only load the lean way is checked against one that loads the
standard way.
"""
import argparse
import hashlib
import json
import pathlib
import sys

import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pi05_ref as ref  # noqa: E402


def digest(tensor):
    """sha256 of a tensor's bytes"""
    return hashlib.sha256(tensor.detach().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--openpi-src", required=True, type=pathlib.Path)
    p.add_argument("--checkpoint", required=True, type=pathlib.Path, help="for its config.json")
    p.add_argument("--out", required=True, type=pathlib.Path)
    args = p.parse_args()

    commit = ref.openpi_commit(args.openpi_src)
    ref.openpi_jax_free.install(args.openpi_src)
    cfg = ref.Pi05Config.from_checkpoint(args.checkpoint, ref.checkpoint_layout(args.checkpoint / "model.safetensors"))
    model = ref.build_model(cfg)
    record = {
        "load": "lean" if ref.LEAN_LOAD else "standard",
        "openpi_commit": commit,
        "torch": torch.__version__,
        "config": {k: getattr(cfg, k) for k in ("action_dim", "action_horizon", "max_token_len", "dtype",
                                                "paligemma_variant", "action_expert_variant", "layout")},
        "buffers": [{"name": name, "dtype": str(buffer.dtype), "shape": list(buffer.shape),
                     "sha256": digest(buffer)} for name, buffer in model.named_buffers()],
        "parameter_dtypes": {name: str(param.dtype) for name, param in model.named_parameters()},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(record, indent=1) + "\n")
    print(f"{record['load']} construction: {len(record['buffers'])} buffers, "
          f"{len(record['parameter_dtypes'])} parameters; wrote {args.out}")


if __name__ == "__main__":
    main()
