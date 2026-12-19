#!/usr/bin/env python3
"""Task book §1.1: the token counts of the fixed workload, queried from the model and its input.

Nothing here is taken from a paper, a config comment or another stack. The checkpoint is loaded the way every
runner of this project loads it (blocks_run.setup), and then

  config    what the model objects say: image size and patch, layers, widths, heads, the padded prompt length
  input     the observation as tensors: the prompt's text and tokens, the views, which of them are masked
  layouts   how many positions openpi's embed_prefix builds from that input ("openpi": three camera slots and
            the padded prompt) and in the contract layout ("contract": the views that exist and the prompt's
            own tokens — what FlashRT runs for this checkpoint, see layout.py); what each position may read;
            the key/value cache the Expert reads; how long the Expert's own sequence is
  blocks    per block and layout, from the operators that really run in one direct call: the matrix products
            with their M, K, N, the FLOPs, the bytes of weights and the bytes of tensors moved — what a
            roofline needs (bounds_run.py measures the peaks and the products themselves)
  flashrt   (--flashrt, --tokenizer) the same counts asked of FlashRT's own frontend for this checkpoint

Usage (tools/pi05_tokens.sh fills in the paths): tokens_run.py --out DIR
No timing here; it need not run locked.
"""
import argparse
import json
import logging
import os
import pathlib
import platform
import socket
import sys
from collections import Counter

import sentencepiece
import torch
from torch.utils._python_dispatch import TorchDispatchMode

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pi05_ref as ref  # noqa: E402
from blocks import Blocks  # noqa: E402
from blocks_run import setup  # noqa: E402
from layout import LAYOUTS, CompactModel, handed_model, split_of, split_options  # noqa: E402

# The matrix products: the operators through which openpi's eager model asks for one.
GEMMS = ("aten.linear", "aten.addmm", "aten.mm", "aten.matmul", "aten.bmm", "aten.baddbmm")
# Operators that only hand out another view of the same storage move nothing.
VIEWS = ("aten.view", "aten.reshape", "aten.expand", "aten.permute", "aten.transpose", "aten.t", "aten.as_strided",
         "aten.detach", "aten.alias", "aten.unsqueeze", "aten.squeeze", "aten.select", "aten.slice", "aten.split",
         "aten.split_with_sizes", "aten.unbind", "aten.lift", "aten._unsafe_view")
# What F.scaled_dot_product_attention and a convolution arrive as: the fused attention's backend kernel (the
# choice is made before a dispatch mode sees it) and the convolution behind nn.Conv2d.
ATTENTION = ("aten.scaled_dot_product_attention", "aten._scaled_dot_product_flash_attention",
             "aten._scaled_dot_product_flash_attention_for_cpu", "aten._scaled_dot_product_efficient_attention",
             "aten._scaled_dot_product_cudnn_attention")
CONVOLUTION = ("aten.conv2d", "aten.convolution")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True, type=pathlib.Path)
    p.add_argument("--tokenizer", required=True, type=pathlib.Path)
    p.add_argument("--openpi-src", required=True, type=pathlib.Path)
    p.add_argument("--out", required=True, type=pathlib.Path)
    p.add_argument("--num-steps", type=int, default=10)
    split_options(p)
    p.add_argument("--seed", type=int, default=41)
    p.add_argument("--observation", type=pathlib.Path)
    p.add_argument("--state-normalized", action="store_true")
    p.add_argument("--noise-from", type=pathlib.Path)
    p.add_argument("--flashrt", type=pathlib.Path, help="FlashRT tree that holds the flash_rt package")
    return p.parse_args()


def mib(n):
    return round(n / 2**20, 2)


def shape_of(module, name):
    part = getattr(module, name, None)
    return list(part.weight.shape) if part is not None else None


def runs_of(flags):
    """-> [(value, length), ...]: the runs of equal values in a list of booleans"""
    out, start = [], 0
    for i in range(1, len(flags) + 1):
        if i == len(flags) or bool(flags[i]) != bool(flags[start]):
            out.append((bool(flags[start]), i - start))
            start = i
    return out


def model_config(model, cfg):
    """The shapes the model objects carry: the vision tower, the two language models, the head modules."""
    pair = model.paligemma_with_expert
    vision, text, expert = (pair.paligemma.vision_tower.config, pair.paligemma.language_model.config,
                            pair.gemma_expert.config)
    layer, xlayer = pair.paligemma.language_model.layers[0], pair.gemma_expert.model.layers[0]
    fields = ("hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads",
              "head_dim", "vocab_size")

    def language(config, block):
        return {**{f: getattr(config, f, None) for f in fields},
                "attention_projections": {n: shape_of(block.self_attn, n) for n in ("q_proj", "k_proj", "v_proj", "o_proj")},
                "mlp_projections": {n: shape_of(block.mlp, n) for n in ("gate_proj", "up_proj", "down_proj")}}

    embeddings = pair.paligemma.vision_tower.vision_model.embeddings
    return {
        "checkpoint_config": {"action_horizon": cfg.action_horizon, "action_dim": cfg.action_dim,
                              "max_token_len": cfg.max_token_len, "dtype": cfg.dtype,
                              "state_in_prompt": cfg.state_in_prompt},
        "vision_tower": {**{f: getattr(vision, f, None) for f in
                            ("image_size", "patch_size", "num_channels", "hidden_size", "intermediate_size",
                             "num_hidden_layers", "num_attention_heads")},
                         "patch_embedding_weight": list(embeddings.patch_embedding.weight.shape),
                         "position_embedding_weight": list(embeddings.position_embedding.weight.shape)},
        "paligemma": language(text, layer),
        "expert": language(expert, xlayer),
        "heads": {n: shape_of(model, n) for n in ("action_in_proj", "action_out_proj", "time_mlp_in", "time_mlp_out")},
    }


def parameter_bytes(model):
    """Weight bytes per part of the model and dtype (the tied embedding is one parameter)."""
    out = {}
    for name, p in model.named_parameters():
        part = ("vision_tower" if ".vision_tower." in name else "expert" if ".gemma_expert." in name
                else "paligemma" if ".paligemma." in name else "heads")
        key = f"{part}:{p.dtype}"
        out[key] = out.get(key, 0) + p.numel() * p.element_size()
    return {k: {"MiB": mib(v), "bytes": v} for k, v in sorted(out.items())}


def layout_parts(model, observation, layout):
    """What _preprocess_observation returns in a layout, the model handed that layout's input."""
    handed = handed_model(model, observation, layout)
    return handed._preprocess_observation(observation, train=False), handed


def view_names(observation, handed):
    return list(observation.images) if isinstance(handed, torch.nn.Module) else [
        list(observation.images)[i] for i in handed.kept_views]


def input_record(model, observation, cfg, sp, n_tokens, data):
    """The observation as the model receives it, and the prompt as the tokenizer renders it."""
    images, img_masks, lang_tokens, lang_masks, _ = model._preprocess_observation(observation, train=False)
    ids, keep = [int(t) for t in lang_tokens[0].cpu()], [bool(m) for m in lang_masks[0].cpu()]
    live = [t for t, k in zip(ids, keep) if k]
    with torch.no_grad():
        tokens_per_view = [int(model.paligemma_with_expert.embed_image(image).shape[1]) for image in images]
    return {
        "prompt": data["prompt"],
        "prompt_text_as_tokenized": sp.decode(live),
        "prompt_pieces": [sp.id_to_piece(t) for t in live],
        "prompt_tokens": len(live), "prompt_tokens_counted_by_the_runner": n_tokens,
        "prompt_positions_padded_to": len(ids),
        "token_ids_in_the_padded_positions": sorted(set(t for t, k in zip(ids, keep) if not k)),
        "views": [{"name": name, "image": list(image.shape), "pixels_in": [round(float(image.min()), 3), round(float(image.max()), 3)],
                   "masked": not bool(mask.all()), "tokens_after_the_vision_tower": tokens}
                  for (name, _), image, mask, tokens in zip(observation.images.items(), images, img_masks, tokens_per_view)],
        "state": {"shape": list(observation.state.shape), "first_8": [round(float(v), 4) for v in observation.state[0][:8]],
                  "in_prompt": cfg.state_in_prompt},
    }


def layout_record(model, cfg, parts, names, num_steps):
    """What one inference computes in a layout, read off the model's own embed_prefix / embed_suffix and the
    key/value cache its prefix pass leaves. `parts` is what _preprocess_observation returns in that layout."""
    import openpi.models_pytorch.pi0_pytorch as pi0_pytorch
    pair = model.paligemma_with_expert
    images, img_masks, lang_tokens, lang_masks, state = parts
    device, bsize = state.device, state.shape[0]
    pair.paligemma.language_model.config._attn_implementation = "eager"  # noqa: SLF001  # as sample_actions does
    with torch.no_grad():
        tokens_per_view = [int(pair.embed_image(image).shape[1]) for image in images]
        embs, pad_masks, att_masks = model.embed_prefix(images, img_masks, lang_tokens, lang_masks)
        att_2d = pi0_pytorch.make_att_2d_masks(pad_masks, att_masks)
        position_ids = torch.cumsum(pad_masks, dim=1) - 1
        _, cache = pair.forward(attention_mask=model._prepare_attention_masks_4d(att_2d), position_ids=position_ids,
                                past_key_values=None, inputs_embeds=[embs, None], use_cache=True)
        # The Expert's sequence, as PI0Pytorch.denoise_step builds it
        x = torch.zeros(bsize, cfg.action_horizon, cfg.action_dim, dtype=torch.float32, device=device)
        time = torch.ones(bsize, dtype=torch.float32, device=device)
        _, suffix_pad, suffix_att, _ = model.embed_suffix(state, x, time)
        full = torch.cat([pad_masks[:, None, :].expand(bsize, suffix_pad.shape[1], pad_masks.shape[1]),
                          pi0_pytorch.make_att_2d_masks(suffix_pad, suffix_att)], dim=2)
        step_position_ids = torch.sum(pad_masks, dim=-1)[:, None] + torch.cumsum(suffix_pad, dim=1) - 1

    live = [bool(v) for v in pad_masks[0].cpu().tolist()]
    keys_read = [int(v) for v in att_2d[0].sum(-1).cpu().tolist()]
    segments, at = [], 0
    for name, count in [*zip(names, tokens_per_view), ("prompt", int(lang_tokens.shape[1]))]:
        segments += [{"segment": name if value else f"{name} (masked)", "positions": length, "live": value}
                     for value, length in runs_of(live[at:at + count])]
        at += count
    pids = [int(v) for v in position_ids[0].cpu().tolist()]
    kv_bytes = sum(t.numel() * t.element_size() for t in cache.key_cache + cache.value_cache)
    expert_keys = sorted(set(int(v) for v in full[0].sum(-1).cpu().tolist()))
    return {
        "sequence": segments,
        "views_computed": len(images), "tokens_per_view": tokens_per_view,
        "prompt_positions": int(lang_tokens.shape[1]), "prompt_tokens_live": int(lang_masks[0].sum()),
        "positions_computed": int(embs.shape[1]), "positions_live": sum(live), "positions_dead": len(live) - sum(live),
        "hidden_size": int(embs.shape[-1]), "prefix_embedding_dtype": str(embs.dtype),
        "keys_a_live_position_reads": sorted(set(k for k, keep in zip(keys_read, live) if keep)),
        "keys_a_dead_position_reads": sorted(set(k for k, keep in zip(keys_read, live) if not keep)),
        "live_position_ids": [min(p for p, keep in zip(pids, live) if keep), max(p for p, keep in zip(pids, live) if keep)],
        "prefix_kv_cache": {"per_layer_shape": list(cache.key_cache[0].shape), "dtype": str(cache.key_cache[0].dtype),
                            "layers": len(cache.key_cache), "MiB_all_layers": mib(kv_bytes)},
        "expert": {"queries_per_step": int(suffix_pad.shape[1]), "keys_per_layer": int(full.shape[-1]),
                   "keys_a_query_reads": expert_keys, "prefix_kv_MiB_per_step": mib(kv_bytes),
                   "first_query_position_id": int(step_position_ids[0, 0]), "steps": num_steps},
    }


def bytes_of(t):
    return t.numel() * t.element_size() if isinstance(t, torch.Tensor) else 0


def tensors_of(values):
    return [v for v in values if isinstance(v, torch.Tensor)]


class Census(TorchDispatchMode):
    """What one direct call asks the GPU for: every operator with its count; the FLOPs of the matrix and
    convolution products; the bytes of weights (parameters) and of every tensor read or written — counted per
    use and without regard for caches, so the tensor bytes are an upper bound on the traffic."""

    def __init__(self, model):
        self.weight_ptrs = {p.data_ptr() for p in model.parameters()}
        self.reset()

    def reset(self):
        self.operators, self.traffic_by_operator = Counter(), Counter()
        self.flops, self.weight_bytes, self.tensor_bytes = 0, 0, 0
        self.products = {}

    def is_weight(self, t):
        return isinstance(t, torch.Tensor) and t.data_ptr() in self.weight_ptrs

    def product(self, m, k, n, weight_bytes, **extra):
        key = f"{m}x{k}x{n}" + ("" if weight_bytes else ", no weight operand")
        entry = self.products.setdefault(key, {"M": m, "K": k, "N": n, "calls": 0, "flops": 0, "weight_bytes": 0, **extra})
        entry["calls"] += 1
        entry["flops"] += 2 * m * k * n
        entry["weight_bytes"] += weight_bytes
        self.flops += 2 * m * k * n
        self.weight_bytes += weight_bytes

    def count(self, name, args, kwargs, out):
        tensors = tensors_of(args) + tensors_of(kwargs.values())
        outs = list(out) if isinstance(out, (list, tuple)) else [out]
        outputs = [t for t in tensors_of(outs) if all(t is not a for a in tensors)]
        self.operators[name] += 1
        if name in VIEWS:
            return
        if name in GEMMS:
            if name == "aten.linear":
                a, b = args[0], args[1]
                m, k, n, batch = a.shape[-2], a.shape[-1], b.shape[0], a.numel() // (a.shape[-1] * a.shape[-2])
            elif name == "aten.mm":
                a, b = args[0], args[1]
                m, k, n, batch = a.shape[0], a.shape[1], b.shape[1], 1
            elif name == "aten.addmm":
                a, b = args[1], args[2]
                m, k, n, batch = a.shape[0], a.shape[1], b.shape[1], 1
            elif name in ("aten.bmm", "aten.baddbmm"):
                a, b = (args[0], args[1]) if name == "aten.bmm" else (args[1], args[2])
                m, k, n, batch = a.shape[1], a.shape[2], b.shape[2], a.shape[0]
            else:  # aten.matmul: batch dimensions are broadcast, right-aligned
                a, b = args[0], args[1]
                m, k, n = a.shape[-2], a.shape[-1], b.shape[-1]
                da, db = list(a.shape[:-2]), list(b.shape[:-2])
                width = max(len(da), len(db))
                batch = 1
                for xa, xb in zip([1] * (width - len(da)) + da, [1] * (width - len(db)) + db):
                    batch *= max(xa, xb)
            self.product(batch * m, k, n, sum(bytes_of(t) for t in (a, b) if self.is_weight(t)))
        elif name in ATTENTION:  # a fused attention: its two products, with as many heads as the queries
            q, k, v = args[0], args[1], args[2]
            heads = max(q.shape[1], k.shape[1], v.shape[1])
            self.product(heads * q.shape[2], q.shape[3], k.shape[2], 0)  # q k^T
            self.product(heads * q.shape[2], v.shape[2], v.shape[3], 0)  # the weights, applied to the values
        elif name in CONVOLUTION:  # (input, weight, bias?, ..., groups): as a product over the kernel window
            w = args[1]
            self.flops += 2 * outputs[0].numel() * w.shape[1] * w.shape[2] * w.shape[3]
        if name == "aten.embedding":
            # Only the rows the ids name are read, not the whole table.
            rows = int(args[1].numel()) * args[0].shape[1] * args[0].element_size()
            self.weight_bytes += rows
            self.tensor_bytes += rows + bytes_of(args[1])
            self.traffic_by_operator[name] += rows + bytes_of(args[1])
            return
        if name not in GEMMS:
            self.weight_bytes += sum(bytes_of(t) for t in tensors if self.is_weight(t))
        traffic = sum(bytes_of(t) for t in tensors + outputs)
        if name.endswith("_") and tensors:  # in place: the first tensor is written as well as read
            traffic += bytes_of(tensors[0])
        self.tensor_bytes += traffic
        self.traffic_by_operator[name] += traffic

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        out = func(*args, **kwargs)
        self.count(".".join(str(func).split(".")[:2]), args, kwargs, out)
        return out

    def result(self):
        return {"operator_calls": sum(self.operators.values()), "operators": dict(self.operators.most_common()),
                "flops": self.flops, "GFLOP": round(self.flops / 1e9, 3),
                "weight_bytes": self.weight_bytes, "weight_MiB": mib(self.weight_bytes),
                "tensor_bytes": self.tensor_bytes, "tensor_MiB": mib(self.tensor_bytes),
                "tensor_MiB_by_operator": {k: mib(v) for k, v in self.traffic_by_operator.most_common(8)},
                "products": sorted(self.products.values(), key=lambda e: -e["flops"])}


def census_block(blocks, name, model, noise):
    """-> Census.result() of one direct call of block `name`."""
    census = Census(model)
    if name == "expert":
        blocks.x_t.copy_(noise)
        blocks.timestep.copy_(blocks.times[0])
    with torch.no_grad(), census:
        blocks.body(name)()
    return census.result()


def block_census(model, cfg, observation, args, layout, noise):
    """The blocks in one layout, and what each of them computes."""
    _, handed = layout_parts(model, observation, layout)
    blocks = Blocks(handed, cfg, observation, args.num_steps, args.layers_per_block, split_of(args))
    out = {name: census_block(blocks, name, model, noise) for name in blocks.names}
    out["_blocks"] = {"names": blocks.names, "layer_blocks": blocks.layer_blocks,
                      "positions_computed": int(blocks.reference_prefix.shape[1])}
    return out


def flashrt_record(args):
    """FlashRT's own frontend, asked the same thing for the same checkpoint and the same observation."""
    import flashrt_ref

    os.environ["FLASH_RT_PALIGEMMA_TOKENIZER"] = str(args.tokenizer)
    sys.path.insert(0, str(args.flashrt))
    ns = argparse.Namespace(checkpoint=args.checkpoint, flashrt=args.flashrt, no_graph=True)
    observation = (flashrt_ref.load_observation(args.observation) if args.observation
                   else flashrt_ref.synthetic_observation(args.seed, flashrt_ref.PROMPT))
    seconds = {}
    config, frontend = flashrt_ref.build_frontend(ns, observation, seconds)
    from flash_rt.core.utils.pi05_prompt import format_pi05_prompt
    return {"num_views": frontend.num_views, "prompt_tokens": frontend.current_prompt_len,
            "encoder_seq_len": frontend.pipeline.encoder_seq_len, "chunk_size": frontend.chunk_size,
            "num_steps": frontend._num_steps, "vision_num_layers": frontend._vision_num_layers,
            "vision_pool_factor": frontend._vision_pool_factor,
            "prompt_text": format_pi05_prompt(observation["prompt"], observation["state"]),
            "checkpoint_config": {k: config.get(k) for k in ("empty_cameras", "image_resolution", "state_cond",
                                                             "n_action_steps", "tokenizer_max_length")},
            "seconds": {k: round(v, 2) for k, v in seconds.items()}}


def main():
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.WARNING)
    ctx = setup(args)
    model, cfg, observation = ctx["model"], ctx["cfg"], ctx["observation"]
    sp = sentencepiece.SentencePieceProcessor(model_proto=args.tokenizer.read_bytes())
    norm_stats, _ = ref.load_norm_stats(args.checkpoint, cfg.layout)
    data = (ref.load_observation(args.observation) if args.observation
            else ref.synthetic_observation(norm_stats, args.seed, contract=cfg.state_in_prompt))
    properties = torch.cuda.get_device_properties(0)
    summary = {
        "environment": {"host": socket.gethostname(), "python": platform.python_version(), "torch": torch.__version__,
                        "device": properties.name, "sms": properties.multi_processor_count,
                        "openpi_commit": ctx["commit"], "checkpoint": str(args.checkpoint),
                        "checkpoint_layout": cfg.layout, "norm_stats": ctx["norm_stats_source"],
                        "observation": str(args.observation) if args.observation else f"synthetic (seed {args.seed})",
                        "layers_per_block": args.layers_per_block, "block_layers": split_of(args)},
        "config": model_config(model, cfg),
        "weight_bytes": parameter_bytes(model),
        "layouts": {}, "blocks": {},
    }
    with torch.no_grad():
        summary["input"] = input_record(model, observation, cfg, sp, ctx["n_tokens"], data)
        for layout in LAYOUTS:
            parts, handed = layout_parts(model, observation, layout)
            summary["layouts"][layout] = layout_record(model, cfg, parts, view_names(observation, handed), args.num_steps)
            summary["blocks"][layout] = block_census(model, cfg, observation, args, layout, ctx["noise"])
    if args.flashrt:
        summary["flashrt"] = flashrt_record(args)

    path = args.out / "summary_tokens.json"
    path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"prompt: {data['prompt']!r} -> {ctx['n_tokens']} tokens: {summary['input']['prompt_text_as_tokenized']!r}", flush=True)
    for layout, record in summary["layouts"].items():
        print(f"layout {layout}: {record['positions_computed']} positions computed, {record['positions_live']} live; "
              + ", ".join(f"{s['segment']} {s['positions']}" for s in record["sequence"]), flush=True)
        print(f"  a live position reads {record['keys_a_live_position_reads']} key(s), a dead one "
              f"{record['keys_a_dead_position_reads'] or 'none'}; the prefix cache is "
              f"{record['prefix_kv_cache']['per_layer_shape']} x {record['prefix_kv_cache']['layers']} layers = "
              f"{record['prefix_kv_cache']['MiB_all_layers']} MiB; the Expert: {record['expert']['queries_per_step']} queries "
              f"reading {record['expert']['keys_a_query_reads']} of {record['expert']['keys_per_layer']} keys, "
              f"{record['expert']['steps']} steps", flush=True)
    for layout, blocks in summary["blocks"].items():
        print(f"blocks in the {layout} layout, one direct call each: GFLOP | weights MiB | tensors MiB (traffic bound) | operator calls", flush=True)
        for name in blocks["_blocks"]["names"]:
            c = blocks[name]
            print(f"  {name:7s} {c['GFLOP']:9.3f} | {c['weight_MiB']:8.1f} | {c['tensor_MiB']:8.1f} | {c['operator_calls']}", flush=True)
    if "flashrt" in summary:
        f = summary["flashrt"]
        print(f"FlashRT: {f['num_views']} views, {f['prompt_tokens']} prompt tokens, encoder_seq_len "
              f"{f['encoder_seq_len']}, chunk {f['chunk_size']}, {f['num_steps']} steps", flush=True)
    print(f"wrote {path}", flush=True)


if __name__ == "__main__":
    main()
