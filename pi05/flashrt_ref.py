#!/usr/bin/env python3
"""π0.5 on the board through FlashRT: the fixed workload (BF16, two views, 49 prompt tokens,
50 actions, 10 denoise steps) run by FlashRT's own torch frontend.

Usage (tools/flashrt_ref.sh fills in the paths):
    flashrt_ref.py check --out DIR               load, capture, then repeat with fixed inputs and noise
    flashrt_ref.py bench --out DIR [--iters N]   timed inferences; run under tools/run_locked.sh

Both go through FlashRT's own entry, Pi05TorchFrontendRtx.set_prompt -> calibrate (graph capture)
-> infer. --no-graph launches the same pipeline's operators one by one instead of replaying the
captured graph (Pi05Pipeline.run_pipeline, the path forward() takes when no graph is recorded).
--stages times the three pipeline stages separately.
"""
from __future__ import annotations

import argparse
import csv
import ctypes
import hashlib
import json
import logging
import os
import pathlib
import platform
import socket
import statistics
import sys
import time

import numpy as np
import torch

PROMPT = "pick up the black bowl and place it on the plate"
GPU_FREQ = pathlib.Path("/sys/class/devfreq/17000000.gpu")
# What the fixed workload's checkpoint must say (FlashRT reads the same file for its own settings).
CONTRACT = {"type": "pi05", "dtype": "bfloat16", "chunk_size": 50, "n_action_steps": 50,
            "num_inference_steps": 10, "state_cond": False, "empty_cameras": 0}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["check", "bench"])
    p.add_argument("--checkpoint", required=True, type=pathlib.Path)
    p.add_argument("--flashrt", required=True, type=pathlib.Path, help="FlashRT tree that holds the flash_rt package")
    p.add_argument("--tokenizer", required=True, type=pathlib.Path, help="paligemma_tokenizer.model")
    p.add_argument("--out", required=True, type=pathlib.Path)
    p.add_argument("--iters", type=int, default=50, help="bench: timed inferences")
    p.add_argument("--warmup", type=int, default=8, help="bench: untimed inferences first")
    p.add_argument("--seed", type=int, default=41, help="seed of the synthetic observation")
    p.add_argument("--noise-seed", type=int, default=0,
                   help="torch seed set before each inference; bench adds the iteration number")
    p.add_argument("--observation", type=pathlib.Path,
                   help=".npz with prompt, state [8] already normalized to [-1, 1] (FlashRT renders it into the "
                        "prompt), image and wrist_image [224,224,3] uint8; default: synthetic")
    p.add_argument("--no-graph", action="store_true",
                   help="launch the pipeline's operators directly instead of replaying the captured graph")
    p.add_argument("--stages", action="store_true",
                   help="also time vision / language encoder / action expert separately")
    p.add_argument("--skip-hash", action="store_true", help="check: do not hash model.safetensors (~20 s)")
    return p.parse_args()


def synthetic_observation(seed, prompt):
    rng = np.random.RandomState(seed)
    return {
        "prompt": prompt,
        "image": rng.randint(0, 255, (224, 224, 3), dtype=np.uint8),
        "wrist_image": rng.randint(0, 255, (224, 224, 3), dtype=np.uint8),
        "state": rng.uniform(-1.0, 1.0, 8).astype(np.float32),
    }


def load_observation(path):
    with np.load(path, allow_pickle=False) as z:
        obs = {"prompt": str(z["prompt"]), "state": np.asarray(z["state"], dtype=np.float32),
               "image": z["image"], "wrist_image": z["wrist_image"]}
    for key in ("image", "wrist_image"):
        if obs[key].shape != (224, 224, 3) or obs[key].dtype != np.uint8:
            raise SystemExit(f"{path}: {key} must be [224,224,3] uint8, got {obs[key].shape} {obs[key].dtype}")
    if obs["state"].shape != (8,):
        raise SystemExit(f"{path}: state must be [8], got {obs['state'].shape}")
    return obs


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def gpu_hz():
    return {k: int((GPU_FREQ / k).read_text()) for k in ("cur_freq", "min_freq", "max_freq")}


def precision_flags(frontend):
    p = frontend.pipeline
    return {k: bool(getattr(p, k, False)) for k in ("use_fp8", "use_fp8_decoder", "use_int8_decoder",
                                                   "use_int8_encoder", "use_int8_vision", "use_int8_vision_static")}


def build_frontend(args, observation, seconds):
    """FlashRT's own frontend, set up the way its README and tests do it."""
    from flash_rt.frontends.torch.pi05_rtx import Pi05TorchFrontendRtx

    config = json.loads((args.checkpoint / "config.json").read_text())
    wrong = {k: (config.get(k), v) for k, v in CONTRACT.items() if config.get(k) != v}
    if wrong:
        raise SystemExit(f"config.json is not the fixed workload's (got, expected): {wrong}")

    t0 = time.perf_counter()
    frontend = Pi05TorchFrontendRtx(args.checkpoint, num_views=2, chunk_size=config["chunk_size"],
                                    num_steps=config["num_inference_steps"], hardware="rtx_sm87",
                                    state_prompt_mode="exact", cache_frames=1)
    seconds["frontend_init"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    frontend.set_prompt(observation["prompt"], state=observation["state"])
    seconds["set_prompt"] = time.perf_counter() - t0

    if args.no_graph:
        # What calibrate() sets up, minus the graph: a stream to run on and the GEMM algorithm choice.
        frontend._graph_torch_stream = torch.cuda.Stream()
        t0 = time.perf_counter()
        frontend.pipeline.autotune_gemms()
        seconds["autotune_gemms"] = time.perf_counter() - t0
    else:
        t0 = time.perf_counter()
        frontend.calibrate(observation)
        seconds["calibrate_and_capture"] = time.perf_counter() - t0

    flags = precision_flags(frontend)
    if any(flags.values()):
        raise SystemExit(f"a quantized path is on, the workload is BF16: {flags}")
    return config, frontend


def direct_infer(frontend, observation):
    """frontend.infer() with the graph replay replaced by the pipeline's own operator launches."""
    from flash_rt.core.utils.actions import unnormalize_actions, LIBERO_ACTION_DIM

    pipeline, stream = frontend.pipeline, frontend._graph_torch_stream
    t0 = time.perf_counter()
    with torch.cuda.stream(stream):
        s = stream.cuda_stream
        frontend._noise_buf.normal_()
        frontend._copy_tensor_to_pipeline_buf_stream(frontend._noise_buf, pipeline.input_noise_buf, s)
        frontend._fill_img_buf(observation)
        frontend._copy_tensor_to_pipeline_buf_stream(frontend._img_buf, pipeline.input_images_buf, s)
        pipeline.run_pipeline(stream=s)
        frontend._cudart.cudaMemcpyAsync(
            ctypes.c_void_p(frontend._noise_out.data_ptr()),
            ctypes.c_void_p(pipeline.bufs["diffusion_noise"].ptr.value),
            frontend._noise_out.numel() * 2, 3, s)
    frontend._cudart.cudaStreamSynchronize(ctypes.c_void_p(stream.cuda_stream))
    inner_ms = (time.perf_counter() - t0) * 1000
    raw = frontend._noise_out.float().cpu().numpy()
    actions = unnormalize_actions(raw, frontend.norm_stats)[:, :LIBERO_ACTION_DIM]
    return {"actions": actions}, inner_ms


def timed_inference(args, frontend, observation, noise_seed):
    """One inference; returns its actions, the model's raw output, and two times in ms."""
    torch.manual_seed(noise_seed)  # infer() draws its noise from torch's default generator
    t0 = time.perf_counter()
    if args.no_graph:
        result, inner_ms = direct_infer(frontend, observation)
    else:
        result = frontend.infer(observation)
        inner_ms = frontend.latency_records[-1]
    wall_ms = (time.perf_counter() - t0) * 1000
    raw = frontend._noise_out.float().cpu().numpy()  # (chunk, 32) as the model output it
    return result["actions"], raw, wall_ms, inner_ms


def stage_times(args, frontend, observation, n):
    """One row per timed stage, n rows per stage."""
    pipeline, cudart = frontend.pipeline, frontend._cudart
    stream = frontend._graph_torch_stream
    rows = []

    def once(iteration, stage, body):
        cudart.cudaStreamSynchronize(ctypes.c_void_p(stream.cuda_stream))
        t0 = time.perf_counter()
        body()
        cudart.cudaStreamSynchronize(ctypes.c_void_p(stream.cuda_stream))
        rows.append({"iter": iteration, "stage": stage, "ms": (time.perf_counter() - t0) * 1000})

    with torch.cuda.stream(stream):
        s = stream.cuda_stream
        for i in range(n):
            if not args.no_graph:
                # FlashRT records a second graph with the decoder alone (its K/V cache path).
                # The rest of the full graph is the vision tower and the language encoder.
                once(i, "full graph", lambda: pipeline._graph.replay(pipeline._graph_stream))
                once(i, "action expert", lambda: pipeline._decoder_only_graph.replay(pipeline._graph_stream))
                continue
            frontend._fill_img_buf(observation)
            frontend._copy_tensor_to_pipeline_buf_stream(frontend._img_buf, pipeline.input_images_buf, s)

            def vision():
                pipeline._copy_lang_embeds_to_encoder_x(stream=s)
                pipeline.vision_encoder(s)
            once(i, "vision", vision)
            once(i, "language encoder", lambda: pipeline.transformer_encoder(s))
            frontend._noise_buf.normal_()
            frontend._copy_tensor_to_pipeline_buf_stream(frontend._noise_buf, pipeline.input_noise_buf, s)
            once(i, "action expert", lambda: pipeline.transformer_decoder(s))
    return rows


def stats(values):
    v = [float(x) for x in values]
    return {"n": len(v), "median": statistics.median(v), "mean": statistics.fmean(v),
            "p5": float(np.percentile(v, 5)), "p95": float(np.percentile(v, 95)),
            "min": min(v), "max": max(v)}


def norm_stats_record(frontend, checkpoint):
    """Which normalization numbers FlashRT unnormalizes with, and whether they are the checkpoint's own."""
    from safetensors import safe_open

    actions = frontend.norm_stats["actions"]
    record = {"blocks": sorted(frontend.norm_stats), "action_keys": sorted(actions)}
    with safe_open(str(checkpoint / "model.safetensors"), framework="np") as f:
        own = {s: f.get_tensor(f"unnormalize_outputs.buffer_action.{s}").reshape(-1).tolist()
               for s in ("mean", "std")}
    record["is_checkpoint_mean_std"] = all(
        s in actions and np.allclose(np.asarray(actions[s], dtype=np.float64), own[s]) for s in ("mean", "std"))
    return record


def environment(args, config, frontend, observation, seconds):
    import flash_rt
    from flash_rt.core.utils.pi05_prompt import format_pi05_prompt

    p = frontend.pipeline
    return {
        "host": socket.gethostname(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(0),
        "capability": list(torch.cuda.get_device_capability(0)),
        "flash_rt_version": flash_rt.__version__,
        "flash_rt_file": flash_rt.__file__,
        "checkpoint": str(args.checkpoint),
        "checkpoint_config": {k: config[k] for k in
                              ("type", "dtype", "chunk_size", "n_action_steps", "num_inference_steps",
                               "paligemma_variant", "action_expert_variant", "normalization_mapping",
                               "state_cond", "empty_cameras", "image_resolution")},
        "num_views": frontend.num_views,
        "chunk_size": frontend.chunk_size,
        "num_steps": frontend._num_steps,
        "encoder_seq_len": p.encoder_seq_len,
        # FlashRT can trade accuracy for speed here; the fixed workload leaves all three at their lossless values.
        "vision_num_layers": frontend._vision_num_layers,
        "vision_pool_factor": frontend._vision_pool_factor,
        "cache_frames": frontend._cache_frames,
        "precision_flags": precision_flags(frontend),
        "force_bf16": bool(frontend._force_bf16),
        "execution": ("direct launches (Pi05Pipeline.run_pipeline)" if args.no_graph
                      else "CUDA graph replay (Pi05TorchFrontendRtx.infer)"),
        "graph_captured": getattr(p, "_graph", None) is not None,
        "flashrt_env": {k: v for k, v in os.environ.items() if k.startswith(("FVK_", "FLASHRT_"))},
        "observation": str(args.observation) if args.observation else f"synthetic (seed {args.seed})",
        "prompt": observation["prompt"],
        "prompt_text": format_pi05_prompt(observation["prompt"], observation["state"]),
        "prompt_tokens": frontend.current_prompt_len,
        "norm_stats": norm_stats_record(frontend, args.checkpoint),
        "load_seconds": {k: round(v, 2) for k, v in seconds.items()},
    }


def cmd_check(args, frontend, observation, summary):
    outputs, runs, first = [], [], None
    for i in range(3):
        actions, raw, wall_ms, inner_ms = timed_inference(args, frontend, observation, args.noise_seed)
        outputs.append(raw)
        if first is None:
            first = actions  # as FlashRT returns them: unnormalized, 7 action dimensions
        runs.append({"wall_ms": round(wall_ms, 3), "flashrt_ms": round(inner_ms, 3),
                     "shape": list(actions.shape), "finite": bool(np.isfinite(actions).all()),
                     "first_action": [round(float(x), 5) for x in actions[0]]})
    np.save(args.out / "noise.npy", frontend._noise_buf.float().cpu().numpy())
    np.save(args.out / "actions_norm.npy", outputs[0])
    np.save(args.out / "actions.npy", first)

    # Same inputs, other noise: the output must move, otherwise the noise buffer is not what the graph reads.
    _, other, _, _ = timed_inference(args, frontend, observation, args.noise_seed + 1)
    summary["check_runs"] = runs
    summary["repeat_bitwise_equal"] = all(np.array_equal(outputs[0], o) for o in outputs[1:])
    summary["repeat_max_abs_diff"] = max(float(np.abs(outputs[0] - o).max()) for o in outputs[1:])
    summary["other_noise_max_abs_diff"] = float(np.abs(outputs[0] - other).max())


def cmd_bench(args, frontend, observation, summary):
    for i in range(args.warmup):
        timed_inference(args, frontend, observation, args.noise_seed + i)
    rows = []
    for i in range(args.iters):
        _, _, wall_ms, inner_ms = timed_inference(args, frontend, observation, args.noise_seed + args.warmup + i)
        rows.append({"iter": i, "wall_ms": wall_ms, "flashrt_ms": inner_ms})
    with open(args.out / "bench.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary["bench"] = {"wall_ms": stats(r["wall_ms"] for r in rows),
                        "flashrt_ms": stats(r["flashrt_ms"] for r in rows)}

    if args.stages:
        rows = stage_times(args, frontend, observation, 20)
        with open(args.out / "stages.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        summary["stages_ms"] = {stage: stats(r["ms"] for r in rows if r["stage"] == stage)
                                for stage in dict.fromkeys(r["stage"] for r in rows)}


def main():
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    os.environ["FLASH_RT_PALIGEMMA_TOKENIZER"] = str(args.tokenizer)
    sys.path.insert(0, str(args.flashrt))
    logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")

    observation = load_observation(args.observation) if args.observation else synthetic_observation(args.seed, PROMPT)
    np.savez(args.out / "observation.npz", prompt=observation["prompt"], state=observation["state"],
             image=observation["image"], wrist_image=observation["wrist_image"])

    summary = {"gpu_hz_at_start": gpu_hz()}
    seconds = {}
    config, frontend = build_frontend(args, observation, seconds)
    summary["environment"] = environment(args, config, frontend, observation, seconds)
    print(f"loaded in {sum(seconds.values()):.1f} s; prompt {frontend.current_prompt_len} tokens; "
          f"encoder length {frontend.pipeline.encoder_seq_len}", flush=True)

    if args.mode == "check":
        if not args.skip_hash:
            t0 = time.perf_counter()
            summary["model_sha256"] = file_sha256(args.checkpoint / "model.safetensors")
            summary["config_sha256"] = file_sha256(args.checkpoint / "config.json")
            summary["hash_seconds"] = round(time.perf_counter() - t0, 1)
        cmd_check(args, frontend, observation, summary)
    else:
        cmd_bench(args, frontend, observation, summary)
    summary["gpu_hz_after_last_inference"] = gpu_hz()

    (args.out / f"summary_{args.mode}.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"wrote {args.out / f'summary_{args.mode}.json'}", flush=True)


if __name__ == "__main__":
    main()
