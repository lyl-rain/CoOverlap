#!/usr/bin/env python3
"""Reference π0.5 inference for CoOverlap: upstream openpi's PyTorch model, unpartitioned, eager.

All model math is openpi's own code at the pinned revision (third_party/OPENPI_COMMIT):
`PI0Pytorch.sample_actions` = one SigLIP + PaliGemma prefix pass, then `num_steps` Expert denoising
steps. This script only

  * stands in for the two openpi helper modules that import jax (openpi_jax_free.py),
  * rebuilds openpi's LIBERO *inference* transforms, which import jax / openpi_client and so cannot be
    imported in jetson-torch-env. Each function names the upstream code it mirrors,
  * loads the checkpoint strictly, compares every tensor with the file, and times the stages,
  * runs in one token layout (--layout): the contract one by default — the model computes only the views
    whose mask is true and the prompt's own tokens, 561 positions for the contract checkpoint's fixed input;
    openpi's LIBERO inference transforms as they are, 968 positions, with --layout openpi.

  pi05_ref.py check --out DIR              load, verify, a few inferences, save reference outputs
  pi05_ref.py bench --out DIR --iters N    N timed inferences (run it through run_locked.sh)

Two checkpoints can be loaded. The project's contract checkpoint (vlash_pi05_libero_async5, 50 actions,
tools/pi05_contract.sh) is the lab trainer's export: this script renames its keys to openpi's, reads the
normalization from the buffers inside the file, and renders the normalized robot state into the prompt
as FlashRT does for the same checkpoint. openpi's own pi05_libero_pytorch export (10 actions,
tools/pi05_ref.sh) is loaded as is and serves as a cross-check of the model code.

Timings: `wall_ms` is host time around a synchronised call; `gpu_ms` is CUDA-event time on the stream.
Neither is GPU-busy time -- if the GPU idles waiting for kernel launches, that idle is included.
"""

import argparse
import csv
import dataclasses
import json
import os
import pathlib
import platform
import statistics
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
import safetensors
import sentencepiece
import torch
from torch.utils._python_dispatch import TorchDispatchMode

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import openpi_jax_free  # noqa: E402
from layout import LAYOUTS, contract_model, positions as layout_positions  # noqa: E402

LIBERO_PROMPT = "pick up the black bowl between the plate and the ramekin and place it on the plate"
CONTRACT_PROMPT = "pick up the black bowl and place it on the plate"  # the contract workload's instruction
IMAGE_SHAPE = (224, 224, 3)

# 1: load the model the way a 16-GB board needs (build_model); unset: the standard way.
LEAN_LOAD = os.environ.get("COOVERLAP_LEAN_LOAD") == "1"


# ---- openpi's LIBERO inference transforms --------------------------------------------------------------
# Upstream order (policies/policy_config.create_trained_policy): LiberoInputs -> Normalize ->
# InjectDefaultPrompt -> ResizeImages -> TokenizePrompt -> PadStatesAndActions -> Observation.from_dict.


def _parse_image(image):
    """openpi.policies.libero_policy._parse_image"""
    image = np.asarray(image)
    if np.issubdtype(image.dtype, np.floating):
        image = (255 * image).astype(np.uint8)
    if image.shape[0] == 3:
        image = np.transpose(image, (1, 2, 0))  # einops "c h w -> h w c"
    return image


def libero_inputs(data):
    """openpi.policies.libero_policy.LiberoInputs(model_type=PI05).__call__"""
    base_image = _parse_image(data["observation/image"])
    wrist_image = _parse_image(data["observation/wrist_image"])
    inputs = {
        "state": data["observation/state"],
        "image": {
            "base_0_rgb": base_image,
            "left_wrist_0_rgb": wrist_image,
            # Pad any non-existent images with zero-arrays of the appropriate shape.
            "right_wrist_0_rgb": np.zeros_like(base_image),
        },
        "image_mask": {
            "base_0_rgb": np.True_,
            "left_wrist_0_rgb": np.True_,
            "right_wrist_0_rgb": np.False_,  # masked for pi05; only pi0-FAST uses the padding image
        },
    }
    if "prompt" in data:
        inputs["prompt"] = data["prompt"]
    return inputs


def normalize(x, stats):
    """openpi.transforms.Normalize._normalize (z-score)"""
    mean, std = stats["mean"][..., : x.shape[-1]], stats["std"][..., : x.shape[-1]]
    return (x - mean) / (std + 1e-6)


def unnormalize(x, stats):
    """openpi.transforms.Unnormalize._unnormalize (z-score)"""
    mean = pad_to_dim(stats["mean"], x.shape[-1], axis=-1, value=0.0)
    std = pad_to_dim(stats["std"], x.shape[-1], axis=-1, value=1.0)
    return x * (std + 1e-6) + mean


def tokenize_prompt(prompt, sp, max_len, state=None):
    """openpi.models.tokenizer.PaligemmaTokenizer.tokenize.
    state=None is the Pi0 format, which openpi's pi05_libero config uses (the state is not in the prompt).
    With a state it is the Pi05 format of the contract checkpoint: the normalized state is discretized into
    256 bins and written into the prompt, so the token count moves with the state values."""
    cleaned_text = prompt.strip().replace("_", " ").replace("\n", " ")
    if state is not None:
        discretized_state = np.digitize(state, bins=np.linspace(-1, 1, 256 + 1)[:-1]) - 1
        state_str = " ".join(map(str, discretized_state))
        tokens = sp.encode(f"Task: {cleaned_text}, State: {state_str};\nAction: ", add_bos=True)
    else:
        # tokenize "\n" separately as the "start of answer" token
        tokens = sp.encode(cleaned_text, add_bos=True) + sp.encode("\n")
    tokens_len = len(tokens)
    if tokens_len < max_len:
        padding = [False] * (max_len - tokens_len)
        mask = [True] * tokens_len + padding
        tokens = tokens + padding
    else:
        if tokens_len > max_len:
            print(f"WARNING: token length ({tokens_len}) exceeds max length ({max_len}); truncating")
        tokens = tokens[:max_len]
        mask = [True] * max_len
    return np.asarray(tokens), np.asarray(mask)


def pad_to_dim(x, target_dim, axis=-1, value=0.0):
    """openpi.transforms.pad_to_dim"""
    current_dim = x.shape[axis]
    if current_dim < target_dim:
        pad_width = [(0, 0)] * len(x.shape)
        pad_width[axis] = (0, target_dim - current_dim)
        return np.pad(x, pad_width, constant_values=value)
    return x


def build_observation(data, norm_stats, sp, cfg, device, batch=1, state_is_normalized=False):
    """The input transforms above, then the tensor conversion of Policy.infer + Observation.from_dict.
    batch > 1 stacks that many copies of the one observation.
    state_is_normalized: the state already lies in [-1, 1] and must not be normalized again."""
    inputs = libero_inputs(data)
    state = np.asarray(inputs.pop("state"), dtype=np.float32)
    if not state_is_normalized:
        state = normalize(state, norm_stats["state"])
    tokens, mask = tokenize_prompt(inputs.pop("prompt"), sp, cfg.max_token_len,
                                   state=state if cfg.state_in_prompt else None)
    inputs["tokenized_prompt"] = tokens
    inputs["tokenized_prompt_mask"] = mask
    inputs["state"] = pad_to_dim(state, cfg.action_dim)

    def to_device(x):  # Policy.infer: every leaf becomes a batched tensor on the device
        return torch.from_numpy(np.array(x)).to(device)[None, ...].repeat(batch, *(1,) * x.ndim)

    images = {}
    for key, image in inputs["image"].items():
        if image.shape != IMAGE_SHAPE:
            raise ValueError(f"{key} is {image.shape}; this runner only mirrors ResizeImages(224, 224) "
                             "as a no-op, i.e. for 224x224 inputs")
        # Observation.from_dict: uint8 -> [-1, 1] float32, channels first
        images[key] = to_device(image).to(torch.float32).permute(0, 3, 1, 2) / 255.0 * 2.0 - 1.0

    observation = SimpleNamespace(
        images=images,
        image_masks={key: to_device(v) for key, v in inputs["image_mask"].items()},
        state=to_device(inputs["state"]),
        tokenized_prompt=to_device(tokens),
        tokenized_prompt_mask=to_device(mask),
        token_ar_mask=None,  # pi0-FAST only; preprocess_observation_pytorch reads them
        token_loss_mask=None,
    )
    return observation, int(mask.sum())


def synthetic_observation(norm_stats, seed, contract=False):
    """Well-formed but not real: noise images and a real instruction. The compute does not depend on the
    pixel or state values, so this is enough to time the model -- except that with the state in the prompt
    (contract checkpoint) the token count does: that fixture fixes the state, and is the same one the
    FlashRT runs use (flashrt_ref.py), with the state drawn already normalized."""
    if contract:
        rng = np.random.RandomState(seed)
        image = rng.randint(0, 255, IMAGE_SHAPE, dtype=np.uint8)
        wrist_image = rng.randint(0, 255, IMAGE_SHAPE, dtype=np.uint8)
        state = rng.uniform(-1.0, 1.0, 8).astype(np.float32)
        return {"observation/state": state, "observation/image": image,
                "observation/wrist_image": wrist_image, "prompt": CONTRACT_PROMPT}
    rng = np.random.default_rng(seed)
    return {
        "observation/state": np.asarray(norm_stats["state"]["mean"][:8], dtype=np.float32),
        "observation/image": rng.integers(0, 256, size=IMAGE_SHAPE, dtype=np.uint8),
        "observation/wrist_image": rng.integers(0, 256, size=IMAGE_SHAPE, dtype=np.uint8),
        "prompt": LIBERO_PROMPT,
    }


def load_observation(path):
    with np.load(path, allow_pickle=False) as z:
        data = {
            "observation/state": np.asarray(z["state"], dtype=np.float32),
            "observation/image": np.asarray(z["image"]),
            "observation/wrist_image": np.asarray(z["wrist_image"]),
            "prompt": str(z["prompt"]),
            # This runner marks what it saves; a file from elsewhere needs --state-normalized to say so.
            "state_is_normalized": "state_normalized" in z.files and bool(z["state_normalized"]),
        }
    return data


# ---- model --------------------------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Pi05Config:
    """openpi.models.pi0_config.Pi0Config: the fields PI0Pytorch reads, with the checkpoint's values.

    The checkpoint's config.json holds the values written for it. pytorch_compile_mode=None keeps
    this reference in eager mode; upstream's default is "max-autotune".
    layout: "openpi" for openpi's own export, "vlash" for the contract checkpoint's.
    """

    pi05: bool = True
    action_dim: int = 32
    action_horizon: int = 10
    max_token_len: int = 200
    dtype: str = "bfloat16"
    paligemma_variant: str = "gemma_2b"
    action_expert_variant: str = "gemma_300m"
    pytorch_compile_mode: str | None = None
    layout: str = "openpi"

    @property
    def state_in_prompt(self):
        """The contract checkpoint was trained with the state written into the prompt, as FlashRT runs it."""
        return self.layout == "vlash"

    @classmethod
    def from_checkpoint(cls, checkpoint, layout):
        saved = json.loads((checkpoint / "config.json").read_text())
        if layout == "vlash":
            # The lab's config names the fixed workload's fields its own way.
            if saved.get("type") != "pi05" or saved.get("n_action_steps") != saved["chunk_size"]:
                raise SystemExit(f"config.json is not a pi05 checkpoint with n_action_steps == chunk_size: {saved}")
            return cls(
                layout="vlash",
                action_dim=saved["max_action_dim"],
                action_horizon=saved["chunk_size"],
                max_token_len=saved["tokenizer_max_length"],
                dtype=saved["dtype"],
                paligemma_variant=saved["paligemma_variant"],
                action_expert_variant=saved["action_expert_variant"],
            )
        known = {"action_dim", "action_horizon", "precision", "paligemma_variant", "action_expert_variant"}
        if set(saved) - known:
            raise SystemExit(f"config.json has fields this runner does not handle: {sorted(set(saved) - known)}")
        return cls(
            action_dim=saved["action_dim"],
            action_horizon=saved["action_horizon"],
            dtype=saved["precision"],
            paligemma_variant=saved["paligemma_variant"],
            action_expert_variant=saved["action_expert_variant"],
        )


# The contract checkpoint's export. Key renames, in order; the first rule whose prefix matches applies.
VLASH_KEY_RULES = (
    ("model.action_expert.", "paligemma_with_expert.gemma_expert."),
    ("model.layers.", "paligemma_with_expert.paligemma.model.language_model.layers."),
    ("model.vlm.model.", "paligemma_with_expert.paligemma.model."),
    ("model.prefix_embedder.lang_embedder.", "paligemma_with_expert.paligemma.lm_head."),
    ("model.suffix_embedder.", ""),
    ("model.action_out_proj.", "action_out_proj."),
)
VLASH_LAYER_PARTS = {".self_attn.vlm_attention.": ".self_attn.", ".mlp.vlm_mlp.": ".mlp."}
VLASH_BUFFERS = ("normalize_inputs.", "normalize_targets.", "unnormalize_outputs.")  # stats, not weights


def checkpoint_layout(path):
    """Which export a model.safetensors file is: openpi's own, or the contract checkpoint's ("vlash")."""
    with safetensors.safe_open(str(path), framework="pt", device="cpu") as f:
        return "vlash" if "model.action_expert.lm_head.weight" in f.keys() else "openpi"


def vlash_to_openpi(key):
    """Parameter name of openpi's PyTorch model for a key of the contract checkpoint; None for a stats buffer."""
    if key.startswith(VLASH_BUFFERS):
        return None
    for src, dst in VLASH_KEY_RULES:
        if key.startswith(src):
            key = dst + key[len(src):]
            break
    for src, dst in VLASH_LAYER_PARTS.items():
        key = key.replace(src, dst)
    return key


def load_norm_stats(checkpoint, layout):
    """-> (stats, source). openpi's export: the LIBERO norm_stats.json next to it. The contract checkpoint:
    the MEAN_STD buffers inside its file, which is also where FlashRT takes them from."""
    if layout == "vlash":
        stats = {}
        with safetensors.safe_open(str(checkpoint / "model.safetensors"), framework="np") as f:
            for target, prefix in (("state", "normalize_inputs.buffer_observation_state"),
                                   ("actions", "unnormalize_outputs.buffer_action")):
                stats[target] = {name: np.asarray(f.get_tensor(f"{prefix}.{name}"), dtype=np.float32)
                                 for name in ("mean", "std")}
        return stats, "buffers inside model.safetensors (MEAN_STD)"
    stats_path = checkpoint / "assets" / "physical-intelligence" / "libero" / "norm_stats.json"
    stats = {
        key: {name: np.asarray(value, dtype=np.float32) for name, value in entry.items()}
        for key, entry in json.loads(stats_path.read_text())["norm_stats"].items()
    }
    return stats, str(stats_path.relative_to(checkpoint))


def verify_weights(model, path, layout):
    """Every weight tensor of the file must be a model parameter with identical values once cast to the
    parameter's dtype. The contract checkpoint's normalization buffers are not parameters; they are counted.

    One exception is openpi's own doing: to_bfloat16_for_selected_params rounds every parameter to bf16 and
    only then casts the norms back to float32, so a float32 parameter of paligemma_with_expert holds bf16
    values. Those are compared after the same rounding and listed in the result."""
    state = model.state_dict()
    mismatches, checked, buffers = [], 0, 0
    rounded = []
    with safetensors.safe_open(str(path), framework="pt", device="cpu") as f:
        file_keys = set()
        for key in f.keys():
            name = key if layout == "openpi" else vlash_to_openpi(key)
            if name is None:
                buffers += 1
                continue
            file_keys.add(name)
            tensor = f.get_tensor(key)
            if name not in state:
                mismatches.append(f"{key}: not a model parameter")
                continue
            expected = tensor.to(state[name].dtype)
            if state[name].shape != tensor.shape:
                mismatches.append(f"{key}: shape differs from the model parameter")
            elif not torch.equal(expected, state[name]):
                if (state[name].dtype == torch.float32 and name.startswith("paligemma_with_expert.")
                        and torch.equal(tensor.to(torch.bfloat16).to(torch.float32), state[name])):
                    rounded.append(name)
                else:
                    mismatches.append(f"{key}: differs from the model parameter")
            checked += 1
    paligemma = model.paligemma_with_expert.paligemma
    # The embedding and lm_head are one tensor. The file keeps it once, under lm_head.weight (its
    # metadata says so), so embed_tokens.weight has no file tensor of its own: it must be the same object.
    embedding_is_lm_head = paligemma.lm_head.weight is paligemma.model.language_model.embed_tokens.weight
    if not embedding_is_lm_head:
        mismatches.append("lm_head.weight and embed_tokens.weight are not the same parameter")
    return {
        "file_tensors_checked": checked,
        "mismatches": mismatches,
        "stats_buffers_not_parameters": buffers,
        "float32_params_holding_bf16_rounded_values": rounded,
        "lm_head_and_embed_tokens_are_one_parameter": embedding_is_lm_head,
        "model_parameters_without_their_own_file_tensor": sorted(k for k in state if k not in file_keys),
    }


class SkipRandomInit(TorchDispatchMode):
    """Fills randomly-initialised tensors with zeros while openpi builds the model.

    openpi constructs the model in float32 with random values, which torch generates serially on the CPU
    (~88 s for 3.6 B parameters) although the checkpoint overwrites every parameter right afterwards.
    Only random in-place fills are replaced. Deterministic buffers (rotary frequencies, position ids) are
    left alone, and load_model(strict=True) followed by verify_weights() still establishes that every
    parameter carries its checkpoint value.
    """

    random_fills = ("aten.normal_", "aten.uniform_", "aten.trunc_normal_", "aten.kaiming_", "aten.xavier_",
                    "aten.random_", "aten.exponential_", "aten.cauchy_", "aten.log_normal_", "aten.bernoulli_")

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if str(func).startswith(self.random_fills):
            return args[0].zero_()
        return func(*args, **(kwargs or {}))


def build_model(cfg):
    """openpi's PI0Pytorch(config=cfg), as openpi.models.model.BaseModelConfig.load_pytorch builds it.

    The standard way, every parameter exists twice: float32 from the constructor, then bfloat16 for most of
    PaliGemma with the Expert. For 3.6 B parameters that is about 20 GB, which a 64-GB board can afford.
    COOVERLAP_LEAN_LOAD=1 builds the same model for a 16-GB board: on the meta device, so that no storage is
    allocated at all. (The constructor cannot be talked into building bfloat16 weights directly: openpi gives
    its two sub-models torch_dtype float32, and they are built with that as the default dtype.) The
    parameters then get their file tensors assigned (load_file_tensor_by_tensor) and the buffers are made
    real here. The dtypes are in any case the standard ones: the constructor ran as it always does, only
    without storage.
    """
    import openpi.models_pytorch.pi0_pytorch as pi0_pytorch

    if not LEAN_LOAD:
        with SkipRandomInit():
            return pi0_pytorch.PI0Pytorch(config=cfg)
    with torch.device("meta"):
        model = pi0_pytorch.PI0Pytorch(config=cfg)
    materialize_buffers(model)
    return model


def materialize_buffers(model):
    """The buffers of a model built on the meta device (the lean way): the values their constructors computed,
    but without storage behind them. This model has three, and none of them reads a weight: SigLIP's position
    ids and the rotary frequencies of the language model and of the Expert. Each is computed again exactly as
    its constructor does, then cast as PaliGemmaWithExpertModel's cast to bfloat16 left it. A buffer this
    function does not know stops the run instead of staying a meta tensor."""
    from transformers.models.gemma.modeling_gemma import GemmaRotaryEmbedding
    from transformers.models.siglip.modeling_siglip import SiglipVisionEmbeddings

    for module in model.modules():
        meta = {name for name, buffer in module._buffers.items() if buffer is not None and buffer.is_meta}
        if not meta:
            continue
        if isinstance(module, GemmaRotaryEmbedding) and meta == {"inv_freq"}:
            inv_freq, _ = module.rope_init_fn(module.config, torch.device("cpu"))  # GemmaRotaryEmbedding.__init__
            module.inv_freq = inv_freq.to(module.inv_freq.dtype)
            module.original_inv_freq = inv_freq
        elif isinstance(module, SiglipVisionEmbeddings) and meta == {"position_ids"}:
            module.position_ids = torch.arange(module.num_positions).expand((1, -1))  # its __init__
        else:
            raise SystemExit(f"lean loading does not know how to give the buffers {sorted(meta)} of "
                             f"{type(module).__name__} their values; they would stay on the meta device")
    left = [name for name, buffer in model.named_buffers() if buffer.is_meta]
    if left:
        raise SystemExit(f"buffers still on the meta device after building the model: {left}")


def load_file_tensor_by_tensor(model, path, layout):
    """What safetensors' load_model with assign=True does for a model built on the meta device (the lean way),
    checked the way strict=True checks: every file tensor becomes the data of the parameter that carries its
    name, cast to the parameter's dtype, which is the standard one; a file tensor that is no model parameter,
    or a model parameter without a file tensor, stops the run. One file tensor is in memory at a time. The
    parameter is a new one that takes the old one's place (a meta parameter cannot be given data): where one
    parameter sits under several names, the tied embedding, all of them get the same new one."""
    parameters = dict(model.named_parameters(remove_duplicate=False))  # both names of the tied embedding
    places = {}  # id() of a parameter -> [(module, attribute), ...]
    for module in model.modules():
        for name, param in module._parameters.items():
            if param is not None:
                places.setdefault(id(param), []).append((module, name))

    def put(param, tensor):
        new = torch.nn.Parameter(tensor, requires_grad=param.requires_grad)
        for module, name in places[id(param)]:
            module._parameters[name] = new

    loaded, foreign = set(), []  # id() of the parameters that got their file tensor; file tensors that are none
    with safetensors.safe_open(str(path), framework="pt", device="cpu") as f:
        for key in f.keys():
            name = key if layout == "openpi" else vlash_to_openpi(key)
            if name is None:
                continue  # the contract checkpoint's normalization buffers; verify_weights counts them
            if name not in parameters:
                foreign.append(key)
                continue
            param = parameters[name]
            put(param, f.get_tensor(key).to(param.dtype))
            loaded.add(id(param))
    if foreign:
        raise SystemExit(f"file tensors that are not model parameters: {foreign}")
    missing = sorted(name for name, param in parameters.items() if id(param) not in loaded)
    if missing:
        raise SystemExit(f"model parameters without a file tensor: {missing}")


def move_tensor_by_tensor(model, device):
    """model.to(device) for the lean path: one parameter or buffer at a time, so that the copy on the CPU and
    the copy on the device never both hold the whole model. The objects stay the ones they are (as
    Module._apply keeps them), so the tied embedding stays tied."""
    seen = set()
    for module in model.modules():
        own = [t for t in module._parameters.values() if t is not None]
        own += [t for t in module._buffers.values() if t is not None]
        for tensor in own:
            if id(tensor) not in seen:
                seen.add(id(tensor))
                tensor.data = tensor.data.to(device)


def load_model(cfg, checkpoint, device, seconds):
    """openpi.models.model.BaseModelConfig.load_pytorch + what create_trained_policy / Policy do next.
    Fills `seconds` with the time each step took. COOVERLAP_LEAN_LOAD=1 puts the three steps that would hold
    the whole model (build, reading the file, the move to the device) into forms that fit a 16-GB board;
    the model is the same, which verify_weights establishes either way."""
    t0 = time.perf_counter()
    model = build_model(cfg)
    seconds["build"] = time.perf_counter() - t0
    path = checkpoint / "model.safetensors"
    t0 = time.perf_counter()
    if LEAN_LOAD:
        load_file_tensor_by_tensor(model, path, cfg.layout)
    elif cfg.layout == "openpi":
        safetensors.torch.load_model(model, str(path))  # strict
    else:
        weights = {}
        with safetensors.safe_open(str(path), framework="pt", device="cpu") as f:
            for key in f.keys():
                name = vlash_to_openpi(key)
                if name is not None:
                    weights[name] = f.get_tensor(key)
        # The file keeps the tied embedding once (lm_head); load_state_dict(strict=True) wants both names.
        weights["paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight"] = (
            weights["paligemma_with_expert.paligemma.lm_head.weight"])
        model.load_state_dict(weights, strict=True)
        del weights
    seconds["load_file"] = time.perf_counter() - t0
    model.paligemma_with_expert.to_bfloat16_for_selected_params("bfloat16")
    t0 = time.perf_counter()
    verification = verify_weights(model, path, cfg.layout)
    verification["load"] = "lean" if LEAN_LOAD else "standard"
    seconds["verify"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    if LEAN_LOAD:
        move_tensor_by_tensor(model, device)
    else:
        model.to(device)
    seconds["move_to_device"] = time.perf_counter() - t0
    model.eval()
    return model, verification


# ---- timing --------------------------------------------------------------------------------------------


def inference(model, observation, noise, num_steps, device):
    return model.sample_actions(device, observation, noise=noise, num_steps=num_steps)


def timed_inference(model, observation, noise, num_steps, device):
    """-> wall_ms, gpu_ms, actions"""
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    start.record()
    actions = inference(model, observation, noise, num_steps, device)
    end.record()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1e3, start.elapsed_time(end), actions


class StageTimer:
    """Time each watched module spends between entering and leaving its forward, from CUDA events.

    Hooks fire only on `module(...)` calls; openpi calls the two language models' `.forward()` directly,
    so their decoder layers are watched instead. Watched modules must not nest.
    """

    def __init__(self):
        self.handles = []
        self.stages = {}

    def watch(self, name, *modules):
        state = {"pending": None, "intervals": []}
        self.stages[name] = state

        def enter(module, args):
            state["pending"] = [torch.cuda.Event(enable_timing=True), None]
            state["pending"][0].record()

        def leave(module, args, output):
            state["pending"][1] = torch.cuda.Event(enable_timing=True)
            state["pending"][1].record()
            state["intervals"].append(state["pending"])

        for module in modules:
            self.handles += [module.register_forward_pre_hook(enter), module.register_forward_hook(leave)]

    def reset(self):
        for state in self.stages.values():
            state["intervals"].clear()

    def totals(self):
        """-> {stage: ms}, {stage: number of forward calls}"""
        return (
            {name: sum(s.elapsed_time(e) for s, e in st["intervals"]) for name, st in self.stages.items()},
            {name: len(st["intervals"]) for name, st in self.stages.items()},
        )

    def remove(self):
        for handle in self.handles:
            handle.remove()


def watch_stages(model, timer):
    expert = model.paligemma_with_expert
    timer.watch("siglip", expert.paligemma.vision_tower)
    timer.watch("projector", expert.paligemma.model.multi_modal_projector)
    timer.watch("paligemma_lm", *expert.paligemma.language_model.layers)
    timer.watch("expert", *expert.gemma_expert.model.layers)
    timer.watch("suffix_mlp", model.action_in_proj, model.time_mlp_in, model.time_mlp_out)
    timer.watch("action_out_proj", model.action_out_proj)


def fixed_noise(cfg, seed, device, batch=1):
    generator = torch.Generator(device=device).manual_seed(seed)
    return torch.normal(  # PI0Pytorch.sample_noise's shape and scale
        mean=0.0, std=1.0, size=(batch, cfg.action_horizon, cfg.action_dim),
        dtype=torch.float32, device=device, generator=generator,
    )


def inference_noise(args, cfg, device, batch=1):
    """The noise the Expert starts from: drawn from --seed, or read from a file such as FlashRT's noise.npy."""
    if args.noise_from is None:
        return fixed_noise(cfg, args.seed, device, batch)
    noise = torch.from_numpy(np.load(args.noise_from).astype(np.float32)).to(device)
    if tuple(noise.shape) != (cfg.action_horizon, cfg.action_dim):
        raise SystemExit(f"{args.noise_from} is {tuple(noise.shape)}; the model needs "
                         f"{(cfg.action_horizon, cfg.action_dim)}")
    return noise[None].repeat(batch, 1, 1)


def action_report(actions, norm_stats):
    """-> dict about one [action_horizon, action_dim] normalized action chunk and its LIBERO form."""
    normalized = actions[0].detach().float().cpu().numpy()
    libero = unnormalize(normalized, norm_stats["actions"])[..., :7]  # LiberoOutputs keeps 7 dims
    return {
        "normalized_shape": list(normalized.shape),
        "normalized_is_finite": bool(np.isfinite(normalized).all()),
        "normalized_abs_mean": float(np.abs(normalized).mean()),
        "normalized_abs_max": float(np.abs(normalized).max()),
        "libero_7d_first_action": [round(float(v), 5) for v in libero[0]],
    }


# ---- commands ------------------------------------------------------------------------------------------


def openpi_commit(openpi_src):
    """-> the commit of the openpi checkout, after checking that it is the pinned one and that its model
    sources are unmodified. Every runner that loads openpi's model goes through here first."""
    repo = openpi_src.parent

    def git(*a):
        return subprocess.run(["git", "-C", str(repo), *a], capture_output=True, text=True, check=True).stdout

    commit = git("rev-parse", "HEAD").strip()
    pinned = (HERE.parent / "third_party" / "OPENPI_COMMIT").read_text().split()[0]
    if commit != pinned:
        raise SystemExit(f"openpi checkout is at {commit}; this project is pinned to {pinned}")
    dirty = git("status", "--porcelain", "--", "src/openpi/models_pytorch", "src/openpi/models/gemma.py",
                "src/openpi/shared/image_tools.py")
    if dirty:
        raise SystemExit(f"openpi model sources are modified:\n{dirty}")
    return commit


def environment(args, cfg, commit, norm_stats_source=None, n_tokens=None, state_is_normalized=False,
                positions=None):
    import transformers

    return {
        "host": platform.node(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(0) if args.device.startswith("cuda") else args.device,
        "transformers": transformers.__version__,
        "safetensors": safetensors.__version__,
        "sentencepiece": sentencepiece.__version__,
        "openpi_commit": commit,
        "checkpoint": str(args.checkpoint),
        "checkpoint_layout": cfg.layout,
        "norm_stats": norm_stats_source,
        "prompt_tokens": n_tokens,
        "token_layout": getattr(args, "layout", "openpi"),
        "positions_computed": positions[0] if positions else None,
        "positions_live": positions[1] if positions else None,
        "state_in_prompt": cfg.state_in_prompt,
        "state_is_normalized": state_is_normalized,
        "noise_from": str(args.noise_from) if args.noise_from else None,
        "num_steps": args.num_steps,
        "config": dataclasses.asdict(cfg),
        "observation": str(args.observation) if args.observation else "synthetic",
        "compile_backend": args.compile_backend,
        "no_pattern_matcher": args.no_pattern_matcher,
        "mask_dtype": args.mask_dtype,
    }


def compile_stats():
    """What torch.compile did: graphs built, graph breaks and their reasons."""
    import torch._dynamo as dynamo
    import torch._inductor.config as inductor_config

    counters = dynamo.utils.counters
    return {
        "inductor_cudagraphs": bool(inductor_config.triton.cudagraphs),
        "stats": dict(counters["stats"]),
        "graph_breaks": sum(counters["graph_break"].values()),
        "graph_break_reasons": [f"{reason}: {n}" for reason, n in counters["graph_break"].most_common(5)],
    }


def is_compiled(args, cfg):
    """Module hooks that record CUDA events would break compiled graphs, so a compiled model gets totals only."""
    return cfg.pytorch_compile_mode is not None or args.compile_backend is not None


def compile_description(args, cfg):
    return f"backend '{args.compile_backend}'" if args.compile_backend else f"openpi mode '{cfg.pytorch_compile_mode}'"


def cmd_check(args, model, cfg, observation, n_tokens, noise, norm_stats, summary):
    """Load-path verification plus a first look at the cost, so the model is known to run before benching."""
    print(f"prompt tokens: {n_tokens} of {cfg.max_token_len}; images: "
          f"{ {k: tuple(v.shape) for k, v in observation.images.items()} }", flush=True)

    # warm-up: the first call pays any PTX JIT and, with --compile-mode, the torch.compile build
    t0 = time.perf_counter()
    inference(model, observation, noise, args.num_steps, args.device)
    torch.cuda.synchronize()
    summary["first_call_seconds"] = round(time.perf_counter() - t0, 1)

    runs = [timed_inference(model, observation, noise, args.num_steps, args.device) for _ in range(3)]
    summary["check_runs"] = [
        {"wall_ms": round(wall, 3), "gpu_ms": round(gpu, 3), **action_report(actions, norm_stats)}
        for wall, gpu, actions in runs
    ]
    # Same input, same noise, same device: how far apart are two eager runs? This is the noise floor that
    # any "partitioned == unpartitioned" comparison has to be judged against.
    first, last = runs[0][2][0].float(), runs[-1][2][0].float()
    summary["repeat_max_abs_diff"] = float((first - last).abs().max())
    if args.reference:
        got = runs[-1][2][0].float().cpu().numpy()
        summary["reference_max_abs_diff"] = float(np.abs(np.load(args.reference) - got).max())

    if is_compiled(args, cfg):
        summary["check_compile"] = compile_stats()
    else:
        timer = StageTimer()
        watch_stages(model, timer)
        timer.reset()
        hooked = timed_inference(model, observation, noise, args.num_steps, args.device)
        totals, calls = timer.totals()
        timer.remove()
        summary["check_stages_ms"] = {name: round(v, 3) for name, v in totals.items()}
        summary["check_stage_calls"] = calls
        summary["check_stages_run"] = {"wall_ms": round(hooked[0], 3), "gpu_ms": round(hooked[1], 3)}

    np.save(args.out / "noise.npy", noise[0].cpu().numpy())
    np.save(args.out / "actions_norm.npy", runs[-1][2][0].float().cpu().numpy())
    print(f"  first call (incl. build-up): {summary['first_call_seconds']} s", flush=True)
    for run in summary["check_runs"]:
        print(f"  inference: wall {run['wall_ms']:.2f} ms, gpu {run['gpu_ms']:.2f} ms; "
              f"|actions| mean {run['normalized_abs_mean']:.4f}, finite {run['normalized_is_finite']}", flush=True)
    if "reference_max_abs_diff" in summary:
        print(f"  max |actions - reference| = {summary['reference_max_abs_diff']:.6f}", flush=True)
    if is_compiled(args, cfg):
        print(f"  torch.compile {compile_description(args, cfg)}: {summary['check_compile']}", flush=True)
    else:
        print(f"  hooked run: wall {hooked[0]:.2f} ms, gpu {hooked[1]:.2f} ms; stages (gpu-timeline ms): "
              + ", ".join(f"{name} {value:.2f}" for name, value in totals.items()), flush=True)


def cmd_bench(args, model, cfg, data, norm_stats, sp, summary):
    """For each batch size: clean timed runs, then hooked runs for the stage breakdown.
    Stacking B copies of one observation makes each call do B times the work without changing what is
    computed per element. How the time grows with B therefore tells the host-bound case (flat) from the
    device-bound one (grows with B)."""
    summary["bench"] = {}
    for batch in args.batches:
        observation, _ = build_observation(data, norm_stats, sp, cfg, args.device, batch=batch,
                                           state_is_normalized=args.state_normalized)
        noise = inference_noise(args, cfg, args.device, batch=batch)
        for _ in range(args.warmup):
            inference(model, observation, noise, args.num_steps, args.device)
        torch.cuda.synchronize()

        runs = [timed_inference(model, observation, noise, args.num_steps, args.device) for _ in range(args.iters)]
        with open(args.out / f"bench_B{batch}.csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["iteration", "wall_ms", "gpu_ms"])
            for i, (wall, gpu, _) in enumerate(runs):
                writer.writerow([i, f"{wall:.4f}", f"{gpu:.4f}"])

        result = {
            "iters": args.iters,
            "wall_ms": {k: round(v, 3) for k, v in
                        {"median": statistics.median(r[0] for r in runs), "min": min(r[0] for r in runs),
                         "max": max(r[0] for r in runs)}.items()},
            "gpu_ms": {k: round(v, 3) for k, v in
                       {"median": statistics.median(r[1] for r in runs), "min": min(r[1] for r in runs),
                        "max": max(r[1] for r in runs)}.items()},
            "last_action": action_report(runs[-1][2], norm_stats),
        }
        # Stage times come from separate, hooked runs so that the clean numbers carry no hook overhead.
        # Hooks that record CUDA events would break torch.compile's graphs, so a compiled model has none.
        if not is_compiled(args, cfg):
            timer = StageTimer()
            watch_stages(model, timer)
            hooked = []
            for _ in range(3):
                timer.reset()
                wall, gpu, _ = timed_inference(model, observation, noise, args.num_steps, args.device)
                totals, calls = timer.totals()
                hooked.append((wall, gpu, totals))
            timer.remove()
            with open(args.out / f"stages_B{batch}.csv", "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["run", "wall_ms", "gpu_ms", *hooked[0][2]])
                for i, (wall, gpu, totals) in enumerate(hooked):
                    writer.writerow([i, f"{wall:.4f}", f"{gpu:.4f}", *(f"{v:.4f}" for v in totals.values())])
            result["stages_ms"] = {name: round(statistics.median(h[2][name] for h in hooked), 3) for name in calls}
            result["stages_calls"] = calls
            result["stages_run_gpu_ms_median"] = round(statistics.median(h[1] for h in hooked), 3)
        if is_compiled(args, cfg):
            result["compile"] = compile_stats()
        summary["bench"][str(batch)] = result
        print(f"  batch {batch}: clean runs ({args.iters}) wall median {result['wall_ms']['median']:.2f} ms "
              f"[{result['wall_ms']['min']:.2f}, {result['wall_ms']['max']:.2f}], "
              f"gpu median {result['gpu_ms']['median']:.2f} ms"
              + ("; hooked stages: " + ", ".join(f"{name} {v:.2f}" for name, v in result["stages_ms"].items())
                 if "stages_ms" in result else ""), flush=True)

    if args.profile:
        from torch.profiler import ProfilerActivity, profile

        batch = args.batches[0]
        observation, _ = build_observation(data, norm_stats, sp, cfg, args.device, batch=batch,
                                           state_is_normalized=args.state_normalized)
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            timed_inference(model, observation, inference_noise(args, cfg, args.device, batch),
                            args.num_steps, args.device)
        (args.out / f"profiler_averages_B{batch}.txt").write_text(
            prof.key_averages().table(sort_by="cuda_time_total", row_limit=60))
        prof.export_chrome_trace(str(args.out / f"trace_B{batch}.json"))
        print(f"  profiler trace written to {args.out / f'trace_B{batch}.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=["check", "bench"])
    parser.add_argument("--checkpoint", required=True, type=pathlib.Path)
    parser.add_argument("--tokenizer", required=True, type=pathlib.Path)
    parser.add_argument("--openpi-src", required=True, type=pathlib.Path)
    parser.add_argument("--out", required=True, type=pathlib.Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num-steps", type=int, default=10, help="PI0Pytorch.sample_actions' default")
    parser.add_argument("--iters", type=int, default=20, help="bench: timed inferences")
    parser.add_argument("--warmup", type=int, default=3, help="bench: untimed inferences first")
    parser.add_argument("--batches", type=lambda s: [int(x) for x in s.split(",")], default=[1],
                        help="bench: batch sizes to time, as e.g. 1,2,4,8")
    parser.add_argument("--seed", type=int, default=0, help="seed of the noise and of a synthetic observation")
    parser.add_argument("--observation", type=pathlib.Path,
                        help=".npz with state [8], image and wrist_image [224,224,3] uint8, prompt; default: synthetic")
    parser.add_argument("--state-normalized", action="store_true",
                        help="with --observation: the file's state is already normalized to [-1, 1] (the way "
                             "flashrt_ref.py saves it); by default the runner normalizes it")
    parser.add_argument("--noise-from", type=pathlib.Path,
                        help=".npy [action_horizon, action_dim] to use as the Expert's starting noise instead "
                             "of drawing it (e.g. FlashRT's noise.npy, to compare two implementations)")
    parser.add_argument("--profile", action="store_true", help="bench: also record one torch.profiler trace")
    parser.add_argument("--compile-mode", default=None,
                        help="openpi's pytorch_compile_mode (e.g. reduce-overhead, max-autotune) instead of eager")
    parser.add_argument("--compile-backend", default=None,
                        help="a torch.compile backend applied by this runner on top of the eager model (e.g. "
                             "cudagraphs: the eager kernels inside CUDA graphs, no inductor rewriting)")
    parser.add_argument("--no-pattern-matcher", action="store_true",
                        help="torch._inductor.config.pattern_matcher = False before compiling. The pattern rewrites "
                             "run in AOTAutograd's joint graph for every backend, and one of them turns the prefix "
                             "pass's fp32-mask attention into a fused kernel that rejects bf16 query + fp32 mask.")
    parser.add_argument("--mask-dtype", default=None,
                        help="dtype of the additive attention mask openpi builds in _prepare_attention_masks_4d "
                             "(upstream: float32). Unmasked positions add 0 and masked ones -2.38e38, so the softmax is "
                             "the same for bf16; a float32 mask is what this torch's compiled attention kernels reject.")
    parser.add_argument("--reference", type=pathlib.Path,
                        help="check: .npy of the eager actions_norm.npy to compare against")
    parser.add_argument("--layout", choices=LAYOUTS, default="contract",
                        help="token layout the model computes: contract = only the views whose mask is true and the "
                        "prompt's own tokens (the default — the layout the experiments run in since 2026-12-10: "
                        "561 positions for the contract checkpoint's fixed input); openpi = the LIBERO inference "
                        "transforms as they are (968 positions, 561 live)")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    commit = openpi_commit(args.openpi_src)
    openpi_jax_free.install(args.openpi_src)
    torch.cuda.init()
    if args.no_pattern_matcher:
        import torch._inductor.config as inductor_config

        inductor_config.pattern_matcher = False
    layout = checkpoint_layout(args.checkpoint / "model.safetensors")
    cfg = Pi05Config.from_checkpoint(args.checkpoint, layout)
    if args.compile_mode:
        cfg = dataclasses.replace(cfg, pytorch_compile_mode=args.compile_mode)
    if layout == "vlash":  # a fixed boundary of the contract workload: the checkpoint's own denoise step count
        steps = json.loads((args.checkpoint / "config.json").read_text())["num_inference_steps"]
        if args.num_steps != steps:
            raise SystemExit(f"--num-steps {args.num_steps} is not the checkpoint's num_inference_steps {steps}")

    t0 = time.perf_counter()
    load_seconds = {}
    model, verification = load_model(cfg, args.checkpoint, args.device, load_seconds)
    parameters_by_dtype = {}
    for p in model.parameters():  # tied parameters are counted once here
        parameters_by_dtype[p.dtype] = parameters_by_dtype.get(p.dtype, 0) + p.numel()
    norm_stats, norm_stats_source = load_norm_stats(args.checkpoint, layout)
    sp = sentencepiece.SentencePieceProcessor(model_proto=args.tokenizer.read_bytes())
    data = load_observation(args.observation) if args.observation else synthetic_observation(
        norm_stats, args.seed, contract=cfg.state_in_prompt)
    state_is_normalized = (args.state_normalized or data.get("state_is_normalized", False)
                           or (args.observation is None and cfg.state_in_prompt))
    observation, n_tokens = build_observation(data, norm_stats, sp, cfg, args.device,
                                              state_is_normalized=state_is_normalized)
    if args.layout == "contract":  # the model itself hands every caller the input of the contract layout
        contract_model(model)
    computed, live = layout_positions(model, observation, args.layout)  # the model's own embed_prefix
    summary = {
        "environment": environment(args, cfg, commit, norm_stats_source, n_tokens, state_is_normalized,
                                   positions=(computed, live)),
        "load_seconds": {k: round(v, 1) for k, v in load_seconds.items()},
        "load_seconds_total": round(time.perf_counter() - t0, 1),
        "parameters": int(sum(parameters_by_dtype.values())),
        "parameter_tensors": len(list(model.parameters())),
        "parameter_dtypes": {str(k): v for k, v in parameters_by_dtype.items()},
        "weight_verification": verification,
    }
    print(f"loaded in {summary['load_seconds_total']} s {summary['load_seconds']}: "
          f"{summary['parameters'] / 1e9:.4f} B parameters, "
          f"{summary['parameter_tensors']} tensors; file tensors checked "
          f"{verification['file_tensors_checked']}, mismatches {len(verification['mismatches'])}", flush=True)
    for line in verification["mismatches"]:
        print(f"  MISMATCH {line}", flush=True)
    print(f"  parameters without their own file tensor: "
          f"{verification['model_parameters_without_their_own_file_tensor']}; lm_head and embedding are one "
          f"parameter: {verification['lm_head_and_embed_tokens_are_one_parameter']}", flush=True)

    if args.mask_dtype:
        mask_dtype = {"fp32": torch.float32, "float32": torch.float32,
                      "bf16": torch.bfloat16, "bfloat16": torch.bfloat16}.get(args.mask_dtype)
        if mask_dtype is None:
            raise SystemExit(f"unknown --mask-dtype {args.mask_dtype!r}; use fp32 or bf16")
        upstream_prepare = model._prepare_attention_masks_4d

        def prepare_attention_masks_4d(att_2d_masks):  # the upstream mask, in another dtype
            return upstream_prepare(att_2d_masks).to(mask_dtype)

        model._prepare_attention_masks_4d = prepare_attention_masks_4d

    if args.compile_backend:
        if cfg.pytorch_compile_mode is not None:
            raise SystemExit("--compile-backend and --compile-mode are alternatives, not companions")
        # What openpi's PI0Pytorch.__init__ does for pytorch_compile_mode, with this runner's choice of backend.
        model.sample_actions = torch.compile(model.sample_actions, backend=args.compile_backend)

    summary["environment"]["tokenizer_pieces"] = int(getattr(sp, "vocab_size", sp.get_piece_size)())
    print(f"  checkpoint layout {cfg.layout}; norm stats from {norm_stats_source}; prompt {n_tokens} tokens"
          f"{' (state included)' if cfg.state_in_prompt else ''}; actions {cfg.action_horizon} x {cfg.action_dim}; "
          f"token layout {args.layout}: {computed} positions computed, {live} live",
          flush=True)

    if args.observation is None:  # keep the synthetic input so later runs replay the same observation
        np.savez(args.out / "observation.npz", state=data["observation/state"], image=data["observation/image"],
                 wrist_image=data["observation/wrist_image"], prompt=np.str_(data["prompt"]),
                 state_normalized=np.bool_(state_is_normalized))

    if args.mode == "check":
        cmd_check(args, model, cfg, observation, n_tokens, inference_noise(args, cfg, args.device), norm_stats, summary)
    else:
        cmd_bench(args, model, cfg, data, norm_stats, sp, summary)

    (args.out / f"summary_{args.mode}.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"wrote {args.out / f'summary_{args.mode}.json'}", flush=True)
    if verification["mismatches"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
