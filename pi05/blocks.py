#!/usr/bin/env python3
"""Sub-blocks of one π0.5 inference as separate, replayable units on the PyTorch stack.

Blocks, as chosen on 2026-12-09 (openpi's eager kernels; Expert = one denoise step):
  siglip         SigLIP over the three images (the masked one included, as upstream does), the projector, the
                 language embedding, and their concatenation -> the prefix embeddings
  pg0, pg1, ...  PaliGemma language-model layers, in order: 6 layers per block by default, or the layer counts
                 given as `block_layers` (e.g. 3,2,3,2,3,2,3 for eight sub-blocks in all); each block writes its
                 layers' key/value cache
  expert         one Expert denoise step: time embedding and time MLP, action_in_proj, the 18-layer expert
                 attending to the prefix cache, action_out_proj, and the Euler update of the noise buffer

Each block is captured as one CUDA graph from the eager kernels, so a replay is bitwise the direct call of the
same function. The block functions mirror openpi's sample_actions line by line. What they leave out is
host-side work that must not sit inside a graph (building masks from Python lists) and the prefix's final
norm, whose result nothing reads in inference.

Everything a block reads or writes is a fixed buffer that lives as long as the object: each block's output,
the prefix key/value cache, the rotary embedding, the noisy actions, the current time. A graph captured later
may point at these buffers, a replay never allocates, and two graphs of one block captured under different SM
masks or green contexts are interchangeable: whichever runs leaves the same buffers in the same state.
"""
import math
import statistics

import torch
import torch.nn.functional as F


class KVCache:
    """The prefix key/value cache as fixed buffers. paligemma_with_expert does two things with the cache: the
    prefix layers write it (update), the Expert layers read it (cache[layer]). Every prefix graph writes this
    same memory, so an Expert graph reads what the prefix graph before it wrote, whichever graphs those are."""

    def __init__(self, key, value):
        self.key, self.value = key, value  # one tensor per layer

    @classmethod
    def like(cls, cache):
        """Zeroed buffers with the shape and dtype of a filled transformers cache."""
        return cls([torch.zeros_like(k) for k in cache.key_cache],
                   [torch.zeros_like(v) for v in cache.value_cache])

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        self.key[layer_idx].copy_(key_states)
        self.value[layer_idx].copy_(value_states)
        return self.key[layer_idx], self.value[layer_idx]

    def __getitem__(self, layer_idx):
        return self.key[layer_idx], self.value[layer_idx]

    def get_seq_length(self, layer_idx=0):
        return self.key[0].shape[-2]


def timed_ms(fn, iters, warmup=3):
    """CUDA-event times in ms of `iters` calls of `fn`, after `warmup` untimed ones."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(iters)]
    for start, end in events:
        start.record()
        fn()
        end.record()
    torch.cuda.synchronize()
    return [start.elapsed_time(end) for start, end in events]


def stats(values):
    return {"n": len(values), "median": statistics.median(values), "min": min(values), "max": max(values)}


def layer_groups(n_layers, layers_per_block=6, block_layers=None):
    """-> [(lo, hi), ...] over the language model's layers: equal blocks of `layers_per_block` layers, or one
    block per entry of `block_layers`, the number of layers in that block."""
    sizes = ([layers_per_block] * (n_layers // layers_per_block) if block_layers is None
             else [int(n) for n in block_layers])
    if not sizes or min(sizes) < 1 or sum(sizes) != n_layers:
        raise ValueError(f"blocks of {sizes} layer(s) do not cover {n_layers} layers exactly")
    groups, lo = [], 0
    for size in sizes:
        groups.append((lo, lo + size))
        lo += size
    return groups


class Blocks:
    """The sub-blocks of one inference on one observation: callable directly, and captured as CUDA graphs."""

    def __init__(self, model, cfg, observation, num_steps, layers_per_block=6, block_layers=None):
        import openpi.models_pytorch.pi0_pytorch as pi0_pytorch
        from transformers.masking_utils import create_causal_mask

        self.model, self.cfg, self.num_steps = model, cfg, num_steps
        self.pi0_pytorch = pi0_pytorch
        self.pair = model.paligemma_with_expert
        self.pair.paligemma.language_model.config._attn_implementation = "eager"  # noqa: SLF001  # as sample_actions does
        self.gemma = self.pair.paligemma.language_model  # openpi keeps this a GemmaModel: .layers, .norm, .rotary_emb
        self.layer_blocks = layer_groups(len(self.gemma.layers), layers_per_block, block_layers)
        self.names = ["siglip"] + [f"pg{i}" for i in range(len(self.layer_blocks))] + ["expert"]
        self.prefix = self.names[:-1]

        device = observation.state.device
        bsize, horizon, dim = observation.state.shape[0], cfg.action_horizon, cfg.action_dim
        images, img_masks, lang_tokens, lang_masks, state = model._preprocess_observation(observation, train=False)
        self.images = [image.clone() for image in images]  # graph inputs: they must not move
        self.lang_tokens = lang_tokens.clone()
        with torch.no_grad():
            # Upstream's prefix pass, once: its embeddings are what the siglip block must reproduce, its masks
            # are what every later block needs, and its cache is what the pg blocks must reproduce.
            self.reference_prefix, pad_masks, att_masks = model.embed_prefix(
                self.images, img_masks, self.lang_tokens, lang_masks)
        att_2d_masks = pi0_pytorch.make_att_2d_masks(pad_masks, att_masks)
        self.prefix_position_ids = torch.cumsum(pad_masks, dim=1) - 1
        self.prefix_mask = model._prepare_attention_masks_4d(att_2d_masks)
        # What GemmaModel.forward derives before its layer loop.
        self.reference_cache = self.upstream_prefix_cache()
        self.cache = KVCache.like(self.reference_cache)
        self.cache_position = torch.arange(self.reference_prefix.shape[1], device=device)
        self.causal_mask = create_causal_mask(
            config=self.gemma.config, input_embeds=self.reference_prefix, attention_mask=self.prefix_mask,
            cache_position=self.cache_position, past_key_values=self.cache,
            position_ids=self.prefix_position_ids)

        # One call of upstream embed_suffix gives the Expert step's masks; its tensor work is mirrored in expert().
        x_sample = torch.zeros(bsize, horizon, dim, dtype=torch.float32, device=device)
        t_sample = torch.ones(bsize, dtype=torch.float32, device=device)
        with torch.no_grad():
            self.reference_suffix = model.embed_suffix(state, x_sample, t_sample)
        _, suffix_pad_masks, suffix_att_masks, _ = self.reference_suffix
        prefix_pad_2d_masks = pad_masks[:, None, :].expand(bsize, suffix_pad_masks.shape[1], pad_masks.shape[1])
        suffix_att_2d_masks = pi0_pytorch.make_att_2d_masks(suffix_pad_masks, suffix_att_masks)
        full_att_2d_masks = torch.cat([prefix_pad_2d_masks, suffix_att_2d_masks], dim=2)
        prefix_offsets = torch.sum(pad_masks, dim=-1)[:, None]
        self.step_position_ids = prefix_offsets + torch.cumsum(suffix_pad_masks, dim=1) - 1
        self.step_mask = model._prepare_attention_masks_4d(full_att_2d_masks)

        # The fixed buffers of the blocks.
        self.dtype = self.gemma.layers[0].self_attn.q_proj.weight.dtype  # what GemmaModel.forward casts the prefix to
        seq = self.reference_prefix.shape[1]
        self.hidden = [torch.empty_like(self.reference_prefix)] + [
            torch.empty(bsize, seq, self.gemma.config.hidden_size, dtype=self.dtype, device=device)
            for _ in self.layer_blocks]
        with torch.no_grad():
            cos, sin = self.gemma.rotary_emb(self.reference_prefix.to(self.dtype), self.prefix_position_ids)
        self.cos, self.sin = cos.clone(), sin.clone()

        # The denoising schedule, with upstream's own float32 arithmetic; the Expert reads the time of step k
        # from one buffer, so one Expert graph serves every step.
        self.dt = torch.tensor(-1.0 / num_steps, dtype=torch.float32, device=device)
        self.times = []
        time = torch.tensor(1.0, dtype=torch.float32, device=device)
        while time >= -self.dt / 2:
            self.times.append(time.expand(bsize).clone())  # upstream: expanded_time = time.expand(bsize)
            time += self.dt
        if len(self.times) != num_steps:
            raise RuntimeError(f"the schedule has {len(self.times)} steps, not {num_steps}")
        self.x_t = torch.empty_like(x_sample)
        self.timestep = torch.empty_like(t_sample)
        self.v_t = torch.empty_like(x_sample)
        self.sets = {}  # graph sets: {set key: {block name: {"graph", "seen"}}}

    # ---- the blocks, as plain functions -------------------------------------------------------------------

    def siglip(self):
        """PI0Pytorch.embed_prefix without its mask bookkeeping, into the first buffer."""
        embs = [self.pair.embed_image(image) for image in self.images]
        lang_emb = self.pair.embed_language_tokens(self.lang_tokens)
        embs.append(lang_emb * math.sqrt(lang_emb.shape[-1]))
        self.hidden[0].copy_(torch.cat(embs, dim=1))

    def paligemma(self, index):
        """The layers of block `index`, called exactly as GemmaModel.forward's loop calls them, with what that
        forward does before its loop (in block 0). Reads buffer `index`, writes buffer `index + 1`."""
        lo, hi = self.layer_blocks[index]
        hidden = self.hidden[index]
        if index == 0:
            if hidden.dtype != self.dtype:
                hidden = hidden.to(self.dtype)
            cos, sin = self.gemma.rotary_emb(hidden, self.prefix_position_ids)
            self.cos.copy_(cos)
            self.sin.copy_(sin)
        for layer in self.gemma.layers[lo:hi]:
            hidden = layer(hidden_states=hidden, attention_mask=self.causal_mask,
                           position_ids=self.prefix_position_ids, past_key_value=self.cache,
                           output_attentions=False, use_cache=True, cache_position=self.cache_position,
                           position_embeddings=(self.cos, self.sin), adarms_cond=None)[0]
        self.hidden[index + 1].copy_(hidden)

    def suffix_parts(self, x_t, timestep):
        """embed_suffix's tensor work for pi05 -> (the action tokens, the adaRMS condition)."""
        model = self.model
        time_emb = self.pi0_pytorch.create_sinusoidal_pos_embedding(
            timestep, model.action_in_proj.out_features, min_period=4e-3, max_period=4.0, device=timestep.device)
        time_emb = time_emb.type(dtype=timestep.dtype)

        def time_mlp_func(time_emb):
            x = model.time_mlp_in(time_emb)
            x = F.silu(x)  # swish == silu
            x = model.time_mlp_out(x)
            return F.silu(x)

        return model.action_in_proj(x_t), time_mlp_func(time_emb)

    def expert(self):
        """PI0Pytorch.denoise_step for pi05 (the state is not used) on the step's fixed masks, then upstream's
        Euler update, both in place: v_t -> its buffer, x_t <- x_t + dt * v_t."""
        action_emb, adarms_cond = self.suffix_parts(self.x_t, self.timestep)
        self.pair.gemma_expert.model.config._attn_implementation = "eager"  # noqa: SLF001
        outputs_embeds, _ = self.pair.forward(attention_mask=self.step_mask, position_ids=self.step_position_ids,
                                              past_key_values=self.cache, inputs_embeds=[None, action_emb],
                                              use_cache=False, adarms_cond=[None, adarms_cond])
        suffix_out = outputs_embeds[1][:, -self.cfg.action_horizon:]
        v_t = self.model.action_out_proj(suffix_out.to(dtype=torch.float32))
        self.v_t.copy_(v_t)
        self.x_t.copy_(self.x_t + self.dt * v_t)

    # ---- the state and running the blocks -----------------------------------------------------------------

    def upstream_prefix_cache(self):
        """-> the cache upstream's own prefix call leaves (the KV the pg blocks must reproduce)."""
        with torch.no_grad():
            _, cache = self.pair.forward(attention_mask=self.prefix_mask, position_ids=self.prefix_position_ids,
                                         past_key_values=None, inputs_embeds=[self.reference_prefix, None],
                                         use_cache=True)
        return cache

    def state(self):
        """The fixed buffers the blocks write, as {name: tensor}. Live buffers, not copies."""
        tensors = {f"hidden_{i}": h for i, h in enumerate(self.hidden)}
        tensors.update(cos=self.cos, sin=self.sin, x_t=self.x_t, v_t=self.v_t)
        for i in range(len(self.cache.key)):
            tensors[f"key_{i}"], tensors[f"value_{i}"] = self.cache.key[i], self.cache.value[i]
        return tensors

    def snapshot(self):
        return {name: tensor.clone() for name, tensor in self.state().items()}

    def restore(self, snapshot):
        for name, tensor in self.state().items():
            tensor.copy_(snapshot[name])

    def body(self, name):
        """Block `name` as one callable over the fixed buffers."""
        if name in ("siglip", "expert"):
            return getattr(self, name)
        return lambda: self.paligemma(int(name[2:]))

    def run_direct(self, noise):
        """The whole inference from the block functions, without graphs."""
        if noise is not None:
            self.x_t.copy_(noise)
        self.siglip()
        for index in range(len(self.layer_blocks)):
            self.paligemma(index)
        for time in self.times:
            self.timestep.copy_(time)
            self.expert()
        return self.x_t.clone()

    def capture(self, key=None, stream=None, witness=None, warmups=3):
        """Capture every block once on `stream` (None: a fresh one), so under that stream's SM mask or green
        context if it has one. The set is kept as self.sets[key]."""
        stream = torch.cuda.Stream() if stream is None else stream
        stream.wait_stream(torch.cuda.current_stream())
        with torch.no_grad(), torch.cuda.stream(stream):
            for _ in range(warmups):
                self.run_direct(self.x_t)
            stream.synchronize()
            self.sets[key] = {name: self._capture(name, stream, witness) for name in self.names}
        return self.sets[key]

    def capture_block(self, name, key, stream, witness=None, warmups=3):
        """A second graph of block `name`, captured on `stream`: interchangeable with the base graph, but it
        carries that stream's SM mask or green context. Kept as self.sets[key][name]."""
        stream.wait_stream(torch.cuda.current_stream())
        body = self.body(name)
        with torch.no_grad(), torch.cuda.stream(stream):
            for _ in range(warmups):
                body()
            stream.synchronize()
            self.sets[key] = {name: self._capture(name, stream, witness)}
        return self.sets[key][name]

    def _capture(self, name, stream, witness):
        """Block `name` as one graph; with a witness, the smid probe is recorded first in the same graph."""
        seen = None if witness is None else witness.buffer()
        body = self.body(name)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            if witness is not None:
                witness.record(seen)
            body()
        return {"graph": graph, "seen": seen}

    def replay_plan(self, plan, noise=None):
        """Replay [(block name, set key), ...] in order on the current stream; each Expert entry takes the next
        time of the schedule. noise=None keeps the noise buffer as it is."""
        if noise is not None:
            self.x_t.copy_(noise)
        step = 0
        for name, key in plan:
            if name == "expert":
                self.timestep.copy_(self.times[step])
                step += 1
            self.sets[key][name]["graph"].replay()
        return self.x_t.clone()

    def replay(self, noise=None, key=None):
        """The whole inference from graph set `key` (None: the set captured without one), on the current stream."""
        return self.replay_plan([(name, key) for name in self.prefix] + [("expert", key)] * self.num_steps, noise)

    def replay_block(self, name, key=None):
        """One block's graph from set `key`, on the current stream, whatever the block's inputs hold now."""
        self.sets[key][name]["graph"].replay()
