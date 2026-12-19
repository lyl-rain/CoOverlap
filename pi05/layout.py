"""How many positions one π0.5 inference computes on this stack, and the contract workload's own layout.

openpi's LIBERO *inference* transforms, which pi05_ref.build_observation mirrors, always carry three camera
slots and pad the prompt to the checkpoint's tokenizer_max_length: a view that does not exist is a zero image
whose tokens are masked, and the prompt is followed by padding tokens. The model computes every position all
the same; the attention mask only keeps the masked ones from being read. So one checkpoint, two views and 49
prompt tokens are

  openpi    3 x 256 + 200 = 968 positions computed, of which 2 x 256 + 49 = 561 are live
  contract  2 x 256 + 49  = 561 positions: what FlashRT runs for this checkpoint (its encoder_seq_len)

— the "560 / 800" calibres task book §1.1 tells not to mix (800 is EagleVLA's: three cameras), and a third
one besides. Every number taken with Blocks before 2026-12-10 is in the openpi layout.

The contract layout is the model's input, and it cannot be the observation's: openpi's own preprocessing
refuses an observation with fewer than its three camera keys (models_pytorch/preprocessing_pytorch.py), so the
masked view and the padded prompt are dropped after that preprocessing, from what _preprocess_observation hands
back. Two ways to do that, and they do not reach the same calls:

  contract_model(model)  the model's own method, replaced on the instance. Every caller sees the layout —
                         sample_actions, a torch.compile of it, Blocks, the graphs — on any batch. This is
                         --layout contract in blocks_run.py, pair_run.py and pi05_ref.py.
  CompactModel           a wrapper: only the calls made on the wrapper see the layout. wrapper.sample_actions
                         is the inner model's bound method (the wrapper's __getattr__ hands it over, with the
                         inner model as self), so it computes the observation as it was built: 968 positions.
                         layout_run.py, tokens_run.py, k8_serial.py and replay_run.py hand Blocks this way.

Either way the model itself is not touched: the views that are not masked and the prompt's own tokens are its
input, in their order, and a live position attends to exactly the live positions it attended to before (the
live outputs are the same function of the live inputs; whether they are the same bits is measured by
layout_run.py check, and the two ways against each other by results/20261210-layout-default-smoke-v3/bridge.py).
"""
import torch

LAYOUTS = ("openpi", "contract")


def split_options(p):
    """How the PaliGemma language model is cut — the same two options blocks_run.py and pair_run.py take."""
    p.add_argument("--layers-per-block", type=int, default=6, help="PaliGemma layers per block")
    p.add_argument("--block-layers", default=None,
                   help="layer counts of the PaliGemma blocks, e.g. 3,2,3,2,3,2,3 (overrides --layers-per-block)")


def split_of(args):
    """-> the layer counts per block the options name: --block-layers, else None for equal blocks."""
    return [int(x) for x in args.block_layers.split(",")] if getattr(args, "block_layers", None) else None


def handed_model(model, observation, layout):
    """The model as a runner in `layout` should hand it to Blocks."""
    return CompactModel(model, observation) if layout == "contract" else model


def positions(model, observation, layout):
    """-> (positions computed, positions live), from the model's own embed_prefix in that layout."""
    with torch.no_grad():
        handed = handed_model(model, observation, layout)
        _, pad_masks, _ = model.embed_prefix(*handed._preprocess_observation(observation, train=False)[:4])
    return int(pad_masks.shape[1]), int(pad_masks[0].sum())


def contract_model(model):
    """`model` itself, its _preprocess_observation replaced on the instance so that it hands every caller the
    input of its observation in the contract layout. -> model.

    After openpi's own preprocessing: only the views whose mask is true and the prompt's own tokens are passed
    on. Any batch whose elements share the prompt mask."""
    upstream = model._preprocess_observation

    def _preprocess_observation(observation, *, train=True):
        images, img_masks, lang_tokens, lang_masks, state = upstream(observation, train=train)
        keep = [i for i, mask in enumerate(img_masks) if bool(mask.all())]
        live = lang_masks[0].bool()
        if not keep or not bool(live.any()):
            raise ValueError("the observation has no live view or no live prompt token")
        if not bool((lang_masks.bool() == live).all()):
            raise ValueError("the prompt mask differs between the batch elements")
        return ([images[i] for i in keep], [img_masks[i] for i in keep],
                lang_tokens[:, live], lang_masks[:, live], state)

    model._preprocess_observation = _preprocess_observation
    return model


class CompactModel:
    """`model`, asked for the input of one observation in the contract layout."""

    def __init__(self, model, observation):
        self.__dict__.update(model=model)
        images, img_masks, lang_tokens, lang_masks, state = model._preprocess_observation(observation, train=False)
        keep = [i for i, mask in enumerate(img_masks) if bool(mask.all())]
        live = lang_masks[0].bool()
        if not keep or not bool(live.any()):
            raise ValueError("the observation has no live view or no live prompt token")
        self.__dict__.update(kept_views=keep, live_prompt=live)
        self.input = ([images[i] for i in keep], [img_masks[i] for i in keep],
                      lang_tokens[:, live], lang_masks[:, live], state)

    def _preprocess_observation(self, observation, *, train=True):
        return self.input

    def __getattr__(self, name):
        return getattr(self.__dict__["model"], name)
