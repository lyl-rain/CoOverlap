"""Stand-ins for the two openpi helper modules that import jax at module level.

openpi's PyTorch π0 model (`openpi/models_pytorch/pi0_pytorch.py`) is pure PyTorch, but it imports
`openpi.models.gemma.get_config` and, through `preprocessing_pytorch`,
`openpi.shared.image_tools.resize_with_pad_torch`. Both of those helper modules import jax at the top,
and jetson-torch-env has no jax. `install()` registers jax-free modules under those two names before
openpi is imported.

The definitions below are copied from the pinned revision (third_party/OPENPI_COMMIT):
  * `Config`, `get_config`       <- src/openpi/models/gemma.py
  * `resize_with_pad_torch`      <- src/openpi/shared/image_tools.py
Left out on purpose: `Config.lora_configs` and the `*_lora` variants, which only the jax model reads.
The values in get_config() are checked indirectly: the checkpoint is loaded with strict=True, so a
width, depth or head count that disagrees with the weights makes the load fail.
"""

import dataclasses
import pathlib
import sys
import types

import torch
import torch.nn.functional as F  # noqa: N812


@dataclasses.dataclass
class Config:
    width: int
    depth: int
    mlp_dim: int
    num_heads: int
    num_kv_heads: int
    head_dim: int


def get_config(variant: str) -> Config:
    """Returns config for specified gemma variant."""
    if variant == "dummy":
        return Config(
            width=64,
            depth=4,
            mlp_dim=128,
            num_heads=8,
            num_kv_heads=1,
            head_dim=16,
        )
    if variant == "gemma_300m":
        # 311M params
        return Config(
            width=1024,
            depth=18,
            mlp_dim=4096,
            num_heads=8,
            num_kv_heads=1,
            head_dim=256,
        )
    if variant == "gemma_2b":
        return Config(
            width=2048,
            depth=18,
            mlp_dim=16_384,
            num_heads=8,
            num_kv_heads=1,
            head_dim=256,
        )
    raise ValueError(f"Unknown variant: {variant}")


def resize_with_pad_torch(
    images: torch.Tensor,
    height: int,
    width: int,
    mode: str = "bilinear",
) -> torch.Tensor:
    """PyTorch version of resize_with_pad. Resizes an image to a target height and width without distortion
    by padding with black. If the image is float32, it must be in the range [-1, 1].

    Args:
        images: Tensor of shape [*b, h, w, c] or [*b, c, h, w]
        height: Target height
        width: Target width
        mode: Interpolation mode ('bilinear', 'nearest', etc.)

    Returns:
        Resized and padded tensor with same shape format as input
    """
    # Check if input is in channels-last format [*b, h, w, c] or channels-first [*b, c, h, w]
    if images.shape[-1] <= 4:  # Assume channels-last format
        channels_last = True
        # Convert to channels-first for torch operations
        if images.dim() == 3:
            images = images.unsqueeze(0)  # Add batch dimension
        images = images.permute(0, 3, 1, 2)  # [b, h, w, c] -> [b, c, h, w]
    else:
        channels_last = False
        if images.dim() == 3:
            images = images.unsqueeze(0)  # Add batch dimension

    batch_size, channels, cur_height, cur_width = images.shape

    # Calculate resize ratio
    ratio = max(cur_width / width, cur_height / height)
    resized_height = int(cur_height / ratio)
    resized_width = int(cur_width / ratio)

    # Resize
    resized_images = F.interpolate(
        images, size=(resized_height, resized_width), mode=mode, align_corners=False if mode == "bilinear" else None
    )

    # Handle dtype-specific clipping
    if images.dtype == torch.uint8:
        resized_images = torch.round(resized_images).clamp(0, 255).to(torch.uint8)
    elif images.dtype == torch.float32:
        resized_images = resized_images.clamp(-1.0, 1.0)
    else:
        raise ValueError(f"Unsupported image dtype: {images.dtype}")

    # Calculate padding
    pad_h0, remainder_h = divmod(height - resized_height, 2)
    pad_h1 = pad_h0 + remainder_h
    pad_w0, remainder_w = divmod(width - resized_width, 2)
    pad_w1 = pad_w0 + remainder_w

    # Pad
    constant_value = 0 if images.dtype == torch.uint8 else -1.0
    padded_images = F.pad(
        resized_images,
        (pad_w0, pad_w1, pad_h0, pad_h1),  # left, right, top, bottom
        mode="constant",
        value=constant_value,
    )

    # Convert back to original format if needed
    if channels_last:
        padded_images = padded_images.permute(0, 2, 3, 1)  # [b, c, h, w] -> [b, h, w, c]
        if batch_size == 1 and images.shape[0] == 1:
            padded_images = padded_images.squeeze(0)  # Remove batch dimension if it was added

    return padded_images


def install(openpi_src: pathlib.Path) -> None:
    """Makes `import openpi...` work from the pinned checkout, with the two jax-bound helpers replaced."""
    sys.path.insert(0, str(openpi_src))
    import openpi.models  # noqa: E402  (empty __init__.py: binds the real package)
    import openpi.shared  # noqa: E402

    gemma = types.ModuleType("openpi.models.gemma")
    gemma.Config = Config
    gemma.get_config = get_config
    image_tools = types.ModuleType("openpi.shared.image_tools")
    image_tools.resize_with_pad_torch = resize_with_pad_torch

    sys.modules[gemma.__name__] = gemma
    sys.modules[image_tools.__name__] = image_tools
    openpi.models.gemma = gemma
    openpi.shared.image_tools = image_tools
