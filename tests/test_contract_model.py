"""contract_model on a mock: does every caller of the model see the layout, on any batch, also under torch.compile."""
import sys
import types

import torch

sys.path.insert(0, "/Users/moblumen/Desktop/CoOverlap2/pi05")
from layout import CompactModel, contract_model, handed_model, positions  # noqa: E402


class Fake(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(4, 4)
        self.preprocess_calls = 0

    def _preprocess_observation(self, observation, *, train=True):
        self.preprocess_calls += 1
        return (list(observation.images.values()), list(observation.image_masks.values()),
                observation.tokenized_prompt, observation.tokenized_prompt_mask, observation.state)

    def embed_prefix(self, images, img_masks, lang_tokens, lang_masks):
        n = sum(image.shape[1] for image in images) + lang_tokens.shape[1]
        pad = torch.ones(lang_tokens.shape[0], n, dtype=torch.bool)
        return torch.zeros(lang_tokens.shape[0], n, 4), pad, pad

    def sample_actions(self, device, observation, noise, num_steps):
        images, img_masks, lang_tokens, lang_masks, state = self._preprocess_observation(observation, train=False)
        x = torch.cat([state, lang_tokens.reshape(state.shape[0], -1)[..., :0]], dim=1)
        for _ in range(num_steps):
            x = self.lin(x)
        return x, (len(images), lang_tokens.shape[1])


def observation(batch):
    b = lambda x: x.repeat(batch, *(1,) * (x.ndim - 1))
    return types.SimpleNamespace(
        images={"a": b(torch.randn(1, 5, 4)), "b": b(torch.randn(1, 5, 4)), "c": b(torch.randn(1, 5, 4))},
        image_masks={"a": b(torch.tensor([True])), "b": b(torch.tensor([True])), "c": b(torch.tensor([False]))},
        tokenized_prompt=b(torch.randn(1, 9, 4)),
        tokenized_prompt_mask=b(torch.tensor([[1] * 5 + [0] * 4], dtype=torch.bool)),
        state=b(torch.randn(1, 4)))


def main():
    model = Fake()
    obs = observation(1)
    full, compact = (3, 9), (2, 5)
    out = {}
    out["as loaded: sample_actions"] = model.sample_actions("cpu", obs, None, 1)[1]
    out["as loaded: positions(contract) — through the wrapper"] = positions(model, obs, "contract")
    wrapped = handed_model(model, obs, "contract")
    out["wrapper._preprocess_observation"] = (len(wrapped._preprocess_observation(obs)[0]), wrapped._preprocess_observation(obs)[2].shape[1])
    out["wrapper.sample_actions (the inner model's method)"] = wrapped.sample_actions("cpu", obs, None, 1)[1]
    assert model.sample_actions("cpu", obs, None, 1)[1] == full and wrapped.sample_actions("cpu", obs, None, 1)[1] == full
    assert (len(wrapped._preprocess_observation(obs)[0]), wrapped._preprocess_observation(obs)[2].shape[1]) == compact

    same_object = contract_model(model) is model
    out["contract_model returns the same object"] = same_object
    out["after: sample_actions, batch 1"] = model.sample_actions("cpu", obs, None, 1)[1]
    out["after: sample_actions, batch 2"] = model.sample_actions("cpu", observation(2), None, 1)[1]
    out["after: positions(contract)"] = positions(model, obs, "contract")
    out["after: positions(openpi) on the model that now carries the layout"] = positions(model, obs, "openpi")
    assert model.sample_actions("cpu", obs, None, 1)[1] == compact
    assert model.sample_actions("cpu", observation(2), None, 1)[1] == compact
    assert positions(model, obs, "contract") == (15, 15)

    # the wrapper over the model that already carries the layout: the same input
    again = handed_model(model, obs, "contract")
    a, b_ = wrapped.input, again.input
    out["wrapper over the contract model: same tensors as the wrapper over the raw model"] = all(
        torch.equal(x, y) for x, y in zip([*a[0], *a[1], a[2], a[3], a[4]], [*b_[0], *b_[1], b_[2], b_[3], b_[4]]))

    # torch.compile on the model's sample_actions
    model2 = contract_model(Fake())
    torch.manual_seed(0)
    fixed = observation(1)
    eager = model2.sample_actions("cpu", fixed, None, 3)[0]
    model2.sample_actions = torch.compile(model2.sample_actions, backend="eager")
    calls = model2.preprocess_calls
    compiled = model2.sample_actions("cpu", fixed, None, 3)
    out["compiled: shape"] = compiled[1]
    out["compiled: same bits as eager"] = torch.equal(compiled[0], eager)
    out["compiled: batch 2 shape"] = model2.sample_actions("cpu", observation(2), None, 3)[1]
    out["compiled: preprocessing calls for 2 compiled calls"] = model2.preprocess_calls - calls
    assert compiled[1] == compact and torch.equal(compiled[0], eager)
    assert model2.sample_actions("cpu", observation(2), None, 3)[1] == compact

    # a batch whose elements disagree on the prompt mask is refused
    odd = observation(2)
    odd.tokenized_prompt_mask = torch.tensor([[1] * 5 + [0] * 4, [1] * 6 + [0] * 3], dtype=torch.bool)
    try:
        model2.sample_actions("cpu", odd, None, 1)
        out["differing prompt masks"] = "NOT refused"
    except ValueError as error:
        out["differing prompt masks"] = f"refused: {error}"
    for name, value in out.items():
        print(f"{name}: {value}")


if __name__ == "__main__":
    main()
