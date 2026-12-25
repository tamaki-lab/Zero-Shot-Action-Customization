"""LoRA branches with scale 0 are skipped only without gradients, and outputs do not change."""
from pathlib import Path
import sys
import unittest


ZEROSCOPE = Path(__file__).resolve().parents[1] / 'backends/zeroscope'

try:
    sys.path.insert(0, str(ZEROSCOPE))
    import torch
    from torch.utils.checkpoint import checkpoint
    from common.lora import LoraInjectedConv3d, LoraInjectedLinear
except ImportError as error:  # the ZeroScope environment is not installed
    raise unittest.SkipTest(f'ZeroScope training dependencies are missing: {error}')
finally:
    sys.path.remove(str(ZEROSCOPE))


def nested_linear(num_loras):
    """One LoRA per action wrapped around the same layer, as add_lora_to_model does."""
    layer = torch.nn.Linear(8, 8)
    loras = []
    for _ in range(num_loras):
        lora = LoraInjectedLinear(8, 8, bias=True, r=2, dropout_p=0.0)
        lora.linear = layer
        torch.nn.init.normal_(lora.lora_up.weight)
        layer = lora
        loras.append(lora)
    return layer, loras


def reference_forward(lora, x):
    """Every branch computed, also when its scale is 0."""
    inner = lora.linear
    base = reference_forward(inner, x) if isinstance(inner, LoraInjectedLinear) else inner(x)
    return base + lora.dropout(lora.lora_up(lora.selector(lora.lora_down(x)))) * lora.scale


def set_scales(loras, active):
    for i, lora in enumerate(loras):
        lora.scale = 1.0 if i == active else 0.0


class LoraSkipTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def test_skip_without_gradients_keeps_output(self):
        model, loras = nested_linear(4)
        set_scales(loras, 2)
        x = torch.randn(3, 8)
        with torch.no_grad():
            self.assertTrue(torch.allclose(model(x), reference_forward(model, x)))

    def test_training_computes_every_branch(self):
        model, loras = nested_linear(4)
        set_scales(loras, 2)
        x = torch.randn(3, 8)
        model(x).sum().backward()
        got = [p.grad.clone() for lora in loras for p in (lora.lora_up.weight, lora.lora_down.weight)]
        model.zero_grad(set_to_none=True)
        reference_forward(model, x).sum().backward()
        want = [p.grad for lora in loras for p in (lora.lora_up.weight, lora.lora_down.weight)]
        for g, w in zip(got, want):
            self.assertTrue(torch.allclose(g, w))
        # Inactive LoRAs get a zero gradient, as before the skip was added.
        self.assertTrue(torch.equal(loras[0].lora_down.weight.grad, torch.zeros_like(loras[0].lora_down.weight)))

    def test_checkpoint_recompute_under_other_scales(self):
        # The training step runs the spatial and temporal forward passes, then
        # the backward passes; the scales change in between, so the checkpointed
        # recomputation sees other scales than the original forward.
        model, loras = nested_linear(4)
        x = torch.randn(3, 8, requires_grad=True)
        for lora, weight in zip(loras, (0.5, 0.3, 0.0, 0.2)):  # composed LoRAs
            lora.scale = weight
        out = checkpoint(model, x, use_reentrant=False)
        set_scales(loras, 2)  # one LoRA when the backward recomputes
        out.sum().backward()

    def test_small_nonzero_scale_is_not_skipped(self):
        model, loras = nested_linear(2)
        loras[0].scale, loras[1].scale = 1e-6, 0.0
        x = torch.randn(3, 8)
        with torch.no_grad():
            self.assertTrue(torch.allclose(model(x), reference_forward(model, x)))

    def test_conv3d_skip(self):
        lora = LoraInjectedConv3d(4, 4, kernel_size=(3, 1, 1), padding=(1, 0, 0), r=2)
        torch.nn.init.normal_(lora.lora_up.weight)
        lora.scale = 0.0
        x = torch.randn(1, 4, 5, 2, 2)
        with torch.no_grad():
            self.assertTrue(torch.equal(lora(x), lora.conv(x)))


if __name__ == '__main__':
    unittest.main()
